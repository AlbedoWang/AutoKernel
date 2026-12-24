"""NCCL collectives over mesh subgroups.

Every group of one mesh dim runs the collective at the same time (as in a plan: a transfer along dim a runs on all
a-groups at once); CUDA-graph timing, median of trials.  Message size convention (price/transfer.py):
all-gather / all-to-all = bytes each rank ends up holding, reduce-scatter / all-reduce = bytes each rank holds before.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.profile_subgroups --out subgroups.jsonl"""
import argparse
import json
import os
import statistics

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

PRIMS = ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "rotation")


def groups_of(world, rank):
    assert world == 16 and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    hosts = [None] * world
    import socket
    dist.all_gather_object(hosts, socket.gethostname())
    assert len(set(hosts)) == 2 and hosts == [hosts[0]]*8 + [hosts[-1]]*8
    assert int(os.environ["LOCAL_RANK"]) == rank % 8
    for ppn in (1, 2, 4, 8):
        groups = [[i + host*8 for host in range(2) for i in range(start,start+ppn)]
                  for start in range(0,8,ppn)]
        for gr in groups:
            pg = dist.new_group(gr) if ppn < 8 else dist.group.WORLD
            if rank in gr:
                mine = (gr,pg)
        yield f"2x{ppn}", 2*ppn, *mine


def run_prim(prim, nbytes, n, pg, dtype=torch.bfloat16):
    es = torch.tensor([], dtype=dtype).element_size()
    m = nbytes // es
    if prim == "all_gather":
        src = torch.ones(m // n, dtype=dtype, device="cuda")
        dst = torch.empty(m, device="cuda", dtype=dtype)
        return lambda: dist.all_gather_into_tensor(dst, src, group=pg)
    if prim == "reduce_scatter":
        src = torch.ones(m, dtype=dtype, device="cuda")
        dst = torch.empty(m // n, device="cuda", dtype=dtype)
        return lambda: dist.reduce_scatter_tensor(dst, src, group=pg)
    if prim == "all_reduce":
        x = torch.zeros(m, dtype=dtype, device="cuda")
        return lambda: dist.all_reduce(x, group=pg)
    r = dist.get_rank(pg)
    if prim == "rotation":
        send = [m if i == (r+1)%n else 0 for i in range(n)]
        recv = [m if i == (r-1)%n else 0 for i in range(n)]
    else:
        assert prim == "all_to_all" and m % n == 0
        send = recv = [m//n if i != r else 0 for i in range(n)]
    src = torch.ones(sum(send), device="cuda", dtype=dtype)
    dst = torch.empty_like(src)
    return lambda: dist.all_to_all_single(dst, src, recv, send, group=pg)


def time_graph(fn, iters, trials=5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        t = torch.tensor([a.elapsed_time(b) / iters * 1e3], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        res.append(t.item())
    del g
    return statistics.median(res), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_log", type=int, default=12)
    ap.add_argument("--max_log", type=int, default=30)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    cases = groups_of(world, rank)
    rows = []
    for label, n, members, pg in cases:
        for prim in PRIMS:
            minimum = 1 if prim in ("rotation","all_reduce") else n.bit_length()
            for lg in range(max(minimum,args.min_log), args.max_log + 1):
                nbytes = 1 << lg
                fn = run_prim(prim, nbytes, n, pg)
                iters = max(3, min(200, int(2e9 / max(nbytes, 1) * 0.05)))
                us, samples = time_graph(fn, iters)
                del fn
                row = dict(group=label, n=n, prim=prim, bytes=nbytes, us=us, contiguous=members == list(range(members[0], members[0] + n)))
                rows.append(row)
                if rank == 0:
                    print(json.dumps(dict(row, samples_us=samples, iters=iters)), flush=True)
                torch.cuda.empty_cache()
    if rank == 0:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
