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

PRIMS = ("all_gather", "reduce_scatter", "all_reduce", "all_to_all")


def groups_of(shape, rank):
    """[(label, n, members, ProcessGroup)] for every dim of a 2-D mesh (high dim major); every rank builds all"""
    A, Bn = shape
    out = []
    for dim in ("a", "b"):
        mine = None
        if dim == "a":
            grps = [[a * Bn + b for a in range(A)] for b in range(Bn)]
        else:
            grps = [[a * Bn + b for b in range(Bn)] for a in range(A)]
        for gr in grps:
            pg = dist.new_group(gr)
            if rank in gr:
                mine = (gr, pg)
        out.append((f"{A}x{Bn}:{dim}", len(mine[0]), mine[0], mine[1]))
    return out


def run_prim(prim, nbytes, n, pg, dtype=torch.bfloat16):
    es = torch.tensor([], dtype=dtype).element_size()
    m = max(n, nbytes // es // n * n)                     # elements a rank holds (divisible by n)
    if prim == "all_gather":
        src = torch.randn(m // n, device="cuda").to(dtype)
        dst = torch.empty(m, device="cuda", dtype=dtype)
        return lambda: dist.all_gather_into_tensor(dst, src, group=pg)
    if prim == "reduce_scatter":
        src = torch.randn(m, device="cuda").to(dtype)
        dst = torch.empty(m // n, device="cuda", dtype=dtype)
        return lambda: dist.reduce_scatter_tensor(dst, src, group=pg)
    if prim == "all_reduce":
        x = torch.randn(m, device="cuda").to(dtype)
        return lambda: dist.all_reduce(x, group=pg)
    src = torch.randn(m, device="cuda").to(dtype)
    dst = torch.empty(m, device="cuda", dtype=dtype)
    return lambda: dist.all_to_all_single(dst, src, group=pg)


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
    return statistics.median(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_log", type=int, default=12)
    ap.add_argument("--max_log", type=int, default=30)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    cases = [("8", world, list(range(world)), dist.group.WORLD)]
    for shape in ((2, 4), (4, 2)):
        cases += groups_of(shape, rank)
    rows = []
    for label, n, members, pg in cases:
        for prim in PRIMS:
            for lg in range(args.min_log, args.max_log + 1):
                nbytes = 1 << lg
                fn = run_prim(prim, nbytes, n, pg)
                iters = max(3, min(200, int(2e9 / max(nbytes, 1) * 0.05)))
                us = time_graph(fn, iters)
                row = dict(group=label, n=n, prim=prim, bytes=nbytes, us=us, contiguous=members == list(range(members[0], members[0] + n)))
                rows.append(row)
                if rank == 0:
                    print(json.dumps(row), flush=True)
                torch.cuda.empty_cache()
    if rank == 0:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
