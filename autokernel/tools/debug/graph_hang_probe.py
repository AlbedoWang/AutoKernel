"""Locate a task that never completes in CUDA-graph replay (a plan whose eager steps pass but whose replay hangs).
The step is captured as interp.capture() does (2 eager warm-up steps, barrier, capture on the compute stream), with a
cuStreamWriteValue32 after every task, on the task's stream, into pinned host memory: mark[i] = 1 once task i (issue
order) and everything before it on its stream are done.  The graph is replayed up to --replays times; while a replay
runs the host polls the marks (no device synchronize, so a hung GPU does not block it).  On a hang every rank prints
its incomplete tasks that have all their dependencies complete (the blocked frontier), per stream.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.debug.graph_hang_probe --plan p.json [--replays 20]
           [--wait_s 60]"""
import argparse
import json
import os
import sys
import time

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--wait_s", type=float, default=60.0)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.workloads.registry import workload
    from autokernel.search import export
    from autokernel.runtime.harness import seeded_values
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.runtime.sync import write_value
    from autokernel.mesh.schedule import apply_recompute
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg)
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    torch.cuda.synchronize()
    dist.barrier()                        # every peer's buffers initialized before any step can write its flags
    order = [t.id for t in it.issue]
    idx = {tid: i for i, tid in enumerate(order)}
    tasks = {t.id: t for t in plan.tasks}
    marks = torch.zeros(len(order), dtype=torch.int32, pin_memory=True)
    host = marks.numpy()

    def mark(t):
        write_value(marks, idx[t.id], 1)            # on the task's stream (step() calls on_task inside its stream)

    def log(*a):
        print(f"[rank {rank}]", *a, flush=True)
    def err():
        return int(it.symm.err.view(torch.int32)[0].item()) if it.symm is not None else 0
    log(f"ERR after init {err()}")
    for k in range(2):
        it.step()
        torch.cuda.synchronize()
        log(f"ERR after warm-up step {k} {err()}")
    dist.barrier()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=it.sm):
        it.step(on_task=mark)
    torch.cuda.synchronize()
    dist.barrier()
    log(f"captured {len(order)} tasks; ERR {err()}")
    for rep in range(args.replays):
        host[:] = 0
        dist.barrier()
        gr.replay()
        ev = torch.cuda.Event()
        ev.record()
        t0 = time.time()
        while not ev.query() and time.time() - t0 < args.wait_s:
            time.sleep(0.05)
        if ev.query():
            log(f"replay {rep}: complete ({int(host.sum())}/{len(order)} marks); ERR {err()}")
            continue
        done = {tid for tid, i in idx.items() if host[i]}
        log(f"replay {rep}: HUNG after {args.wait_s}s; {len(done)}/{len(order)} tasks done")
        for st in ("sm", "comm"):
            first = next((tid for tid in order if tasks[tid].stream == st and tid not in done), None)
            if first is not None:
                t = tasks[first]
                miss = [dd for dd in t.deps if dd not in done]
                log(f"  {st:4s} stream blocked at {idx[first]:4d} {t.kind:10s} seg {t.seg:3d} {first}  undone deps {miss[:4]}")
        later = [tid for tid in order if tid in done and idx[tid] > min(idx[x] for x in order if x not in done)]
        log(f"  done after the first undone task: {later[:6]}")
        sys.stdout.flush()
        os._exit(3)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
