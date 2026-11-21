"""Where a plan's time goes: torch.profiler over eager steps, kernels attributed to the interpreter task that launched
them (rank 0 prints; every rank runs).  Per task: GPU time of its kernels (compute vs NCCL vs copies) and count.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.profile_plan --plan p.json [--steps 3] [--out prof.json]"""
import argparse
import collections
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--graph", action="store_true", help="profile CUDA-graph replays (kernel names only, no task attribution)")
    ap.add_argument("--trace", default="", help="--graph: rank 0 writes a chrome trace of the profiled replays here")
    ap.add_argument("--bound_out", default="", help="--graph: append the ideal-overlap lower bound (per rank the GPU "
                    "kernel time of compute and of communication (NCCL, copies) per step; bound = max over ranks of the larger)")
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    from autokernel.workloads.registry import workload
    from autokernel.search import export
    from autokernel.runtime.harness import seeded_values
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.mesh.schedule import apply_recompute
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg, pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0))
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(3):
        it.step()
    torch.cuda.synchronize()
    dist.barrier()
    if args.graph:
        it.capture()
        for _ in range(3):
            it.replay()
        torch.cuda.synchronize()
        dist.barrier()
        acts = [torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as prof:
            for _ in range(args.steps):
                it.replay()
            torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        dist.barrier()
        a.record()
        for _ in range(10):
            it.replay()
        b.record()
        b.synchronize()
        if rank == 0 and args.trace:
            prof.export_chrome_trace(args.trace)
        if args.bound_out:
            comp = comm = 0.0
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    us = (e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total) / args.steps
                    n = e.name.lower()
                    if "nccl" in n or "copy" in n or "memcpy" in n:
                        comm += us
                    elif "memset" not in n:
                        comp += us
            per = [None] * world
            dist.all_gather_object(per, (comp, comm))
            if rank == 0:
                rec = dict(plan=os.path.basename(args.plan), workload=d.get("workload"), pred_us=d.get("pred_us", 0.0),
                           graph_us=a.elapsed_time(b) / 10 * 1e3, compute_us=[x[0] for x in per], comm_us=[x[1] for x in per],
                           bound_us=max(max(x) for x in per))
                with open(args.bound_out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if rank == 0:
            kt, kn = collections.Counter(), collections.Counter()
            span = [float("inf"), 0.0]
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    kt[e.name[:100]] += e.device_time_total / args.steps if hasattr(e, "device_time_total") else e.cuda_time_total / args.steps
                    kn[e.name[:100]] += 1
            print(f"plan {os.path.basename(args.plan)} pred {d.get('pred_us', 0):.1f} us  graph step {a.elapsed_time(b) / 10 * 1e3:.1f} us")
            cls = collections.Counter()
            for n, us in kt.items():
                c = "nccl" if "nccl" in n.lower() else ("copy" if ("copy" in n.lower() or "Memcpy" in n or "Memset" in n) else
                                                        ("gemm" if ("nvjet" in n or "gemm" in n.lower() or "sm90_xmma" in n) else
                                                         ("attn" if "sdpa" in n or "flash" in n else "other")))
                cls[c] += us
            print("  by class (kernel us per step):", {k: round(v, 1) for k, v in cls.most_common()})
            for n, us in kt.most_common(25):
                print(f"  {us:9.1f} x{kn[n] // args.steps:4d}  {n}")
        dist.barrier()
        os._exit(0)
    orig = it.run_task

    def run_task(t):
        with torch.profiler.record_function(f"T|{t.kind}|{t.id}"):
            return orig(t)
    it.run_task = run_task
    acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=acts) as prof:
        for _ in range(args.steps):
            it.step()
        torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    dist.barrier()
    a.record()
    for _ in range(args.steps):
        it.step()
    b.record()
    b.synchronize()
    eager_ms = a.elapsed_time(b) / args.steps
    if rank != 0:
        dist.barrier()
        os._exit(0)
    # attribute every GPU kernel to the innermost task range on its launching thread (correlation via the profiler's
    # parent linkage: kernels carry the CPU op that launched them; walk up to a T| range)
    per_task = collections.defaultdict(lambda: collections.Counter())
    count = collections.Counter()
    events = prof.events()
    by_id = {e.id: e for e in events}
    def task_of(e):
        p = e.cpu_parent
        while p is not None:
            if p.name.startswith("T|"):
                return p.name
            p = p.cpu_parent
        return None
    for e in events:
        if e.device_type != torch.autograd.DeviceType.CPU:
            continue
        for k in e.kernels:
            tk = task_of(e) if not e.name.startswith("T|") else e.name
            cls = "nccl" if "nccl" in k.name.lower() else ("copy" if ("copy" in k.name.lower() or "Memcpy" in k.name) else "compute")
            per_task[tk or "?"][cls] += k.duration / args.steps
            count[tk or "?"] += 1
    rows = sorted(per_task.items(), key=lambda kv: -sum(kv[1].values()))
    tot = collections.Counter()
    print(f"plan {os.path.basename(args.plan)} pred {d.get('pred_us', 0):.1f} us  eager step {eager_ms * 1e3:.1f} us")
    print(f"{'task':70s} {'compute':>9s} {'nccl':>9s} {'copy':>9s} {'n':>5s}")
    for tk, c in rows:
        tot.update(c)
        print(f"{tk[:70]:70s} {c['compute']:9.1f} {c['nccl']:9.1f} {c['copy']:9.1f} {count[tk] // args.steps:5d}")
    print(f"{'TOTAL (kernel time, us)':70s} {tot['compute']:9.1f} {tot['nccl']:9.1f} {tot['copy']:9.1f}")
    # the top kernels
    kt = collections.Counter()
    for e in events:
        for k in getattr(e, "kernels", []):
            kt[k.name[:90]] += k.duration / args.steps
    print("top kernels:")
    for n, us in kt.most_common(15):
        print(f"  {us:9.1f}  {n}")
    if args.out:
        json.dump(dict(plan=args.plan, eager_us=eager_ms * 1e3, tasks={k: dict(v) for k, v in rows}), open(args.out, "w"), indent=1)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
