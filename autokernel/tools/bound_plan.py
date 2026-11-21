"""Ideal-overlap lower bound of a plan: the step captured three times -- as is, with
only its compute tasks (communication tasks skipped: every comm-stream task and the transfer / collective / barrier
kinds), and with only its communication tasks -- each replayed as a CUDA graph; bound = max(compute-only,
comm-only), slowest rank.  Skipped tasks leave their outputs stale (timing only, no check).  A serial (ring /
streamed) op stays in the compute part with its own fetches, so for plans with serial ops the bound is not a strict
lower bound of perfect overlap (it already contains their in-op communication).
usage: torchrun --nproc_per_node=8 -m autokernel.tools.bound_plan --plan p.json --out bounds.jsonl"""
import argparse
import json
import os
import sys

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

COMM_KINDS = {"xfer", "coll", "barrier", "lam_ag", "copy", "flag_reset"}


def is_comm(t):
    return t.stream == "comm" or t.kind in COMM_KINDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=20)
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
    from autokernel.mesh.schedule import apply_recompute
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg, pred_us=d.get("pred_us", 0.0))
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    torch.cuda.synchronize()
    dist.barrier()
    orig = it.run_task
    res = {}
    import autokernel.runtime.interp as I
    import autokernel.runtime.serial_exec as SE
    real_wait = I.wait_value
    for part, keep in (("full", lambda t: True), ("compute", lambda t: not is_comm(t)), ("comm", is_comm)):
        it.run_task = (lambda t, keep=keep: orig(t) if keep(t) else None)
        if part != "full":
            # a skipped producer never writes the flags / progress words a kept task waits for: stream waits become
            # no-ops and the ERR word is set, which short-circuits every bounded in-kernel spin (timing only)
            I.wait_value = SE.wait_value = (lambda *a, **k: None)
            if getattr(it, "symm", None) is not None:
                it.symm.err.fill_(1)
        for _ in range(2):
            it.step()
        torch.cuda.synchronize()
        dist.barrier()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr, stream=it.sm):
            it.step()
        torch.cuda.synchronize()
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(args.iters):
            gr.replay()
        b.record()
        b.synchronize()
        ms = torch.tensor([a.elapsed_time(b) / args.iters], device="cuda")
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        res[part] = ms.item()
        I.wait_value = SE.wait_value = real_wait
        if getattr(it, "symm", None) is not None:
            it.symm.err.zero_()
        del gr
        torch.cuda.synchronize()
        dist.barrier()
    if rank == 0:
        rec = dict(plan=os.path.basename(args.plan), workload=d.get("workload"), pred_us=d.get("pred_us", 0.0),
                   full_ms=res["full"], compute_ms=res["compute"], comm_ms=res["comm"], bound_ms=max(res["compute"], res["comm"]),
                   n_comm_tasks=sum(1 for t in plan.tasks if is_comm(t)), n_tasks=len(plan.tasks))
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    dist.barrier()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
