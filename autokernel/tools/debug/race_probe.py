"""Locate a missing cross-stream dependency: a plan that is correct when every task is followed by a device
synchronize (check_all.py) but wrong in a normal step.  Every trial restores the persistent buffers (parameters, optimizer
states, inputs) from a snapshot, runs one eager step synchronizing after a chosen set of tasks, and checks the outputs
against the reference (harness.check).  Binary search over the issue order for the shortest prefix of synchronized
tasks that makes the step correct; then the single task whose synchronization alone fixes it (the producer side of
the race) and its neighbours are printed.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.debug.race_probe --plan p.json [--tol 5e-2]"""
import argparse
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--tol", type=float, default=5e-2)
    ap.add_argument("--delay_us", type=int, default=200, help="random delay (up to) before every comm-stream / kernel / "
                    "serial / transfer task (verify/soak.py's delay kernel): exposes races a warm run hides; 0 = off")
    ap.add_argument("--reps", type=int, default=3, help="a trial passes only if every repetition passes")
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.workloads.registry import workload
    from autokernel.runtime import lib
    from autokernel.search import export
    from autokernel.runtime.harness import _ref_bytes, agree, check, seeded_values
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.mesh.schedule import apply_recompute
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg)
    vals = seeded_values(g, 0)
    it = Interpreter(g, plan, rank, world, vals, asg)
    big = _ref_bytes(g, 4) > 0.35 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    ref = lib.reference(g, vals, dtype=torch.bfloat16 if big else torch.float32) if rank == 0 else None
    snap = {b: x.clone() for b, x in it.buf.items() if b.startswith(("P:", "S:", "I:"))}
    steps0 = {k: v.clone() for k, v in getattr(it, "adam_steps", {}).items()}
    order = [t.id for t in it.issue]
    torch.cuda.synchronize()
    dist.barrier()

    orig = it.run_task
    if args.delay_us:
        from autokernel.verify.soak import _delay_lib
        L = _delay_lib()
        ctr = torch.zeros(1, dtype=torch.int32, device="cuda")

        def run_task(t):
            if t.stream == "comm" or t.kind in ("kernel", "lam_ag", "serial", "xfer", "op_chunk"):
                L.ak_soak_delay(ctr.data_ptr(), args.delay_us, 1 + 7919 * rank, torch.cuda.current_stream().cuda_stream)
            return orig(t)
        it.run_task = run_task

    def trial(sync_ids):
        worst = 0.0
        for _ in range(args.reps):
            for b, x in snap.items():
                it.buf[b].copy_(x)
            for k, v in steps0.items():
                it.adam_steps[k].copy_(v)
            torch.cuda.synchronize()
            dist.barrier()
            it.step(on_task=lambda t: torch.cuda.synchronize() if t.id in sync_ids else None)
            torch.cuda.synchronize()
            w, _ = check(it, ref, args.tol, False)
            worst = max(worst, agree(w))
        return worst

    def log(*a):
        if rank == 0:
            print(*a, flush=True)
    w_none, w_all = trial(set()), trial(set(order))
    log(f"no sync: worst {w_none:.3e}   sync after every task: worst {w_all:.3e}   ({len(order)} tasks)")
    if not (w_none > args.tol and w_all <= args.tol):
        log("not a synchronization race (or not reproduced)")
    else:
        lo, hi = 0, len(order)                        # the shortest prefix [0, k) whose synchronization fixes the step
        while lo < hi:
            mid = (lo + hi) // 2
            if trial(set(order[:mid])) <= args.tol:
                hi = mid
            else:
                lo = mid + 1
        k = lo
        log(f"shortest synchronized prefix: {k} tasks; last one {order[k - 1] if k else None}")
        single = [i for i in range(max(0, k - 6), min(len(order), k + 2)) if trial({order[i]}) <= args.tol]
        tasks = {t.id: t for t in plan.tasks}
        for i in range(max(0, k - 6), min(len(order), k + 4)):
            t = tasks[order[i]]
            log(f"  {i:4d} {'*' if i in single else ' '} {t.kind:9s} {t.stream:5s} seg {t.seg:3d} issue {t.issue_seg:3d} "
                f"{t.id:34s} deps {t.deps[:4]}  outs {list((t.args.get('outs') or {}).values())[:3]}")
        log("(* = synchronizing after this task alone makes the step correct)")
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
