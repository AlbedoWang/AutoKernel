"""Locate a device-side hang of a plan: one eager step with an event after every task (and every serial-op step),
then every rank reports, after a grace period, the first event that has not completed.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.debug.hang_probe --plan p.json [--wait 60]"""
import argparse
import json
import os
import time

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--wait", type=float, default=60)
    ap.add_argument("--steps", type=int, default=1, help="eager steps back to back (the trace covers the last one; "
                    "earlier ones run untraced, like the harness's warm-up steps before a capture)")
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
    plan = lower(g, asg, pred_us=d.get("pred_us", 0.0))
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    torch.cuda.synchronize()
    dist.barrier()
    trace = []
    orig = it.run_task

    def run_task(t):
        r = orig(t)
        ex = getattr(it, "serials", {}).get(t.id)
        if ex is not None and ex.trace is None:
            pass
        return r

    # serial ops record their own step events into the same list
    import autokernel.runtime.serial_exec as SE
    init = SE.SerialExec.__init__

    def init2(self, *a, **k):
        init(self, *a, **k)
        self.trace = trace
    SE.SerialExec.__init__ = init2
    # every step traced (a hang may sit in any of the back-to-back steps); entries tagged with the step index
    for s in range(args.steps):
        n0 = len(trace)
        it.step(trace=trace)
        trace[n0:] = [((s, t), ev) for t, ev in trace[n0:]]
    t0 = time.time()
    while time.time() - t0 < args.wait:
        if all(ev.query() for _, ev in trace):
            break
        time.sleep(1)

    def name(x):
        s, t = x
        return f"s{s} " + (t if isinstance(t, str) else f"{t.kind} {t.stream} {t.id}")
    pending = [(i, name(x)) for i, (x, ev) in enumerate(trace) if not ev.query()]
    print(f"[rank {rank}] {len(trace)} events, {len(pending)} pending; first pending: {pending[:3]}", flush=True)
    for st in ("sm", "comm"):
        p = [(i, name(x)) for i, (x, ev) in enumerate(trace) if not ev.query() and not isinstance(x[1], str) and x[1].stream == st]
        if p:
            print(f"[rank {rank}]   first pending on {st}: {p[0]}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
