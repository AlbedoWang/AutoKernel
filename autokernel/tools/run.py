"""Run plan JSONs: lowering (incl. generated-kernel tasks) + the harness (runtime/harness.py) with the interpreter:
correctness vs the fp32 reference, CUDA-graph timing, JSONL record.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.run --plan plans/x.json [--out r.jsonl]"""
import argparse
import json
import os
import sys

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.runtime import harness
from autokernel.runtime.lower import lower, summary
from autokernel.search import export


def _numel(g, t):
    def size(a):
        ax = g.axes[a]
        if ax.parts:                                   # composite axis (e.g. hd = h x d)
            n = 1
            for p in ax.parts:
                n *= size(p)
            return n
        return ax.size
    n = 1
    for a in g.tensors[t].axes:
        n *= size(a)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, nargs="+")
    ap.add_argument("--out", default="")
    ap.add_argument("--tol", type=float, default=5e-2)
    ap.add_argument("--ref", default="auto", choices=["auto", "fp32", "bf16", "none"],
                    help="the single-GPU reference: auto (fp32 if it fits, else bf16), or none: timed only (whole models too "
                         "large for one GPU; tools/check_ops.py checks them op by op)")
    ap.add_argument("--legacy", action="store_true", help="plans saved before constructed fragments: re-derive their "
                    "tasks from the decisions (default: strict assembly of the saved fragments)")
    ap.add_argument("--soak", type=int, default=0, help="gate G3: replays of a delay-injected capture of the step (verify/soak.py)")
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.workloads.registry import workload
    for pf in args.plan:
        d = json.load(open(pf))
        g, _ = workload(d["workload"])
        asg = export.plan_from_json(d)
        asg.kernels = d.get("kernels", [])
        kw = dict(pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0), meta=dict(workload=d["workload"]))
        if args.legacy:
            # a plan saved before fragments: its tasks are re-derived from the decisions (not the selected execution)
            if asg.graph is None:
                from autokernel.mesh.schedule import apply_recompute
                g, asg = apply_recompute(g, asg)
            plan = lower(g, asg, **kw)
        else:
            # the selected fragments are instantiated as saved (PLAN_redesign 3.6; the lowering restores the solved
            # graph -- extraction, recompute clones -- from the plan)
            from autokernel.runtime.lower import assemble
            plan = assemble(g, asg, **kw)
        if rank == 0:
            print("plan:", os.path.basename(pf), summary(plan), "kernel tasks:", sum(1 for t in plan.tasks if t.kind == "kernel"), flush=True)
        wd = d["workload"]
        from autokernel.workloads.registry import tag as wl_tag
        tag = wl_tag(wd) + f" plan:{os.path.basename(pf)}"
        # the single-GPU reference holds every global tensor: fp32 unless that would not fit next to the plan's own
        # buffers (then bf16; the tolerance is relative to bf16 rounding either way)
        ref_bytes = sum(4 * _numel(g, t) for t in g.tensors)
        big = ref_bytes > 0.35 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory and \
            not os.environ.get("AK_REF_FP32")       # (AK_REF_FP32=1: an fp32 reference whenever it fits at all)
        post = None
        if args.soak:
            from autokernel.verify.soak import soak
            post = lambda it, ref, ok: soak(it, ref, ok, n=args.soak)          # noqa: E731
        ref_dtype = (torch.bfloat16 if wd.get("case") in ("C4", "W4") or big else torch.float32)
        ref_dtype = dict(auto=ref_dtype, fp32=torch.float32, bf16=torch.bfloat16, none=None)[args.ref]
        harness.run(g, asg, plan, rank, world, tag=tag, out=args.out or None, tol=args.tol, ref_dtype=ref_dtype,
                    post=post if ref_dtype is not None else None,
                    ref_auto=args.ref == "auto" and wd.get("case") not in ("C4", "W4"))
        torch.cuda.synchronize()
        dist.barrier()
    # every record is written and every rank is past the last barrier: leave without the communicator / symmetric-
    # memory teardown, which can hang at interpreter exit after graph captures with in-kernel peer waits
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
