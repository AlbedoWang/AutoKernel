"""Locate a numerical deviation inside a plan: one eager step, then every op output buffer (B:<tensor>) compared with the
fp32 single-GPU reference of that tensor, in task order -- the first tensor far above the rest is where it starts.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.check_all --plan p.json"""
import argparse
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    from autokernel.workloads.registry import workload
    from autokernel.runtime import lib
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
    vals = seeded_values(g, 0)
    it = Interpreter(g, plan, rank, world, vals, asg)
    from autokernel.runtime.harness import _ref_bytes
    big = _ref_bytes(g, 4) > 0.35 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    ref = lib.reference(g, vals, dtype=torch.bfloat16 if big else torch.float32) if rank == 0 else None
    torch.cuda.synchronize()
    dist.barrier()
    # every output buffer right after its producing task (later tasks may reuse a dead buffer's arena memory)
    def on_task(t):
        torch.cuda.synchronize()
        for o, bid in (t.args.get("outs") or {}).items():
            if not bid.startswith("B:") or o not in g.tensors:
                continue
            rel = it.rel_error(bid, o, ref[o] if ref is not None else None)
            if rank == 0:
                print(f"{t.kind:7s} {t.id:28s} {o:12s} rel {rel:.2e}", flush=True)
    it.step(on_task=on_task)
    torch.cuda.synchronize()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
