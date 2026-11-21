"""Which task sets the ERR word (a bounded in-kernel spin timed out)?  One eager step with a device synchronize and an
ERR read after every task; every rank reports the first task after which its ERR word is set, and the word (its low
bits encode the flag address / task the spin waited on).
usage: torchrun --nproc_per_node=8 -m autokernel.tools.debug.err_probe --plan p.json"""
import argparse
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--sync_after", default="all", help="all | none | comma list of task ids: synchronize (and read ERR) "
                    "only after these tasks")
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
    plan = lower(g, asg)
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    torch.cuda.synchronize()
    dist.barrier()
    print(f"[rank {rank}] flag buffers " + " ".join(f"{b}@{hex(x.data_ptr())}" for b, x in it.buf.items() if b.startswith("F:"))
          + f"  one@{hex(it.symm.one.data_ptr()) if it.symm is not None else None}", flush=True)
    first = []

    sel = None if args.sync_after == "all" else (set() if args.sync_after == "none" else set(args.sync_after.split(",")))

    def on_task(t):
        if sel is not None and t.id not in sel:
            return
        torch.cuda.synchronize()
        if it.symm is not None and not first:
            w = int(it.symm.err.view(torch.int32)[0].item()) & 0xffffffff
            if w:
                first.append((t.id, t.kind, t.stream, hex(w)))
    for s in range(args.steps):
        it.step(on_task=on_task)
        torch.cuda.synchronize()
        dist.barrier()
        w_end = int(it.symm.err.view(torch.int32)[0].item()) & 0xffffffff if it.symm is not None else 0
        if w_end and it.symm is not None:
            fl = {b: it.buf[b].view(torch.int32).tolist()[:16] for b in it.buf if b.startswith("F:")}
            print(f"[rank {rank}] flags {fl}  one {it.symm.one.view(torch.int32).tolist()[:4]}", flush=True)
        print(f"[rank {rank}] step {s}: first ERR after {first[0] if first else None}  ERR at step end {hex(w_end)}", flush=True)
        if it.symm is not None:
            it.symm.err.zero_()
        first.clear()
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
