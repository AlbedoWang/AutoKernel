"""One mesh-level serial task captured alone as a CUDA graph (after eager warm-up steps of the whole plan), with a
cuStreamWriteValue32 into pinned host memory after every fetch / compute / deliver / finish call of its SerialExec (on
the stream the call ran on): on a hang every rank prints the last marks reached.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.debug.serial_graph_probe --plan p.json --task O:op
           [--wait_s 30]"""
import argparse
import json
import os
import time

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--wait_s", type=float, default=30.0)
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
    import autokernel.runtime.serial_exec as SE
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg)
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    task = next(t for t in plan.tasks if t.id == args.task)

    def log(*a):
        print(f"[rank {rank}]", *a, flush=True)
    for _ in range(2):
        it.step()
    torch.cuda.synchronize()
    dist.barrier()
    log("warm", task.args.get("step_real"), "ce", task.args.get("ce"), "ce_push", task.args.get("ce_push"))
    marks = torch.zeros(4096, dtype=torch.int32, pin_memory=True)
    host = marks.numpy()
    names = []
    capturing = [False]

    def wrap(name):
        f = getattr(SE.SerialExec, name)

        def w(self, *a, **k):
            r = f(self, *a, **k)
            if capturing[0]:
                names.append(f"{name}{a[:1] if a and isinstance(a[0], int) else ''} "
                             f"on {'side' if torch.cuda.current_stream() == self.side else 'main'}")
                write_value(marks, len(names) - 1, 1)
            return r
        setattr(SE.SerialExec, name, w)
    for nm in ("fetch", "compute", "deliver", "finish", "carry_in"):
        if hasattr(SE.SerialExec, nm):
            wrap(nm)
    gr = torch.cuda.CUDAGraph()
    capturing[0] = True
    with torch.cuda.graph(gr, stream=it.sm):
        it.run_task(task)
    capturing[0] = False
    torch.cuda.synchronize()
    dist.barrier()
    log(f"captured {len(names)} marks")
    for rep in range(3):
        host[:] = 0
        dist.barrier()
        gr.replay()
        ev = torch.cuda.Event()
        ev.record()
        t0 = time.time()
        while not ev.query() and time.time() - t0 < args.wait_s:
            time.sleep(0.05)
        if ev.query():
            log(f"replay {rep}: complete")
            continue
        done = [i for i in range(len(names)) if host[i]]
        undone = [f"{i}:{names[i]}" for i in range(len(names)) if not host[i]]
        log(f"replay {rep}: HUNG; {len(done)}/{len(names)} marks; first undone {undone[:5]}; last done "
            f"{[names[i] for i in done[-3:]]}")
        os._exit(3)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
