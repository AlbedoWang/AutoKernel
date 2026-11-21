"""Time every task of a plan in situ (eager steps, CUDA events around each task on its stream after its dependency
waits) and write one row per priced item -- what tools/loop.py ingests into the price stores:
  kernel  a generated kernel without boundary hooks: its body (key = the kernel record's measure_key)
  leaf    a library op task: its leaf (key = price/leaf.leaf_key of the op under its tiling)
  program a serial (ring / streamed) op: its step program (key = the plan's step_real prog_key)
Every rank runs; the row's time is the median over steps of the slowest rank.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.measure_tasks --plan p.json --out m.jsonl [--steps 10]"""
import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    from autokernel.mesh.schedule import apply_recompute
    from autokernel.price.leaf import leaf_key
    from autokernel.runtime.harness import seeded_values
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    from autokernel.workloads.registry import workload
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    plan = lower(g, asg, pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0))
    it = Interpreter(g, plan, rank, world, seeded_values(g, 0), asg)
    for _ in range(args.warmup):
        it.step()
    torch.cuda.synchronize()
    # the event pair's own cost after the pre-task spin (interp.step(timing=...)): an empty interval, subtracted from
    # every task (on an H100: ~3.3 us; a 1-kernel op's interval is its graph-replay time + this)
    base = []
    with torch.cuda.stream(it.sm):
        for _ in range(20):
            torch.cuda._sleep(int(float(os.environ.get("AK_TIMING_SLEEP_US", 3000)) * 1980))
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(it.sm)
            e1.record(it.sm)
            torch.cuda.synchronize()
            base.append(e0.elapsed_time(e1) * 1e3)
    base_us = statistics.median(base)
    ids = [t.id for t in plan.tasks]
    per = {i: [] for i in ids}
    for _ in range(args.steps):
        dist.barrier()
        tm = {}
        it.step(timing=tm)
        torch.cuda.synchronize()
        x = torch.tensor([max(0.0, tm[i][0].elapsed_time(tm[i][1]) * 1e3 - base_us) if i in tm else 0.0 for i in ids],
                         dtype=torch.float64, device="cuda")
        dist.all_reduce(x, op=dist.ReduceOp.MAX)
        for i, v in zip(ids, x.tolist()):
            per[i].append(v)
    if rank == 0:
        kern = {k["anchor"]: k for k in d.get("kernels", [])}
        srs = d.get("step_real", {})
        rows = []
        for t in plan.tasks:
            us = statistics.median(per[t.id])
            row = dict(task=t.id, kind=t.kind, us=us)
            if t.kind == "kernel":
                k = kern.get(t.args["ops"][0]) or next((k for k in d.get("kernels", []) if t.id == f"K:{k['anchor']}"), None)
                if k is not None and not any(k.get("modes", {}).values()):
                    row.update(item="kernel", key=k.get("measure_key", ""), family=k.get("family"), pred_us=k.get("analytic_body_us"))
            elif t.kind == "op":
                op = g.op_by_name(t.args["op"])
                if op.phase != "opt" and op.name in asg.tilings:
                    row.update(item="leaf", key=leaf_key(g, op, asg.tilings[op.name]))
            elif t.kind == "serial":
                sr = srs.get(t.args["op"], {})
                if sr.get("prog_key"):
                    row.update(item="program", key=sr["prog_key"], family="program", pred_us=sr.get("pred_us"))
            rows.append(row)
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows)} task rows ({sum(1 for r in rows if r.get('item'))} priced items, event baseline "
              f"{base_us:.2f} us subtracted) -> {args.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
