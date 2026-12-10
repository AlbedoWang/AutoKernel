"""Need-ordered CE queues, executor alignment: per plan JSON given (a plans.py record the H100 executed), its Plan
re-priced by this tree's S1 (the need order), its S1 section regenerated (plans.report_json) and written next to the
record as a new plan JSON (OUT_DIR/<name>); then per device r, offline, the executor's copy queue exactly as
h100_anchor/execute.py:543 builds it from a plan JSON's S1 nodes -- sorted(k for nodes with ["copy", r] in res, key=
order) -- against the S1 timeline's own order of that queue (the nodes holding ("copy", r) by start, then order:
cost.schedule runs a queue as a FIFO, so its starts are non-decreasing in queue order); also whether the
executor's queue changed against the record's old S1 section.
usage (README section 5 environment): python -P exec_align.py OUT_DIR PLAN.json ..."""
import json
import os
import sys

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.h100_anchor.plans import plan_from, report_json


def exec_queue(nodes, r):
    """execute.py:543: the copy queue of rank r from a plan JSON's S1 nodes"""
    return sorted((k for k, nd in enumerate(nodes) if ["copy", r] in nd["res"]), key=lambda k: nodes[k]["order"])


def main(out, paths):
    os.makedirs(out, exist_ok=True)
    m, tab = load("h100x8")
    for p in paths:
        d = json.load(open(p))
        cs = case(d["case"], "full")
        plan = plan_from(d["plan"])
        rep = price(cs, plan, m, tab, Blocks(cs, m, tab))
        new = report_json(rep)
        new_nodes = json.loads(json.dumps(new["nodes"]))        # as the executor reads them (lists)
        old_nodes = d["s1"]["nodes"]
        world = max(dev for nd in new_nodes for _, dev in nd["res"]) + 1
        same, changed = [], []
        for r in range(world):
            q = exec_queue(new_nodes, r)
            s1 = sorted((k for k, nd in enumerate(rep.nodes) if ("copy", r) in nd.res),
                        key=lambda k: (rep.nodes[k].start, rep.nodes[k].order))
            same.append(q == s1)
            changed.append(q != exec_queue(old_nodes, r))
        rec = dict(d, s1=new, s1_old_makespan=d["s1"]["makespan"], s1_order="need-ordered CE queues (fullayer/need_ce)")
        json.dump(rec, open(os.path.join(out, os.path.basename(p)), "w"))
        print(f"{os.path.relpath(p)}: S1 {d['s1']['makespan'] * 1e3:.3f} -> {rep.makespan * 1e3:.3f} ms; executor copy "
              f"queue == new S1 queue order on every device: {all(same)} ({sum(same)}/{world}); queue order changed "
              f"against the old S1 section on {sum(changed)}/{world} devices; written {os.path.join(out, os.path.basename(p))}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
