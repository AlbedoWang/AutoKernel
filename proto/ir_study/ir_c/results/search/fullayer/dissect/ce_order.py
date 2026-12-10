"""Dissection, step 5: the copy-engine queue on the critical device with and without the #1's fence.  The #1 P and P
without its fence, both at P's weight starts, fused (milp.fuse of the unpacked program), lowered and priced by S1 in
this process (common/cost.price) to keep the Report's timeline: per variant the critical device d*, and every node
holding d*'s copy engine ("copy", d*) in its queue order -- cost.schedule (cost.py:820-846) runs each resource's
nodes in Node.order = (plan step, plan position) as an in-order FIFO, a node starting after its dependences and its
queue predecessor -- with the class it moves, its order, data-ready time (the latest finish of its dependences),
start, finish and how long it queued behind the previous copy (start - ready); also d*'s compute launches with the
wait before each (start - previous finish) and the class whose copy ended it.  Lower's fence is Builder.barrier
(builders.py:244-246): every task emitted after it gets a step past every earlier task's, so the fence moves the
fenced block's copies behind everything emitted before it in every copy queue.
usage (README section 5 environment): python -P ce_order.py CASE_MESH OUT.json"""
import json
import sys
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c.coarsen import unpack
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from lib import Case  # noqa: E402


def timeline(K, prog, m, tab, blocks):
    fused, _ = fuse(K.cs, K.mesh, unpack(K.cg, prog), m, tab, blocks)
    plan = lower(K.cs, K.mesh, replace(fused, params=K.P_starts))
    rep = price(K.cs, plan, m, tab, blocks)
    nodes, d = rep.nodes, rep.critical
    ready = {k: max((nodes[p].finish for p in nd.deps), default=0.0) for k, nd in enumerate(nodes)}

    def what(k):
        t = plan.tasks[nodes[k].tasks[0]]
        return t.op if isinstance(t, Compute) else t.tensor
    ce = sorted((k for k, nd in enumerate(nodes) if ("copy", d) in nd.res), key=lambda k: nodes[k].order)
    copies = [dict(node=k, kind=nodes[k].kind, moves=what(k), order=list(nodes[k].order), ready_us=ready[k] * 1e6,
                   start_us=nodes[k].start * 1e6, finish_us=nodes[k].finish * 1e6, dur_us=nodes[k].dur * 1e6,
                   queued_us=(nodes[k].start - ready[k]) * 1e6) for k in ce]
    comp = sorted((k for k, nd in enumerate(nodes) if ("compute", d) in nd.res), key=lambda k: nodes[k].order)
    launches, prev = [], 0.0
    for k in comp:
        nd = nodes[k]
        a = nd.after
        launches.append(dict(node=k, kind=nd.kind, what=what(k), start_us=nd.start * 1e6,
                             wait_us=(nd.start - prev) * 1e6, after=what(a) if a is not None else None,
                             after_kind=nodes[a].kind if a is not None else None))
        prev = nd.finish
    return dict(s1_ms=rep.makespan * 1e3, critical=d, breakdown={k: v * 1e3 for k, v in rep.breakdown.items()
                                                                 if isinstance(v, float)},
                copies=copies, launches=launches, steps=max(t.step for t in plan.tasks) + 1)


def main(name, out):
    K = Case(name)
    m, tab = load("h100x8")
    blocks = Blocks(K.cs, m, tab)
    res = {"#1": timeline(K, K.P, m, tab, blocks), "#1 without its fence": timeline(K, replace(K.P, fences=()), m,
                                                                                    tab, blocks)}
    print(f"{name}: the #1's fence {list(K.P.fences)} (first op {K.cg.macro_by_name[K.P.fences[0]].ops[0]})")
    for lab, r in res.items():
        b = r["breakdown"]
        print(f"\n## {lab}: S1 {r['s1_ms']:.3f} ms, critical device {r['critical']}, {r['steps']} plan steps; CE busy "
              f"{b['ce']:.3f}, wait comm {b['wait_comm']:.3f}, wait devices {b['wait_devices']:.3f} ms")
        print("copy queue into d* in FIFO order: moves | order (step, pos) | ready -> start (queued) -> finish us")
        for c in r["copies"]:
            print(f"    {c['moves']} | {c['order']} | {c['ready_us']:.1f} -> {c['start_us']:.1f} "
                  f"({c['queued_us']:+.1f}) -> {c['finish_us']:.1f}")
        print("d* launches with a wait > 1 us: what | start | wait | ended by")
        for x in r["launches"]:
            if x["wait_us"] > 1.0:
                print(f"    {x['what']} ({x['kind']}) | {x['start_us']:.1f} | {x['wait_us']:.1f} | {x['after']} "
                      f"({x['after_kind']})")
    a, b = ([c["moves"] for c in res[k]["copies"]] for k in res)
    print(f"\ncopy queue order on d*: same sequence of classes with and without the fence: {a == b}; "
          f"total queued time (start - ready) {sum(c['queued_us'] for c in res['#1']['copies']):.1f} us with, "
          f"{sum(c['queued_us'] for c in res['#1 without its fence']['copies']):.1f} us without")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
