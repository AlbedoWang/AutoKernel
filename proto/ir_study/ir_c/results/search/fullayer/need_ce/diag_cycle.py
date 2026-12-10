"""Need-ordered CE queues, the cycles: for one M0c expert's fused program at its M0c final starts with its fences
removed (price_all.py's "fence-free|fused", the variant that cycles), the nodes cost.schedule could not order:
cost.schedule is wrapped to keep the nodes and its predecessor relation (dependences + each resource queue's previous
node by Node.order, cost.py:820-835), and one cycle is extracted (depth-first over the predecessors); per node of
the cycle its kind, name, Node.order, the plan steps of its tasks, the edge into the next one (dependence or which
queue).  Then the counterfactual with D5's need (step3/d5_diag.py:55-68: a CE node keyed by the Node.order of the
earliest compute / merge launch on its receiver that depends on it -- node level, not the reading task's step):
whether that schedules.
usage (README section 5 environment): python -P diag_cycle.py CASE MESH "LABEL" 'KNOBS_JSON'"""
import json
import sys
from collections import defaultdict
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common import cost
from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options

ORIG = cost.schedule


def preds_of(nodes):
    queues = defaultdict(list)
    for k, nd in enumerate(nodes):
        for r in nd.res:
            queues[r].append(k)
    preds = defaultdict(dict)
    for k, nd in enumerate(nodes):
        for p in nd.deps:
            preds[k][p] = "dependence"
    for r, q in queues.items():
        q.sort(key=lambda k: nodes[k].order)
        for a, b in zip(q, q[1:]):
            preds[b].setdefault(a, f"queue {r}")
    return preds


def cycle(nodes):
    preds = preds_of(nodes)
    state, stack = {}, []

    def dfs(k):
        state[k] = 1
        stack.append(k)
        for p in preds[k]:
            if state.get(p) == 1:
                return stack[stack.index(p):] + [p]
            if p not in state:
                c = dfs(p)
                if c:
                    return c
        state[k] = 2
        stack.pop()
        return None
    sys.setrecursionlimit(100000)
    for k in range(len(nodes)):
        if k not in state:
            c = dfs(k)
            if c:
                return c, preds
    return None, preds


def main(cn, ms, label, knobs):
    cs, mesh = case(cn, "full"), MESH_NAMES[ms]
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    rows = json.load(open(f"proto/ir_study/ir_c/results/search/fullayer/m0c/out/2_baseline/b_baseline_{cn}_{ms}.json"))
    p = next(x for x in rows["programs"] if x["program"] == label and x["knobs"] == knobs)
    make = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == label and kn == knobs)
    fused, _ = fuse(cs, mesh, make(), m, tab, blocks)
    st = tuple((w, next(d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == a))
               for w, a in p["best"]["params"])
    plan = lower(cs, mesh, replace(fused, params=st, fences=()))
    kept = {}

    def keep(nodes):
        kept["nodes"] = nodes
        return ORIG(nodes)
    cost.schedule = keep
    try:
        cost.price(cs, plan, m, tab, blocks)
        print("schedules (no cycle)")
        return
    except ValueError as e:
        print(f"{label} {knobs} on {cn} {ms}, fences removed: {e}")
    finally:
        cost.schedule = ORIG
    nodes = kept["nodes"]
    cyc, preds = cycle(nodes)
    print(f"a cycle of {len(cyc) - 1} nodes (each waits for the next):")
    for a, b in zip(cyc, cyc[1:]):
        nd = nodes[a]
        steps = sorted({plan.tasks[i].step for i in nd.tasks})
        print(f"    {nd.kind} {nd.name} order {nd.order} task steps {steps[:3]}{'...' if len(steps) > 3 else ''} "
              f"<- {preds[a][b]}")

    class NodeNeed(cost._Run):
        def need_order(self):                               # D5's definition (d5_diag.py:55-68)
            users = defaultdict(list)
            for k, nd in enumerate(self.nodes):
                for q in nd.deps:
                    users[q].append(k)
            for k, nd in enumerate(self.nodes):
                if nd.kind == "ce":
                    d = nd.res[0][1]
                    need = [self.nodes[u].order for u in users[k] if self.nodes[u].kind in ("compute", "merge")
                            and ("compute", d) in self.nodes[u].res]
                    nd.order = (min(need) if need else (float("inf"), 0)) + nd.order
    try:
        r = NodeNeed(cs, plan, Blocks(cs, m, tab), {}).report()
        print(f"D5's node-level need (counterfactual, not the change): schedules, S1 {r.makespan * 1e3:.3f} ms")
    except ValueError as e:
        print(f"D5's node-level need (counterfactual): {e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
