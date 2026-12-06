"""IR E at toy size: the e-graph of a case built from the rules under toy bounds (no time level, no local part), its
classes hash-consed by their denotation (what every device holds), and its extraction by a Gurobi ILP over an additive
proxy cost.  It validates the encoding only (README section 4.7: a toy solve, never timed as a result): the extracted
term is rebuilt as a program, lowered and checked.  The full-bound sizes are counted, not built (count.py).
Usage: python egraph.py CASE MESH_INDEX (prints the e-graph and ILP sizes and the check of the extracted plan).

Classes: made (t, per device (box, coverage)) -- written by op nodes or initial residency; need (t, per device box) --
read by op nodes.  Nodes: op (one per op and tiling; children: its need classes), leaf (inputs at their contract;
parameters directly in every need class: a weight starts where it is read), hold / fetch (a need class from a made
class of the same tensor).  Every supply node reads a made class and every op node reads need classes, so the e-graph
is acyclic by construction (no ordering variables)."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from autokernel.mesh.partial import op_kernel_graph
from proto.ir_study.common.builders import coverage, covers, intersect, ivs, masked, project
from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_e import rules as RU
from proto.ir_study.ir_e.tile import Choice, atoms, program, region


@dataclass
class EGraph:
    case: object
    mesh: tuple
    classes: dict           # class key -> [node index]
    nodes: list             # (kind, info, child class keys, cost)
    roots: list             # root class keys

    def sizes(self):
        kinds = defaultdict(int)
        for kind, *_ in self.nodes:
            kinds[kind] += 1
        made = sum(1 for k in self.classes if k[0] == "v")
        return dict(classes=len(self.classes), made=made, need=len(self.classes) - made, nodes=len(self.nodes),
                    **{f"{k}_nodes": v for k, v in sorted(kinds.items())},
                    child_rows=sum(len(n[2]) for n in self.nodes))


def _volume(g, axes, box):
    return math.prod(sum(hi - lo for lo, hi in ivs(g, box, a)) for a in axes)


def evaluable(g, o):
    """an op check.py can execute (it has an expression) with one output (the toy's made classes are per output)"""
    op = g.op_by_name(o)
    return op_kernel_graph(g, op) is not None and len(op.outputs) == 1


def build(case, mesh, levels=0, locals_=()):
    if levels:
        raise ValueError("the toy e-graph has no time levels (stream classes are counted in count.py)")
    g, W, nbits = case.g, math.prod(n for _, n in mesh), len(atoms(mesh))
    classes, nodes = defaultdict(list), []
    made, needs = defaultdict(set), defaultdict(set)

    def add(key, kind, info, kids, cost):
        classes[key].append(len(nodes))
        nodes.append((kind, info, tuple(kids), cost))

    for o in case.ops:
        if not evaluable(g, o):
            continue
        op = g.op_by_name(o)
        y, = op.outputs
        c = case.class_of[y]
        for T in RU.tilings(g, op, nbits, levels, locals_):
            live = {d: r for d in range(W) for r in [region(g, op, T, d, (), nbits)] if not masked(g, op, r)}
            out = ("v", c, tuple((d, project(g, op, r, y), coverage(g, op, y, r)) for d, r in live.items()))
            kids = []
            for x in dict.fromkeys(op.inputs):
                key = ("n", x, tuple((d, project(g, op, r, x)) for d, r in live.items()))
                needs[x].add(key)
                kids.append(key)
            add(out, "op", (o, T), kids, max(_volume(g, op.iter_axes, r) for r in live.values()))
            made[c].add(out)
    inputs, contract = case.io(mesh)
    for x, places in inputs.items():
        key = ("v", x, tuple((d, b, None) for d, b in places))
        add(key, "leaf", x, (), 0)
        made[x].add(key)
    roots = []
    for x, places in contract.items():
        key = ("n", x, tuple(places))
        needs[x].add(key)
        roots.append(key)
    for x, keys in needs.items():
        esize = g.tensors[x].esize
        for n in keys:
            if x in case.params:            # a weight starts where it is read: memory, the proxy cost
                add(n, "leaf", x, (), sum(_volume(g, leaves(g, x), b) for _, b in n[2]) * esize)
                continue
            for v in made[x]:
                held = {d: (b, cov) for d, b, cov in v[2]}
                if all(d in held and held[d][1] is None and covers(g, [held[d][0]], b) for d, b in n[2]):
                    add(n, "hold", x, (v,), 0)
                    continue
                cost = 0
                for d, b in n[2]:
                    if any(cov is not None for _, cov in held.values()):   # a reduction of the partials
                        cost += _volume(g, leaves(g, x), b) * sum(1 for e, (hb, _) in held.items()
                                                                  if e != d and intersect(g, hb, b) is not None)
                    else:
                        got = intersect(g, held[d][0], b) if d in held else None
                        cost += _volume(g, leaves(g, x), b) - (_volume(g, leaves(g, x), got) if got else 0)
                add(n, "fetch", x, (v,), cost * esize)
    return EGraph(case, tuple(mesh), dict(classes), nodes, roots)


def ilp(eg, threads=8):
    """the extraction ILP (gurobipy model, binary x per node): every root class has a chosen node; a chosen node's
    child classes have chosen nodes; one op node per op; one producer per class with alternatives (G'); min sum cost"""
    import gurobipy as gp
    m = gp.Model("ir_e_extract")
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    x = m.addVars(len(eg.nodes), vtype=gp.GRB.BINARY, name="x")
    for r in eg.roots:
        m.addConstr(gp.quicksum(x[i] for i in eg.classes[r]) == 1)
    per_op, per_class = defaultdict(list), defaultdict(set)
    for i, (kind, info, kids, _) in enumerate(eg.nodes):
        for k in kids:
            m.addConstr(x[i] <= gp.quicksum(x[j] for j in eg.classes[k]))
        if kind == "op":
            per_op[info[0]].append(i)
    g = eg.case.g
    for o, idx in per_op.items():
        m.addConstr(gp.quicksum(x[i] for i in idx) <= 1)
        per_class[eg.case.class_of[g.op_by_name(o).outputs[0]]].add(o)
    for ops in per_class.values():
        if len(ops) > 1:
            m.addConstr(gp.quicksum(x[i] for o in ops for i in per_op[o]) <= 1)
    m.setObjective(gp.quicksum(n[3] * x[i] for i, n in enumerate(eg.nodes) if n[3]), gp.GRB.MINIMIZE)
    m.update()
    return m, x


def extract(eg, threads=8):
    """solve the extraction ILP; -> (the extracted term as a program, model statistics)"""
    m, x = ilp(eg, threads)
    m.optimize()
    if m.Status != 2:
        raise RuntimeError(f"extraction ILP status {m.Status}")
    chosen = [eg.nodes[i] for i in range(len(eg.nodes)) if x[i].X > 0.5]
    choose = {info[0]: Choice(info[1]) for kind, info, _, _ in chosen if kind == "op"}
    g = eg.case.g
    choice = {eg.case.class_of[g.op_by_name(o).outputs[0]]: o for o in choose}
    choice = {c: o for c, o in choice.items() if len(eg.case.alternatives.get(c, ())) > 1}
    stats = dict(vars=m.NumVars, rows=m.NumConstrs, objective=m.ObjVal, chosen=len(chosen))
    return program(eg.case, eg.mesh, choose, choice=choice, name="ilp-extracted"), stats


if __name__ == "__main__":
    import sys
    from proto.ir_study.common.cases import MESHES, case
    from proto.ir_study.common.catalog import family
    from proto.ir_study.common.check import check
    from proto.ir_study.common.signature import signature
    from proto.ir_study.ir_e.tile import lower
    cs, mesh = case(sys.argv[1]), MESHES[int(sys.argv[2])]
    eg = build(cs, mesh)
    print("e-graph", eg.sizes())
    term, stats = extract(eg)
    print("ilp", stats)
    plan = lower(term)
    r = check(cs, plan)
    print("check ok", r.ok, r.error, "family", family(cs, plan))
    print(signature(cs, plan).describe())
