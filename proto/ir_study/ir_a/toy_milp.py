"""Toy-size validation of IR A's graph-level encoding (NOTES.md section 6): the feasible set of the MILP equals the
legal class-level programs counted by brute force.  Not a timing result.

Instance: the first three consecutive ops of C3 (topological order) with one splittable axis each, each reading the
previous one's output; flat mesh; choices = signature classes (space.signature_classes).  Variables:
  x[o, c]          op o runs class c in a nest of its own
  z[R, n]          the contiguous run R (>= 2 ops) is one nest of trip count n (compute_at)
  w[R, n, o, c]    member o of nest (R, n) runs class c (a class whose time level 1 has trip count n)
  y[e, l, m]       edge e = (p, c, t) crossing a nest boundary moves t from producer layout l to consumer layout m
Rows:
  cover            sum_c x[o, c] + sum_{R ∋ o, n, c} w[R, n, o, c] = 1                       per op
  member           sum_c w[R, n, o, c] = z[R, n]                                            per (R, n, o in R)
  satisfy          sum_l y[e, l, m] = sum_{choices of the consumer with layout m, outside nests holding p}   per (e, m)
  available        y[e, l, m] <= sum_{choices of the producer with layout l, outside nests holding c}       per (e, l, m)
usage: toy_milp.py OUT_JSON
"""
import itertools
import json
import math
import sys

import gurobipy as gp

from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.count import layout_classes, out_of
from proto.ir_study.ir_a.ir import computed


def instance():
    cs = case("C3")
    g, mesh = cs.g, MESHES[0]
    ops = computed(cs, cs.choice)
    for i in range(len(ops) - 2):
        run = ops[i:i + 3]
        reads = [cs.class_of[g.op_by_name(a).outputs[0]] in g.op_by_name(b).inputs for a, b in zip(run, run[1:])]
        if all(len(S.split_axes(g, o)) == 1 for o in run) and all(reads):
            break
    edges = [(a, b, cs.class_of[g.op_by_name(a).outputs[0]]) for a, b in zip(run, run[1:])]
    F = S.factors(mesh)
    classes = {o: list(S.signature_classes(g, mesh, o)) for o in run}
    trip = {o: {n: set(S.signature_classes(g, mesh, o, n)) for n in F} for o in run}

    def lay(o, c, t, side):
        x = out_of(cs, o, t) if side == "p" else t
        return next(iter(layout_classes(g, o, x, [c])))
    return cs, run, edges, F, classes, trip, lay


def brute(run, edges, F, classes, trip):
    """legal programs: a partition of the run into contiguous nests, a trip count per multi-op nest, a class per op
    (of that trip count inside a multi-op nest); the edge moves follow"""
    total = 0
    for cuts in itertools.product((0, 1), repeat=len(run) - 1):
        parts, cur = [], [run[0]]
        for o, cut in zip(run[1:], cuts):
            if cut:
                parts.append(cur)
                cur = [o]
            else:
                cur.append(o)
        parts.append(cur)
        ways = 1
        for p in parts:
            ways *= len(classes[p[0]]) if len(p) == 1 else sum(math.prod(len(trip[o][n]) for o in p) for n in F)
        total += ways
    return total


def milp(run, edges, F, classes, trip, lay):
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = 8
    runs = [tuple(run[i:j]) for i in range(len(run)) for j in range(i + 2, len(run) + 1)]
    x = {(o, c): m.addVar(vtype="B") for o in run for c in classes[o]}
    z = {(R, n): m.addVar(vtype="B") for R in runs for n in F}
    w = {(R, n, o, c): m.addVar(vtype="B") for R in runs for n in F for o in R for c in trip[o][n]}
    for o in run:
        m.addConstr(gp.quicksum(v for (p, _), v in x.items() if p == o) +
                    gp.quicksum(v for (_, _, p, _), v in w.items() if p == o) == 1)
    for (R, n), v in z.items():
        for o in R:
            m.addConstr(gp.quicksum(w[(R, n, o, c)] for c in trip[o][n]) == v)

    def choices(o, other):
        """(variable, class) of o's choices outside the nests holding `other`"""
        return [(v, c) for (p, c), v in x.items() if p == o] + \
               [(v, c) for (R, _, p, c), v in w.items() if p == o and other not in R]
    y = {}
    for p, c, t in edges:
        prod = choices(p, c)
        cons = choices(c, p)
        L = {lay(p, k, t, "p") for _, k in prod}
        M = {lay(c, k, t, "c") for _, k in cons}
        for l, mu in itertools.product(L, M):
            y[(p, c, l, mu)] = m.addVar(vtype="B")
        for mu in M:
            m.addConstr(gp.quicksum(y[(p, c, l, mu)] for l in L) ==
                        gp.quicksum(v for v, k in cons if lay(c, k, t, "c") == mu))
        for l, mu in itertools.product(L, M):
            m.addConstr(y[(p, c, l, mu)] <= gp.quicksum(v for v, k in prod if lay(p, k, t, "p") == l))
    m.Params.PoolSearchMode = 2
    m.Params.PoolSolutions = 2_000_000
    m.optimize()
    return m.SolCount, m.NumVars, m.NumConstrs


def main(out):
    cs, run, edges, F, classes, trip, lay = instance()
    want = brute(run, edges, F, classes, trip)
    got, nv, nc = milp(run, edges, F, classes, trip, lay)
    res = dict(ops=run, classes={o: len(c) for o, c in classes.items()}, brute_force=want, pool=got, vars=nv, rows=nc)
    print(json.dumps(res, indent=1))
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
