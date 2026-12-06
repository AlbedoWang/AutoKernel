"""Toy-size Gurobi validation of the coefficient encoding with mod linearization (NOTES.md section 6), never a timing.

One op, blocks (q, k) in [0, P)^2, block (q, k) on device q (space map fixed).  Unknown: integer time coefficients
(a, b, c), t(q, k) = (a q + b k + c) mod P, linearized as t = a q + b k + c - P m (m integer, 0 <= t <= P - 1).
  (1) a device runs its P blocks at distinct times: per pair one binary z, t1 - t2 >= 1 - P z, t2 - t1 >= 1 - P (1 - z)
  (2) the first block a device runs is its own key block: t(q, q) = 0
  (3) systolic reuse: key block k is used one step after its use on the next device, t(q, k) = t(q+1, k) + 1 mod P:
      t(q, k) - t(q+1, k) - 1 = P w (w integer)
Check of the encoding: every (a, b, c) in |a|, |b| <= P, 0 <= c < P is classified by brute force against the mod
constraints; Gurobi's solution pool (PoolSearchMode 2, no objective) must be exactly that feasible set.  Then each
solution is read as an IR-B map -- t = (j_k - dev) mod P is a time digit on the key axis skewed by the device digit --
lowered on C2 (flat mesh, P = 8; the other ops as in the catalog ring) and checked: family ring.
usage: toy_milp.py
"""
from __future__ import annotations

import itertools

import gurobipy as gp

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.ir_b.ir import MESH, TIME, AxisMap, Digit, OpMap
from proto.ir_study.ir_b.lower import lower
from proto.ir_study.ir_b.witness import program

P = 8


def feasible(a, b, c):
    t = {(q, k): (a * q + b * k + c) % P for q in range(P) for k in range(P)}
    return (all(len({t[q, k] for k in range(P)}) == P for q in range(P))
            and all(t[q, q] == 0 for q in range(P))
            and all((t[q, k] - t[(q + 1) % P, k] - 1) % P == 0 for q in range(P) for k in range(P)))


def model():
    m = gp.Model("ir_b_toy")
    m.Params.OutputFlag = 0
    m.Params.Threads = 8
    m.Params.PoolSearchMode = 2
    m.Params.PoolSolutions = 10000
    a = m.addVar(lb=-P, ub=P, vtype="I", name="a")
    b = m.addVar(lb=-P, ub=P, vtype="I", name="b")
    c = m.addVar(lb=0, ub=P - 1, vtype="I", name="c")
    t = m.addVars(P, P, lb=0, ub=P - 1, vtype="I", name="t")
    q_ = m.addVars(P, P, lb=-4 * P, ub=4 * P, vtype="I", name="m")
    for q, k in itertools.product(range(P), range(P)):
        m.addConstr(t[q, k] == a * q + b * k + c - P * q_[q, k])
    for q in range(P):
        for k1, k2 in itertools.combinations(range(P), 2):
            z = m.addVar(vtype="B")
            m.addConstr(t[q, k1] - t[q, k2] >= 1 - P * z)
            m.addConstr(t[q, k2] - t[q, k1] >= 1 - P * (1 - z))
        m.addConstr(t[q, q] == 0)
    for q, k in itertools.product(range(P), range(P)):
        w = m.addVar(lb=-1, ub=0, vtype="I")
        m.addConstr(t[q, k] - t[(q + 1) % P, k] - 1 == P * w)
    m.update()
    return m, (a, b, c)


def main():
    brute = {(a, b, c) for a in range(-P, P + 1) for b in range(-P, P + 1) for c in range(P) if feasible(a, b, c)}
    m, (a, b, c) = model()
    print(f"model: {m.NumVars} variables ({m.NumIntVars} integer, {m.NumBinVars} binary), {m.NumConstrs} constraints")
    m.optimize()
    pool = set()
    for i in range(m.SolCount):
        m.Params.SolutionNumber = i
        pool.add((round(a.Xn), round(b.Xn), round(c.Xn)))
    print(f"brute-force feasible {sorted(brute)}")
    print(f"gurobi pool ({m.SolCount}) {sorted(pool)}  status {m.Status}")
    assert pool == brute and brute, "the linearized model and the mod constraints disagree"
    cs, mesh = case("C2"), MESHES[0]
    (u, _), = mesh
    R = C.roles(cs)
    for sol in sorted(pool):
        x, y, z = sol
        assert (y % P, (x + y) % P, z) == (1, 0, 0), sol      # t = (k - q) mod P: key digit skewed by the device
        prog = program(cs, mesh, "ring")
        prog.ops[R.attention] = OpMap(tuple(sorted({R.seq: AxisMap((Digit(P, (MESH, u, 0)),)),
                                                    R.key: AxisMap((Digit(P, (TIME, 1), ((u, 0),)),))}.items())),
                                      ((P,),))
        plan = lower(cs, prog)
        r = check(cs, plan)
        print(f"solution {sol}: check ok {r.ok} (max error {max(r.error.values()):.1e}), family {C.family(cs, plan)}")
        assert r.ok and C.family(cs, plan) == "ring"


if __name__ == "__main__":
    main()
