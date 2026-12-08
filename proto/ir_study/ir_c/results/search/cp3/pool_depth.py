"""CP3 diagnostic of the experts-space pool (C2 full, flat 8, h100x8 model values): with a pool of up to 5000
(PoolSearchMode 2), the MILP objectives of the pool, how many solutions differ only in the weight start placements (z),
and the first pool position whose attention takes the Ulysses family's digits.
usage: python -P pool_depth.py  (README section 5 environment, from the worktree root)"""
from collections import Counter

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import Space
from proto.ir_study.ir_c.search import experts_space

cs, (m, tab), mesh = case("C2", "full"), load("h100x8"), MESHES[0]
fams, places, _ = experts_space(cs, mesh)
mi = MILP(Space(cs, mesh, fams, places, m, tab))
mi.m.Params.OutputFlag = 0
n = mi.solve(600, pool=5000)
ulysses = next(f.digits for f in P.program(cs, mesh, "ulysses").families if f.op == "attention26")
objs, xs, first = [], set(), None
for k in range(n):
    mi.m.Params.SolutionNumber = k
    objs.append(round(mi.m.PoolObjVal / US * 1e3, 4))
    xs.add(tuple(sorted(key for key, v in mi.x.items() if v.Xn > 0.5)))
    att = next(r for (op, r), v in mi.x.items() if op == "attention26" and v.Xn > 0.5)
    if first is None and mi.space.options["attention26"][att].fam.digits == ulysses:
        first = (k, objs[-1])
print(f"pool {n} solutions, status {mi.m.Status}; distinct x (options, placements aside) {len(xs)}")
print("MILP objective (ms) -> solutions:", sorted(Counter(objs).items())[:15])
print("first pool solution with the Ulysses attention digits (index, MILP ms):", first)
