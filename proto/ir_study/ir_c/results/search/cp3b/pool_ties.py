"""CP3b step 2 diagnostic (C2 full, flat 8, experts space, h100x8 model values): solve with a pool of 200 (PoolIgnore on
every variable but the op options and G', as milp.MILP.solve sets), then for pool solutions with the same op options
list the variables that are not pool-ignored and differ, and the pool's distinct op-option assignments and T values.
usage: python -P pool_ties.py  (README section 5 environment, from the worktree root)"""
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import Space
from proto.ir_study.ir_c.search import experts_space

cs, (m, tab), mesh = case("C2", "full"), load("h100x8"), MESHES[0]
fams, places, _ = experts_space(cs, mesh)
mi = MILP(Space(cs, mesh, fams, places, m, tab))
mi.m.Params.OutputFlag = 0
n = mi.solve(1800, pool=200)
kept = [v for v in mi.m.getVars() if not v.PoolIgnore]
print(f"pool {n}; variables {mi.m.NumVars}, not pool-ignored {len(kept)} ({sum(v.VType == 'B' for v in kept)} binary)")
groups = defaultdict(list)
for k in range(n):
    mi.m.Params.SolutionNumber = k
    groups[tuple(sorted(key for key, v in mi.x.items() if v.Xn > 0.5))].append(
        (k, round(mi.T.Xn / US * 1e3, 4), tuple(round(v.Xn, 6) for v in kept)))
print(f"distinct op-option assignments {len(groups)}; pool solutions per assignment",
      sorted((len(g) for g in groups.values()), reverse=True)[:10])
for g in list(groups.values())[:3]:
    if len(g) > 1:
        (k0, t0, a), (k1, t1, b) = g[0], g[1]
        diff = [kept[i].VarName for i in range(len(kept)) if a[i] != b[i]]
        print(f"pool {k0} (T {t0}) vs {k1} (T {t1}): same op options, kept variables differing: {diff[:10]}")
