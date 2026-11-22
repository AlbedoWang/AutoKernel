"""Time one problem build + solve (search cost diagnosis): workload JSON, gen provider on/off, space name."""
import dataclasses
import json
import sys
import time

from autokernel.price import machine as PM
from autokernel.search import milp
from autokernel.search.problem import LIB_REALIZATIONS, build
from autokernel.search.providers import GenProvider, any_skeleton_executable
from autokernel.search.space import BASE, FULL
from autokernel.workloads.registry import workload

wd = json.loads(sys.argv[1])
space = {"base": lambda: BASE, "full": lambda: FULL, "spec": lambda: dataclasses.replace(BASE, rewrites=False)}[sys.argv[2]]()
m, tab = PM.load("h100x8")
g, kw = workload(wd)
t = time.time()
gp = GenProvider(m, executable=any_skeleton_executable, general=space.general_engine)
p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=space, **kw)
tb = time.time() - t
sol = milp.solve(p, time_limit=120)
print(f"ops {len(p.g.ops)} cands {len(p.cands)} build {tb:.1f}s solve {time.time() - t - tb:.1f}s "
      f"obj {sol['obj'] * 1e6 if sol else None}", flush=True)
