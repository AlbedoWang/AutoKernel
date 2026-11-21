import dataclasses, collections, sys
from autokernel.price import machine as PM
from autokernel.kernel.api import PriceStore
from autokernel.search.problem import LIB_REALIZATIONS, build
from autokernel.search.providers import GenProvider, any_skeleton_executable, codegen_spec
from autokernel.search.space import FULL
from autokernel.workloads.registry import workload
N = int(sys.argv[1])
m, tab = PM.load("h100x8")
g, kw = workload(dict(kind="mla", variant="abs", B=32, N=N, world=8, mesh=[8]))
gp = GenProvider(m, executable=any_skeleton_executable, general=True, prices=PriceStore("autokernel/data/prices/h100x8.jsonl"))
p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=dataclasses.replace(FULL, windows="convex"), **kw)
kinds = collections.Counter()
for c in p.cands:
    if getattr(c, "provider", "lib") != "gen":
        continue
    r = codegen_spec(g, c.kappa, c.kernel)
    kinds[r[0] if r else None] += 1
    if r and r[0] == "general" and r[1]["src"].count("float* W = p.ws") > 1:
        kinds["DOUBLE"] += 1
        print("DOUBLE", c.name, flush=True)
print(N, len(p.cands), dict(kinds), flush=True)
