import sys, time, resource
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import SpatialMILP, MacroView
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
lam, lim = float(sys.argv[4]), float(sys.argv[5])
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
t0 = time.time(); sp = SpatialSpace(cg, mesh, m, tab, procs=16); print(f"space {time.time()-t0:.1f} s, pairs {len(sp.pairs)}", flush=True)
t0 = time.time(); mi = SpatialMILP(MacroView(sp)); mi.m.update(); print(f"build {time.time()-t0:.1f} s: vars {mi.m.NumVars} (bin {mi.m.NumBinVars}) rows {mi.m.NumConstrs} nz {mi.m.NumNZs}; dag {mi.ce_stats}", flush=True)
mi.objective(lam)
mi.m.Params.OutputFlag = 1
mi.m.Params.LogFile = sys.argv[6]
rec = mi.run(lim)
print({k: v for k, v in rec.items() if k not in ("sel", "mat", "z")})
print("rss MiB self", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
