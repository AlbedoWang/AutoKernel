import sys, time, resource
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons, MacroView, additive_value
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
lams = tuple(float(x) for x in sys.argv[4].split(",")); k = int(sys.argv[5]); lim = float(sys.argv[6])
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
t0 = time.time(); sp = SpatialSpace(cg, mesh, m, tab, procs=16); print(f"space {time.time()-t0:.1f} s", flush=True)
sk, base, st = solve_pareto_skeletons(sp, lams, k, lim)
print("build", st["build_seconds"], "sweep", st["sweep_seconds"], "skeletons", len(sk))
for nm, rec in base.items():
    print(nm, rec["objective"], additive_value(MacroView(sp), rec["sel"], rec["mat"], rec["z"]))
print("rss MiB self", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "children", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
