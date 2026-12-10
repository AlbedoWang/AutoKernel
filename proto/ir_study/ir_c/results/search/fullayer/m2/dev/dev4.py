import sys, time, resource, json
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c import spatial_milp as SM
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
sp = SpatialSpace(cg, mesh, m, tab, procs=16)
view = SM.MacroView(sp)
for variant in sys.argv[4].split(","):
    if variant == "nodag":
        SM.SpatialMILP._dag_rows = lambda self, S: setattr(self, "ce_stats", {})
    t0 = time.time(); mi = SM.SpatialMILP(view); mi.m.update(); b = time.time() - t0
    for lam in [float(x) for x in sys.argv[6].split(",")]:
        mi.objective(lam); mi.m.reset(); mi.m.Params.Method = int(sys.argv[7])
        mi.m.Params.OutputFlag = 1; mi.m.Params.LogFile = f"{sys.argv[5]}_{variant}_{lam}.log"
        rec = mi.run(60)
        print(variant, lam, f"build {b:.1f} s; {rec['seconds']:.1f} s obj {rec['objective']:.2f} bound {rec['bound']:.2f} gap {rec['gap']:.4f} T {rec['T']:.1f} CE {rec['CE_max']:.1f}", flush=True)
