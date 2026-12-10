import sys, time, json
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c import spatial_milp as SM
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
sp = SpatialSpace(cg, mesh, m, tab, procs=16)
t0 = time.time(); mi = SM.SpatialMILP(SM.MacroView(sp)); mi.m.update(); print(f"build {time.time()-t0:.1f} s; {mi.m.NumVars} vars {mi.m.NumConstrs} rows {mi.m.NumNZs} nz", flush=True)
for tag, params in json.loads(sys.argv[4]):
    for lam in (0.0, 1.0, 2.0):
        mi.objective(lam); mi.m.reset(); mi.m.resetParams(); mi.m.Params.Threads = 8; mi.m.Params.OutputFlag = 0
        for k, v in params.items():
            mi.m.setParam(k, v)
        rec = mi.run(60)
        print(tag, lam, f"{rec['seconds']:.1f} s obj {rec['objective']:.2f} bound {rec['bound']:.2f} gap {rec['gap']:.4f}", flush=True)
