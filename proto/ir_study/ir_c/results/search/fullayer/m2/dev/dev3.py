import sys, time, resource
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) / 1024
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import SpatialMILP, MacroView
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
print("rss start", rss(), flush=True)
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
print("rss case", rss(), flush=True)
t0 = time.time(); sp = SpatialSpace(cg, mesh, m, tab, procs=16); print(f"space {time.time()-t0:.1f} s, pairs {len(sp.pairs)}; rss {rss()}", flush=True)
t0 = time.time(); mi = SpatialMILP(MacroView(sp)); mi.m.update(); print(f"build {time.time()-t0:.1f} s; rss {rss()}", flush=True)
import json
for lam in (0.0, 1.0):
  mi.objective(lam)
  for tag, params in json.loads(sys.argv[4]):
    mi.m.reset()
    for k, v in params.items():
        mi.m.setParam(k, v)
    rec = mi.run(60)
    print(lam, tag, f"{rec['seconds']:.1f} s obj {rec['objective']:.2f} bound {rec['bound']:.2f} gap {rec['gap']:.4f}; rss {rss()} max {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f}", flush=True)
    mi.m.resetParams(); mi.m.Params.Threads = 8; mi.m.Params.OutputFlag = 0
