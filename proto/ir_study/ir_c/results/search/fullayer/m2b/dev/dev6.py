import sys, time
from autokernel.price.machine import load
from proto.ir_study.common.cases import case, full_layer_gate, MESH_NAMES
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons
name, size, mesh = full_layer_gate(sys.argv[1]), sys.argv[2], MESH_NAMES[sys.argv[3]]
cs = case(name, size); cg = coarsen(cs); m, tab = load("h100x8")
sp = SpatialSpace(cg, mesh, m, tab, procs=16)
sk, base, st = solve_pareto_skeletons(sp, lambdas=tuple(float(x) for x in sys.argv[4].split(",")))
print("options", sum(st["options_before"].values()), "->", sum(st["options_after"].values()), "model", st["vars"], st["rows"], st["nonzeros"], "build", st["build_seconds"], "sweep", st["sweep_seconds"], "skeletons", len(sk))
for mc in st["options_before"]:
    if st["options_before"][mc] != st["options_after"][mc]:
        print("  ", mc, st["options_before"][mc], "->", st["options_after"][mc])
