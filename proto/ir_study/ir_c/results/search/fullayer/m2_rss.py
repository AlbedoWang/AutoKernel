"""M2 acceptance 1, memory: the peak RSS of Stage 1 alone on a full-layer case and mesh -- the case and SpatialSpace
built first (the case's tracing peaks on its own: m2_stage1.py's ru_maxrss), then the process's high-water mark reset
(/proc/self/clear_refs 5, Linux), then spatial_milp.SpatialMILP built and solved once per lambda in LAMBDAS (30 s
each, the sweep's limit) and the static SPMD baselines; VmHWM / VmRSS read after each step.
usage: python -P m2_rss.py OUT.json LAMBDAS --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, static_spmd


def mem():
    out = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmHWM", "VmRSS")):
            k, v = line.split(":")
            out[k] = int(v.split()[0]) / 1024
    return out


def main(out, lambdas, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    steps = [("case + SpatialSpace", mem())]
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    steps.append(("high-water mark reset", mem()))
    t0 = time.time()
    view = MacroView(sp)
    milp = SpatialMILP(view)
    milp.m.update()
    steps.append((f"Stage 1 MILP built ({time.time() - t0:.1f} s, {milp.m.NumVars} vars, {milp.m.NumConstrs} rows, "
                  f"{milp.m.NumNZs} nonzeros)", mem()))
    for lam in lambdas:
        milp.objective(lam)
        rec = milp.run(30.0)
        steps.append((f"solved lambda {lam} ({rec['seconds']:.1f} s, gap {rec['gap']:.3g})", mem()))
    static_spmd(view, log=lambda *_: None)
    steps.append(("static SPMD baselines", mem()))
    for s, v in steps:
        print(f"{s}: VmRSS {v['VmRSS']:.0f} MiB, VmHWM {v['VmHWM']:.0f} MiB", flush=True)
    json.dump(dict(case=name, mesh=mesh_name(mesh), steps=steps), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("lambdas")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, [float(x) for x in args.lambdas.split(",")], *target(args))
