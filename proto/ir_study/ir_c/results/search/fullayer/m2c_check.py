"""M2c step 3, the lossless check: the Stage 1 MILP of a full-layer case and mesh without and with the exclusive-reader
view reduction (spatial_milp.SpatialMILP exclusive=False / True; both over the pruned MacroView, root method METHOD),
solved per lambda in LAMBDAS with the static SPMD MIP start (no pool), limit LIMIT s each: size, seconds, objective,
bound, gap; the optima must agree (each objective inside the other run's [bound, objective] when both stop at their
gap tolerance).
usage: python -P m2c_check.py OUT.json LAMBDAS LIMIT METHOD --case CASE --mesh {8,2x4,4x2}  (README section 5
       environment)"""
import argparse
import json
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, static_spmd


def main(out, lambdas, limit, method, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = MacroView(sp, prune=True)
    start = static_spmd(view, log=lambda *_: None)["free"]
    res = {}
    for reduced in (False, True):
        t0 = time.time()
        milp = SpatialMILP(view, exclusive=reduced, method=method)
        milp.m.update()
        size = dict(build_seconds=time.time() - t0, vars=milp.m.NumVars, binaries=milp.m.NumBinVars,
                    rows=milp.m.NumConstrs, nonzeros=milp.m.NumNZs)
        runs = []
        for lam in lambdas:
            milp.objective(lam)
            milp.m.reset()
            milp.start(start["sel"], start["mat"], start["z"])
            rec = milp.run(limit)
            runs.append(dict(lam=lam, **{k: v for k, v in rec.items() if k not in ("sel", "mat", "z")}))
            print(f"{'reduced' if reduced else 'full'} lambda {lam}: {rec['seconds']:.1f} s, objective "
                  f"{rec['objective']:.3f}, bound {rec['bound']:.3f}, gap {rec['gap']:.2e}, status {rec['status']}",
                  flush=True)
        res["reduced" if reduced else "full"] = dict(size=size, runs=runs)
        print(f"{'reduced' if reduced else 'full'} model: {size}", flush=True)
    agree = []
    for a, b in zip(res["full"]["runs"], res["reduced"]["runs"]):
        ok = (b["bound"] - 1e-6 <= a["objective"] and a["bound"] - 1e-6 <= b["objective"])
        agree.append(dict(lam=a["lam"], full=a["objective"], reduced=b["objective"], consistent=ok,
                          diff=b["objective"] - a["objective"]))
        print(f"lambda {a['lam']}: full {a['objective']:.3f} [{a['bound']:.3f}], reduced {b['objective']:.3f} "
              f"[{b['bound']:.3f}]: consistent {ok}", flush=True)
    json.dump(dict(case=name, mesh=mesh_name(mesh), method=method, limit=limit, results=res, agree=agree),
              open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("lambdas")
    ap.add_argument("limit", type=float)
    ap.add_argument("method", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, [float(x) for x in args.lambdas.split(",")], args.limit, args.method, *target(args))
