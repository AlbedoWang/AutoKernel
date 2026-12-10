"""M2c step 2: measurement solves (not a search) of the Stage 1 MILP of a full-layer case and mesh at lambda LAM, the
static SPMD solution as MIP start (as the sweep): per root method in METHODS (Gurobi Method: 2 barrier, 1 dual simplex,
3 deterministic concurrent) one solve with its time limit, Gurobi's log in LOGDIR; from each log: presolve time, the
presolved size, the root relaxation's time and iterations, and every progress line (time, incumbent, bound, gap).
usage: python -P m2c_measure.py OUT.json LOGDIR LAM METHOD:LIMIT[,METHOD:LIMIT...] --case CASE --mesh {8,2x4,4x2}
       (README section 5 environment)"""
import argparse
import json
import os
import re
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, static_spmd


def parse(path):
    out = dict(progress=[])
    for line in open(path):
        if line.startswith("Presolve time"):
            out["presolve_seconds"] = float(re.findall(r"[\d.]+", line)[0])
        elif line.startswith("Presolved:"):
            out["presolved"] = line.strip()
        elif line.startswith("Root relaxation"):
            out["root"] = line.strip()
        elif re.match(r"^[ H*]\s*\d+\s+\d+", line) and "%" in line:
            parts = line.split()
            pct = [p for p in parts if p.endswith("%")]
            tm = parts[-1].rstrip("s")
            out["progress"].append(dict(line=line.rstrip(), gap=pct[-1] if pct else None, seconds=tm))
        elif line.startswith(("Best objective", "Explored", "Time limit", "Optimal")):
            out.setdefault("end", []).append(line.strip())
    return out


def main(out, logdir, lam, runs, name, mesh):
    os.makedirs(logdir, exist_ok=True)
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = MacroView(sp, prune=True)
    start = static_spmd(view, log=lambda *_: None)["free"]
    t0 = time.time()
    milp = SpatialMILP(view)
    milp.m.update()
    build = time.time() - t0
    res = []
    for method, limit in runs:
        milp.objective(lam)
        milp.m.reset()
        milp.start(start["sel"], start["mat"], start["z"])
        log = os.path.join(logdir, f"{name}_{mesh_name(mesh)}_lam{lam}_method{method}.log")
        if os.path.exists(log):
            os.remove(log)
        milp.m.Params.Method = method
        milp.m.Params.LogFile, milp.m.Params.OutputFlag, milp.m.Params.LogToConsole = log, 1, 0
        rec = milp.run(limit)
        p = parse(log)
        res.append(dict(method=method, limit=limit, seconds=rec["seconds"], objective=rec["objective"],
                        bound=rec["bound"], gap=rec["gap"], log=log, **p))
        print(f"method {method}, limit {limit} s: {rec['seconds']:.1f} s, objective {rec['objective']:.1f}, bound "
              f"{rec['bound']:.1f}, gap {rec['gap']:.4f}; presolve {p.get('presolve_seconds')} s; "
              f"{p.get('presolved')}; {p.get('root', 'root relaxation not finished')}", flush=True)
        for q in p["progress"]:
            print(f"    {q['line']}")
    json.dump(dict(case=name, mesh=mesh_name(mesh), lam=lam, build_seconds=build, vars=milp.m.NumVars,
                   rows=milp.m.NumConstrs, nonzeros=milp.m.NumNZs, runs=res), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("logdir")
    ap.add_argument("lam", type=float)
    ap.add_argument("runs")
    add_target_args(ap)
    args = ap.parse_args()
    runs = [(int(a), float(b)) for a, b in (x.split(":") for x in args.runs.split(","))]
    main(args.out, args.logdir, args.lam, runs, *target(args))
