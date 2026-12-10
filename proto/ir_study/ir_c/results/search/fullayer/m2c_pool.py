"""M2c: Gurobi's solution pool on the (reduced) Stage 1 MILP of a full-layer case and mesh at lambda LAM, the static
SPMD MIP start, 30 s: per PoolSearchMode in MODES (0: the incumbents met, 1: more effort, 2: the n best;
SpatialMILP.pool_run, PoolSolutions 50, the pool ignoring every variable but the contracting MacroOps' x) the seconds,
objective, bound, gap, pool size, distinct contracting projections, and from the Gurobi log the presolved size and
the root relaxation.
usage: python -P m2c_pool.py OUT.json LOGDIR LAM MODES --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import os
import re

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, static_spmd


def main(out, logdir, lam, modes, name, mesh):
    os.makedirs(logdir, exist_ok=True)
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = MacroView(sp, prune=True)
    start = static_spmd(view, log=lambda *_: None)["free"]
    milp = SpatialMILP(view)
    rows = []
    for mode in modes:
        milp.objective(lam)
        milp.m.reset()
        milp.start(start["sel"], start["mat"], start["z"])
        log = os.path.join(logdir, f"{name}_{mesh_name(mesh)}_lam{lam}_pool{mode}.log")
        if os.path.exists(log):
            os.remove(log)
        milp.m.Params.LogFile = log
        recs, rec, lines = milp.pool_run(30.0, 50, 5, mode=mode)
        txt = open(log).read()
        pre = re.findall(r"Presolved: .*", txt)
        root = re.findall(r"Root relaxation: .*", txt)
        rows.append(dict(mode=mode, seconds=rec["seconds"], objective=rec["objective"], bound=rec["bound"],
                         gap=rec["gap"], pool=rec["solutions"], distinct=len(recs), presolved=pre, root=root,
                         objectives=[r["objective"] for r in recs], start=lines))
        print(f"PoolSearchMode {mode}: {rec['seconds']:.1f} s, objective {rec['objective']}, bound {rec['bound']:.1f}, "
              f"gap {rec['gap']}, pool {rec['solutions']}, distinct contracting projections {len(recs)} "
              f"{[round(r['objective'], 1) for r in recs]}; {pre}; {root or 'root relaxation not finished'}",
              flush=True)
    json.dump(dict(case=name, mesh=mesh_name(mesh), lam=lam, rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("logdir")
    ap.add_argument("lam", type=float)
    ap.add_argument("modes")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.logdir, args.lam, [int(x) for x in args.modes.split(",")], *target(args))
