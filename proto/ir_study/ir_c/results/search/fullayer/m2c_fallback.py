"""M2c: why the no-good fallback solves of the Stage 1 sweep do not end their root LP on C6 2x4.  At lambda LAM: one
pool solve (SpatialMILP.pool_run, PoolSearchMode 0, as solve_pareto_skeletons), its distinct contracting projections
cut (SpatialMILP.cut), then one 30 s solve per variant: as the sweep (PoolIgnore left set, the static SPMD MIP start),
PoolIgnore cleared, no MIP start, both; per variant the Gurobi log's presolved size and root relaxation, objective,
bound, gap.
usage: python -P m2c_fallback.py OUT.json LOGDIR LAM --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import os
import re

from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, static_spmd


def main(out, logdir, lam, name, mesh):
    os.makedirs(logdir, exist_ok=True)
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = MacroView(sp, prune=True)
    start = static_spmd(view, log=lambda *_: None)["free"]
    milp = SpatialMILP(view)
    milp.objective(lam)
    milp.start(start["sel"], start["mat"], start["z"])
    recs, rec, _ = milp.pool_run(30.0, 50, 5, mode=0)
    print(f"pool solve: {rec['seconds']:.1f} s, {len(recs)} distinct projections, gap {rec['gap']}", flush=True)
    for r in recs:
        milp.cut(r["sel"])
    rows = []
    for tag, clear, nostart in (("as the sweep", False, False), ("PoolIgnore cleared", True, False),
                                ("no MIP start", False, True), ("both", True, True)):
        milp.m.reset()
        for v in milp.m.getVars():
            v.PoolIgnore = 0 if clear else v.PoolIgnore
            if nostart:
                v.Start = GRB.UNDEFINED
        if not nostart:
            milp.start(start["sel"], start["mat"], start["z"])
        log = os.path.join(logdir, f"{name}_{mesh_name(mesh)}_lam{lam}_{tag.replace(' ', '_')}.log")
        if os.path.exists(log):
            os.remove(log)
        milp.m.Params.LogFile, milp.m.Params.OutputFlag, milp.m.Params.LogToConsole = log, 1, 0
        r = milp.run(30.0)
        txt = open(log).read()
        row = dict(variant=tag, seconds=r["seconds"] if r else None, objective=r and r["objective"],
                   bound=r and r["bound"], gap=r and r["gap"], presolved=re.findall(r"Presolved: .*", txt),
                   root=re.findall(r"Root relaxation: .*", txt), start=re.findall(r".*MIP start.*", txt))
        rows.append(row)
        print(f"{tag}: {row}", flush=True)
    json.dump(dict(case=name, mesh=mesh_name(mesh), lam=lam, rows=rows), open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("logdir")
    ap.add_argument("lam", type=float)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.logdir, args.lam, *target(args))
