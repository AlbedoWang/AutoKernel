"""Step 3 D, part 11 (ii): the LP relaxation of the full search-mode factored MILP (FMILP(PICKLE), as d4_solve.py
builds it, without starts) -- run once on the D11 code (flow forest rows) and once on D10's (00f7669, subset rows)
with the same pickle; the two optima must be equal.  Model.relax(), Gurobi defaults, Threads 8, its log in OUT's
directory.  Prints the LP optimum T (us), status, LP seconds and the model size (with the forest encoding's per part
when the code has it).
usage: python -P d11_rootlp.py OUT.json PICKLE CASE  (README section 5 environment)"""
import json
import os
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace


def main(out, path, case_name):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace.load(path, cs, m, tab)
    t_load = time.time() - t0
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    t_build = time.time() - t0
    M = mi.m
    R = M.relax()
    R.Params.Threads = 8
    R.Params.LogFile = os.path.splitext(out)[0] + "_gurobi.log"
    t0 = time.time()
    R.optimize()
    res = dict(case=case_name, pickle=path, status=R.Status, lp_T_us=R.ObjVal if R.SolCount else None,
               lp_seconds=time.time() - t0, load_seconds=t_load, build_seconds=t_build,
               size=dict(variables=M.NumVars, binaries=M.NumBinVars, rows=M.NumConstrs, nonzeros=M.NumNZs),
               forest=getattr(mi, "forest_stats", None))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])
