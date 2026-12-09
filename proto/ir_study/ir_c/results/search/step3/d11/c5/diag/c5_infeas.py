# scratch (D11 C5 diagnosis): the expert starts fixed as d2_build.py fixes them (x, resident choice, weight starts),
# in the order given; per start the status; for the first infeasible one an IIS (its rows and bounds, summarized)
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.milp import fuse

X = "proto/ir_study/ir_c/results/search/step3"
spec = importlib.util.spec_from_file_location("d2_build", os.path.join(X, "d2_build.py"))
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
MESH = MESHES[0]


def main(path, baseline, order):
    cs = case("C5", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    print(f"built in {time.time() - t0:.0f} s", flush=True)
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 120
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    progs = {f"{label} {knobs}": (label, knobs, make) for label, knobs, make in E.programs(cs, MESH)}
    builders, done_iis = {}, False
    for name in order:
        label, knobs, make = progs[name]
        ref = best[(label, json.dumps(knobs, sort_keys=True))]
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
        prog, _ = fuse(cs, MESH, make(), m, tab, fs.blocks)
        prog = replace(prog, params=params)
        choice = {**cs.choice, **dict(prog.choice)}
        pick = {f.op: B.map_family(fs, builders, f)[0] for f in prog.families}
        place = {w: fs.placements[w].index(d) for w, d in params}
        fixed = []
        for (op, r), v in mi.x.items():
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = int(pick.get(op) == r)
        for c, w in fs.residents.items():
            v = mi.mat[w]
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = int(choice.get(c) == w)
        for (w, k), v in mi.z.items():
            if w in place:
                fixed.append((v, v.LB, v.UB))
                v.LB = v.UB = int(place[w] == k)
        M.optimize()
        used = sorted(op for op in cs.ops if op in pick)
        print(f"{name}: status {M.Status}; ops picked {len(pick)}; resident choice "
              f"{ {c: choice.get(c) for c in fs.residents} }", flush=True)
        if M.Status == 3 and not done_iis:
            done_iis = True
            M.Params.TimeLimit = 1200
            t0 = time.time()
            M.computeIIS()
            rows = [c.ConstrName for c in M.getConstrs() if c.IISConstr]
            lbs = [v.VarName for v in M.getVars() if v.IISLB]
            ubs = [v.VarName for v in M.getVars() if v.IISUB]
            kind = Counter(r.split("[")[0] for r in rows)
            print(f"  IIS in {time.time() - t0:.0f} s: {len(rows)} rows {dict(kind)}; {len(lbs)} lower bounds, "
                  f"{len(ubs)} upper bounds", flush=True)
            for r in rows[:60]:
                c = M.getConstrByName(r)
                print(f"    row {r}: {M.getRow(c)} {c.Sense} {c.RHS}", flush=True)
            for v in (lbs + ubs)[:60]:
                print(f"    bound {v}", flush=True)
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        M.update()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(";"))
