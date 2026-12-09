"""Step 3 D, part 12 (check 3): the optional-op rule changes no legal program.  The programs of POOL_JSON (D9's no-start
pool, d9/c/nostart/diag/pool_programs.json: every pool solution's program) on the factored model of PICKLE (C2,
`optional` by the current rule): each program's families mapped to options as d2_build.py maps them, x fixed to them
(an op the program does not compute: every x 0), its weight starts (z) and resident choices (mat) fixed, everything
else free (fusion included: D10's time class forbids pool 12's elementwise7 -> 8 fusion, not its options); solved for
min T (MIPGap 0.01, TimeLimit LIMIT).  Feasible (status 2) required for every program.  The C5 experts are the same
check in d2_build.py (x, mat and z fixed per expert).
usage: python -P d12_legal.py OUT.json PICKLE POOL_JSON LIMIT  (README section 5 environment)"""
import json
import os
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D5 = _module("d5_diag")


def main(out, path, pool_json, limit):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = limit
    M.Params.MIPGap = 0.01
    builders, rows = {}, []
    for rec in json.load(open(pool_json)):
        prog = D5.program(rec["program"])
        choice = {**cs.choice, **dict(prog.choice)}
        pick, why = {}, None
        for f in prog.families:
            r, note = D5.map_family(fs, builders, f)
            if r is None:
                why = note
                break
            pick[f.op] = r
        place = {w: fs.placements[w].index(d) for w, d in prog.params if d in fs.placements[w]}
        if why or len(place) != len(prog.params):
            rows.append(dict(pool=rec["pool"], mapped=False, why=why or "a weight start is not a 1/N placement"))
            print(f"pool {rec['pool']}: not mapped: {rows[-1]['why']}", flush=True)
            continue
        fixed = []
        for (op, r), v in mi.x.items():
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = int(pick.get(op) == r)
        for c, w in fs.residents.items():
            fixed.append((mi.mat[w], mi.mat[w].LB, mi.mat[w].UB))
            mi.mat[w].LB = mi.mat[w].UB = int(choice.get(c) == w)
        for (w, k), v in mi.z.items():
            if w in place:
                fixed.append((v, v.LB, v.UB))
                v.LB = v.UB = int(place[w] == k)
        t0 = time.time()
        M.optimize()
        row = dict(pool=rec["pool"], mapped=True, status=M.Status, seconds=time.time() - t0, ops=len(pick),
                   milp_ms_d9=rec["milp_ms"], milp_ms=mi.T.X / US * 1e3 if M.SolCount else None)
        rows.append(row)
        print(f"pool {rec['pool']}: {len(pick)} ops; status {M.Status}; MILP T {row['milp_ms']} ms (D9's pool value "
              f"{rec['milp_ms']:.3f}); {row['seconds']:.1f} s", flush=True)
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        M.update()
    ok = all(r.get("status") == 2 for r in rows)
    json.dump(dict(pickle=path, pool=pool_json, rows=rows, ok=ok, optional=sorted(fs.optional)), open(out, "w"),
              indent=1)
    print(f"\n{len(rows)} programs; all mapped and feasible: {ok}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
