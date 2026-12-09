"""Step 3 D, part 10 (regression for the time-class key, factored.py `tclass`): the D9 no-start pool program 12
(d9/c/nostart/diag/pool_programs.json: elementwise6 / 7 [s 2 t0] fused with elementwise8 [s 8 u, s 2 t0]) on the
factored space of PICKLE (priced with the new key): its families mapped to options as d2_build.py maps them, the
options' time classes for elementwise6, 7, 8, and with that x fixed (its weight starts too) the largest value the
model lets f take on the edges elementwise6 -> 7 and elementwise7 -> 8 (each maximized alone, everything else free).
usage: python -P d10_tclass.py PICKLE POOL_PROGRAMS_JSON OUT.json  (README section 5 environment)"""
import json
import os
import sys

from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D5 = _module("d5_diag")
OPS = ("elementwise6", "elementwise7", "elementwise8")


def main(path, pool_json, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    rec = next(r for r in json.load(open(pool_json)) if r["pool"] == 12)
    prog = D5.program(rec["program"])
    builders, pick, notes = {}, {}, {}
    for f in prog.families:
        r, note = D5.map_family(fs, builders, f)
        pick[f.op] = r
        if note:
            notes[f.op] = note
    res = dict(milp_ms=rec["milp_ms"], options={}, notes=notes)
    for op in OPS:
        f = next(f for f in prog.families if f.op == op)
        o = fs.options[op][pick[op]]
        res["options"][op] = dict(digits=[(d.axis, d.n, d.role) for d in f.digits], option=pick[op],
                                  tclass=[list(map(str, k)) for k in o.tclass], fusable=o.fusable)
        print(f"{op}: digits {res['options'][op]['digits']}, option {pick[op]}, time class {o.tclass}", flush=True)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    for (op, r), v in mi.x.items():
        v.LB = v.UB = float(pick.get(op) == r)
    place = {w: fs.placements[w].index(d) for w, d in prog.params if d in fs.placements[w]}
    for (w, k), v in mi.z.items():
        if w in place:
            v.LB = v.UB = float(place[w] == k)
    res["edges"] = {}
    for e in mi.f:
        if (e[1], e[2]) not in (("elementwise6", "elementwise7"), ("elementwise7", "elementwise8")):
            continue
        row = M.getConstrByName(f"tclass[{e}]")
        M.setObjective(mi.f[e], GRB.MAXIMIZE)
        M.optimize()
        best = mi.f[e].X if M.SolCount else None
        terms = M.getRow(row) if row is not None else None
        common = [M.getRow(row).getVar(k).VarName for k in range(terms.size())] if terms is not None else []
        res["edges"][str(e)] = dict(status=M.Status, max_f=best, tclass_row=row is not None, row_terms=common)
        print(f"edge {e}: the tclass row (f <= the tg of the time classes both ends have) holds {len(common) - 1} "
              f"tg terms; with pool 12's x fixed the largest f is {best} (status {M.Status})", flush=True)
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:4])
