"""Step 3 D, part 10: does row (3') `dags` bind at the fixed programs, and by how much does it raise their MILP T?  The
programs of d8_fixed.py (the 25 expert starts of BUILD_JSON, the 9 programs of the D6 pools) fixed in the factored
model of PICKLE as d8_fixed.py fixes them, each solved twice (MIPGap 0): with every row, and with every `dags` row
switched off (its right-hand side set to -1e9, restored after); T with and without, the difference, and the `dags`
rows tight at the first solution.
usage: python -P d10_dags.py PICKLE BUILD_JSON D6_STARTS_JSON D6_NOSTART_JSON OUT.json
       (README section 5 environment)"""
import json
import os
import sys

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D8F = _module("d8_fixed")


def main(path, build, starts, nostart, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 120
    M.Params.MIPGap = 0.0
    dags = [c for c in M.getConstrs() if c.ConstrName.startswith("dags[")]
    rhs = {c: c.RHS for c in dags}
    jobs = [(f"expert {n}", st, None) for n, st in json.load(open(build))["starts"].items()]
    seen = set()
    for p, run in ((starts, "starts"), (nostart, "nostart")):
        for k, row in enumerate(json.load(open(p))["rows_"]):
            if row.get("s1") is None or row["signature"] in seen:
                continue
            seen.add(row["signature"])
            jobs.append((f"pool {run} {k + 1} {row['signature']}", None, D8F.D5.program(row["program"])))
    builders, rows = {}, []
    for name, st, prog in jobs:
        fixed = D8F.fix_start(mi, fs, cs, st) if st is not None else D8F.D7.fix_program(mi, fs, prog, cs, builders)[2]
        M.optimize()
        T1 = mi.T.X if M.SolCount else None
        tight = sorted(c.ConstrName for c in dags if abs(c.Slack) < 1e-4) if M.SolCount else []
        for c in dags:
            c.RHS = -1e9
        M.optimize()
        T0 = mi.T.X if M.SolCount else None
        for c in dags:
            c.RHS = rhs[c]
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        rows.append(dict(name=name, T_with=T1, T_without=T0, raise_us=None if None in (T1, T0) else T1 - T0,
                         tight=tight))
        print(f"{name}: T with (3') {T1:.1f} us, without {T0:.1f} us, raise {T1 - T0:+.1f} us; dags rows tight "
              f"{len(tight)} {tight[:4]}", flush=True)
    json.dump(dict(dags_rows=len(dags), rows=rows), open(out, "w"), indent=1)
    up = [r for r in rows if r["raise_us"] and r["raise_us"] > 1e-3]
    print(f"\n{len(dags)} dags rows; (3') raises T on {len(up)} of {len(rows)} programs; largest raise "
          f"{max((r['raise_us'] for r in rows), default=0.0):.1f} us")


if __name__ == "__main__":
    main(*sys.argv[1:6])
