"""Step 3 D, part 15 (check 4b): the fixed-program MILP T of C5's o (0f4a85e7cd) and ulysses (815de7c4b1) on the
current code (D15's first-slot share in dagp / dags), each program from RUN_JSON (the D13 run's rows_) fixed as
d7_diag.fix_program fixes it (x, residents, weight starts, fused edges), T minimized (MIPGap 0); per program the share
milp._share gives every input of every op whose option has a time digit, with the route, and the value of every
nonzero cu of a tensor such an op reads.  The values before (D14, on 7048280's whole-first rule) are in
d14/1_diag/diag.log.
usage: python -P d15_fixed.py PICKLE RUN_JSON OUT.json  (README section 5 environment)"""
import json
import os
import sys

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.ir import timed


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D7 = _module("d7_diag")
SIG = {"ulysses": "815de7c4b1", "o": "0f4a85e7cd"}


def main(path, run, out):
    cs = case("C5", "full")
    m, tab = load("h100x8")
    rows = {n: next(r for r in json.load(open(run))["rows_"] if r["signature"] == s) for n, s in SIG.items()}
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.MIPGap = 0.0
    res = {}
    for name, row in rows.items():
        prog = D7.D5.program(row["program"])
        pick, notes, fixed = D7.fix_program(mi, fs, prog, cs, {})
        M.optimize()
        T = mi.T.X
        shares = []
        for c, r in pick.items():
            fam = fs.options[c][r].fam
            if not timed(fam.digits):
                continue
            for t in dict.fromkeys(cs.g.op_by_name(c).inputs):
                shares.append(dict(op=c, input=t, share=mi._share(t, c, r), route=dict(fam.routes).get(t, "stream"),
                                   time_digits=[(d.axis, d.n, d.role) for _, d in timed(fam.digits)]))
        read = {s["input"] for s in shares}
        cu = {v.VarName: v.X for v in M.getVars() if v.VarName.startswith("cu[") and v.X > 1e-9
              and v.VarName[3:].rsplit(",", 1)[0] in read}
        res[name] = dict(signature=row["signature"], status=M.Status, T=T, run_milp=row["milp"] * 1e6, shares=shares,
                         cu=cu, notes=notes)
        print(f"## {name} ({row['signature']}): fixed-program T {T:.1f} us (status {M.Status}; the D13 run's MILP "
              f"{row['milp'] * 1e6:.1f})", flush=True)
        for s in shares:
            print(f"  {s['op']} reads {s['input']}: share {s['share']:.4g} (route {s['route']}; time digits "
                  f"{s['time_digits']})")
        print(f"  nonzero cu of those inputs: { {k: round(v, 1) for k, v in cu.items()} }", flush=True)
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        M.update()
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:4])
