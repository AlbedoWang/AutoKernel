"""Step 3 D, part 14 (rule 5 of the user's add-on: counterfactuals, diagnostics only -- no model or rule change): in o's
fixed program, the inputs of its attention op are not whole-first (milp._whole_first: the attention option has a time
digit), so no cu of theirs reaches dagp (2) / dags (3').  Each counterfactual changes only that: in a scratch copy of
the fixed model (rows added after the build, removed after), the attention's input transfers are counted as if their
reader were whole-first, i.e. rows
    dagp*:    S_att >= (dagp[att]'s own terms) + E
    dags*[u]: S_att - S_u >= (dags[u, att]'s own terms, if the row exists) + E_u     for every u in Anc(att)
are added, E = the sum over the attention's input transfers of their seconds, E_u over those whose producer op is u
or after u (milp._dag_rows' grouping), the gates at their fixed values (use = 1).  The seconds:
    CF1 min_d:   min over devices of the selected pair's CE busy into the device (milp._whole_first_ce's u);
    CF2 per d:   the same rows once per device d with the pair's CE busy into d;
    CF3 S1 per d: as CF2 with S1's realized CE seconds into d (the CE nodes of the tensor into d in TIMELINE_CSV).
Prediction per counterfactual, from the base solution alone (the earliest schedule at the base T, as d14_diag.py): L =
the largest bound on S_att the added rows give at the base values; the base chain from F[att] to T is tight
(d14_diag.py), so T should rise by max(0, max_d(L + dur(att, d)) - F[att]). Then T is minimized again (x, residents,
weight starts, fused edges fixed as d7_diag.fix_program; every other variable free; MIPGap 0) and the rise compared.
usage: python -P d14_cf.py PICKLE RUN_JSON TIMELINE_CSV OUT.json  (README section 5 environment)"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

import gurobipy as gp
from gurobipy import GRB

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


D7 = _module("d7_diag")
SIG = "0f4a85e7cd"


def main(path, run, timeline, out):
    cs = case("C5", "full")
    m, tab = load("h100x8")
    row = next(r for r in json.load(open(run))["rows_"] if r["signature"] == SIG)
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.MIPGap = 0.0
    prog = D7.D5.program(row["program"])
    pick, notes, fixed = D7.fix_program(mi, fs, prog, cs, {})
    att = next(op for op in pick if cs.g.op_by_name(op).kind == "attention")
    M.optimize()
    T0 = mi.T.X
    bins = [(v, v.LB, v.UB) for v in M.getVars() if v.VType == GRB.BINARY]
    for v, _, _ in bins:                    # the base values: d14_diag.py's earliest schedule at T0
        v.LB = v.UB = round(v.X)
    tub = mi.T.UB
    mi.T.UB = T0 + 1e-6
    M.setObjective(gp.quicksum(mi.Sv.values()) + gp.quicksum(mi.Fv.values()), GRB.MINIMIZE)
    M.optimize()
    allv = M.getVars()
    base = dict(zip(M.getAttr("VarName", allv), M.getAttr("X", allv)))
    durs = {d: mi.dur(att, d).getValue() for d in range(mi.world)}
    for v, lb, ub in bins:
        v.LB, v.UB = lb, ub
    mi.T.UB = tub
    M.setObjective(mi.T, GRB.MINIMIZE)
    M.optimize()                            # back at T0 with the binaries free again (the transfers' w / y read below)
    # the attention's input transfers: selected pairs (y), their variant, CE busy per device; S1's per device
    nodes = list(csv.DictReader(open(timeline)))
    s1 = defaultdict(float)
    for x in nodes:
        if x["kind"] == "ce":
            s1[x["tensor"], int(re.search(r"->(\d+)$", x["name"]).group(1))] += float(x["dur"])
    transfers = []
    for t in dict.fromkeys(cs.g.op_by_name(att).inputs):
        p = next((q for q in cs.alternatives.get(t, ()) if q in pick), None)
        if p is None or t not in fs.prod:
            continue
        for i, j in mi.pairs(t, p, att):
            if (t, att, i, j) not in mi.w or mi.w[t, att, i, j].X < 0.5:
                continue
            for weight, pr in mi.variants(t, i, j):
                wv = weight if isinstance(weight, (int, float)) else gp.LinExpr(weight).getValue()
                if wv < 0.5:
                    continue
                per = {d: pr.busy.get(("copy", d), 0.0) * US for d in range(mi.world)}
                transfers.append(dict(tensor=t, producer=p, per_device=per, min_d=min(per.values()),
                                      s1_per_device={d: s1[t, d] for d in range(mi.world)},
                                      whole_first=mi._whole_first(t, att, pick[att])))
    anc = mi.anc[att]
    cons = M.getConstrs()
    rows = {n: c for c, n in zip(cons, M.getAttr("ConstrName", cons)) if n == f"dagp[{att}]" or
            n.startswith(f"dags[") and n.endswith(f",{att}]")}

    def expr_of(c):
        """the row's left side minus its S terms, as a value at the base solution, and its right-hand side"""
        r = M.getRow(c)
        other = sum(r.getCoeff(k) * base[r.getVar(k).VarName] for k in range(r.size())
                    if r.getVar(k).VarName[:2] != "S[")
        return other, c.RHS

    def add_rows(sec):
        """sec(transfer, d or None) -> seconds; returns (added constraints, predicted rise)"""
        added, L = [], 0.0
        devs = [None] if sec.__name__ == "min_d" else list(range(mi.world))
        for d in devs:
            E = sum(sec(x, d) for x in transfers)
            c = rows.get(f"dagp[{att}]")
            r = M.getRow(c) if c is not None else gp.LinExpr(mi.Sv[att])
            rhs = c.RHS if c is not None else 0.0
            added.append(M.addConstr(r >= rhs + E))
            other, _ = expr_of(c) if c is not None else (0.0, 0.0)
            L = max(L, rhs + E - other)                             # S_att's lower bound from this row
            for u in anc:
                Eu = sum(sec(x, d) for x in transfers if x["producer"] == u or u in mi.anc[x["producer"]])
                if Eu <= 0:
                    continue
                c = rows.get(f"dags[{u},{att}]")
                r = M.getRow(c) if c is not None else gp.LinExpr(mi.Sv[att] - mi.Sv[u])
                rhs = c.RHS if c is not None else 0.0
                added.append(M.addConstr(r >= rhs + Eu))
                other, _ = expr_of(c) if c is not None else (-base[f"S[{u}]"], 0.0)
                if c is not None:
                    other = other - base[f"S[{u}]"]
                L = max(L, rhs + Eu - other)
        pred = max(0.0, max(L + durs[d] for d in durs) - base[f"F[{att}]"])
        return added, pred, L

    def min_d(x, d):
        return x["min_d"]

    def per_d(x, d):
        return x["per_device"][d]

    def s1_d(x, d):
        return x["s1_per_device"][d]
    res = dict(T_base=T0, attention=att, S_att=base[f"S[{att}]"], F_att=base[f"F[{att}]"], dur=durs,
               transfers=transfers, cf={})
    print(f"base: T {T0:.1f}; S[{att}] {base[f'S[{att}]']:.1f}, F[{att}] {base[f'F[{att}]']:.1f}, dur per device "
          f"{ {d: round(v, 1) for d, v in durs.items()} }")
    for x in transfers:
        print(f"  input {x['tensor']} from {x['producer']}: whole-first {x['whole_first']}; CE into d (pair) "
              f"{ {d: round(v, 1) for d, v in x['per_device'].items()} }, min_d {x['min_d']:.1f}; S1 into d "
              f"{ {d: round(v, 1) for d, v in x['s1_per_device'].items()} }")
    for name, sec in (("CF1 min_d", min_d), ("CF2 per device", per_d), ("CF3 S1 per device", s1_d)):
        added, pred, L = add_rows(sec)
        M.optimize()
        T1 = mi.T.X if M.SolCount else None
        res["cf"][name] = dict(rows_added=len(added), S_att_bound=L, predicted_rise=pred, T=T1,
                               rise=None if T1 is None else T1 - T0, status=M.Status,
                               S_att=mi.Sv[att].X if M.SolCount else None)
        print(f"{name}: {len(added)} rows; S[{att}] >= {L:.1f} at the base values; predicted T rise {pred:.1f}; "
              f"T {T1:.1f} (rise {T1 - T0:+.1f}); S[{att}] now {mi.Sv[att].X:.1f}; status {M.Status}", flush=True)
        for c in added:
            M.remove(c)
        M.update()
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:5])
