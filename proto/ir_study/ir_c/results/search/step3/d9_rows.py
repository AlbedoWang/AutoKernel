"""Step 3 D, part 9 (validity check, nothing changed): the order-related rows of the MILP on the code on the path,
evaluated on S1 schedules.  Per program: its x fixed in the MILP and solved (T first, then the fusion savings, as T3's
fixed mode does), its plan priced by S1; then every row of the classes below evaluated with S and F of every op set
to S1's (S = the earliest start of its launches over devices, F = the latest end; T = S1's makespan) and every other
variable at the solve's value -- so every gated row (pipe / overlap, yr, use[o]) is read with the program's own values
of its gates --, except the D8 / D9 switch variables `cu` (each at the least value its own rows allow under the
solve's x) and their sums `cs`.  A row whose S / F belongs to an op the plan does not compute (an unused G' alternative)
is skipped (counted).  A row whose S / F belongs to an op S1 runs inside a fused multi-op launch is counted apart
("[fused]": S1 gives such an op no S / F of its own, only the launch's).  Classes: stream rows (named `stream`) of
adjacent pairs with and without a data edge; their capacity rows F_b >= S_a + dur(a, d) + dur(b, d) + in(b, d)
(unnamed: rebuilt from the model's dur and the data edges' compute-stream seconds; with no edge only on the code that
still has them); `smono`; D4's `ceprefix` /
`ceinterval`; D8's `ceprefixS` / `ceintervalS`; D9's `dagc` (1), `dagp` (2), `dagi` (3); D10's `dags` (3').  A row
is violated when it
misses by more than TOL us.  For every violated D9 row: the program, the row, by how much, and for (1) / (3) the ops of
its window that start before S_u or end after F_v in S1; for the kept data-edge stream rows violated on unfused ops,
the worst cases (program, row, us).
Programs: the 32 of T3 (test_search.solve: the exact encoding) and, on the factored D6 model (the D8 re-priced pickle),
the 25 expert starts (d6/build.json) and the 9 D6 pool programs.
usage: python -P d9_rows.py OUT.json PICKLE BUILD_JSON D6_STARTS_JSON D6_NOSTART_JSON
       (README section 5 environment)"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c import test_search as TS
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D8F = _module("d8_fixed")
MESH = MESHES[0]
TOL = 0.01
CLASSES = ("stream", "smono", "ceprefix", "ceinterval", "ceprefixS", "ceintervalS", "dagc", "dagp", "dagi", "dags")


def s1_times(rep, plan):
    S, F = {}, {}
    for nd in rep.nodes:
        if nd.kind != "compute":
            continue
        for i in nd.tasks:
            t = plan.tasks[i]
            if isinstance(t, Compute):
                S[t.op] = min(S.get(t.op, nd.start * US), nd.start * US)
                F[t.op] = max(F.get(t.op, nd.finish * US), nd.finish * US)
    return S, F


def least_switches(M):
    """value of every `cu` (its least value under its own >= rows) and `cs` (the sum its equality row defines)"""
    val = {}
    for v in M.getVars():
        if not v.VarName.startswith("cu["):
            continue
        col, best = M.getCol(v), 0.0
        for k in range(col.size()):
            c, a = col.getConstr(k), col.getCoeff(k)
            if c.Sense != ">" or a <= 0:
                continue
            row = M.getRow(c)
            rest = sum(row.getCoeff(n) * row.getVar(n).X for n in range(row.size()) if row.getVar(n) is not v)
            best = max(best, (c.RHS - rest) / a)
        val[v.VarName] = best
    for v in M.getVars():
        if not v.VarName.startswith("cs["):
            continue
        col = M.getCol(v)
        for k in range(col.size()):
            c = col.getConstr(k)
            if c.Sense != "=":
                continue
            row = M.getRow(c)
            a = next(row.getCoeff(n) for n in range(row.size()) if row.getVar(n) is v)
            rest = sum(row.getCoeff(n) * val.get(row.getVar(n).VarName, row.getVar(n).X)
                       for n in range(row.size()) if row.getVar(n) is not v)
            val[v.VarName] = (c.RHS - rest) / a
    return val


def edge_pairs(mi, S):
    """the (producer, reader) op pairs a data edge joins (the MILP's precedence edges)"""
    return {(p, c) for (t, p, c) in mi.overlaps}


def fused_ops(rep, plan):
    """the ops S1 runs in a launch that holds another op's tasks too"""
    out = set()
    for nd in rep.nodes:
        if nd.kind == "compute":
            ops = {plan.tasks[i].op for i in nd.tasks if isinstance(plan.tasks[i], Compute)}
            if len(ops) > 1:
                out |= ops
    return out


def evaluate(name, mi, sp, plan, rep, res, viol, kept=None):
    M = mi.m
    S1, F1 = s1_times(rep, plan)
    fused = fused_ops(rep, plan)
    T1 = rep.makespan * US
    sw = least_switches(M)
    ops = list(sp.case.ops)
    win = re.compile(r"^(dagc|dagi)\[(.*),(.*),(\d+)\]$|^(dags)\[(.*),(.*)\]$")

    eps = edge_pairs(mi, sp)

    def value(var):
        n = var.VarName
        if n.startswith("S["):
            return S1.get(n[2:-1])
        if n.startswith("F["):
            return F1.get(n[2:-1])
        if n == "T":
            return T1
        return sw.get(n, var.X)
    for c in M.getConstrs():
        cls = c.ConstrName.split("[", 1)[0]
        if cls not in CLASSES:
            continue
        row = M.getRow(c)
        vals = [value(row.getVar(k)) for k in range(row.size())]
        if any(v is None for v in vals):
            res[cls]["skipped"] += 1
            continue
        lhs = sum(row.getCoeff(k) * v for k, v in enumerate(vals))
        gap = lhs - c.RHS if c.Sense == ">" else c.RHS - lhs if c.Sense == "<" else 0.0
        if cls == "stream":
            a, b = c.ConstrName[7:-1].rsplit(",", 1)[0].split(",", 1)
            cls = "stream (data edge)" if (a, b) in eps else "stream (no data edge)"
        touched = {row.getVar(k).VarName[2:-1] for k in range(row.size()) if row.getVar(k).VarName[:2] in ("S[", "F[")}
        if touched & fused:
            cls += " [fused]"
        res[cls]["rows"] += 1
        if gap < -TOL:
            res[cls]["violated"] += 1
            res[cls]["worst"] = min(res[cls].get("worst", 0.0), gap)
            if cls == "stream (data edge)" and kept is not None:
                kept.append(dict(program=name, row=c.ConstrName, by=gap, S_b=S1.get(b), F_a=F1.get(a)))
            if cls.startswith("dag"):
                rec = dict(program=name, row=c.ConstrName, by=gap, fused=bool(touched & fused))
                mt = win.match(c.ConstrName)
                if mt:
                    u, v = (mt.group(2), mt.group(3)) if mt.group(1) else (mt.group(6), mt.group(7))
                    omega = [o for o in ops if o in (u, v) or (u in mi.anc[o] and o in mi.anc[v])]
                    rec.update(S_u=S1.get(u), F_v=F1.get(v),
                               early=[(o, S1[o]) for o in omega if o in S1 and S1[o] < S1[u] - TOL],
                               late=[(o, F1[o]) for o in omega if o in F1 and F1[o] > F1[v] + TOL])
                viol.append(rec)
    # the capacity rows of adjacent pairs (unnamed): rebuilt; the code before D9 has them for every adjacent pair
    every_pair = "pairs_dag" not in getattr(mi, "ce_stats", {})
    for a, b in zip(ops, ops[1:]):
        if a not in S1 or b not in S1:
            res["capacity (any)"]["skipped"] += 1
            continue
        edge = (a, b) in eps
        if not edge and not every_pair:
            continue
        cls = ("capacity (data edge)" if edge else "capacity (no data edge)") + (" [fused]" if {a, b} & fused else "")
        edges = [t for t in dict.fromkeys(sp.g.op_by_name(b).inputs) if (t, a, b) in mi.overlaps]
        for d in range(mi.world):
            inflow = sum(pr.busy.get(("compute", d), 0.0) * US * gp.LinExpr(w).getValue() for t in edges
                         for i, j in mi.pairs(t, a, b) for w, pr in mi.variants(t, i, j, b))
            need = S1[a] + mi.dur(a, d).getValue() + mi.dur(b, d).getValue() + inflow
            res[cls]["rows"] += 1
            if F1[b] < need - TOL:
                res[cls]["violated"] += 1
                res[cls]["worst"] = min(res[cls].get("worst", 0.0), F1[b] - need)


def solve_fixed(mi):
    M = mi.m
    M.ModelSense = GRB.MINIMIZE
    M.setObjectiveN(mi.T, 0, priority=1)
    M.setObjectiveN(-gp.quicksum(mi.sav.values()), 1, priority=0)
    M.optimize()


def main(out, path, build, starts, nostart):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    res, viol, done, kept = defaultdict(Counter), [], [], []
    for label, prog, choose in TS.PROGRAMS:
        sp, mi, prog, plan, rep = TS.solve(cs, m, tab, prog, choose)
        if mi.m.Status != 2:
            print(f"T3 {label}: status {mi.m.Status}", flush=True)
            continue
        evaluate(f"T3 {label}", mi, sp, plan, rep, res, viol, kept)
        done.append(f"T3 {label}")
        print(f"T3 {label}: done", flush=True)
    blocks = Blocks(cs, m, tab)
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    mi.m.Params.OutputFlag = 0
    mi.m.Params.TimeLimit = 120
    mi.m.Params.MIPGap = 0.0
    D7 = D8F.D7
    jobs = [(f"expert {n}", st, None) for n, st in json.load(open(build))["starts"].items()]
    seen = set()
    for pth, run in ((starts, "starts"), (nostart, "nostart")):
        for k, row in enumerate(json.load(open(pth))["rows_"]):
            if row.get("s1") is None or row["signature"] in seen:
                continue
            seen.add(row["signature"])
            jobs.append((f"pool {run} {k + 1} {row['signature']}", None, D8F.D5.program(row["program"])))
    builders = {}
    for name, st, prog in jobs:
        fixed = D8F.fix_start(mi, fs, cs, st) if st is not None else D7.fix_program(mi, fs, prog, cs, builders)[2]
        solve_fixed(mi)
        if mi.m.SolCount:
            plan = lower(cs, MESH, mi.program())
            evaluate(name, mi, fs, plan, price(cs, plan, m, tab, blocks), res, viol, kept)
            done.append(name)
        print(f"{name}: status {mi.m.Status}", flush=True)
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
    json.dump(dict(programs=done, classes={k: dict(v) for k, v in res.items()}, violations=viol,
                   kept_stream_unfused=sorted(kept, key=lambda r: r["by"])[:200]), open(out, "w"), indent=1,
              default=str)
    print(f"\n{len(done)} programs\n\n| row class | rows evaluated | violated (> {TOL} us) | worst (us) | skipped (an "
          f"unused op's S / F) |\n|---|---|---|---|---|")
    for k in sorted(res):
        v = res[k]
        print(f"| {k} | {v['rows']} | {v['violated']} | {v.get('worst', 0.0):.1f} | {v['skipped']} |")
    print(f"\nkept data-edge stream rows violated on unfused ops: {len(kept)}; worst (program: row, us, S1 S_b / F_a):")
    for r in sorted(kept, key=lambda r: r["by"])[:20]:
        print(f"  {r['program']}: {r['row']} by {r['by']:.1f}; S_b {r['S_b']:.1f}, F_a {r['F_a']:.1f}")
    print(f"\nviolated D9 rows: {len(viol)} ({sum(not r['fused'] for r in viol)} on unfused ops)")
    for r in sorted(viol, key=lambda r: r["by"])[:40]:
        print(f"  {r['program']}: {r['row']}{' [fused]' if r['fused'] else ''} by {r['by']:.1f} us" + (
            f"; S_u {r['S_u']:.1f}, F_v {r['F_v']:.1f}; ops starting before S_u {r['early']}, ending after F_v "
            f"{r['late']}" if "S_u" in r else ""))


if __name__ == "__main__":
    main(*sys.argv[1:6])
