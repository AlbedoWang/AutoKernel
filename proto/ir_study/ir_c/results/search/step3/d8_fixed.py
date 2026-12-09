"""Step 3 D, part 8 (the two MILP fixes of 2026-12-09): fixed-program solves on the D6 factored model with the MILP code
on the path (before / fix 1 / fix 2 / both: which code tree and which pickle -- d8_reprice.py's -- is the run's
config), C2 full, flat 8, h100x8 model values.  Programs: the 25 expert starts (d6/build.json: every x, the weight
starts, residents and fused edges, as d4_solve.py loads them, here as bounds) and the 9 programs of the D6 pools
(d6/starts, d6/nostart rows_; x mapped and fixed as d5_diag.py / d7_diag.py do, fused edges by kernel).  Per program
the fixed MILP solved (MIPGap 0, the rest free), its T, S1 of the program its solution stands for (FMILP.program(),
lowered and priced) and MILP / S1; Spearman(MILP T, S1) over the 34 and over them deduped by S1 program signature.  For
the ulysses start (= the anchor's d, fused) and o (f092c56412) also the tight chain from the op ending at T in one
canonical schedule (every binary at its value, T at its optimum, sum(S + F) minimized; d7_diag.py's walk) and which CE
rows are tight there.
usage: python -P d8_fixed.py PICKLE BUILD_JSON D6_STARTS_JSON D6_NOSTART_JSON OUT.json
       (README section 5 environment)"""
import json
import os
import sys
import time

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D5, D7 = _module("d5_diag"), _module("d7_diag")
MESH = MESHES[0]
WATCH = {"expert ulysses {}": "ulysses", "f092c56412": "o"}     # name or signature hash in it -> tag


def fix_start(mi, fs, cs, st):
    fixed = []
    for (op, r), v in mi.x.items():
        fixed.append((v, v.LB, v.UB))
        v.LB = v.UB = float(st["x"].get(op) == r)
    for w, val in st["mat"].items():
        fixed.append((mi.mat[w], mi.mat[w].LB, mi.mat[w].UB))
        mi.mat[w].LB = mi.mat[w].UB = float(val)
    for (w, k), v in mi.z.items():
        if w in st["z"]:
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = float(st["z"][w] == k)
    fused = {tuple(e) for e in st["f"]}
    for e, v in mi.f.items():
        fixed.append((v, v.LB, v.UB))
        v.LB = v.UB = float(e in fused)
    return fixed


def chain(mi, M):
    """the canonical schedule's tight chain and the tight CE rows (d7_diag.py)"""
    bins = [(v, v.LB, v.UB) for v in M.getVars() if v.VType == GRB.BINARY]
    for v, _, _ in bins:
        v.LB = v.UB = round(v.X)
    T, tub = mi.T.X, mi.T.UB
    mi.T.UB = T + 1e-6
    M.setObjective(gp.quicksum(mi.Sv.values()) + gp.quicksum(mi.Fv.values()), GRB.MINIMIZE)
    M.optimize()
    out, v, seen = [], mi.Fv[max(mi.Fv, key=lambda op: mi.Fv[op].X)], set()
    while v is not None and v.VarName not in seen:
        seen.add(v.VarName)
        hs = D7.holding_row(M, v)
        if not hs:
            out.append(dict(var=v.VarName, value=v.X, row=None))
            break
        h = min(hs, key=lambda h: D7.prefer(v.VarName, h))
        out.append(dict(var=v.VarName, value=v.X, **{k: h[k] for k in ("row", "pred", "gap")},
                        also=[x["row"] for x in hs if x is not h][:6]))
        v = M.getVarByName(h["pred"]) if h["pred"] else None
    ce = [c for c in M.getConstrs() if c.ConstrName.startswith(("ceprefix", "ceinterval"))]
    tight = sorted(c.ConstrName for c in ce if abs(c.Slack) < D7.TOL)
    S = {op: v.X for op, v in mi.Sv.items()}
    for v, lb, ub in bins:
        v.LB, v.UB = lb, ub
    mi.T.UB = tub
    M.setObjective(mi.T, GRB.MINIMIZE)
    return out, tight, S


def main(path, build, starts, nostart, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    t0 = time.time()
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    t_build = time.time() - t0
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 120
    M.Params.MIPGap = 0.0
    jobs = [(f"expert {name}", st, None) for name, st in json.load(open(build))["starts"].items()]
    seen = set()
    for p, run in ((starts, "starts"), (nostart, "nostart")):
        for k, row in enumerate(json.load(open(p))["rows_"]):
            if row.get("s1") is None or row["signature"] in seen:
                continue
            seen.add(row["signature"])
            jobs.append((f"pool {run} {k + 1} {row['signature']}", None, D5.program(row["program"])))
    builders, rows = {}, []
    for name, st, prog in jobs:
        fixed = fix_start(mi, fs, cs, st) if st is not None else D7.fix_program(mi, fs, prog, cs, builders)[2]
        t1 = time.time()
        M.optimize()
        row = dict(name=name, status=M.Status, seconds=time.time() - t1)
        if M.SolCount:
            row["milp"] = mi.T.X
            plan = lower(cs, MESH, mi.program())
            r = price(cs, plan, m, tab, blocks)
            row.update(s1=r.makespan * US, ratio=mi.T.X / (r.makespan * US), signature=repr(signature(cs, plan).key))
            if tag(name):
                row["chain"], row["ce_tight"], row["S"] = chain(mi, M)
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        rows.append(row)
        print(f"{name}: status {row['status']}, MILP {row.get('milp', float('nan')):.1f} us, S1 "
              f"{row.get('s1', float('nan')):.1f} us, MILP / S1 {row.get('ratio', float('nan')):.3f}"
              + (" (> 1)" if row.get("ratio", 0) > 1 + 1e-9 else ""), flush=True)
    ok = [r for r in rows if "milp" in r]
    rho = D7_spearman([r["milp"] for r in ok], [r["s1"] for r in ok])
    dedup = {}
    for r in ok:
        dedup.setdefault(r["signature"], r)
    rho_d = D7_spearman([r["milp"] for r in dedup.values()], [r["s1"] for r in dedup.values()])
    size = dict(variables=M.NumVars, rows=M.NumConstrs, **getattr(mi, "ce_stats", {}))
    res = dict(build_seconds=t_build, size=size,
               rows=[{k: v for k, v in r.items() if k != "signature"} for r in rows],
               spearman=rho, spearman_dedup=rho_d, programs=len(ok), distinct=len(dedup),
               roofline_pieces=sum(blocks.fallback.values()))
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"\nload + build {t_build:.1f} s; {res['size']}")
    print(f"Spearman(MILP T, S1): {rho:.3f} over {len(ok)} programs; {rho_d:.3f} over {len(dedup)} distinct S1 plans")
    print(f"MILP / S1 > 1: {[r['name'] for r in ok if r['ratio'] > 1 + 1e-9] or 'none'}; max "
          f"{max(r['ratio'] for r in ok):.3f}")
    for r in rows:
        if not tag(r["name"]) or "chain" not in r:
            continue
        print(f"\n## {tag(r['name'])}: MILP {r['milp']:.1f} us, S1 {r['s1']:.1f} us, S1 - MILP "
              f"{r['s1'] - r['milp']:.1f}, MILP / S1 {r['ratio']:.3f}; tight CE rows ({len(r['ce_tight'])}): "
              f"{r['ce_tight'][:12]}")
        for h in r["chain"]:
            print(f"  {h['var']} = {h['value']:.1f}; {h.get('row')}; pred {h.get('pred')}; gap "
                  f"{h.get('gap', 0):.1f}; also tight {h.get('also', [])}")
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, the S1 prices above): {res['roofline_pieces']}")
    if res["roofline_pieces"]:
        sys.exit(1)


def tag(name):
    return next((v for k, v in WATCH.items() if name == k or k in name and not k.startswith("expert")), None)


def D7_spearman(a, b):
    from proto.ir_study.h100_anchor.summary import spearman
    return spearman(a, b)


if __name__ == "__main__":
    main(*sys.argv[1:6])
