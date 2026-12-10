"""Step 3 D, part 6: after the full-space solves (d4_solve.py with and without the expert starts), the plans to time
on the H100 box against the anchor's d.  Reads the solves' CASE_MESH_factored.json (rows_: the top 20 by MILP T
re-ranked by S1, plus the starts) and b_baseline.json (the experts: fused, best 1/N placement), all priced again here
by one Blocks:
  - every expert program at its best 1/N placement, fused (milp.fuse), lowered: its signature and S1;
  - every re-ranked row's program lowered: its signature, S1, and whether it is an expert's (its signature key equal to
    one of the experts', or its label a catalog family);
  - the #1 (the lowest S1 over both runs), the best row that is no expert's and the MILP optimum (the lowest MILP T
    over both runs, ties by S1), each once, written UNFUSED (every "group:" kernel back to "own", as
    h100_anchor/plans.py writes every plan) in the h100_anchor plans format (label, name, case, mesh, program,
    weights, plan, s1; the top-level case and mesh -- the --case / --mesh it was written for -- are what execute.py
    builds from) as LABEL_NAME.json in OUT_DIR (NAME tagged by the step directory of the first solve JSON, e.g. d6),
    with S1 of the written (unfused) plan and its program's differences from d's (per op: digits, merge, kernel,
    routes; the weight starts);
  - the anchor's d (its plan JSON as timed) priced by the same code, the reference those plans are timed against.
Attention pieces priced by the roofline over everything priced here (Blocks.fallback; exit 1 when any).
usage: python -P d6_plans.py OUT_DIR BASELINE_JSON D_PLAN_JSON|- SOLVE_JSON ... --case CASE --mesh {8,2x4,4x2}
       [--legacy-sublayer-override]  (README section 5 environment; every solve JSON's case and mesh must be the flags';
       - : no anchor plan: the written plans' programs are compared with the best expert's instead, unfused like them;
       C2 / C5 frozen without the override, CLAUDE.md)"""
import argparse
import json
import os
import re
import sys
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.signature import signature
from proto.ir_study.h100_anchor.plans import load as load_plan
from proto.ir_study.h100_anchor.plans import plan_json, program_from_json, program_json, report_json, unfused
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse

MESH = None                             # set by main (--mesh)
CATALOG_OUTSIDE = "outside"


def parts(r):
    b = r.breakdown
    return {k: (v * 1e3 if isinstance(v, float) else v) for k, v in b.items()}


def main(out_dir, baseline, d_path, solves, case_name, mesh):
    global MESH
    MESH = mesh
    os.makedirs(out_dir, exist_ok=True)
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(MESH)}", flush=True)
    for path in solves:
        d = json.load(open(path))
        if d.get("case") != case_name or tuple(tuple(x) for x in d.get("mesh", ())) != MESH:
            raise SystemExit(f"{path}: case {d.get('case')}, mesh {d.get('mesh')} -- not --case {case_name} --mesh "
                             f"{mesh_name(MESH)}")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    experts = {}
    for label, knobs, make in E.programs(cs, MESH):
        ref = best.get((label, json.dumps(knobs, sort_keys=True)))
        if not ref or "best" not in ref:
            continue
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
        prog, _ = fuse(cs, MESH, make(), m, tab, blocks)
        plan = lower(cs, MESH, replace(prog, params=params))
        r = price(cs, plan, m, tab, blocks)
        experts[f"{label} {knobs}"] = dict(key=signature(cs, plan).key, s1=r.makespan, parts=parts(r),
                                           prog=replace(prog, params=params))
    rows = []
    for path in solves:
        run = os.path.basename(os.path.dirname(path))
        for k, row in enumerate(json.load(open(path))["rows_"]):
            if row.get("s1") is None:
                continue
            prog = program_from_json(row["program"])
            plan = lower(cs, MESH, prog)
            key = signature(cs, plan).key
            r = price(cs, plan, m, tab, blocks)
            match = [n for n, e in experts.items() if e["key"] == key]
            rows.append(dict(run=run, rank=k + 1, pool_index=row["pool_index"], label=row["label"],
                             signature=row.get("signature"), milp=row["milp"], s1=r.makespan, s1_solve=row["s1"],
                             expert=match, is_expert=bool(match) or row["label"] != CATALOG_OUTSIDE, prog=prog,
                             parts=parts(r)))
    rows.sort(key=lambda x: x["s1"])
    top = rows[0]
    other = next((x for x in rows if not x["is_expert"]), None)
    plan_d, rec_d = (load_plan(d_path)[0::2] if d_path != "-" else (None, None))
    rd = price(cs, plan_d, m, tab, blocks) if plan_d is not None else None
    best_expert = min(experts.items(), key=lambda kv: kv[1]["s1"])
    base = "d"
    if rec_d is None:                   # no anchor: the best expert's program, unfused as the written plans are
        base = f"the best expert ({best_expert[0]})"
        pb = unfused(best_expert[1]["prog"])
        rec_d = dict(program=program_json(pb), plan=plan_json(lower(cs, MESH, pb)))
    written = []
    optimum = min(rows, key=lambda x: (x["milp"], x["s1"]))
    tag = next((x for x in reversed(os.path.abspath(solves[0]).split(os.sep)) if re.fullmatch(r"d\d+", x)), "d6")
    picks = [("m", f"{tag}_winner", top)] + ([("n", f"{tag}_best_outside", other)]
                                             if other is not None and other is not top else [])
    if all(x is not optimum for _, _, x in picks):
        picks.append(("o", f"{tag}_milp_optimum", optimum))
    for lab, name, x in picks:
        prog = unfused(x["prog"])
        try:
            plan = lower(cs, MESH, prog)
        except (Illegal, ValueError, IndexError) as e:
            written.append(dict(label=lab, name=name, error=f"{type(e).__name__}: {e}"[:300]))
            continue
        r = price(cs, plan, m, tab, blocks)
        rec = dict(label=lab, name=name, case=case_name, mesh=mesh_name(MESH), program=program_json(prog),
                   weights=dict(source=f"{tag} {x['run']} rows_ rank {x['rank']} (pool {x['pool_index']}) params "
                                       f"(1/N)"),
                   plan=plan_json(plan), s1=report_json(r))
        p = os.path.join(out_dir, f"{lab}_{name}.json")
        json.dump(rec, open(p, "w"))
        written.append(dict(label=lab, name=name, path=p, run=x["run"], rank=x["rank"], s1_fused=x["s1"],
                            s1_unfused=r.makespan, parts_unfused=parts(r), milp=x["milp"], label_catalog=x["label"],
                            expert=x["expert"], signature=x["signature"],
                            compared_with=base, diff_vs_d=diff(rec["program"], rec_d["program"], base),
                            same_plan_as_d=all(_json(rec["plan"][k]) == _json(rec_d["plan"][k])
                                               for k in ("tasks", "inputs", "outputs", "choice", "mesh"))))
    fallback = sum(blocks.fallback.values())
    res = dict(experts={n: dict(s1=e["s1"], parts=e["parts"]) for n, e in experts.items()},
               rows=[{k: v for k, v in x.items() if k != "prog"} for x in rows], written=written,
               d=dict(path=d_path, s1=rd.makespan, parts=parts(rd), s1_recorded=rec_d["s1"]["makespan"]) if rd
               else None,
               best_expert=dict(name=best_expert[0], s1=best_expert[1]["s1"]),
               winner_beats_best_expert=top["s1"] < best_expert[1]["s1"], roofline_pieces=fallback)
    json.dump(res, open(os.path.join(out_dir, "d6_plans.json"), "w"), indent=1, default=str)
    print("| expert (fused, best 1/N) | S1 ms | compute / merge / NCCL / CE / wait comm / wait dev / launches |\n"
          "|---|---|---|")
    for n, e in sorted(experts.items(), key=lambda kv: kv[1]["s1"]):
        q = e["parts"]
        print(f"| {n} | {e['s1'] * 1e3:.3f} | {q['compute']:.3f} / {q['merge']:.3f} / {q['nccl']:.3f} / "
              f"{q['ce']:.3f} / {q['wait_comm']:.3f} / {q['wait_devices']:.3f} / {q['kernels']} |")
    print("\n| run | rank in run | S1 ms (here) | S1 ms (solve) | MILP ms | label | signature | expert's |\n"
          "|---|---|---|---|---|---|---|---|")
    for x in rows:
        whose = ", ".join(x["expert"]) or ("catalog" if x["is_expert"] else "-")
        print(f"| {x['run']} | {x['rank']} | {x['s1'] * 1e3:.3f} | {x['s1_solve'] * 1e3:.3f} | {x['milp'] * 1e3:.3f} | "
              f"{x['label']} | {x['signature']} | {whose} |")
    if rd is not None:
        q = parts(rd)
        print(f"\nd (anchor plan JSON as timed, unfused): S1 {rd.makespan * 1e3:.3f} ms (recorded in the JSON "
              f"{rec_d['s1']['makespan'] * 1e3:.3f}); compute {q['compute']:.3f}, merge {q['merge']:.3f}, NCCL "
              f"{q['nccl']:.3f}, CE {q['ce']:.3f}, wait comm {q['wait_comm']:.3f}, wait dev {q['wait_devices']:.3f}, "
              f"launches {q['kernels']}")
    print(f"best expert in S1: {best_expert[0]} {best_expert[1]['s1'] * 1e3:.3f} ms; #1 {top['run']} rank "
          f"{top['rank']} S1 {top['s1'] * 1e3:.3f} ms beats it: {res['winner_beats_best_expert']}")
    for w in written:
        if "error" in w:
            print(f"{w['label']} {w['name']}: not written: {w['error']}")
            continue
        q = w["parts_unfused"]
        print(f"wrote {w['path']}: {w['run']} rank {w['rank']} signature {w['signature']} ({w['label_catalog']}; "
              f"expert's: {w['expert'] or '-'}), MILP {w['milp'] * 1e3:.3f} ms, S1 fused {w['s1_fused'] * 1e3:.3f} ms, "
              f"as written (unfused) {w['s1_unfused'] * 1e3:.3f} ms: compute {q['compute']:.3f}, merge "
              f"{q['merge']:.3f}, NCCL {q['nccl']:.3f}, CE {q['ce']:.3f}, wait comm {q['wait_comm']:.3f}, wait dev "
              f"{q['wait_devices']:.3f}, launches {q['kernels']}; the same plan as {base}: {w['same_plan_as_d']}")
        for line in w["diff_vs_d"] or [f"  no difference from {base}'s program"]:
            print(f"    {line}")
    if other is None:
        print("no re-ranked row outside the expert families")
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, everything priced here): {fallback}")
    if fallback:
        sys.exit(1)


def _json(x):
    """x as written to and read back from JSON (tuples as lists)"""
    return json.loads(json.dumps(x))


def diff(a, b, base="d"):
    """[line] per op whose family (digits, merge, kernel, routes) differs between program JSONs a and b (b: base), and
    per weight whose start differs"""
    def digits(f):
        return [(x["axis"], x["n"], x["role"]) + ((tuple(x["shift"]),) if x["shift"] else ()) +
                (("zigzag",) if x["zigzag"] else ()) for x in f["digits"]]
    a, b = _json(a), _json(b)
    fb = {f["op"]: f for f in b["families"]}
    out = []
    for f in a["families"]:
        g = fb.get(f["op"])
        if g is None:
            out.append(f"{f['op']}: {digits(f)} (not in {base})")
            continue
        parts = [f"{k} {g[k]} -> {f[k]}" for k in ("merge", "kernel", "routes") if f[k] != g[k]]
        if f["digits"] != g["digits"]:
            parts.insert(0, f"digits {digits(g)} -> {digits(f)}")
        if parts:
            out.append(f"{f['op']}: " + "; ".join(parts))
    out += [f"{op}: only in {base}" for op in fb if op not in {f['op'] for f in a['families']}]
    pa, pb = dict((w, d) for w, d in a["params"]), dict((w, d) for w, d in b["params"])
    out += [f"weight {w}: {[x['axis'] for x in pb.get(w, [])]} -> {[x['axis'] for x in pa.get(w, [])]}"
            for w in sorted(set(pa) | set(pb)) if pa.get(w) != pb.get(w)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("baseline")
    ap.add_argument("d_plan", help="the anchor plan JSON, or -")
    ap.add_argument("solves", nargs="+")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out_dir, args.baseline, args.d_plan, args.solves, *target(args))
