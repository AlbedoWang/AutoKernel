"""The two-stage search end to end on one full-layer case x mesh (the user's plan; h100x8 model values):
  (a) build    coarsen.coarsen, spatial.SpatialSpace (PROCS processes; Blocks.fallback == 0 asserted by it at full size)
  (b) Stage 1  spatial_milp.solve_pareto_skeletons(sspace) -> the skeletons (the seeds) and the static SPMD baselines
               (default / free G').  --dev-seeds random (development only, recorded in the output): random non-expert
               macro programs (lns.random_macro_program, none whose lns.own_signature is an expert's) instead of the
               sweep; the static baselines then from spatial_milp.static_spmd alone.  --stage1-json PATH: the
               Stage 1 output saved by fullayer/m2_stage1.py (no solve, spatial_milp not imported): every skeleton's
               and static baseline's macro program rebuilt from its saved option indices `sel` over this run's
               SpatialSpace and its saved G' `choice`, as spatial_milp.skeleton_programs builds it; asserted against
               the saved spatial digits of every MacroOp it lists and, through the pipeline below, its saved S1 (the
               source path and its sha256 recorded); an entry without `sel` / `choice` stops the run naming it
  (c) Stage 2  lns.search_stage2(seeds = the Stage 1 skeletons only, budget BUDGET s, PROCS processes, seed SEED)
  (d) report   one pipeline for every row -- macro program -> unpack -> milp.fuse -> weights.weight_coord_descent -> S1
               (lns.m4 on a fresh S1Pool) -- and the S1 breakdown (compute / merge / NCCL / CE / wait comm / wait
               devices) of: the search's #1 (no expert warm start: experts never enter the seeds or the result), the
               static SPMD baselines, the full-layer expert best (the strict #1 of M0c, fullayer/m0c/out/2_baseline +
               3_fence: its program, fence-free when M0c's strict S1 is the fence-free one, re-priced here and shown
               next to M0c's number) and, on a 2-D mesh, the best 2-D expert (the best by M0c strict S1 among the
               experts with a family splitting two different axes over the two mesh dims); evaluations, the per-round
               trajectory, T4 of the #1, the wall time per stage.  Expert coincidence, said explicitly: the #1's
               signature against every M0c expert priced at its M0c final starts (lns.S1Pool.evaluate_macro), and its
               own_signature against lns.expert_signatures; the seeds' own_signatures likewise
  plans        for the M4 batch (h100_anchor/execute.py): per row a plans.py record (top-level case / mesh, program,
               Plan, S1 report) of its program with its weight starts, UNFUSED as every anchor plan
               (h100_anchor/plans.py: kernels back to "own"); the record keeps the fused S1 next to the unfused plan's
  --objective unfused  Stage 2 and every row of (d) priced by the unfused pipeline (lns.S1Pool(fused=False): unpack,
               every kernel own, weight_coord_descent, S1 -- what the H100 anchor executes); recorded in the output.
               The --stage1-json rebuild is still checked against M2's saved (fused) S1 through the fused pipeline
  --emit-fused  per row two records instead of the one: <case>_<mesh>_<label>_<name>_unfused.json (the default
               record's plan) and ..._fused.json (the program as milp.fuse grouped it, "group:" kernels kept, its fused
               S1 timeline; under --objective unfused milp.fuse of the row's program at its starts), each with `fused`
               false / true (export_plans.records)
usage (README section 5 environment): python -P run_twostage.py OUT_DIR --case C4|C6 --mesh 2x4|8 [--size full|small]
       [--budget 240] [--procs 16] [--seed 0] [--dev-seeds random] [--dev-n 6] [--stage1-json PATH]
       [--objective fused|unfused] [--emit-fused]"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.h100_anchor.plans import plan_from, plan_json, program_json, report_json
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen, macro_program, unpack
from proto.ir_study.ir_c.ir import Family, Program
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options
from proto.ir_study.ir_c.spatial import SpatialSpace

M0C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fullayer", "m0c", "out")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))         # export_plans (python -P: no script dir)
PARTS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")


def dev_seeds(cg, mesh, n, m, tab, blocks):
    """development seeds: random macro programs whose own_signature is no expert's"""
    experts = lns.expert_signatures(cg.case, mesh)
    rng, mv, out, seen = random.Random(12345), lns.Moves(cg, mesh), [], set()
    while len(out) < n:
        mp = lns.random_macro_program(cg, mesh, rng, mv)
        if lns.canonical(mp) in seen:
            continue
        seen.add(lns.canonical(mp))
        try:
            if lns.own_signature(cg.case, mesh, unpack(cg, mp), m, tab, blocks) not in experts:
                out.append(mp)
        except (Illegal, ValueError):
            continue
    return out


def saved_program(cg, sspace, entry, what):
    """the macro program of a saved Stage 1 entry (sel, choice), as spatial_milp.skeleton_programs builds it; its
    families' digits asserted equal to the entry's saved digits ('contracting', 'grouped')"""
    missing = [k for k in ("sel", "choice") if k not in entry]
    if missing:
        raise SystemExit(f"{what}: the saved Stage 1 entry lacks {missing}; not reconstructed")
    cs = cg.case
    choice = {c: p for c, p in entry["choice"]}
    keep = set(computed(cs, {**cs.choice, **choice}))
    fams = [Family(mc.name, sspace.options[mc.name][entry["sel"][mc.name]].digits,
                   sspace.options[mc.name][entry["sel"][mc.name]].merge)
            for mc in cg.macros if mc.name in entry["sel"] and set(mc.ops) <= keep]
    saved = {**entry.get("contracting", {}), **entry.get("grouped", {})}
    got = {f.op: [[d.axis, d.n, d.role, d.zigzag] for d in f.digits] for f in fams}
    bad = [mc for mc, ds in saved.items() if mc in got and got[mc] != [list(x) for x in ds]]
    if bad or not saved:
        raise SystemExit(f"{what}: rebuilt digits differ from the saved ones on {bad} (saved {len(saved)})")
    return Program(tuple(fams), (), tuple(sorted(choice.items()))), len(saved)


def load_stage1(path, cg, sspace, procs):
    """(seeds, static baselines {name: {"macro_program"}}, info) from m2_stage1.py's JSON; every entry priced through
    lns.m4 and its S1 asserted equal to the saved one"""
    d = json.load(open(path))
    seeds, checked = [], 0
    for k, sk in enumerate(d["skeletons"]):
        mp, n = saved_program(cg, sspace, sk, f"skeleton {k}")
        seeds.append(mp)
        checked += n
    base = {}
    for name, b in d["baselines"].items():
        mp, n = saved_program(cg, sspace, b, f"static baseline {name}")
        base[name] = dict(macro_program=mp)
        checked += n
    progs = seeds + [b["macro_program"] for b in base.values()]
    pool = lns.S1Pool(cg.case.name, sspace.mesh, procs, size=cg.case.size)
    try:
        got = {lns.canonical(c.macro_prog): c.s1_ms for c in lns.m4(pool, cg, progs)[0]}
    finally:
        pool.close()
    want = [sk["s1"] * 1e3 for sk in d["skeletons"]] + [b["s1"] * 1e3 for b in d["baselines"].values()]
    diff = [abs(got.get(lns.canonical(mp), float("inf")) - w) for mp, w in zip(progs, want)]
    if max(diff) != 0.0:
        raise SystemExit(f"{path}: rebuilt programs priced off the saved S1 by up to {max(diff)} ms: {diff}")
    info = dict(source=os.path.relpath(path), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(),
                skeletons=len(seeds), digits_checked=checked, s1_checked=len(diff), s1_max_abs_diff_ms=max(diff),
                best_skeleton_s1_ms=min(want[:len(seeds)]),
                saved_baseline_s1_ms={n: b["s1"] * 1e3 for n, b in d["baselines"].items()})
    return seeds, base, info


def m0c_experts(cs_name, ms):
    """M0c's experts with a final S1, by strict S1: (program, knobs, strict S1 ms, fence-free?, final starts as axes)"""
    t = f"{cs_name}_{ms}"
    b = json.load(open(os.path.join(M0C, "2_baseline", f"b_baseline_{t}.json")))
    f = json.load(open(os.path.join(M0C, "3_fence", f"fence_{t}.json")))
    fence = {(r["program"], json.dumps(r["knobs"], sort_keys=True)): r for r in f["rows"]}
    rows = []
    for p in b["programs"]:
        if "best" not in p:
            continue
        fr = fence.get((p["program"], json.dumps(p["knobs"], sort_keys=True)))
        free = fr is not None and fr["strict_fence"] == "no"
        rows.append(dict(program=p["program"], knobs=p["knobs"], strict_ms=(fr["strict_s1"] if free else
                                                                            p["best"]["makespan"]) * 1e3,
                         fence_free=free, params=(fr["best"] if free else p["best"])["params"]))
    return sorted(rows, key=lambda r: r["strict_ms"])


def starts(cs, mesh, axes_params):
    out = []
    for w, axes in axes_params:
        cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == axes]
        if len(cand) != 1:
            return None
        out.append((w, cand[0]))
    return tuple(out)


def expert_prog(cs, mesh, row):
    make = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == row["program"] and kn == row["knobs"])
    prog = make()
    return replace(prog, fences=()) if row["fence_free"] else prog


def name_of(row):
    return f"{row['program']} {json.dumps(row['knobs'], sort_keys=True)}" if row["knobs"] else row["program"]


def two_d(prog, mesh):
    """some family splits two different axes over the two mesh dims"""
    if len(mesh) != 2:
        return False
    (a, _), (b, _) = mesh
    return any({d.axis for d in f.digits if d.role == a} and {d.axis for d in f.digits if d.role == b}
               and {d.axis for d in f.digits if d.role == a} != {d.axis for d in f.digits if d.role == b}
               for f in prog.families)


def plan_record(cs, mesh, label, name, cand, m, tab, blocks, fused=True):
    """the plans.py record of a candidate's program with its starts, unfused"""
    prog = lns.own_kernels(cand.unpacked)
    plan = lower(cs, mesh, prog, name)
    if plan_from(plan_json(plan)).tasks != plan.tasks:
        raise AssertionError(f"{label}: the plan JSON does not round-trip")
    r = price(cs, plan, m, tab, blocks)
    return dict(label=label, name=name, case=cs.name, mesh=mesh_name(mesh), program=program_json(prog),
                weights=dict(source="weights.weight_coord_descent on the fused program (run_twostage.py)"),
                plan=plan_json(plan), s1=report_json(r), fused_s1_ms=cand.s1_ms if fused else None,
                unfused_s1_ms=r.makespan * 1e3, objective_s1_ms=cand.s1_ms,
                signature=cand.sig_hash)


def row_of(label, cand, extra=None):
    b = cand.report.breakdown
    return dict(label=label, s1_ms=cand.s1_ms, signature=cand.sig_hash, **{k: b[k] * 1e3 for k in PARTS},
                **(extra or {}))


def main(out_dir, case_name, mesh, size, budget, procs, seed, dev, dev_n, stage1_json, objective, emit_fused=False):
    os.makedirs(out_dir, exist_ok=True)
    ms = mesh_name(mesh)
    fused = objective == "fused"
    rec = dict(case=case_name, mesh=ms, size=size, budget_seconds=budget, procs=procs, seed=seed,
               objective="fused S1 (unpack -> milp.fuse -> weight_coord_descent -> S1)" if fused else
               "unfused S1 (unpack, every kernel own -> weight_coord_descent -> S1: the plans the H100 anchor runs)",
               seeds_source="dev: random non-expert macro programs (--dev-seeds random)" if dev else
               f"Stage 1, saved: {os.path.relpath(stage1_json)} (m2_stage1.py's skeletons)" if stage1_json else
               "Stage 1", wall_s={})
    t0 = time.perf_counter()
    cs = case(case_name, size)
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    cg = coarsen(cs)
    sspace = SpatialSpace(cg, mesh, m, tab, procs=procs, blocks=blocks)
    rec["wall_s"]["a_build"] = time.perf_counter() - t0
    rec["spatial"] = dict(macros=len(cg.macros), options=sum(len(v) for v in sspace.options.values()),
                          pairs=len(sspace.pairs), fallback=sspace.fallback)
    print(f"(a) {case_name} {size} {ms}: {len(cg.macros)} MacroOps, {rec['spatial']['options']} options, "
          f"{len(sspace.pairs)} pairs, Blocks.fallback {sspace.fallback}; {rec['wall_s']['a_build']:.1f} s", flush=True)
    t0 = time.perf_counter()
    if stage1_json:                             # Stage 1's saved output: spatial_milp not imported
        seeds, base, info = load_stage1(stage1_json, cg, sspace, procs)
        rec["stage1"] = dict(saved=info)
    elif dev:
        from proto.ir_study.ir_c import spatial_milp as SM      # Stage 1 (M2), imported when used
        seeds = dev_seeds(cg, mesh, dev_n, m, tab, blocks)
        base = SM.static_spmd(SM.MacroView(sspace))
        rec["stage1"] = dict(skeletons=None, dev_seeds=len(seeds))
    else:
        from proto.ir_study.ir_c import spatial_milp as SM
        skeletons, base, stats = SM.solve_pareto_skeletons(sspace)
        seeds = [s.macro_program for s in skeletons]
        rec["stage1"] = dict(skeletons=len(skeletons), solves=stats["solves"], build_seconds=stats["build_seconds"],
                             sweep_seconds=stats["sweep_seconds"])
    rec["wall_s"]["b_stage1"] = time.perf_counter() - t0
    print(f"(b) seeds: {len(seeds)} ({rec['seeds_source']}); {rec['wall_s']['b_stage1']:.1f} s", flush=True)
    t0 = time.perf_counter()
    cands, trace = lns.search_stage2(cg, mesh, m, tab, seeds, budget_seconds=budget, procs=procs, seed=seed,
                                     fused=fused)
    rec["wall_s"]["c_stage2"] = time.perf_counter() - t0
    rec["trace"] = trace
    top = cands[0]
    print(f"(c) Stage 2: {len(trace['rounds'])} rounds, stop {trace['final']['stop']}, #1 {top.s1_ms:.4f} ms "
          f"({top.sig_hash}); {rec['wall_s']['c_stage2']:.1f} s", flush=True)
    # (d) every row through one pipeline
    t0 = time.perf_counter()
    pool = lns.S1Pool(case_name, mesh, procs, size=size, fused=fused)
    try:
        base_c = {k: lns.m4(pool, cg, [v["macro_program"]])[0] for k, v in base.items()}
        ranked = m0c_experts(case_name, ms)
        best = ranked[0]
        best_c, _ = lns.m4(pool, cg, [macro_program(cg, expert_prog(cs, mesh, best))])
        two = next((r for r in ranked if two_d(expert_prog(cs, mesh, r), mesh)), None)
        two_c = lns.m4(pool, cg, [macro_program(cg, expert_prog(cs, mesh, two))])[0] if two else None
        # expert coincidence: every M0c expert as a macro program, and priced at its M0c final starts
        exps, ws, names = [], [], []
        for r in ranked:
            exps.append(macro_program(cg, expert_prog(cs, mesh, r)))
            names.append(f"{r['program']} {json.dumps(r['knobs'], sort_keys=True)}")
            ws.append(starts(cs, mesh, r["params"]))
        priced = [(mp, w, n) for mp, w, n in zip(exps, ws, names) if w is not None]
        at_starts = {x.signature: n for x, (_, _, n) in
                     zip(pool.evaluate_macro(cg, [p[0] for p in priced], [p[1] for p in priced]), priced)}
    finally:
        pool.close()
    own = lns.expert_signatures(cs, mesh, procs)
    top_own = lns.own_signature(cs, mesh, unpack(cg, top.macro_prog), m, tab, blocks)
    seeds_own = [lns.own_signature(cs, mesh, unpack(cg, s), m, tab, blocks) for s in seeds]
    rec["wall_s"]["d_report"] = time.perf_counter() - t0
    rows = [row_of("search #1 (no expert warm start)", top)]
    rows += [row_of(f"static SPMD ({k} G')", c[0]) for k, c in base_c.items() if c]
    rows.append(row_of(f"expert best: {name_of(best)} (M0c strict #1{', fence-free' if best['fence_free'] else ''})",
                       best_c[0], dict(m0c_strict_ms=best["strict_ms"])))
    if two_c:
        rows.append(row_of(f"2-D expert: {name_of(two)} (M0c strict rank {ranked.index(two) + 1})", two_c[0],
                           dict(m0c_strict_ms=two["strict_ms"])))
    rec["rows"] = rows
    verbatim = {lns.canonical(replace(mp, params=())): n for mp, n in zip(exps, names)}
    seeds_verbatim = [verbatim[k] for k in (lns.canonical(replace(s, params=())) for s in seeds) if k in verbatim]
    if dev:                                     # the dev seeds are drawn non-expert; Stage 1's are reported below
        assert not seeds_verbatim and not any(s in own for s in seeds_own), "an expert among the dev seeds"
    rec["expert_coincidence"] = dict(
        top_macro_program_is_expert=verbatim.get(lns.canonical(replace(top.macro_prog, params=()))),
        seeds_macro_program_is_expert=seeds_verbatim,
        top_equals_expert_at_m0c_starts=at_starts.get(top.sig_hash), experts_priced_at_m0c_starts=len(priced),
        expert_signatures_at_m0c_starts=len(at_starts),
        top_own_signature=top_own, top_own_equals_expert=top_own in own, expert_own_signatures=len(own),
        seeds_own_equal_to_expert=sum(s in own for s in seeds_own))
    total = trace["init"]["m4_evaluations"] + sum(r["evaluations"] + r["m4_evaluations"] for r in trace["rounds"]) + \
        trace["final"]["m4_evaluations"]
    rec["evaluations"] = total
    # the programs compared, for the diagnosis: macro program, weight starts, blame hotspots (k 5)
    rec["programs"] = {name: dict(macro_program=program_json(c.macro_prog), starts=[[w, [x.axis for x in d]]
                                                                                  for w, d in c.unpacked.params],
                                  hotspots=lns.hotspots(c.report, 5), s1_ms=c.s1_ms, signature=c.sig_hash)
                       for name, c in (("search_1", top), ("expert_best", best_c[0]),
                                       ("static_default", base_c.get("default", [None])[0])) if c is not None}
    # plan JSONs for M4
    plans = [("a", "searched_1", top), ("b", "static_spmd_default", base_c.get("default", [None])[0]),
             ("c", "expert_best", best_c[0])] + ([("d", "expert_2d", two_c[0])] if two_c else [])
    rec["plans"] = []
    for label, name, c in plans:                # written for the full size only (execute.py builds the full case)
        if c is None:
            continue
        if emit_fused:
            from export_plans import records, write_pair
            prog = c.unpacked if fused else replace(fuse(cs, mesh, c.unpacked, m, tab, blocks)[0],
                                                    params=c.unpacked.params)       # (unfused objective: own kernels)
            u, f = records(cs, mesh, label, name, prog, m, tab, blocks, "run_twostage.py --emit-fused")
            if size == "full":
                write_pair(out_dir, f"{case_name}_{ms}_{label}_{name}", u, f)
            rec["plans"].append(dict(files=[f"{case_name}_{ms}_{label}_{name}_{x}.json" for x in ("unfused", "fused")],
                                     label=label, name=name, fused_s1_ms=f["fused_s1_ms"],
                                     unfused_s1_ms=u["unfused_s1_ms"]))
            continue
        r = plan_record(cs, mesh, label, name, c, m, tab, blocks, fused)
        path = os.path.join(out_dir, f"{case_name}_{ms}_{label}_{name}.json") if size == "full" else None
        if path:
            json.dump(r, open(path, "w"))
        rec["plans"].append(dict(file=path and os.path.basename(path), label=label, name=name,
                                 fused_s1_ms=r["fused_s1_ms"], unfused_s1_ms=r["unfused_s1_ms"]))
    json.dump(rec, open(os.path.join(out_dir, f"twostage_{case_name}_{ms}_{size}.json"), "w"), indent=1, default=str)
    report(rec, top)


def report(rec, top):
    ref = rec["rows"][0]["s1_ms"]
    print(f"\n## Two-stage search: {rec['case']} {rec['mesh']} ({rec['size']}), budget {rec['budget_seconds']:.0f} s, "
          f"{rec['procs']} processes, seed {rec['seed']}; seeds: {rec['seeds_source']}; objective (every row): "
          f"{rec['objective']}\n")
    print("| row | S1 ms | vs #1 | compute | merge | NCCL | CE | wait comm | wait devices | signature | "
          "M0c strict ms |")
    print("|" + "---|" * 11)
    for r in rec["rows"]:
        m0c = f"{r['m0c_strict_ms']:.3f}" if "m0c_strict_ms" in r else "-"
        print(f"| {r['label']} | {r['s1_ms']:.3f} | {r['s1_ms'] / ref:.3f}x | " +
              " | ".join(f"{r[k]:.3f}" for k in PARTS) + f" | {r['signature']} | {m0c} |")
    ec = rec["expert_coincidence"]
    print(f"\nexpert coincidence (stated, not hidden): #1's macro program is an expert's: "
          f"{ec['top_macro_program_is_expert'] or 'no'}; #1 signature {top.sig_hash} equals an M0c expert's at its "
          f"M0c starts: {ec['top_equals_expert_at_m0c_starts'] or 'no'} ({ec['experts_priced_at_m0c_starts']} "
          f"experts priced, {ec['expert_signatures_at_m0c_starts']} distinct signatures); #1 own_signature "
          f"{ec['top_own_signature']} equals an expert's: "
          f"{ec['top_own_equals_expert']}; seeds whose macro program is an expert's: "
          f"{ec['seeds_macro_program_is_expert'] or 'none'}; seeds whose own_signature is an expert's: "
          f"{ec['seeds_own_equal_to_expert']}")
    tr = rec["trace"]
    print(f"evaluations (S1, the search's: neighbours + M4 descents): {rec['evaluations']}; init "
          f"{json.dumps(tr['init'])}")
    for r in tr["rounds"]:
        print(f"    round {r['round']:3d}: best {r['best_s1_ms']:.4f} ms, evaluations {r['evaluations']} + M4 "
              f"{r['m4_evaluations']}, illegal {r['illegal_family']} / {r['illegal_priced']}, wall {r['wall_s']:.1f} s,"
              f" elapsed {r['elapsed_s']:.1f} s; generated {r['by_operator']}, entered the beam "
              f"{r.get('accepted_by_operator')}")
    print(f"lineage of #1 (operators from its seed): {tr.get('lineage')}")
    print(f"final {json.dumps(tr['final'])}; Stage 2 elapsed {tr['elapsed_s']:.1f} s (budget {rec['budget_seconds']}"
          f" s, predictive stop)")
    print(f"T4 of #1: {json.dumps(tr['t4'])}")
    print(f"Blocks.fallback: SpatialSpace {rec['spatial']['fallback']}; asserted 0 in every S1 worker at full size "
          f"({'full' if rec['size'] == 'full' else 'small: not asserted, mechanics only'})")
    print(f"wall seconds per stage: {json.dumps({k: round(v, 1) for k, v in rec['wall_s'].items()})}")
    print(f"M4 plan records (unfused; files at full size only): {json.dumps(rec['plans'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    add_target_args(ap)
    ap.add_argument("--size", default="full", choices=("full", "small"))
    ap.add_argument("--budget", type=float, default=240.0)
    ap.add_argument("--procs", type=int, default=lns.PROCESSES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-seeds", choices=("random",), default=None, help="development only: random non-expert seeds")
    ap.add_argument("--dev-n", type=int, default=6)
    ap.add_argument("--stage1-json", default=None, help="Stage 1's saved output (fullayer/m2/1_stage1/*.json)")
    ap.add_argument("--objective", choices=("fused", "unfused"), default="fused")
    ap.add_argument("--emit-fused", action="store_true")
    a = ap.parse_args()
    main(a.out_dir, *target(a), a.size, a.budget, a.procs, a.seed, a.dev_seeds is not None, a.dev_n, a.stage1_json,
         a.objective, a.emit_fused)
