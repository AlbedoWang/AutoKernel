"""M1 acceptance 2 (and the fusion-formula check): every expert of ir_c/experts.py on a full-layer case and mesh,
mapped to a macro program (coarsen.macro_program) and unpacked (coarsen.unpack):
  representable, or the rule that stops it (NotRepresentable);
  lossless: the unpacked program's families equal the expert's (digits, merge, routes; kernels aside);
  S1 of the unpacked program (lowered by lower.py, priced by common/cost.price) with the expert's M0b weight starts
  (BASELINE_JSON: step3/b_baseline.py's coordinate-descent 1/N starts, "best") against
    fused  the expert as M0b priced it: milp.fuse's kernel groups, the same weight starts (BASELINE_JSON's final S1,
           recomputed here) -- per differing expert the kernel groups that differ (fuse's vs the MacroOps');
    same   the expert with its kernels set to the MacroOps' groups (unpack's), the same weight starts;
  the fusion formula: per multi-op MacroOp and device, coarsen.macro_compute_price's net compute and saving against
  S1's compute nodes of its members in the priced unpacked plan (node.dur, node.saved);
and on the case's small instance, per mesh: the unpacked program lowered and executed by common/check.py (T4).
usage: python -P m1_experts.py BASELINE_JSON OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
from collections import defaultdict
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, add_target_args, case, mesh_name, target
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks, _Run, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.coarsen import NotRepresentable, coarsen, macro_compute_price, macro_program, unpack
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse


def groups(prog):
    out = defaultdict(set)
    for f in prog.families:
        if f.kernel.startswith("group:"):
            out[f.kernel].add(f.op)
    return {frozenset(v) for v in out.values()}


def strip(prog):
    return {f.op: (f.digits, f.merge, dict(f.routes)) for f in prog.families}


def formula(cs, cg, mesh, U, mp, params, m, tab, blocks):
    """max |macro_compute_price - S1's nodes| over the multi-op MacroOps and devices (net, saving)"""
    plan = lower(cs, mesh, replace(U, params=params))
    run = _Run(cs, plan, blocks, {})
    fam = {f.op: f for f in mp.families}
    worst = [0.0, 0.0]
    for mc in cg.macros:
        if len(mc.ops) == 1 or mc.name not in fam:
            continue
        net, saving = macro_compute_price(cg, mc, fam[mc.name], blocks, mesh)
        got_n, got_s = defaultdict(float), defaultdict(float)
        for nd in run.nodes:
            if nd.kind == "compute" and any(plan.tasks[i].op in mc.ops for i in nd.tasks):
                d = nd.res[0][1]
                got_n[d] += nd.dur
                got_s[d] += nd.saved
        for d in range(len(net)):
            worst[0] = max(worst[0], abs(net[d] - got_n[d]))
            worst[1] = max(worst[1], abs(saving[d] - got_s[d]))
    return worst


def main(baseline, out, case_name, mesh):
    cs, small = case(case_name, "full"), case(case_name)
    cg, cgs = coarsen(cs), coarsen(small)
    print(f"case {case_name} ({len(cs.ops)} ops, {len(cg.macros)} MacroOps), mesh {mesh_name(mesh)}", flush=True)
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    base = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    rows = []
    for label, knobs, make in E.programs(cs, mesh):
        ref = base.get((label, json.dumps(knobs, sort_keys=True)))
        if not ref or "best" not in ref:
            continue
        row = dict(program=label, knobs=knobs)
        P = make()
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(mesh, axes))) for w, axes in ref["best"]["params"])
        try:
            mp = macro_program(cg, P)
        except NotRepresentable as ex:
            rows.append(dict(row, representable=False, rule=str(ex)[:400]))
            print(f"{label} {knobs}: NOT representable: {ex}", flush=True)
            continue
        U = unpack(cg, mp)
        row["lossless"] = strip(U) == strip(P)
        fused, _ = fuse(cs, mesh, P, m, tab, blocks)
        s_fused = price(cs, lower(cs, mesh, replace(fused, params=params)), m, tab, blocks)
        s_macro = price(cs, lower(cs, mesh, replace(U, params=params)), m, tab, blocks)
        kern = {f.op: f.kernel for f in U.families}
        same = replace(P, families=tuple(replace(f, kernel=kern[f.op]) for f in P.families), params=params)
        s_same = price(cs, lower(cs, mesh, same), m, tab, blocks)
        gf, gm = groups(fused), groups(U)
        row.update(representable=True, s1_macro=s_macro.makespan, s1_fused=s_fused.makespan,
                   s1_m0b=ref["best"]["makespan"], s1_same=s_same.makespan,
                   error_vs_fused=s_macro.makespan - s_fused.makespan, error_vs_same=s_macro.makespan - s_same.makespan,
                   ce_macro=s_macro.breakdown["ce"], ce_fused=s_fused.breakdown["ce"],
                   groups_only_fuse=[sorted(x) for x in gf - gm], groups_only_macro=[sorted(x) for x in gm - gf],
                   formula=formula(cs, cg, mesh, U, mp, params, m, tab, blocks))
        t4 = {}
        for msh in MESHES:
            try:
                Ps = next(mk for lb, kn, mk in E.programs(small, msh) if lb == label and kn == knobs)()
                plan = lower(small, msh, unpack(cgs, macro_program(cgs, Ps)))
                r = check(small, plan)
                t4[mesh_name(msh)] = dict(ok=r.ok and max(r.error.values()) <= 1e-9, max_error=max(r.error.values()),
                                          violations=sorted(r.violations))
            except (NotRepresentable, StopIteration, ValueError) as ex:      # ValueError: not applicable on msh
                t4[mesh_name(msh)] = dict(ok=None, error=f"{type(ex).__name__}: {ex}"[:300])
        row["t4"] = t4
        rows.append(row)
        print(f"{label} {knobs}: lossless {row['lossless']}; S1 macro {s_macro.makespan * 1e3:.4f} ms, fused "
              f"{s_fused.makespan * 1e3:.4f} (M0b {ref['best']['makespan'] * 1e3:.4f}), same groups "
              f"{s_same.makespan * 1e3:.4f}; error vs fused {row['error_vs_fused'] * 1e3:+.4f} ms; formula max diff "
              f"{row['formula']}; T4 {[(k, v['ok']) for k, v in t4.items()]}", flush=True)
        if gf != gm:
            print(f"    kernel groups only in milp.fuse: {row['groups_only_fuse']}; only in the MacroOps: "
                  f"{row['groups_only_macro']}", flush=True)
    ok = [r for r in rows if r["representable"]]
    print(f"\n{len(rows)} experts: {len(ok)} representable, {sum(r['lossless'] for r in ok)} lossless; S1 error vs "
          f"same-group expert: max |.| {max(abs(r['error_vs_same']) for r in ok):.3e} s; vs the M0b fused expert: "
          f"{sum(r['error_vs_fused'] == 0 for r in ok)} exactly 0, max |.| "
          f"{max(abs(r['error_vs_fused']) for r in ok):.3e} s; fusion formula max diff (net, saving) "
          f"{[max(r['formula'][i] for r in ok) for i in range(2)]}; T4 failures "
          f"{[(r['program'], k) for r in ok for k, v in r['t4'].items() if v['ok'] is False]}; T4 not applicable "
          f"{[(r['program'], k) for r in ok for k, v in r['t4'].items() if v['ok'] is None]}")
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), baseline=baseline, macros=len(cg.macros), rows=rows),
              open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.baseline, args.out, *target(args))
