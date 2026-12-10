"""M1 acceptance 4: the zigzag experts of a full-layer case, mapped into the spatial space.  The zigzag experts: every
catalog composition (catalog.families) whose attention family takes the zigzag knob (experts.ZIGZAG), written by
programs.program with zigzag=True -- experts.programs does not generate them on a full layer (its knob rule reads the
family name's last "+" part, "agkv|sp" for a composition, so ZIGZAG / CHUNKS never match: M1 report).  Per expert:
  own       fused by milp.fuse, its weights started by ir_c/weights.weight_coord_descent (M0b's baseline rule): S1;
  macro     coarsen.macro_program + unpack (the MacroOps' kernel groups), the same weight starts: S1;
  resolved  every MacroOp whose family is spatial only (no time / local digit) takes the SpatialSpace option with the
            same digits (zigzag included; spatial.macro_digits, the options SpatialSpace prices) -- it must exist --,
            every other keeps the expert's family (its time digits are Stage 2's); unpacked, the same weight starts:
            S1 and its CE seconds against macro's (equal: no extra relayout).
usage: python -P m1_zigzag.py OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.coarsen import NotRepresentable, coarsen, macro_program, unpack
from proto.ir_study.ir_c.experts import ZIGZAG
from proto.ir_study.ir_c.ir import LOCAL, TIME, Family
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.spatial import macro_digits
from proto.ir_study.ir_c.weights import weight_coord_descent


def zigzag_experts(cs, mesh):
    out = []
    for name, variants in C.families(cs, mesh).items():
        att = name.split("|")[0].replace(C.ABSORB, "").rpartition("+")[2]
        if "|" in name and att in ZIGZAG:
            out += [(name, dict(v, zigzag=True)) for v in variants]
    return out


def main(out, case_name, mesh):
    cs = case(case_name, "full")
    cg = coarsen(cs)
    print(f"case {case_name} ({len(cs.ops)} ops, {len(cg.macros)} MacroOps), mesh {mesh_name(mesh)}", flush=True)
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    space = {mc.name: set(macro_digits(cg, mc, mesh)) for mc in cg.macros}
    rows = []
    for name, knobs in zigzag_experts(cs, mesh):
        row = dict(program=name, knobs=knobs)
        prog = P.program(cs, mesh, name, **knobs)
        fused, _ = fuse(cs, mesh, prog, m, tab, blocks)
        wc = weight_coord_descent(cs, mesh, fused, m, tab, blocks)
        own = price(cs, lower(cs, mesh, replace(fused, params=wc.params)), m, tab, blocks)
        try:
            mp = macro_program(cg, prog)
        except NotRepresentable as ex:
            rows.append(dict(row, representable=False, rule=str(ex)[:400], own=own.makespan))
            print(f"{name} {knobs}: NOT representable: {ex}", flush=True)
            continue
        macro = price(cs, lower(cs, mesh, unpack(cg, replace(mp, params=wc.params))), m, tab, blocks)
        fams, missing, timed_ = [], [], []
        for f in mp.families:
            if any(d.role in TIME or d.role == LOCAL for d in f.digits):
                timed_.append(f.op)
                fams.append(f)
            elif f.digits in space[f.op] and f.merge == "consumer" and not f.routes:
                fams.append(Family(f.op, f.digits, "consumer"))
            else:
                missing.append((f.op, [(d.axis, d.n, d.role, d.zigzag) for d in f.digits], f.merge, f.routes))
                fams.append(f)
        res = price(cs, lower(cs, mesh, unpack(cg, replace(mp, families=tuple(fams), params=wc.params))), m, tab,
                    blocks)
        zig = sorted(f.op for f in mp.families if any(d.zigzag for d in f.digits))
        row.update(representable=True, own=own.makespan, macro=macro.makespan, resolved=res.makespan,
                   ce_macro=macro.breakdown["ce"], ce_resolved=res.breakdown["ce"], ce_own=own.breakdown["ce"],
                   missing=missing, kept_timed=timed_, zigzag_macros=zig, weights=[[w, [d.axis for d in ds]]
                                                                                  for w, ds in wc.params])
        rows.append(row)
        print(f"{name} {knobs}: S1 own {own.makespan * 1e3:.4f} ms, macro {macro.makespan * 1e3:.4f}, resolved "
              f"{res.makespan * 1e3:.4f} (resolved - macro {(res.makespan - macro.makespan) * 1e3:+.4f}); CE own "
              f"{own.breakdown['ce'] * 1e3:.4f}, macro {macro.breakdown['ce'] * 1e3:.4f}, resolved "
              f"{res.breakdown['ce'] * 1e3:.4f}; zigzag MacroOps {len(zig)}; options missing {missing}; time digits "
              f"kept {timed_}", flush=True)
    ok = [r for r in rows if r["representable"]]
    print(f"\n{len(rows)} zigzag experts: {len(ok)} representable; resolved == macro for "
          f"{sum(r['resolved'] == r['macro'] for r in ok)}; CE equal for "
          f"{sum(r['ce_resolved'] == r['ce_macro'] for r in ok)}; missing options "
          f"{sum(bool(r['missing']) for r in ok)}; resolved == own (milp.fuse) for "
          f"{sum(r['resolved'] == r['own'] for r in ok)}; Blocks.fallback {sum(blocks.fallback.values())}")
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), rows=rows, fallback=sum(blocks.fallback.values())),
              open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_target_args(ap)
    ap.add_argument("out")
    args = ap.parse_args()
    main(args.out, *target(args))
