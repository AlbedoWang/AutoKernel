"""M0c step 3, fusion parity: Stage 2's pricing pipeline against the expert baseline, per expert of BASELINE_JSON (M0c
step 2's b_baseline, coordinate-descent weight starts) with a final S1 on one case x mesh (h100x8 model values).
  pipeline   the expert (experts.programs' maker) -> coarsen.macro_program(cg, .) -> lns.S1Pool.evaluate_macro: unpack,
             milp.fuse (b_baseline's call), params replaced by the expert's final weight starts (the JSON's digit axes
             mapped back to the one space.param_options candidate), lower, S1 -- required equal to the JSON's final S1
             (b_baseline: fuse of the expert itself, the same starts)
  NotRepresentable  an expert macro_program refuses: reported with the rule it names
  diagnosis  for every expert (mismatch or not), in this process: A = milp.fuse(expert), B = milp.fuse(unpack(
             macro_program(expert))): the families aside from kernel (op -> digits, merge, routes), fences, params,
             choice compared, and the kernel groups as sets of ops (group names aside; "own" ops each alone, "carry"
             kept as its own kind); a group of A not in B or of B not in A listed with the MacroOps of its ops
usage (README section 5 environment): python -P m0c_parity.py BASELINE_JSON OUT.json --case C4|C6 --mesh 2x4
       [--processes 16]"""
import argparse
import json
import sys
import time
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import NotRepresentable, coarsen, macro_program, unpack
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options


def starts(cs, mesh, p):
    out = []
    for w, axes in p["best"]["params"]:
        cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == axes]
        if len(cand) != 1:
            raise AssertionError(f"{p['program']}: {w} {axes} matches {len(cand)} 1/N candidates")
        out.append((w, cand[0]))
    return tuple(out)


def groups(prog):
    """the kernel groups as sets of ops: one per group:<name>, every other op alone (with its kernel kind)"""
    by = {}
    for f in prog.families:
        k = f.kernel if f.kernel.startswith("group:") else f"{f.kernel}:{f.op}"
        by.setdefault(k, set()).add(f.op)
    return {frozenset(v): (k.partition(":")[0] if not k.startswith("group:") else "group") for k, v in by.items()}


def compare(cg, a, b):
    """differences of fused programs a (expert) and b (through the macro program)"""
    out = {}
    fa = {f.op: (f.digits, f.merge, dict(f.routes)) for f in a.families}
    fb = {f.op: (f.digits, f.merge, dict(f.routes)) for f in b.families}
    if fa != fb:
        out["families"] = sorted(op for op in set(fa) | set(fb) if fa.get(op) != fb.get(op))
    for x in ("fences", "params", "choice"):
        if set(getattr(a, x)) != set(getattr(b, x)):
            out[x] = [str(getattr(a, x)), str(getattr(b, x))]
    ga, gb = groups(a), groups(b)
    if ga != gb:
        def show(g):
            return [dict(ops=sorted(s), kind=g[s], macros=sorted({cg.op_to_macro[op] for op in s})) for s in g]
        out["kernel_groups"] = dict(only_expert=show({s: ga[s] for s in ga if gb.get(s) != ga[s]}),
                                    only_macro_path=show({s: gb[s] for s in gb if ga.get(s) != gb[s]}))
    return out


def main(path, out, case_name, mesh, procs):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    t0 = time.perf_counter()
    cg = coarsen(cs)
    print(f"case {case_name}, mesh {mesh_name(mesh)}: coarsen {time.perf_counter() - t0:.1f} s, {len(cg.macros)} "
          f"MacroOps ({sum(len(x.ops) > 1 for x in cg.macros)} multi-op) over {len(cs.ops)} ops", flush=True)
    makes = {(lb, json.dumps(kn, sort_keys=True)): mk for lb, kn, mk in E.programs(cs, mesh)}
    rows, mps, ws = [], [], []
    for p in json.load(open(path))["programs"]:
        if "best" not in p:
            continue
        prog = makes[(p["program"], json.dumps(p["knobs"], sort_keys=True))]()
        row = dict(program=p["program"], knobs=p["knobs"], baseline_ms=p["best"]["makespan"] * 1e3)
        try:
            mp = macro_program(cg, prog)
        except NotRepresentable as ex:
            row["not_representable"] = str(ex)[:300]
            rows.append(row)
            continue
        w = starts(cs, mesh, p)
        a, _ = fuse(cs, mesh, prog, m, tab, blocks)
        b, _ = fuse(cs, mesh, unpack(cg, mp), m, tab, blocks)
        row["diff"] = compare(cg, a, b)
        rows.append(row)
        mps.append(mp)
        ws.append(w)
    pool = lns.S1Pool(case_name, mesh, procs)
    t0 = time.perf_counter()
    res = pool.evaluate_macro(cg, mps, ws)
    wall = time.perf_counter() - t0
    pool.close()
    k = 0
    for row in rows:
        if "not_representable" in row:
            continue
        r = res[k]
        k += 1
        row.update(s1_ms=r.s1_ms, illegal=r.illegal, abs_diff_ms=abs(r.s1_ms - row["baseline_ms"]),
                   seconds=r.seconds)
    priced = [r for r in rows if "s1_ms" in r]
    bad = [r for r in priced if r["abs_diff_ms"] != 0.0]
    print(f"{len(rows)} experts with a final S1: {len(priced)} through macro_program -> evaluate_macro in {wall:.1f} s "
          f"on {procs} processes, {len(rows) - len(priced)} not representable; S1 identical to the baseline: "
          f"{len(priced) - len(bad)} / {len(priced)}; max |diff| {max((r['abs_diff_ms'] for r in priced), default=0):.3e}"
          f" ms; fused programs structurally different (families / fences / params / choice / kernel groups): "
          f"{sum(bool(r['diff']) for r in priced)}", flush=True)
    for r in rows:
        name = f"{r['program']} {json.dumps(r['knobs'], sort_keys=True)}"
        if "not_representable" in r:
            print(f"    not representable: {name}: {r['not_representable']}")
        elif r["abs_diff_ms"] != 0.0 or r["diff"]:
            print(f"    {name}: baseline {r['baseline_ms']:.6f} ms, macro path {r['s1_ms']:.6f} ms "
                  f"(diff {r['s1_ms'] - r['baseline_ms']:+.6f}){' illegal: ' + r['illegal'] if r['illegal'] else ''}; "
                  f"fused difference: {json.dumps(r['diff'])}")
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), baseline=path, macros=[dict(name=x.name, ops=list(x.ops))
                                                                               for x in cg.macros],
                   wall_s=wall, rows=rows), open(out, "w"), indent=1, default=str)
    if bad or len(priced) != len(rows):
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("out")
    add_target_args(ap)
    ap.add_argument("--processes", type=int, default=lns.PROCESSES)
    args = ap.parse_args()
    main(args.baseline, args.out, *target(args), args.processes)
