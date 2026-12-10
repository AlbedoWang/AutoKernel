"""M2d, for M1: the MacroOps a G' computes, per G' of a case at full size (coarsen.coarsen's MacroOps; coarsen._branches'
G': the distinct op sets lower.computed's semantics gives, every class the outputs need taking one of its producers or
its resident; a MacroOp is computed by the G' computing all its members), and which G' exceed LIMIT.
The G' are described by regions: the MacroOps some G' does not compute, joined when one reads a class the other makes
or both make one class (alternative producers); a G' restricted to a region is its local choice there. When every
combination of local choices is a G' (checked: the product of the regions' local choice counts equals the G' count and
the map G' -> local choices is one to one), a G''s MacroOp count is the default G''s plus the sum of its local deltas,
so the G' above LIMIT are listed per delta combination, and each region's local choices are listed with their
MacroOps beyond / missing from the default's local choice (each MacroOp with its members' kind / fn, the weights it
reads, the MacroOps it reads from in the region and the default MacroOp whose class it makes).
usage: python -P m2d_gprime.py OUT.json LIMIT --case CASE  (README section 5 environment)"""
import argparse
import json
from collections import Counter, defaultdict
from math import prod

from proto.ir_study.common.cases import case, full_layer_gate
from proto.ir_study.ir_c.coarsen import _branches, coarsen
from proto.ir_study.ir_c.lower import computed


def regions(cg, var):
    """the regions over the MacroOps `var`: union-find on reads-from and same-class-made"""
    up = {m: m for m in var}

    def find(m):
        while up[m] != m:
            up[m] = up[up[m]]
            m = up[m]
        return m

    made = defaultdict(list)
    for m in var:
        for c in cg.macro_by_name[m].outputs:
            made[c].append(m)
    for ms in made.values():
        for m in ms[1:]:
            up[find(m)] = find(ms[0])
    for m in var:
        for c in cg.macro_by_name[m].inputs:
            for p in made.get(c, ()):
                up[find(m)] = find(p)
    out = defaultdict(list)
    for m in sorted(var):
        out[find(m)].append(m)
    return sorted(out.values(), key=lambda r: [cg.macros.index(cg.macro_by_name[m]) for m in r][0])


def describe(cs, cg, mc, region, dflt):
    ops = [cs.g.op_by_name(x) for x in mc.ops]
    kinds = sorted({f"{o.kind}{':' + o.spec['fn'] if o.spec.get('fn') else ''}" for o in ops})
    params = sorted({t for o in ops for t in o.inputs if t in cs.params})
    src = sorted({m for c in mc.inputs for m in region if c in cg.macro_by_name[m].outputs})
    alt = sorted({m for c in mc.outputs for m in dflt if m != mc.name and c in cg.macro_by_name[m].outputs})
    return (f"{mc.name} [{'/'.join(kinds)}" + (f"; reads {','.join(params)}" if params else "")
            + (f"; reads {','.join(src)}" if src else "") + (f"; makes the class of {','.join(alt)}" if alt else "")
            + "]")


def main(out, limit, name):
    cs = case(name, "full")
    cg = coarsen(cs)
    br = _branches(cs)
    gps = sorted(set().union(*br.values()))
    mset = {mc.name: frozenset.intersection(*(br[x] for x in mc.ops)) for mc in cg.macros}
    per = {k: frozenset(m for m, s in mset.items() if k in s) for k in gps}
    dist = Counter(len(v) for v in per.values())
    dflt_ops = set(computed(cs, cs.choice))
    dflt = frozenset(mc.name for mc in cg.macros if set(mc.ops) <= dflt_ops)
    dk = [k for k, v in per.items() if v == dflt]
    print(f"{name}: {len(cg.macros)} MacroOps, {len(gps)} distinct G'; the default G' computes {len(dflt)} "
          f"(it is G' {dk})\n\n| MacroOps computed | G' |\n|---|---|")
    for n in sorted(dist):
        print(f"| {n} | {dist[n]} |")
    var = {m for m, s in mset.items() if len(s) < len(gps)}
    regs = regions(cg, var)
    local = [{k: per[k] & set(r) for k in gps} for r in regs]
    choices = [sorted(set(lc.values()), key=lambda s: (len(s), sorted(s))) for lc in local]
    keys = {tuple(lc[k] for lc in local) for k in gps}
    product = prod(len(c) for c in choices) == len(gps) == len(keys)
    print(f"\n{len(var)} MacroOps not computed by every G', in {len(regs)} regions; local choices per region "
          f"{[len(c) for c in choices]}, product {prod(len(c) for c in choices)}; every combination is a G' (product = "
          f"G' count, one to one): {product}")
    rows = []
    for i, (r, ch) in enumerate(zip(regs, choices)):
        d0 = dflt & set(r)
        print(f"\nregion {i}: {len(r)} MacroOps; the default's local choice computes {len(d0)}: {sorted(d0)}; local "
              f"choices by delta (MacroOps computed minus the default's): "
              + ", ".join(f"{d:+d}: {n}" for d, n in sorted(Counter(len(c) - len(d0) for c in ch).items())))
        rows.append(dict(macros=r, default=sorted(d0), choices=[sorted(c) for c in ch]))
    over = [k for k in gps if len(per[k]) > limit]
    print(f"\nG' computing more than {limit} MacroOps: {len(over)}")
    if not product:
        for k in over:
            print(f"- G' {k}: {len(per[k])}: beyond the default {sorted(per[k] - dflt)}; missing {sorted(dflt - per[k])}")
        json.dump(dict(case=name, macros=len(cg.macros), gprimes=len(gps), default=len(dflt), limit=limit,
                       distribution={str(k): v for k, v in sorted(dist.items())}, regions=rows, product=product,
                       over={k: sorted(per[k]) for k in over}), open(out, "w"), indent=1)
        return
    delta = [{c: len(c) - len(dflt & set(r)) for c in ch} for r, ch in zip(regs, choices)]
    combos = Counter(tuple(delta[i][local[i][k]] for i in range(len(regs))) for k in over)
    print("\n| MacroOps | " + " | ".join(f"delta region {i}" for i in range(len(regs))) + " | G' |\n|"
          + "---|" * (len(regs) + 2))
    for t, n in sorted(combos.items(), key=lambda x: (-sum(x[0]), x[0])):
        print(f"| {len(dflt) + sum(t)} | " + " | ".join(f"{d:+d}" for d in t) + f" | {n} |")
    used = [sorted({local[i][k] for k in over}, key=lambda s: (-len(s), sorted(s))) for i in range(len(regs))]
    by = {m.name: m for m in cg.macros}
    for i, (r, ch) in enumerate(zip(regs, choices)):
        d0 = dflt & set(r)
        print(f"\nregion {i}, the local choices the G' above {limit} take ({len(used[i])} of {len(ch)}):")
        for c in used[i]:
            print(f"  delta {len(c) - len(d0):+d}: beyond the default: "
                  + ("; ".join(describe(cs, cg, by[m], r, d0) for m in sorted(c - d0)) or "none")
                  + " || missing of the default: " + (", ".join(sorted(d0 - c)) or "none"))
    json.dump(dict(case=name, macros=len(cg.macros), gprimes=len(gps), default=len(dflt), limit=limit,
                   distribution={str(k): v for k, v in sorted(dist.items())}, regions=rows, product=product,
                   over_count=len(over), over_by_delta=[dict(macros=len(dflt) + sum(t), deltas=t, gprimes=n)
                                                        for t, n in combos.items()],
                   over_local=[[sorted(c) for c in u] for u in used]), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("limit", type=int)
    ap.add_argument("--case", required=True)
    ap.add_argument("--legacy-sublayer-override", action="store_true")
    a = ap.parse_args()
    main(a.out, a.limit, full_layer_gate(a.case, a.legacy_sublayer_override))
