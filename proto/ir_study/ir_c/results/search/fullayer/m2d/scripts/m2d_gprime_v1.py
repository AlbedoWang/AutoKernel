"""M2d, for M1: the MacroOps a G' computes, per G' of a case (coarsen.coarsen's MacroOps; coarsen._branches' G': the
distinct op sets lower.computed's semantics gives, every class the outputs need taking one of its producers or its
resident), at full size: the distribution (MacroOps computed -> number of G'), the default G' (case.choice), and every
G' above LIMIT with the MacroOps it computes beyond the default G' and the default ones it does not (each with its
members' kind / fn and inputs that are weights), grouped when equal.
usage: python -P m2d_gprime.py OUT.json LIMIT --case CASE  (README section 5 environment)"""
import argparse
import json
from collections import Counter, defaultdict

from proto.ir_study.common.cases import case, full_layer_gate
from proto.ir_study.ir_c.coarsen import _branches, coarsen
from proto.ir_study.ir_c.lower import computed


def describe(cs, mc):
    g = cs.g
    ops = [g.op_by_name(x) for x in mc.ops]
    kinds = sorted({f"{o.kind}{':' + o.spec['fn'] if o.spec.get('fn') else ''}" for o in ops})
    params = sorted({t for o in ops for t in o.inputs if t in cs.params})
    return f"{mc.name} [{'/'.join(kinds)}{'; reads ' + ','.join(params) if params else ''}]"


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
    over = defaultdict(list)
    for k, v in per.items():
        if len(v) > limit:
            over[(len(v), tuple(sorted(v - dflt)), tuple(sorted(dflt - v)))].append(k)
    print(f"{name}: {len(cg.macros)} MacroOps, {len(gps)} distinct G'; the default G' computes {len(dflt)} "
          f"(it is G' {dk})\n\n| MacroOps computed | G' |\n|---|---|")
    for n in sorted(dist):
        print(f"| {n} | {dist[n]} |")
    print(f"\nG' computing more than {limit} MacroOps: {sum(len(v) for v in over.values())}, in {len(over)} groups "
          f"(same count, same MacroOps beyond / missing from the default G')\n")
    byname = cg.macro_by_name
    rows = []
    for (n, extra, missing), ks in sorted(over.items(), key=lambda x: (-x[0][0], x[0][1])):
        rows.append(dict(macros=n, gprimes=len(ks), extra=[describe(cs, byname[x]) for x in extra],
                         missing=[describe(cs, byname[x]) for x in missing]))
        print(f"- {n} MacroOps, {len(ks)} G': beyond the default {len(extra)}: "
              + "; ".join(describe(cs, byname[x]) for x in extra)
              + f" || not computed of the default {len(missing)}: "
              + "; ".join(describe(cs, byname[x]) for x in missing))
    json.dump(dict(case=name, macros=len(cg.macros), gprimes=len(gps), default=len(dflt), limit=limit,
                   distribution={str(k): v for k, v in sorted(dist.items())}, over=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("limit", type=int)
    ap.add_argument("--case", required=True)
    ap.add_argument("--legacy-sublayer-override", action="store_true")
    a = ap.parse_args()
    main(a.out, a.limit, full_layer_gate(a.case, a.legacy_sublayer_override))
