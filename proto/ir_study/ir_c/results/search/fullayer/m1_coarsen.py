"""M1 acceptance 1: coarsen.coarsen on a full-layer case (small and full size): the MacroOps (members, contracting,
required, in the default G' (case.choice), axes, forbidden axes, inputs / exits), their count over the whole coarse
graph (every G' alternative), in the default G', and per G' (min / max over the distinct G' of coarsen._branches).
usage: python -P m1_coarsen.py OUT.json --case CASE  (README section 5 environment)"""
import argparse
import json
import time
from collections import defaultdict

from proto.ir_study.common.cases import case, full_layer_gate
from proto.ir_study.ir_c.coarsen import _branches, coarsen
from proto.ir_study.ir_c.lower import computed


def main(out, name):
    res = {}
    for size in ("small", "full"):
        cs = case(name, size)
        t0 = time.time()
        cg = coarsen(cs)
        sec = time.time() - t0
        dflt = set(computed(cs, cs.choice))
        br = _branches(cs)
        per = defaultdict(int)
        for mc in cg.macros:
            for k in set.intersection(*(set(br[x]) for x in mc.ops)):
                per[k] += 1
        res[size] = dict(ops=len(cs.ops), macros=len(cg.macros), default=sum(set(mc.ops) <= dflt for mc in cg.macros),
                         required=len(cg.required), gprime=len(set().union(*br.values())), per_min=min(per.values()),
                         per_max=max(per.values()), seconds=sec,
                         rows=[dict(name=mc.name, ops=list(mc.ops), contracting=mc.is_contracting,
                                    required=mc.name in cg.required, default=set(mc.ops) <= dflt, axes=list(mc.axes),
                                    forbidden=list(mc.forbidden_spatial_axes), inputs=list(mc.inputs),
                                    outputs=list(mc.outputs)) for mc in cg.macros])
        r = res[size]
        print(f"{name} {size}: {r['ops']} ops -> {r['macros']} MacroOps ({sec:.1f} s); in the default G' "
              f"{r['default']}; required {r['required']}; {r['gprime']} distinct G', MacroOps computed per G' "
              f"{r['per_min']}..{r['per_max']}", flush=True)
        for x in r["rows"]:
            print(f"  {x['name']:28s} {'C' if x['contracting'] else ' '} {'req' if x['required'] else 'opt'} "
                  f"{'dflt' if x['default'] else '    '} axes={x['axes']} forbid={x['forbidden']} "
                  f"members={x['ops'] if len(x['ops']) > 1 else '-'} in={len(x['inputs'])} out={len(x['outputs'])}")
    json.dump(dict(case=name, sizes=res), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--case", required=True)
    ap.add_argument("--legacy-sublayer-override", action="store_true")
    args = ap.parse_args()
    main(args.out, full_layer_gate(args.case, args.legacy_sublayer_override))
