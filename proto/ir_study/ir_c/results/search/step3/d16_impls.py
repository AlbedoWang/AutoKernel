"""Step 3 D, part 16 (step 2's count): which implementation S1 priced the attention leaves of the C5 factored space
with, the fa3_qv leaf against the dispatch default (common/cost.py Blocks.leaf_impl: the cheapest of runtime/dispatch.
capable_impls).  For every attention op of CASE: whether dispatch.fa3_qv_fits holds; for every option of PICKLE's space
(after dominance), every block of its family (ir.instantiate: per slot and device, the computed region) priced by a
fresh Blocks with leaf_impl wrapped to record its answers (nothing else changed); per op the options with at least one
fa3_qv leaf, those with only default leaves, those with no library leaf (regional blocks: per-piece measured rows,
cost.py Blocks._call), the distinct leaf blocks per implementation and their seconds.
usage: python -P d16_impls.py PICKLE CASE OUT.json  (README section 5 environment)"""
import json
import sys
import time
from collections import Counter, defaultdict

from autokernel.mesh.ir import Mesh
from autokernel.price.machine import load
from autokernel.runtime.dispatch import fa3_qv_fits
from proto.ir_study.common.builders import ivs
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c.factored import FSpace
from proto.ir_study.ir_c.ir import instantiate

MESH = MESHES[0]


def main(path, case_name, out):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    blocks = Blocks(cs, m, tab)
    seen, stack, memo = {}, [], {}
    orig = blocks.leaf_impl

    def leaf_impl(op, ext, skip=()):
        r = orig(op, ext, skip)
        k = (op.name, tuple(sorted(ext.items())), tuple(skip))
        seen[k] = r
        for top in stack:
            top.add(k)
        return r
    blocks.leaf_impl = leaf_impl

    def leaves_of(name, region):
        """the leaf keys Blocks.compute(name, region) prices through, keyed as its memo (cost.py Blocks.compute)"""
        op = cs.g.op_by_name(name)
        ext = {a: sum(hi - lo for lo, hi in ivs(cs.g, region, a)) for a in op.iter_axes}
        causal = op.kind == "attention" and op.spec.get("causal")
        key = (name, tuple(sorted(ext.items())),
               tuple(tuple(ivs(cs.g, region, op.spec[a])) for a in ("query_axis", "key_axis")) if causal else ())
        if key not in memo:
            stack.append(set())
            blocks.compute(name, region)
            memo[key] = stack.pop()
        return memo[key]
    mesh = Mesh(tuple(tuple(d) for d in MESH))
    res, t0 = {}, time.time()
    for name in cs.ops:
        op = cs.g.op_by_name(name)
        if op.kind != "attention":
            continue
        fits = fa3_qv_fits(cs.g, op)
        per_opt = Counter()
        for o in fs.options[name]:
            keys = set()
            for _, per in instantiate(cs.g, mesh, o.fam):
                for _, (_, region) in per.items():
                    if region is not None:
                        keys |= leaves_of(name, region)
            impls = {seen[k][0] or "default" for k in keys}
            per_opt["some fa3_qv leaf" if "fa3_qv" in impls else "default leaves only" if impls else
                    "no library leaf (regional pieces)"] += 1
        leaves = defaultdict(list)
        for k, (impl, sec) in seen.items():
            if k[0] == name:
                leaves[impl or "default"].append((dict(k[1]), sec * 1e6))
        res[name] = dict(fa3_qv_fits=fits, options=len(fs.options[name]), options_by_impl=dict(per_opt),
                         leaves={i: sorted(v, key=lambda x: x[1]) for i, v in leaves.items()})
        print(f"{name}: fa3_qv_fits {fits}; {len(fs.options[name])} options {dict(per_opt)}; distinct leaf blocks per "
              f"impl { {i: len(v) for i, v in leaves.items()} }", flush=True)
        for i, v in leaves.items():
            for ext, us in v[:12]:
                print(f"    {i}: {ext} {us:.1f} us")
    json.dump(dict(case=case_name, pickle=path, seconds=time.time() - t0, ops=res), open(out, "w"), indent=1,
              default=str)


if __name__ == "__main__":
    main(*sys.argv[1:4])
