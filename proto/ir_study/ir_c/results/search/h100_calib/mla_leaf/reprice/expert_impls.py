"""C5's expert table before and after the fa3_qv rows: two b_baseline.py runs (C5 full, flat 8, every 1/N start combination,
fused; BEFORE with the h100 tables as committed, AFTER on a scratch copy whose leaf_measured.jsonl has the staged fa3_qv
rows appended), per program the best S1 of each and the change; the best expert of each.  Then every expert program at
AFTER's best placement, fused (milp.fuse), lowered and priced again here by one fresh Blocks of this tree's tables (the
AFTER copy when run there): per attention block S1 priced as one library leaf (common/cost.Blocks.leaf_impl), the
implementation it picked (the dispatch default, or another with its own measured row) and its seconds; checked equal
to AFTER's best S1.
usage (pro6000, README section 5 environment, from the AFTER copy): python -P expert_impls.py BEFORE.json AFTER.json"""
import json
import sys
from collections import Counter
from dataclasses import replace

from autokernel.price.machine import load
from autokernel.runtime.dispatch import dispatch
from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse

MESH = MESHES[0]


def best(path):
    return {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p.get("best")
            for p in json.load(open(path))["programs"] if p.get("applicable")}


def main(before_path, after_path):
    before, after = best(before_path), best(after_path)
    print("| program | knobs | S1 ms before | S1 ms after | change ms |")
    print("|---|---|---|---|---|")
    for k in before:
        b, a = before[k], after.get(k)
        bs, as_ = (x["makespan"] * 1e3 if x else None for x in (b, a))
        print(f"| {k[0]} | {k[1]} | {bs and f'{bs:.3f}'} | {as_ and f'{as_:.3f}'} | "
              f"{f'{as_ - bs:+.3f}' if bs and as_ else ''} |")
    for name, d in (("before", before), ("after", after)):
        k, x = min(((k, x) for k, x in d.items() if x), key=lambda kx: kx[1]["makespan"])
        print(f"best expert {name}: {k[0]} {k[1]} {x['makespan'] * 1e3:.3f} ms")
    cs = case("C5", "full")
    m, tab = load("h100x8")
    g = cs.g
    print("\nattention blocks priced as one library leaf, at AFTER's best placement (Blocks.leaf_impl):")
    for label, knobs, make in E.programs(cs, MESH):
        ref = after.get((label, json.dumps(knobs, sort_keys=True)))
        if not ref:
            continue
        blocks = Blocks(cs, m, tab)
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["params"])
        prog, _ = fuse(cs, MESH, make(), m, tab, blocks)
        r = price(cs, lower(cs, MESH, replace(prog, params=params)), m, tab, blocks)
        picks = Counter()
        for (op, ext, skip), (impl, secs) in sorted(blocks._impls.items()):
            o = g.op_by_name(op)
            if o.kind == "attention":
                heads = dict(ext).get("q_b_proj_weight00")
                picks[(op, impl or f"default {dispatch(g, o)}", heads, round(secs * 1e3, 3))] += 1
        tag = "absorb" if C.ABSORB in label else "plain"
        print(f"{label} {knobs} [{tag}]: S1 {r.makespan * 1e3:.3f} ms (AFTER best {ref['makespan'] * 1e3:.3f}, equal: "
              f"{r.makespan == ref['makespan']})")
        for (op, impl, heads, ms), n in sorted(picks.items()):
            print(f"    {op} heads {heads}: {impl}, {ms} ms per call ({n} distinct leaf blocks)")
        if not picks:
            print("    (no attention block priced as one leaf: regional pieces only)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
