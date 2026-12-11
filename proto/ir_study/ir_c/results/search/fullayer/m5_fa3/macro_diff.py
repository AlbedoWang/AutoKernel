"""M5: the new #1 against the M3 #1 at the macro level, per case (2x4): every family of the two macro programs
(twostage_<case>_2x4_full.json "programs": search_1) side by side, op by op -- digits (axis, n, role, zigzag), merge,
kernel, routes -- with the families that differ marked; and in each one's fused plan record, the causal attention
Compute tasks: how many per device, whether their regions cut the query / key axes (a regional block: one library call
per piece, LSE merges) and their pieces (runtime/dispatch._attention_interval_pieces), and the implementation S1 priced
each block with under this copy's table (cost.Blocks.attention_impl).
usage (README section 5 environment, from the run copy): python -P macro_diff.py M3_DIR M5_DIR M3_PLAN_DIR"""
import json
import os
import sys
from collections import Counter

from autokernel.price.machine import load
from autokernel.runtime.dispatch import _attention_interval_pieces
from proto.ir_study.common.builders import ivs
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.h100_anchor.plans import plan_from


def fams(rec):
    return {f["op"]: f for f in rec["programs"]["search_1"]["macro_program"]["families"]}


def attention(cs, bl, path):
    rec = json.load(open(path))
    plan = plan_from(rec["plan"])
    g = cs.g
    out = []
    for t in plan.tasks:
        op = g.op_by_name(t.op) if hasattr(t, "op") and hasattr(t, "region") else None
        if op is None or op.kind != "attention" or not op.spec.get("causal"):
            continue
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        rows, cols = ivs(g, t.region, qa), ivs(g, t.region, ka)
        pieces = _attention_interval_pieces(rows, cols, True)
        whole = rows == ((0, g.axes[qa].size),) and cols == ((0, g.axes[ka].size),)
        out.append(dict(dev=t.dev, op=t.op, whole_sequence=whole, rows=sum(b - a for a, b in rows),
                        keys=sum(b - a for a, b in cols), pieces=len(pieces), impl=bl.attention_impl(t.op, t.region)))
    return rec["s1"]["makespan"] * 1e3, out


def main(m3, m5, m3_plans):
    m, tab = load("h100x8")
    for cn in ("C4", "C6"):
        a = json.load(open(os.path.join(m3, f"{cn}_2x4", f"twostage_{cn}_2x4_full.json")))
        b = json.load(open(os.path.join(m5, f"{cn}_2x4", f"twostage_{cn}_2x4_full.json")))
        fa, fb = fams(a), fams(b)
        pa, pb = a["programs"]["search_1"], b["programs"]["search_1"]
        print(f"\n## {cn} 2x4: M3 #1 {pa['s1_ms']:.3f} ms (signature {pa['signature']}) vs new #1 {pb['s1_ms']:.3f} ms "
              f"(signature {pb['signature']}); G' choice M3 {pa['macro_program'].get('choice')} / new "
              f"{pb['macro_program'].get('choice')}; fences M3 {pa['macro_program'].get('fences')} / new "
              f"{pb['macro_program'].get('fences')}")
        same = 0
        for op in sorted(set(fa) | set(fb)):
            x, y = fa.get(op), fb.get(op)
            if x == y:
                same += 1
                continue
            show = lambda f: None if f is None else (  # noqa: E731
                f["kernel"], f["merge"], [(d["axis"], d["n"], d["role"], d["zigzag"]) for d in f["digits"]],
                f["routes"])
            print(f"  DIFFERS {op}:\n    M3  {show(x)}\n    new {show(y)}")
        print(f"  families equal: {same} of {len(set(fa) | set(fb))}")
        cs = case(cn, "full")
        bl = Blocks(cs, m, tab)
        m3_rec = os.path.join(m3_plans, f"{cn}_2x4_search_1_fused.json")
        for label, path in (("M3 #1 (re-priced, this table)", m3_rec),
                            ("new #1", os.path.join(m5, f"{cn}_2x4", f"{cn}_2x4_a_searched_1_fused.json"))):
            s1, att = attention(cs, bl, path)
            per_dev = Counter(x["dev"] for x in att)
            print(f"  {label}: plan S1 {s1:.3f} ms; causal attention tasks {len(att)} ({dict(per_dev)} per device); "
                  f"whole-sequence blocks {sum(x['whole_sequence'] for x in att)}; regional blocks "
                  f"{sum(not x['whole_sequence'] for x in att)}; pieces {sum(x['pieces'] for x in att)}; "
                  f"implementations {dict(Counter(x['impl'] for x in att))}; per-device rows x keys "
                  f"{sorted({(x['rows'], x['keys'], x['pieces']) for x in att})[:6]}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
