"""Step 3 D, part 8: where a fixed program's MILP T exceeds S1 (T3's bound assert) after the two fixes.  For the T3
programs named (test_search.PROGRAMS labels), T3's own solve (test_search.solve: the exact encoding, x fixed to the
program), then one canonical schedule (every binary at its value, T at its optimum, sum(S + F) minimized; d7_diag.py),
next to S1 on the program's plan read as the MILP reads it (per op the earliest start of its launches over devices, the
latest end).  Per op in stream order its MILP S against S1's earliest start (flagged where above), the MILP's tight
chain from the op ending at T, and for every block row on it the selected pair's blocking lag per reader device
(Pair.latest) and realization.
usage: python -P d8_above.py OUT.json LABEL ...  (README section 5 environment)"""
import json
import os
import re
import sys
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c import test_search as TS
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D8F = _module("d8_fixed")
D7 = D8F.D7


def other(h):
    return [x for x in h.get("also", []) if not x.startswith(("dur", "stream"))][:4]


def s1_ops(rep, plan):
    first, last = {}, {}
    for nd in rep.nodes:
        if nd.kind != "compute":
            continue
        for i in nd.tasks:
            t = plan.tasks[i]
            if isinstance(t, Compute):
                first[t.op] = min(first.get(t.op, nd.start), nd.start)
                last[t.op] = max(last.get(t.op, nd.finish), nd.finish)
    return {op: v * US for op, v in first.items()}, {op: v * US for op, v in last.items()}


def main(out, labels):
    cs, (m, tab) = case("C2", "full"), load("h100x8")
    res = {}
    for label, prog, choose in TS.PROGRAMS:
        if label not in labels:
            continue
        sp, mi, prog, plan, rep = TS.solve(cs, m, tab, prog, choose)
        T = mi.T.X
        chain, tight, S = D8F.chain(mi, mi.m)       # the canonical schedule's chain, tight CE rows, S per op
        s1_first, s1_last = s1_ops(rep, plan)
        print(f"\n## {label}: MILP {T:.1f} us, S1 {rep.makespan * US:.1f} us (ratio {T / (rep.makespan * US):.4f})")
        rows = []
        for op in cs.ops:
            if op not in S or op not in s1_first:
                continue
            rows.append(dict(op=op, milp_S=S[op], s1_first=s1_first[op], s1_last=s1_last[op],
                             over=S[op] - s1_first[op]))
        res[label] = dict(milp=T, s1=rep.makespan * US, chain=chain, ce_tight=tight, ops=rows)
        for r in rows:
            flag = "  <-- MILP S above S1's earliest start" if r["over"] > 1e-3 else ""
            print(f"  {r['op']}: MILP S {r['milp_S']:.1f} | S1 first {r['s1_first']:.1f} last {r['s1_last']:.1f}{flag}")
        print("  MILP tight chain:")
        for h in chain:
            print(f"    {h['var']} = {h['value']:.1f}; {h.get('row')}; pred {h.get('pred')}; gap "
                  f"{h.get('gap', 0):.1f}; also {other(h)}")
        # the selected pairs of the block rows on the chain
        for h in chain:
            mt = re.match(r"block\[(.*),(.*)\]", h.get("row") or "")
            if not mt:
                continue
            t, c = mt.group(1), mt.group(2)
            for (t2, c2, i, j), w in mi.w.items():
                if (t2, c2) != (t, c) or w.X < 0.5:
                    continue
                r = mi.yr.get((t, i, j))
                pr = sp.pairs[t, i, j].nccl if r is not None and r.X > 0.5 else sp.pairs[t, i, j]
                per = defaultdict(float)
                for (e, d), v in pr.after_last.items():
                    if e in pr.latest:
                        per[d] = max(per[d], v * US)
                print(f"    pair of {t[:24]} -> {c}: realization {'nccl' if pr is not sp.pairs[t, i, j] else 'ce'}, "
                      f"latest {sorted(pr.latest)}, blocking lag per reader device {dict(sorted(per.items()))}")
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
