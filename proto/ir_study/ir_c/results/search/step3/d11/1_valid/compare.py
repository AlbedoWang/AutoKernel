"""D11 (ii) comparisons against D10 (nothing solved here): the LP relaxations (rootlp_new / rootlp_old), the T3 lines
(d10/3_b/t3.log vs t3.log), c_experts' MILP T, the fixed programs' MILP T (d8_fixed), and the fixed programs'
Spearman with MILP T rounded to 1e-6 us (ties: near-equal T values differ by ~1e-10 us run to run).
usage: python3 d11/1_valid/compare.py  (from results/search/step3, the worktree root on sys.path)"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath("../../../../../.."))
from proto.ir_study.h100_anchor.summary import spearman  # noqa: E402

V, D = "d11/1_valid/", "d10/3_b/"
new, old = json.load(open(V + "rootlp_new.json")), json.load(open(V + "rootlp_old.json"))
print(f"LP relaxation T: new {new['lp_T_us']!r} us, old {old['lp_T_us']!r} us, |diff| "
      f"{abs(new['lp_T_us'] - old['lp_T_us']):.2e} us; size new {new['size']}, old {old['size']}")
t_old = [x for x in open(D + "t3.log") if x.startswith("T3 ")]
t_new = [x for x in open(V + "t3.log") if x.startswith("T3 ")]
print(f"T3 lines: {len(t_new)} (D10 {len(t_old)}), identical: {t_old == t_new}")
a = {r["program"]: r for r in json.load(open(D + "c_experts.json"))["rows"]}
b = {r["program"]: r for r in json.load(open(V + "c_experts.json"))["rows"]}
diffs = [abs(r["milp"] - a[k]["milp"]) * 1e6 for k, r in b.items() if r.get("milp") is not None]
print(f"c_experts: {len(diffs)} programs solved, max |MILP T D11 - D10| {max(diffs):.2e} us")
fa, fb = json.load(open(D + "fixed.json")), json.load(open(V + "fixed.json"))
names = [x["name"] for x in fa["rows"]] == [x["name"] for x in fb["rows"]]
worst = max(abs(x["milp"] - y["milp"]) for x, y in zip(fa["rows"], fb["rows"]))
print(f"fixed programs: {len(fb['rows'])}, same order {names}, max |MILP T D11 - D10| {worst:.2e} us")
for tag, f in (("D10", fa), ("D11", fb)):
    rows = [r for r in f["rows"] if r.get("milp") is not None and r.get("s1") is not None]
    print(f"  {tag} Spearman over {len(rows)}: as reported {f['spearman']:.4f}; MILP T rounded to 1e-6 us "
          f"{spearman([round(r['milp'], 6) for r in rows], [r['s1'] for r in rows]):.4f}")
