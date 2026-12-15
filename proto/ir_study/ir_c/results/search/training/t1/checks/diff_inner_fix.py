"""diff two check_inner_fix.py `case` JSONs (without / with --patch): every key whose value differs"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in ("traced_axes", "traced_ops", "axes", "ops", "case_ops", "splittable", "heads"):
    x, y = a.get(k), b.get(k)
    if x == y:
        print(f"{k}: identical")
        continue
    if isinstance(x, dict):
        keys = sorted(set(x) | set(y))
        diff = [(q, x.get(q), y.get(q)) for q in keys if x.get(q) != y.get(q)]
        print(f"{k}: {len(diff)} differ")
        for d in diff[:20]:
            print("   ", d)
    else:
        print(f"{k}: differ ({len(x)} vs {len(y)} entries)")
