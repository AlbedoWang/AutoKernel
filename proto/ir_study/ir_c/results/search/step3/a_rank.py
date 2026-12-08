"""Step 3 item A: the CE tie-breaker's sandbox rerun against CP3c.  Per run: the top 20 after the S1 re-rank (MILP T,
objective, S1, the critical device's CE busy and wait comm from S1's breakdown) and Spearman's rank correlation of the
objective (CP3c: T) with S1 inside the top 20 (average ranks on ties; undefined when one side is constant).
usage: python -P a_rank.py CP3C_JSON STEP3_A_JSON"""
import json
import sys


def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    out, k = [0.0] * len(v), 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and v[order[j + 1]] == v[order[k]]:
            j += 1
        for i in order[k:j + 1]:
            out[i] = (k + j) / 2 + 1
        k = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else None


for path in sys.argv[1:]:
    rows = json.load(open(path))["rows_"]
    obj = [round(r.get("objective", r["milp"]) * 1e6, 4) for r in rows]   # us, rounded to 1e-4 us
    s1 = [round(r["s1"] * 1e6, 4) for r in rows]
    print(f"\n{path}: Spearman(objective, S1) over the top {len(rows)} = {spearman(obj, s1)}")
    print("| S1 rank | MILP T us | objective us | S1 us | CE (critical device) us | wait comm us |")
    print("|---|---|---|---|---|---|")
    for k, r in enumerate(rows, 1):
        b = r["breakdown"]
        print(f"| {k} | {r['milp'] * 1e6:.3f} | {obj[k - 1]:.4f} | {s1[k - 1]:.3f} | {b['ce'] * 1e6:.1f} | "
              f"{b['wait_comm'] * 1e6:.1f} |")
