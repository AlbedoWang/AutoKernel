# D13 gate before the measurement run: every mapped C5 start in BUILD_JSON status 2 with MILP <= its resolved S1
import json, sys
rows = [r for r in json.load(open(sys.argv[1]))["rows"] if r.get("mapped")]
bad = [r["program"] for r in rows if r.get("status") != 2 or r.get("milp") is None or r.get("s1_resolved") is None
       or r["milp"] > r["s1_resolved"] * (1 + 1e-9)]
over = [(r["program"], r["milp"] * 1e3, r["s1_one_n"] * 1e3) for r in rows if r.get("milp") and r["milp"] > r["s1_one_n"]]
print(f"{len(rows)} mapped starts; failing (status != 2 or MILP > S1 resolved): {bad}")
print(f"MILP above the expert's own 1/N S1 (one-variant-per-skeleton pricing, accepted): {over}")
sys.exit(1 if bad or len(rows) != 23 else 0)
