"""Step 3 D, part 16: the derived numbers NOTES section 24 quotes, from d16's and d13's saved JSONs (nothing priced).
usage: python3 d16_numbers.py  (from results/search/step3)"""
import json

for tag, path in (("D13", "d13/3_c5/build.json"), ("D16", "d16/2_build/build.json")):
    rows = {r["program"]: r for r in json.load(open(path))["rows"] if r.get("milp")}
    for n in ("agkv[absorb] {'zigzag': True}", "ring[absorb] {'zigzag': True}"):
        r = rows[n]
        print(f"{tag} {n}: MILP - expert S1 = {(r['milp'] - r['s1_one_n']) * 1e3:.3f} ms; S1 resolved - expert S1 = "
              f"{(r['s1_resolved'] - r['s1_one_n']) * 1e3:.3f} ms; MILP / S1 resolved "
              f"{r['milp'] / r['s1_resolved']:.3f}")
run = json.load(open("d16/3_run/starts/C5_8_factored.json"))
s = run["solver"]
print(f"D16 run: load {s['load_seconds']:.1f} s, build {s['build_seconds']:.1f} s, solve {s['solve_seconds']:.1f} s, "
      f"post {run['post_seconds']:.1f} s; runtime {s['runtime']:.1f}; gap {s['gap']:.4%}; pool {run['pool']}")
best = min((r for r in run["rows_"] if r.get("pool_index") is not None and not r.get("starts")), key=lambda r: r["s1"])
print(f"D16 best pool-only row: {best['signature']} MILP {best['milp'] * 1e3:.3f} S1 {best['s1'] * 1e3:.3f} ms; "
      f"against cm_asynctp 13.805: {best['s1'] * 1e3 / 13.805 - 1:+.1%}")
