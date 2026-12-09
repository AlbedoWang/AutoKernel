"""Step 3 D, part 14: every derived number NOTES_search.md section 22 quotes, computed from d14's saved files (no
model, no S1): differences of the fixed-program T and S1, the compute gaps, the counterfactual increments, the pair
against S1 copy seconds per device, the K / V slots' start - ready, the use gates.
usage: python3 d14_numbers.py D14_DIR  (from results/search/step3)"""
import json
import os
import sys


def main(d):
    j = lambda *p: json.load(open(os.path.join(d, *p)))     # noqa: E731
    o, u = j("1_diag", "diag_o.json"), j("1_diag", "diag_ulysses.json")
    cf, pipe = j("5_cf", "cf.json"), j("4_pipe", "pipe.json")
    for name, r in (("ulysses", u), ("o", o)):
        b, p = r["s1_breakdown"], r["parts"][str(r["dstar"])]
        print(f"{name}: S1 - MILP T = {r['s1']:.3f} - {r['T']:.3f} = {r['s1'] - r['T']:.1f} us; S1 compute - MILP "
              f"compute engine at d* = {b['compute']:.3f} - {p['compute_engine']:.3f} = "
              f"{b['compute'] - p['compute_engine']:.1f} us")
    unused = [op for op, v in o["gates"]["use"].items() if v < 0.5]
    print(f"o: use = 0 on {len(unused)} ops ({', '.join(sorted(unused))}); use = 1 on "
          f"{sum(1 for v in o['gates']['use'].values() if v > 0.5)} ops; the program computes {len(o['families'])} ops")
    c = cf["cf"]
    t1, t2, t3 = (c[k]["T"] for k in ("CF1 min_d", "CF2 per device", "CF3 S1 per device"))
    print(f"CF: CF2 - CF1 = {t2 - t1:.1f} us; CF3 - CF2 = {t3 - t2:.1f} us; CF1 - base = {t1 - cf['T_base']:.1f} us; "
          f"o S1 - CF3 T = {o['s1'] - t3:.1f} us; CF1 T - ulysses T = {t1 - u['T']:.1f} us")
    for x in cf["transfers"]:
        rel = [(x["s1_per_device"][str(dv)] / v - 1) * 100 for dv, v in x["per_device"].items() if v > 0]
        print(f"  {x['tensor']}: S1 / pair CE seconds - 1 per device: {min(rel):.1f}% .. {max(rel):.1f}%")
    for e in pipe["edges"]:
        n = e["n"]
        slots = {k: v for k, v in e["s1_slots"].items() if k.startswith(f"{o['dstar']}|")}
        if not slots:
            continue
        print(f"  {e['edge'][0]} {e['edge'][1]} -> {e['edge'][2]}: MILP last / n = {e['last'] / n:.1f}, tail / n = "
              f"{e['tail'] / n:.1f}; S1 into d* per step: " + "; ".join(
                  f"step {k.split('|')[1]}: {v['dur']:.1f} us, start - ready {v['start'] - v['ready']:.1f}"
                  for k, v in sorted(slots.items())))


if __name__ == "__main__":
    main(sys.argv[1])
