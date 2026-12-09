"""D6 sampled estimate of the run (pricing with 16 processes, builds, starts, both solves, post-processing), from the
sample files only (nothing priced here):
  d_estimate.json   the 2% sample (seed 0) priced in one process, scaled to the full space per op / per class
                    (options; pairs between the chained-key bounds; build scaled by options + pairs)
  d2_identity.log   the same sample priced with procs=1 and procs=16: the speedup of options and of pairs
  b_baseline.json   388 expert plans lowered and priced on 8 processes: seconds per plan (lowering + S1)
Pricing (16 processes) = the one-process estimate / the sample's speedup, plus dominance scaled by options before
dominance; three loads + builds (d2_build and the two solves); 25 fixed start solves at 3 s each (D2 / D4 measured
1.5-2.6 s, older code: an assumption, not sampled) plus their S1; two solves at the 600 s TimeLimit; per solve 200 pool
plans lowered + 20 S1 prices at the per-plan seconds; d6_plans ~70 plans.
usage: python3 total.py DIR  (DIR: d6, holding estimate/ and b_baseline.json)"""
import json
import os
import re
import sys


def main(d):
    est = json.load(open(os.path.join(d, "estimate", "d_estimate.json")))
    text = open(os.path.join(d, "estimate", "d2_identity.log")).read()
    ph = {int(n): eval(p) for n, p in re.findall(r"procs=(\d+): [0-9.]+ s, phases (\{.*\})", text)}
    base = json.load(open(os.path.join(d, "b_baseline.json")))
    e, s = est["estimate_seconds"], est["sample"]
    so, sp = ph[1]["options"] / ph[16]["options"], ph[1]["pairs"] / ph[16]["pairs"]
    dom = ph[1]["dominance"] * est["totals"]["options_before_dominance"] / s["options_before"]
    per_plan = base["wall_seconds"] / base["jobs"] * base["processes"]
    price = (e["options"] / so + e["pairs_lower"] / sp + dom, e["options"] / so + e["pairs"] / sp + dom)
    build = (e["build_lower"], e["build"])
    starts = 25 * 3 + 25 * per_plan
    solve, post, plans = 2 * 600, 2 * (200 + 20) * per_plan, 70 * per_plan
    total = [p + 3 * b + starts + solve + post + plans for p, b in zip(price, build)]
    out = dict(speedup_options=so, speedup_pairs=sp, pricing=price, options=e["options"] / so,
               pairs=(e["pairs_lower"] / sp, e["pairs"] / sp), dominance=dom, build_each=build, starts=starts,
               solves=solve, post=post, plans=plans, seconds_per_plan=per_plan, total_seconds=total,
               total_minutes=[t / 60 for t in total])
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
