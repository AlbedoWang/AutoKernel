"""D10 C5 step c, narrowed: total.py's sampled estimate with its two widest terms replaced -- the options priced on 16
processes = the measured full-space run (cover_pairs.json, 465 s), the pairs = the exact count (cover_pairs.json) x the
sample's seconds per pair / the sample's 16-process speedup (d2_identity.log; the same rule predicted C2's 0.893 ms per
pair, measured 0.893 in d10/2_price) -- and each load + build = the C5 sample's seconds per (option + pair) x the ratio
C2 measured / C2 sample (d10/2_price/build.json vs d6/estimate) x the exact units; 23 start solves at C2's mean
seconds x the size ratio; two 600 s solves; post 150 s and plans 30 s (total.py's assumptions).  Nothing priced here.
usage: python3 narrow.py  (from results/search/step3)"""
import json
import re

c2s = json.load(open("d6/estimate/d_estimate.json"))["sample"]
c5s = json.load(open("d10/c5/estimate/d_estimate.json"))["sample"]
c2b = json.load(open("d10/2_price/build.json"))
c2p = json.load(open("d10/2_price/price.json"))
cov = json.load(open("d10/c5/estimate/cover_pairs.json"))
txt = open("d10/c5/estimate/d2_identity.log").read()
ph = {int(n): eval(p) for n, p in re.findall(r"procs=(\d+): [0-9.]+ s, phases (\{.*\})", txt)}
u2s, u5s = c2s["options_after"] + c2s["pairs"], c5s["options_after"] + c5s["pairs"]
u2 = c2p["totals"]["options_after"] + c2p["totals"]["pairs"]
u5 = cov["options_after"] + cov["pairs"]
ratio = (c2b["size"]["build_seconds"] / u2) / (c2s["build_seconds"] / u2s)
build = c5s["build_seconds"] / u5s * ratio * u5 + c2b["size"]["load_seconds"] * u5 / u2
pairs = cov["pairs"] * c5s["pair_seconds_mean"] / (ph[1]["pairs"] / ph[16]["pairs"])
save = c2p["phases"]["save"] * u5 / u2
fix = [r["seconds"] for r in c2b["rows"] if r.get("seconds")]
starts = 23 * sum(fix) / len(fix) * u5 / u2
price = cov["wall_seconds"] + pairs + save
total = price + 3 * build + starts + 2 * 600 + 150 + 30
print(json.dumps(dict(pairs_exact=cov["pairs"], options_after=cov["options_after"], options_seconds=cov["wall_seconds"],
                      pairs_seconds=pairs, save_seconds=save, pricing_seconds=price, build_ratio_c2=ratio,
                      load_build_each_seconds=build, starts_seconds=starts, solves_seconds=1200, post_seconds=150,
                      plans_seconds=30, total_seconds=total, total_minutes=total / 60), indent=1))
