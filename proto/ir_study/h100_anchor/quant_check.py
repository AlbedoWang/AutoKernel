"""Attention table for the full IR C space, step 1: does a full (non-causal) cuDNN piece of rows x keys cost the same as
ceil128(rows) x ceil128(keys)?

make     from attn_calls.json(.gz) (attn_calls.py): the full-piece calls whose rows or keys are not a multiple of 128,
         N of them drawn at random (seed) with C2 and C5 in proportion; written as a calib_micro `attention` calls file
         in which every exact call and its rounded twin (rows, keys rounded up to 128; all else equal) run on the same
         rank one after the other: blocks of 2 W calls, W exact then the same W rounded (calib_micro gives call j to rank
         j mod W).  Also counts the distinct shapes of the space after rounding (full pieces rounded, diagonal exact).
summary  rounded / exact per pair from calib_micro's output: median, p90, max, the worst pairs, and by case / keys /
         rows class.
usage: python -m proto.ir_study.h100_anchor.quant_check make ATTN_CALLS.json[.gz] OUT_CALLS.json [N] [SEED]
       python -m proto.ir_study.h100_anchor.quant_check summary MEASURED.json OUT_SUMMARY.json"""
from __future__ import annotations

import gzip
import json
import random
import statistics
import sys
from collections import Counter, defaultdict

W = 8
SHAPE = ("B", "Hq", "Hkv", "Dqk", "Dv")


def up128(n):
    return -(-n // 128) * 128


def load(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        return json.load(f)["calls"]


def make(src, out, n=200, seed=0):
    calls = load(src)
    exact = {tuple(c[k] for k in SHAPE + ("rows", "keys", "diagonal")) for c in calls}
    rounded = {tuple(c[k] for k in SHAPE) + ((c["rows"], c["keys"]) if c["diagonal"] else
                                              (up128(c["rows"]), up128(c["keys"]))) + (c["diagonal"],) for c in calls}
    print(f"calls {len(calls)}, distinct numeric shapes {len(exact)}; after rounding full pieces up to 128: "
          f"{sum(not s[-1] for s in rounded)} full + {sum(s[-1] for s in rounded)} diagonal = {len(rounded)}")
    pool = [c for c in calls if not c["diagonal"] and (c["rows"] % 128 or c["keys"] % 128)]
    by_case = defaultdict(list)
    for c in pool:
        by_case[c["case"]].append(c)
    rng = random.Random(seed)
    quota = {k: round(n * len(v) / len(pool)) for k, v in sorted(by_case.items())}
    quota[max(quota, key=quota.get)] += n - sum(quota.values())
    pick = [c for k in sorted(by_case) for c in rng.sample(by_case[k], quota[k])]
    rng.shuffle(pick)
    print(f"eligible full pieces (rows or keys not a multiple of 128): {len(pool)} "
          f"{ {k: len(v) for k, v in sorted(by_case.items())} }; sampled {len(pick)} {quota}")
    order = []
    for i in range(0, len(pick), W):
        blk = pick[i:i + W]
        order += [dict(c, pair=i + j, variant="exact") for j, c in enumerate(blk)]
        order += [dict(c, pair=i + j, variant="rounded", rows=up128(c["rows"]), keys=up128(c["keys"]),
                       exact_rows=c["rows"], exact_keys=c["keys"]) for j, c in enumerate(blk)]
    assert len(pick) % W == 0                       # whole blocks: a pair's two calls on one rank, one after the other
    json.dump(dict(source=src, seed=seed, n=len(pick), quota=quota, calls=order), open(out, "w"), indent=1)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def summary(measured, out):
    rows = json.load(open(measured))["rows"]
    pairs = defaultdict(dict)
    for r in rows:
        pairs[r["pair"]][r["variant"]] = r
    res = []
    for p, d in sorted(pairs.items()):
        e, r = d.get("exact"), d.get("rounded")
        if not e or not r or "us" not in e or "us" not in r:
            res.append(dict(pair=p, error=[x.get("error") for x in (e, r) if x]))
            continue
        res.append(dict(pair=p, case=e["case"], B=e["B"], Hq=e["Hq"], Hkv=e["Hkv"], Dqk=e["Dqk"], Dv=e["Dv"],
                        rows=e["rows"], keys=e["keys"], rows128=r["rows"], keys128=r["keys"], exact_us=e["us"],
                        rounded_us=r["us"], ratio=r["us"] / e["us"]))
    ok = [x for x in res if "ratio" in x]
    ratios = [x["ratio"] for x in ok]
    dev = [abs(x - 1) for x in ratios]
    out_d = dict(pairs=len(res), measured=len(ok), errors=[x for x in res if "error" in x],
                 median=statistics.median(ratios), p10=pct(ratios, 0.1), p90=pct(ratios, 0.9), min=min(ratios),
                 max=max(ratios), max_abs_dev=max(dev), within_3pct=sum(d <= 0.03 for d in dev), rows=ok)
    print(f"pairs {len(res)}, measured {len(ok)}, errors {len(out_d['errors'])}")
    print(f"rounded / exact: median {out_d['median']:.4f}, p10 {out_d['p10']:.4f}, p90 {out_d['p90']:.4f}, "
          f"min {out_d['min']:.4f}, max {out_d['max']:.4f}; max |ratio - 1| {out_d['max_abs_dev']:.4f}; "
          f"within 3%: {out_d['within_3pct']} / {len(ok)}")

    def cls(n):
        return "<128" if n < 128 else "<512" if n < 512 else "<2048" if n < 2048 else ">=2048"
    for name, f in (("case", lambda x: x["case"]), ("rows", lambda x: cls(x["rows"])), ("keys", lambda x: cls(x["keys"])),
                    ("exact us", lambda x: "<20" if x["exact_us"] < 20 else "<100" if x["exact_us"] < 100 else ">=100")):
        groups = defaultdict(list)
        for x in ok:
            groups[f(x)].append(x["ratio"])
        print(f"by {name}: " + "; ".join(f"{k}: n {len(v)}, median {statistics.median(v):.4f}, min {min(v):.4f}, "
                                         f"max {max(v):.4f}, > 3%: {sum(abs(r - 1) > 0.03 for r in v)}"
                                         for k, v in sorted(groups.items())))
    print("worst 15 by |ratio - 1|: case B Hq Hkv Dqk Dv | rows -> rows128 | keys -> keys128 | exact us | rounded us | ratio")
    for x in sorted(ok, key=lambda x: -abs(x["ratio"] - 1))[:15]:
        print(f"  {x['case']} {x['B']} {x['Hq']} {x['Hkv']} {x['Dqk']} {x['Dv']} | {x['rows']} -> {x['rows128']} | "
              f"{x['keys']} -> {x['keys128']} | {x['exact_us']:.2f} | {x['rounded_us']:.2f} | {x['ratio']:.4f}")
    json.dump(out_d, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:6]))
    else:
        summary(sys.argv[2], sys.argv[3])
