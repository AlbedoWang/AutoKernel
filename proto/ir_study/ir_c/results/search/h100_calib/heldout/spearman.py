"""H100 calibration step 4: Spearman(measured, frozen S1) on the five held-out plans and on all twelve, from the result
files (nothing priced or timed here).  The anchor's seven: S1 in the move realizations the harness executed
(reprice/reprice_anchor.json) against the corrected measurement (timing_v2); the held-out five: the frozen S1 of their
plan JSONs (S1 chose the realizations the harness executed) against heldout/timing.
usage: python proto/ir_study/ir_c/results/search/h100_calib/heldout/spearman.py RESULTS_DIR"""
import glob
import json
import os
import sys

from proto.ir_study.h100_anchor.summary import spearman


def main(res):
    anchor = {r["label"]: (r["s1_new_ms"], r["measured_ms"]) for r in json.load(open(os.path.join(res, "reprice",
                                                                                              "reprice_anchor.json")))["rows"]}
    meas = {json.loads(ln)["label"]: json.loads(ln)["ms"] for ln in open(os.path.join(res, "heldout", "timing",
                                                                                      "timing.jsonl"))}
    held = {}
    for p in sorted(glob.glob(os.path.join(res, "heldout", "plans", "*.json"))):
        d = json.load(open(p))
        held[d["label"]] = (d["s1"]["makespan"] * 1e3, meas[d["label"]])
    rows = {**anchor, **held}
    for name, keys in (("held-out 5", sorted(held)), ("held-out without k", sorted(set(held) - {"k"})),
                       ("all 12", sorted(rows)), ("all without k", sorted(set(rows) - {"k"}))):
        s1, ms = [rows[k][0] for k in keys], [rows[k][1] for k in keys]
        print(f"{name}: Spearman(measured, S1) = {spearman(ms, s1):.3f}; S1 order {' < '.join(sorted(keys, key=lambda k: rows[k][0]))}; "
              f"measured order {' < '.join(sorted(keys, key=lambda k: rows[k][1]))}")
    print("\n| plan | S1 ms | measured ms | measured / S1 |\n|---|---|---|---|")
    for k in sorted(rows):
        print(f"| {k} | {rows[k][0]:.3f} | {rows[k][1]:.3f} | {rows[k][1] / rows[k][0]:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1])
