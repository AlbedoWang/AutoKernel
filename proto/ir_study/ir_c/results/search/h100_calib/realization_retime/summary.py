"""Realization retime: S1 at the committed realization rule (the regenerated plan JSONs, S1's own choice) against the
one-run timing of the 11 plans; S1 components on its critical device; Spearman on the anchor's 7, the 4 held-out and
all 11; d first, a / b / c above d; the realization changes against the previous timing (compare.json); the timings
before (timing_v2, heldout/timing) for reference.
usage: PYTHONPATH=<repo> python proto/ir_study/ir_c/results/search/h100_calib/realization_retime/summary.py R2 [TIMING_DIR
       [EXTRA_PLAN.json ...]]   (TIMING_DIR default realization_retime/timing; extra plans: S1 from their own JSON)"""
import glob
import json
import os
import sys

from proto.ir_study.h100_anchor.summary import spearman


def main(r2, timing=None, extra=()):
    R = os.path.join(r2, "realization_retime")
    meas = {json.loads(ln)["label"]: json.loads(ln) for ln in open(os.path.join(timing or os.path.join(R, "timing"),
                                                                                  "timing.jsonl"))}
    before = {json.loads(ln)["label"]: json.loads(ln)["ms"] for f in ("timing_v2/timing.jsonl", "heldout/timing/timing.jsonl")
              for ln in open(os.path.join(r2, f))}
    cmp_ = json.load(open(os.path.join(R, "compare.json")))
    rows = {}
    for p in sorted(glob.glob(os.path.join(R, "plans", "*.json"))) + list(extra):
        d = json.load(open(p))
        if d["label"] not in meas:
            continue
        rows[d["label"]] = (d["name"], d["s1"]["makespan"] * 1e3, d["s1"]["breakdown"], d["s1"]["critical"])
    print("| plan | S1 ms | measured ms (p10-p90) | measured / S1 | S1 critical dev: compute / merge / NCCL / idle (wait comm, "
          "wait dev) / CE busy / launches | measured before (old realizations) | realization changes |\n"
          "|---|---|---|---|---|---|---|")
    for k, (name, s1, b, crit) in rows.items():
        mm = meas[k]
        ch = "; ".join(f"{t} {a}->{b2}" for t, _, a, b2 in cmp_[k]["changed"]) if k in cmp_ else "(new plan)"
        print(f"| {k} {name} | {s1:.3f} | {mm['ms']:.3f} ({mm['p10']:.3f}-{mm['p90']:.3f}) | {mm['ms'] / s1:.2f} | dev {crit}: "
              f"{b['compute'] * 1e3:.3f} / {b['merge'] * 1e3:.3f} / {b['nccl'] * 1e3:.3f} / {b['idle'] * 1e3:.3f} "
              f"({b['wait_comm'] * 1e3:.3f}, {b['wait_devices'] * 1e3:.3f}) / {b['ce'] * 1e3:.3f} / {b['kernels']} | "
              f"{before[k] if k in before else float('nan'):.3f} | {ch} |")
    sets = (("anchor 7", "abcdefg"), ("held-out 4", "ijkl"), ("all 11", "abcdefgijkl"), ("all 11 without k", "abcdefgijl"),
            ("held-out without k", "ijl"), ("all timed", "".join(sorted(rows))),
            ("all timed without k", "".join(sorted(set(rows) - {"k"}))))
    for name, ks in sets:
        ks = [k for k in ks if k in rows]
        s1, ms = [rows[k][1] for k in ks], [meas[k]["ms"] for k in ks]
        print(f"{name}: Spearman(measured, S1) = {spearman(ms, s1):.3f}; S1 order "
              f"{' < '.join(sorted(ks, key=lambda k: rows[k][1]))}; measured order "
              f"{' < '.join(sorted(ks, key=lambda k: meas[k]['ms']))}")
    first = min(rows, key=lambda k: rows[k][1])
    print(f"S1 first: {first}; measured first: {min(rows, key=lambda k: meas[k]['ms'])}; "
          f"d first among the anchor's 7 in S1: {min('abcdefg', key=lambda k: rows[k][1]) == 'd'}; a, b, c above d in "
          f"S1: {all(rows[k][1] > rows['d'][1] for k in 'abc')}; measured: d {meas['d']['ms']:.3f}, "
          f"a / b / c {meas['a']['ms']:.3f} / {meas['b']['ms']:.3f} / {meas['c']['ms']:.3f}")
    print("k's harness layout copies per iteration (rank 0):", meas["k"]["stats_rank0_iteration"].get("layout_copies"))
    for k in sorted(set(rows) - set("abcdefgijkl")):
        print(f"{k}: S1 {rows[k][1]:.3f} vs d {rows['d'][1]:.3f} ms; measured {meas[k]['ms']:.3f} vs d {meas['d']['ms']:.3f} ms "
              f"(p10-p90 {meas[k]['p10']:.3f}-{meas[k]['p90']:.3f} vs {meas['d']['p10']:.3f}-{meas['d']['p90']:.3f}); measured d < "
              f"{k}: {meas['d']['ms'] < meas[k]['ms']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3:])
