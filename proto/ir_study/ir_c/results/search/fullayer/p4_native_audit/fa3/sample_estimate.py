"""FA3 step 3 cost estimate and paired sample (box/out/measure_sample): per-call wall (calib_micro's wall_s: setup,
first call, reps_for, 5 samples) of the 160 sampled calls x 57405 calls / 8 ranks; per call FA3 / cuDNN us on the same
box and batch, by case; the largest calls.  usage: python3 sample_estimate.py MEASURE_SAMPLE_DIR"""
import json
import statistics
import sys


def main(d):
    rows = {n: json.load(open(f"{d}/{n}.json"))["rows"] for n in ("fa3_sample", "cudnn_sample")}
    for n, rs in rows.items():
        walls = [sum(r["wall_s"].values()) for r in rs if "wall_s" in r]
        print(f"{n}: {len(rs)} calls, per-call wall mean {statistics.mean(walls):.3f} s (median "
              f"{statistics.median(walls):.3f}, max {max(walls):.3f}) -> 57405 calls / 8 ranks: "
              f"{statistics.mean(walls) * 57405 / 8:.0f} s")
    key = lambda r: (r["case"], r["op"], json.dumps(r["other"]), r["rows"], r["keys"], r["diagonal"])   # noqa: E731
    fa, cu = ({key(r): r for r in rows[n]} for n in ("fa3_sample", "cudnn_sample"))
    for c in ("C4", "C6"):
        v = sorted(fa[k]["us"] / cu[k]["us"] for k in fa if k[0] == c)
        print(f"{c}: FA3 / cuDNN per call over {len(v)} calls: median {statistics.median(v):.3f}, p10 "
              f"{v[len(v) // 10]:.3f}, p90 {v[9 * len(v) // 10]:.3f}, min {v[0]:.3f}, max {v[-1]:.3f}; FA3 faster on "
              f"{sum(x < 1 for x in v)}")
    for k in sorted(fa, key=lambda k: -cu[k]["us"])[:10]:
        print(f"  {k[0]} B {fa[k]['B']} Hq {fa[k]['Hq']} Hkv {fa[k]['Hkv']} D {fa[k]['Dqk']}/{fa[k]['Dv']} rows {k[3]} "
              f"keys {k[4]} diagonal {k[5]}: cuDNN {cu[k]['us']:.1f} us, FA3 {fa[k]['us']:.1f} us")


if __name__ == "__main__":
    main(sys.argv[1])
