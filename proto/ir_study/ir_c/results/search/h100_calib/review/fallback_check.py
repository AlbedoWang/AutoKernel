"""Review of the H100 calibration: the attention roofline fallback of common/cost.py (_piece_compute: eff 1 on diagonal
pieces, noncausal_attention_eff on full pieces) against the measured cuDNN calls already in the result files -- the
160 sampled calls of the full C2 / C5 space (attention/attention_sample.json) and the twelve plans' calls.  Nothing is
timed or priced by the pricer here; the roofline line is re-evaluated from each row's shape with the h100x8 constants
(autokernel/data/machines/h100x8.json) and noncausal_attention_eff = 0.7721 (tests/nc_eff.log).
usage: python3 fallback_check.py H100_CALIB_DIR"""
import json
import os
import statistics as st
import sys

TC, HBM, SMS, LAUNCH, EFF_NC = 9.209e14, 3.067e12, 132, 0.827e-6, 0.7721


def waves(rows, heads):                    # autokernel/price/leaf.py attn_waves, ATTN_Q_TILE 128
    t = -(-rows // 128) * heads
    return t / (-(-t // SMS) * SMS)


def roofline(r):                           # proto/ir_study/common/cost.py _piece_compute, one piece
    inst, rows, keys, causal = r["B"] * r["Hq"], r["rows"], r["keys"], r["diagonal"]
    pairs = rows * (2 * keys - rows + 1) // 2 if causal else rows * keys
    comp = 2 * (r["Dqk"] + r["Dv"]) * inst * pairs / (TC * (1.0 if causal else EFF_NC) * waves(rows, inst))
    res = (rows * (inst * r["Dqk"] * 2 + inst * (r["Dv"] * 2 + 4)) + keys * r["B"] * r["Hkv"] * (r["Dqk"] + r["Dv"]) * 2) / HBM
    return max(comp, res) + LAUNCH


def main(res):
    for f in ("attention/attention_sample.json", "attention/attention_plans.json", "attention/attention_heldout.json"):
        rows = json.load(open(os.path.join(res, f)))["rows"]
        print(f"== {f}: {len(rows)} calls")
        for case in ("C2", "C5"):
            for diag in (True, False):
                rs = [r for r in rows if r["case"] == case and r["diagonal"] == diag]
                if not rs:
                    continue
                q = sorted(r["us"] * 1e-6 / roofline(r) for r in rs)
                big = [r["us"] * 1e-6 / roofline(r) for r in rs if r["us"] > 100]
                print(f"  {case} diagonal={diag}: n={len(rs)} measured/roofline median {st.median(q):.2f} p10 "
                      f"{q[len(q) // 10]:.2f} p90 {q[9 * len(q) // 10]:.2f} min {q[0]:.2f} max {q[-1]:.2f}; calls > 100 us: "
                      f"n={len(big)} median {st.median(big) if big else float('nan'):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
