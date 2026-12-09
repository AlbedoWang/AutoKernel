"""The calls files of the MLA-leaf box batch (PROPOSAL_mla_leaf.md section 5; data preparation, nothing is run or timed):
  fa3_qv_calls.json  the C5 calls of form A (N_9d65473e956e3366) of nonregional_calls.json (the full IR C space
                     enumeration, sample 0) with "impl": "fa3_qv" -- calib_micro.py leaf times them, keyed with the impl
  check_calls.json   the same op at short sequences for calib_micro.py leaf --check: s = s_k in (256, 1000, 4096) x query
                     heads in (1, 16, 128), and the long point s = s_k = 32768 with one head (upstream FA3 tests stop at
                     4224); other extents as the full-size call
  naive_calls.json   the paired arm: the C5 naive attention's (attention53, cuDNN) whole-sequence causal calls of
                     attn_calls.json.gz (rows = keys = 32768, diagonal) -- the calls the table's rows at those keys came
                     from, for calib_micro.py attention on the same box
Each list is ordered so that calib_micro's round-robin (call j on rank j mod 8) spreads the largest calls over ranks.
usage (repository root): python3 -I proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/prepare_calls.py"""
import gzip
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ATT = os.path.join(HERE, "..", "attention")
FORM_A = "N_9d65473e956e3366"
HEADS = "q_b_proj_weight00"


def size(ext):
    return math.prod(n for _, n in ext)


def main():
    calls = [c for c in json.load(open(os.path.join(ATT, "nonregional_calls.json")))["calls"]
             if c["case"] == "C5" and c["op"] == FORM_A]
    calls.sort(key=lambda c: -size(c["ext"]))
    timed = [dict(case=c["case"], op=c["op"], ext=c["ext"], impl="fa3_qv", math_key=c["key"]) for c in calls]
    full = dict(timed[0]["ext"])                              # the 128-head call: every other extent at full size
    shapes = [(s, h) for s in (4096, 1000, 256) for h in (128, 16, 1)] + [(32768, 1)]
    shapes.sort(key=lambda sh: -(sh[0] ** 2 * sh[1]))
    check = [dict(case="C5", op=FORM_A, impl="fa3_qv",
                  ext=sorted([*((a, n) for a, n in full.items() if a not in ("s", "s_k", HEADS)),
                              ("s", s), ("s_k", s), (HEADS, h)])) for s, h in shapes]
    naive = [c for c in json.load(gzip.open(os.path.join(ATT, "attn_calls.json.gz")))["calls"]
             if c["case"] == "C5" and c["rows"] == c["keys"] == 32768 and c["diagonal"]]
    naive.sort(key=lambda c: -c["B"] * c["Hq"])
    out = os.path.join(HERE, "calls")
    os.makedirs(out, exist_ok=True)
    for name, rows, src in (("fa3_qv_calls", timed, f"nonregional_calls.json, case C5, op {FORM_A}, impl fa3_qv"),
                            ("check_calls", check, f"{FORM_A} at short sequences (prepare_calls.py)"),
                            ("naive_calls", naive, "attn_calls.json.gz, case C5, rows = keys = 32768, diagonal")):
        json.dump(dict(source=src, calls=rows), open(os.path.join(out, f"{name}.json"), "w"), indent=1)
        print(f"{name}.json: {len(rows)} calls")
        for j, c in enumerate(rows):
            what = dict(c["ext"]) if "ext" in c else dict(B=c["B"], Hq=c["Hq"], rows=c["rows"], keys=c["keys"])
            print(f"  call {j} (rank {j % 8}): {what}")


if __name__ == "__main__":
    main()
