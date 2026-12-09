"""Summary of one MLA-leaf box batch pulled back to OUT/BATCH (box_batch.sh; stdlib only, run on the Mac).
  check    per call (s = s_k, query heads): the whole call and the regional call against the fp64 math path by
           calib_micro.check_call's rule -- out: max|lib - ref| <= 2 max|pt - ref| + fwd_atol (FlashAttention-3's
           hopper/test_flash_attn.py:256-257, :286 at c3d14b2; pt the bf16 math path), statistic: |lse - ref| <=
           1e-3 + 1e-3 |ref| (FlashInfer tests/attention/test_deepseek_mla.py:195-196 at v0.7.6); exit 1 when a call
           fails, raised or is missing
  measure  the fa3_qv rows (median us, sample spread, achieved TFLOP/s at 2 (512 + 64 + 512) FLOP per visible pair and
           head) against the table's math-path row of the same op and heads; the naive arm (attention53, cuDNN, 2 (192
           + 128) FLOP) against the table's row of the same key (drift = here / table - 1, the table's rows come from
           another physical box); the paired ratio fa3_qv / naive at each head count (same box, same batch); exit 1
           when a call raised or is missing
usage: python3 -I summary.py OUT check|measure"""
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 8))
TABLE = os.path.join(ROOT, "autokernel/data/tables/h100/leaf_measured.jsonl")
S = 32768
PAIRS = S * (S + 1) // 2
HEADS = "q_b_proj_weight00"


def cv(samples):
    return statistics.pstdev(samples) / statistics.mean(samples)


def table():
    return {r["key"]: r["us"] for r in map(json.loads, (ln for ln in open(TABLE) if ln.startswith("{")))
            if r.get("probe") == "leaf"}


def check(out):
    rows = json.load(open(os.path.join(out, "check", "check.json")))["rows"]
    calls = json.load(open(os.path.join(ROOT, "proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/calls",
                                        "check_calls.json")))["calls"]
    print("rule: out max|lib - ref| <= 2 max|pt - ref| + fwd_atol (FA3 test convention; ref fp64 math path, pt bf16 "
          "math path); lse |lib - ref| <= 1e-3 + 1e-3 |ref|")
    print("| s | heads | call | max abs | bound 2 pt + fwd_atol | lib / pt | rel | pt max abs | pt rel | fwd_atol | "
          "lse max abs | ok |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    bad = len(calls) - len(rows)
    for r in sorted(rows, key=lambda r: (dict(r["ext"])["s"], dict(r["ext"])[HEADS])):
        ext = dict(r["ext"])
        if "error" in r:
            print(f"| {ext['s']} | {ext[HEADS]} | raised | {r['error'][:150]} |")
            bad += 1
            continue
        for part in ("whole", "regional"):
            x = r[part]
            if isinstance(x, str):
                print(f"| {ext['s']} | {ext[HEADS]} | {part} | {x} |")
                continue
            print(f"| {ext['s']} | {ext[HEADS]} | {part} | {x['max_abs']:.3e} | "
                  f"{2 * x['pt_max_abs'] + x['fwd_atol']:.3e} | {x['max_abs'] / x['pt_max_abs']:.2f} | {x['rel']:.3e} | "
                  f"{x['pt_max_abs']:.3e} | {x['pt_rel']:.3e} | {x['fwd_atol']:.3e} | "
                  f"{x.get('lse_max_abs', float('nan')):.3e} | {x['ok']} |")
            bad += not x["ok"]
    print(f"calls {len(calls)}, rows {len(rows)}, failed / raised / missing {bad}")
    return bad == 0


def measure(out):
    tab = table()
    ok = True
    fa3 = json.load(open(os.path.join(out, "measure", "fa3_qv.json")))["rows"]
    naive = json.load(open(os.path.join(out, "measure", "naive.json")))["rows"]
    here = {}
    print("| heads | fa3_qv us (median) | samples min-max | CV | reps | first call (eager, wall ms) | TFLOP/s | "
          "table math-path us | math / fa3_qv |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(fa3, key=lambda r: dict(r["ext"])[HEADS]):
        h = dict(r["ext"])[HEADS]
        if "us" not in r:
            print(f"| {h} | raised: {r.get('error', '')[:150]} |")
            ok = False
            continue
        us = here[h] = r["us"]
        m = tab.get(r["math_key"])
        math_cols = f"{m:.1f} | {m / us:.1f}" if m else "- | -"
        print(f"| {h} | {us:.1f} | {min(r['samples_us']):.1f}-{max(r['samples_us']):.1f} | {cv(r['samples_us']):.2%} | "
              f"{r['reps']} | {r['wall_s']['first_call'] * 1e3:.1f} | "
              f"{2 * PAIRS * h * (512 + 64 + 512) / (us * 1e-6) / 1e12:.1f} | {math_cols} |")
    print("\n| heads | naive us here (median) | samples min-max | CV | table us | drift | TFLOP/s | fa3_qv / naive "
          "(paired) | achieved-rate ratio fa3_qv / naive |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(naive, key=lambda r: r["B"] * r["Hq"]):
        h = r["B"] * r["Hq"]
        if "us" not in r:
            print(f"| {h} | raised: {r.get('error', '')[:150]} |")
            ok = False
            continue
        us, t = r["us"], tab.get(r["key"])
        table_cols = f"{t:.1f} | {us / t - 1:+.2%}" if t else "- | -"
        paired = f"{here[h] / us:.2f} | {2176 / 640 / (here[h] / us):.2f}" if h in here else "- | -"
        print(f"| {h} | {us:.1f} | {min(r['samples_us']):.1f}-{max(r['samples_us']):.1f} | {cv(r['samples_us']):.2%} | "
              f"{table_cols} | {2 * PAIRS * h * (192 + 128) / (us * 1e-6) / 1e12:.1f} | {paired} |")
    ok = ok and len(fa3) == 8 and len(naive) == 8
    print(f"\nfa3_qv rows {len(fa3)}, naive rows {len(naive)}; FLOP ratio per pair and head 2176 / 640 = 3.4 "
          f"(theoretical); every us is the harness's median of 5 samples")
    return ok


if __name__ == "__main__":
    sys.exit(0 if {"check": check, "measure": measure}[sys.argv[2]](sys.argv[1]) else 1)
