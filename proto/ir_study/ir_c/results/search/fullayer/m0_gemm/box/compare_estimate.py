"""The M0 GEMM batch against S1's old prices (no GPU; reads the pulled-back batch and the tables):
  rows       every job of out/gemm.json: measured, or raised (listed); the harness's CV per row (population stdev / mean
             of its 5 timed replays) and the rows above 5 %
  estimate   measured / old S1 estimate per row, the old estimate being LeafTable.gemm(M, N, K) on the legacy table as
             committed (git HEAD's leaf_tables.jsonl; autokernel/price/leaf_tables.py:106-129: nearest N K's efficiency
             scaled by FLOPs for an absent (N, K), linear in M above a sweep), over every row and per (N, K) (its median)
  blocks     at every (M, N, K) mlp_gemm_calls.json's union needs from these (N, K): S1's price with the appended table
             (this worktree's leaf_tables.jsonl) / with the committed one -- the change S1 sees
  wall       the batch's seconds (calib_micro's own) and the GPU-lock wait (out/lock.txt: LOCK_REQUEST -> LOCK_ACQUIRED)
usage (repository root): PYTHONPATH=. python3 -I proto/ir_study/ir_c/results/search/fullayer/m0_gemm/box/compare_estimate.py"""
import datetime
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 8))
sys.path.insert(0, ROOT)
TABLE = "autokernel/data/tables/h100/leaf_tables.jsonl"


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]


def dist(name, xs):
    print(f"{name}: n {len(xs)}, median {statistics.median(xs):.3f}, p10 {q(xs, 0.1):.3f}, p90 {q(xs, 0.9):.3f}, "
          f"min {min(xs):.3f}, max {max(xs):.3f}")


def main():
    from autokernel.price.leaf_tables import LeafTable
    from autokernel.price.machine import load
    m, new = load("h100x8")
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        f.write(subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{TABLE}"], capture_output=True, text=True,
                               check=True).stdout)
        f.flush()
        old = LeafTable(f.name, machine=m)
    d = json.load(open(os.path.join(HERE, "out", "gemm.json")))
    rows = d["rows"]["table"]
    ok = [r for r in rows if "graph_ms" in r]
    bad = [r for r in rows if "graph_ms" not in r]
    print(f"rows: {len(rows)} jobs, {len(ok)} measured, {len(bad)} raised")
    for r in bad:
        print(f"  raised: M {r['M']} N {r['N']} K {r['K']}: {r.get('error')}")
    cv = [statistics.pstdev(r["samples_ms"]) / statistics.mean(r["samples_ms"]) * 100 for r in ok]
    dist("CV % per row (5 timed replays)", cv)
    high = sorted(((c, r) for c, r in zip(cv, ok) if c > 5), key=lambda x: -x[0])
    print(f"rows with CV > 5 %: {len(high)}" + "".join(f"\n  {c:.1f} %: M {r['M']} N {r['N']} K {r['K']} "
                                                       f"{r['graph_ms'] * 1e3:.1f} us" for c, r in high[:15]))
    ratio = {(r["M"], r["N"], r["K"]): r["graph_ms"] * 1e-3 / old.gemm(r["M"], r["N"], r["K"]) for r in ok}
    dist("measured / old S1 estimate, every row", list(ratio.values()))
    per_nk = {}
    for (mm, n, k), x in ratio.items():
        per_nk.setdefault((n, k), []).append(x)
    dist("measured / old S1 estimate, per (N, K) median", [statistics.median(v) for v in per_nk.values()])
    worst = sorted(ratio.items(), key=lambda kv: -abs(math.log(kv[1])))[:12]
    print("worst rows (measured / old estimate): " + ", ".join(f"M {a} N {b} K {c}: {x:.2f}" for (a, b, c), x in worst))
    union = json.load(open(os.path.join(HERE, "..", "mlp_gemm_calls.json")))["scopes"]["union"]
    blocks = [(mm, e["N"], e["K"]) for e in union if (e["N"], e["K"]) in per_nk for mm in e["M"]]
    change = {b: new.gemm(*b) / old.gemm(*b) for b in blocks}
    dist(f"S1 price new / old at the {len(blocks)} needed (M, N, K) of these (N, K)", list(change.values()))
    worst = sorted(change.items(), key=lambda kv: -abs(math.log(kv[1])))[:12]
    print("largest changes (new / old): " + ", ".join(f"M {a} N {b} K {c}: {x:.2f}" for (a, b, c), x in worst))
    stamps = dict(line.strip().rsplit("_", 1) for line in open(os.path.join(HERE, "out", "lock.txt")) if "_" in line)
    t = {k: datetime.datetime.fromisoformat(v.replace("Z", "+00:00")) for k, v in stamps.items()}
    print(f"wall: calib_micro gemm {d['seconds']:.0f} s; lock wait "
          f"{(t['LOCK_ACQUIRED'] - t['LOCK_REQUEST']).total_seconds():.0f} s; lock held "
          f"{(t['BATCH_END'] - t['LOCK_ACQUIRED']).total_seconds():.0f} s ({stamps})")


if __name__ == "__main__":
    main()
