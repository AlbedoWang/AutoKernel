"""Why is C6 new #1 faster than TorchTitan AsyncTP?  Per-event listing of the SAME iteration nsys_split.buckets chose
(critical device, median-wall iteration, read from its buckets_*.json), so every number here sums into the closed
bucket table of REPORT_m5_fa3.md section 4.

usage: python why.py BUCKETS_JSON SQLITE
prints, in time order on the critical device:
  - every GEMM kernel (offset ms from the iteration start, duration, grid) and its phase: before / after the first
    attention kernel;
  - every communication event (NCCL / symm_mem kernels, peer-to-peer memcpy) with its exposed part (time in which no
    attention / GEMM / elementwise kernel runs on the device);
  - every idle gap >= 20 us (no event at all) with the events around it;
  - phase sums: GEMM kernel time before / after attention, exclusive bucket time per phase.
"""
import json
import sqlite3
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from nsys_split import bucket, exclusive  # noqa: E402  (h100_anchor/nsys_split.py at ead924e, copied next to this file)

COMPUTE = ("attention", "gemm_relayout", "elementwise")


def kind(name):
    if name == "memcpy peer-to-peer" or name == "memset":
        return "comm_sync"
    if name == "memcpy local":
        return "gemm_relayout"
    return bucket(name)


def main(bj, db):
    b = json.load(open(bj))
    d = b["critical_device"]
    lo, hi = b["devices"][str(d)]["chosen"]
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    ev = [(a, e, s.get(n, "?"), (gx, gy, gz)) for a, e, n, gx, gy, gz in c.execute(
        "select start, end, demangledName, gridX, gridY, gridZ from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = ?",
        (d,))]
    tables = {t for t, in c.execute("select name from sqlite_master where type = 'table'")}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        ev += [(a, e, "memcpy peer-to-peer" if k == 10 else "memcpy local", (nb, 0, 0)) for a, e, k, nb in c.execute(
            "select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId = ?", (d,))]
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        ev += [(a, e, "memset", (0, 0, 0)) for a, e in c.execute(
            "select start, end from CUPTI_ACTIVITY_KIND_MEMSET where deviceId = ?", (d,))]
    ev = sorted((max(a, lo), min(e, hi), n, g) for a, e, n, g in ev if a < hi and e > lo)
    att0 = min(a for a, e, n, g in ev if kind(n) == "attention")
    att1 = max(e for a, e, n, g in ev if kind(n) == "attention")
    ms = lambda t: t * 1e-6                                             # noqa: E731
    print(f"{db}: device {d}, iteration [{lo}, {hi}) = {ms(hi - lo):.3f} ms; attention spans "
          f"[{ms(att0 - lo):.3f}, {ms(att1 - lo):.3f}] ms")
    comp = sorted((a, e) for a, e, n, g in ev if kind(n) in COMPUTE)

    def covered(a, e):                                                  # compute-covered ns inside [a, e)
        t, cur = 0, a
        for x, y in comp:
            if y <= cur or x >= e:
                continue
            x = max(x, cur)
            if x > cur:
                cur = x
            y2 = min(y, e)
            if y2 > cur:
                t += y2 - cur
                cur = y2
        return t

    print("\nGEMM kernels (offset ms | dur ms | grid | phase | name)")
    gsum = defaultdict(float)
    for a, e, n, g in ev:
        if kind(n) == "gemm_relayout" and n.startswith(("nvjet", "void cutlass", "sm90", "void cublas")):
            ph = "pre" if a < att0 else ("post" if a >= att1 else "during")
            gsum[ph] += ms(e - a)
            print(f"  {ms(a - lo):8.3f} | {ms(e - a):6.3f} | {g} | {ph:6s} | {n[:60]}")
    print("GEMM kernel time by phase (ms):", {k: round(v, 3) for k, v in gsum.items()},
          "total", round(sum(gsum.values()), 3))

    print("\ncommunication events (offset ms | dur ms | exposed ms | name)")
    exp_tot = defaultdict(float)
    for a, e, n, g in ev:
        if kind(n) == "comm_sync":
            x = ms(e - a - covered(a, e))
            exp_tot[n[:40]] += x
            if e - a >= 20000 or x >= 0.02:
                print(f"  {ms(a - lo):8.3f} | {ms(e - a):6.3f} | {x:6.3f} | {n[:70]}")
    print("raw-exposed time by name (ms; overlapping comm events counted per event):",
          {k: round(v, 3) for k, v in sorted(exp_tot.items(), key=lambda kv: -kv[1]) if v >= 0.005})

    print("\nidle gaps >= 20 us (offset ms | gap ms | before -> after)")
    busy = sorted((a, e, n) for a, e, n, g in ev)
    cur, last, gaps = lo, "iteration start", []
    for a, e, n in busy:
        if a - cur >= 20000:
            gaps.append((cur, a, last, n))
        if e > cur:
            cur, last = e, n
    if hi - cur >= 20000:
        gaps.append((cur, hi, last, "iteration end"))
    for x, y, p, q in gaps:
        print(f"  {ms(x - lo):8.3f} | {ms(y - x):6.3f} | {p[:45]} -> {q[:45]}")
    print("idle in gaps >= 20 us:", round(sum(ms(y - x) for x, y, _, _ in gaps), 3), "ms")

    print("\nexclusive buckets by phase (ms)")
    for name, (x, y) in (("pre-attention", (lo, att0)), ("attention span", (att0, att1)), ("post-attention", (att1, hi))):
        part = exclusive([(max(a, x), min(e, y), kind(n)) for a, e, n, g in ev if a < y and e > x], x, y)
        print(f"  {name:15s} wall {ms(y - x):7.3f} |", " ".join(f"{k} {ms(v):.3f}" for k, v in part.items()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
