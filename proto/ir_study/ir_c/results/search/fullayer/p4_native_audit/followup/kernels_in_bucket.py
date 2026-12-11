"""Follow-up D / F: the kernels of one bucket in the chosen iteration of a trace (the critical device's median-wall
iteration, as h100_anchor/nsys_split.buckets picked it: BUCKETS.json "chosen"), grouped by (name, grid, block): count,
total and per-call ms, registers, shared memory; optionally only names containing a substring.
usage: python3 kernels_in_bucket.py TRACE.sqlite BUCKETS.json BUCKET [NAME_SUBSTRING]"""
import json
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.nsys_split import bucket


def main(db, bj, want, sub=None):
    b = json.load(open(bj))
    d = b["critical_device"]
    lo, hi = b["devices"][str(d)]["chosen"]
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    rows = defaultdict(list)
    for a, e, n, gx, gy, gz, bx, by, bz, reg, ssm, dsm in c.execute(
            "select start, end, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread, "
            "staticSharedMemory, dynamicSharedMemory from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = ? "
            "and start >= ? and start < ?", (d, lo, hi)):
        name = s.get(n, "?")
        if bucket(name) != want or (sub and sub not in name):
            continue
        rows[(name, (gx, gy, gz), (bx, by, bz), reg, ssm + dsm)].append(e - a)
    tot = 0
    print(f"{db.split('/')[-1]}: device {d}, iteration [{lo}, {hi}) = {(hi - lo) * 1e-6:.3f} ms, bucket {want}"
          + (f", names containing {sub!r}" if sub else ""))
    print("count | total ms | ms per call (min-max) | grid | block | regs | smem B | name")
    for (name, g, bl, reg, sm), ts in sorted(rows.items(), key=lambda x: -sum(x[1])):
        tot += sum(ts)
        print(f"{len(ts)} | {sum(ts) * 1e-6:.3f} | {min(ts) * 1e-6:.3f}-{max(ts) * 1e-6:.3f} | {g} | {bl} | {reg} | {sm} "
              f"| {name[:150]}")
    print(f"sum of kernel durations {tot * 1e-6:.3f} ms")


if __name__ == "__main__":
    main(*sys.argv[1:])
