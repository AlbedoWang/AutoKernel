"""Follow-up C: why the P4 bucket tables do not close.  For a saved trace, the critical device's iterations as the P4
version of h100_anchor/nsys_split.buckets cut them (the batch's code, unchanged: exclusive() per iteration, then
`med = {k: sorted(r[k] for r in its)[len(its) // 2] ...}` per key, nsys_split.py:315 at fefdf97): per iteration the
exclusive buckets and their sum vs the wall, then the per-key "medians" and their sum vs the median wall -- the
counterfactual: the per-iteration partition closes exactly, the per-key upper medians do not.
usage: python3 closure_check.py TRACE.sqlite [...]"""
import os
import sqlite3
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = subprocess.check_output(["git", "-C", HERE, "rev-parse", "--show-toplevel"], text=True).strip()
SRC = subprocess.check_output(["git", "-C", ROOT, "show", "fefdf97:proto/ir_study/h100_anchor/nsys_split.py"], text=True)
NS = {}
exec(compile(SRC, "nsys_split@fefdf97", "exec"), NS)          # the P4 batch's split, as committed


def per_iteration(db):
    """the critical device (fefdf97's rule) and its iterations: [(per-bucket ns of the exclusive partition, wall ns)]"""
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    ev = [(a, b, d, s.get(n, "?"), pid, node) for a, b, d, n, pid, node in
          c.execute("select start, end, deviceId, demangledName, globalPid, graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL")]
    dev_of_pid = {}
    for _, _, d, _, pid, _ in ev:
        dev_of_pid.setdefault(pid, d)
    tables = {t for t, in c.execute("select name from sqlite_master where type = 'table'")}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        ev += [(a, b, d, "memcpy peer-to-peer" if k == 10 else "memcpy local", None, n) for a, b, d, k, n in
               c.execute("select start, end, deviceId, copyKind, graphNodeId from CUPTI_ACTIVITY_KIND_MEMCPY")]
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        ev += [(a, b, d, "memset", None, n) for a, b, d, n in
               c.execute("select start, end, deviceId, graphNodeId from CUPTI_ACTIVITY_KIND_MEMSET")]
    win = {}
    for a, b, txt, tid, gtid in c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null"):
        if (txt if txt is not None else s.get(tid)) == "graph replays":
            win[dev_of_pid.get(gtid >> 24 << 24)] = (a, b)
    kind = {"memcpy peer-to-peer": "comm_sync", "memcpy local": "gemm_relayout", "memset": "comm_sync"}
    out = {}
    for d, (wa, wb) in win.items():
        es = sorted((a, b, n, node) for a, b, dd, n, _, node in ev if dd == d and wa <= a <= wb)
        bars = sorted(b for a, b, n, _ in es if "_k_kbar" in n)
        cuts = bars if len(bars) >= 2 else [a for a, b, n, node in es if node == es[0][3]]
        its = []
        for lo, hi in zip(cuts, cuts[1:]):
            inside = [(max(a, lo), min(b, hi), kind.get(n) or NS["bucket"](n)) for a, b, n, _ in es if a < hi and b > lo]
            its.append((NS["exclusive"](inside, lo, hi), hi - lo))
        out[d] = its
    crit = max(out, key=lambda d: sorted(w for _, w in out[d])[len(out[d]) // 2])
    return crit, out[crit]


def main(paths):
    for p in paths:
        crit, its = per_iteration(p)
        keys = list(its[0][0])
        print(f"\n## {os.path.basename(p)}: critical device {crit}, {len(its)} iterations (ms)")
        print("iteration | " + " | ".join(keys) + " | sum | wall | sum - wall")
        for k, (bk, w) in enumerate(its):
            print(f"{k} | " + " | ".join(f"{bk[x] * 1e-6:.3f}" for x in keys)
                  + f" | {sum(bk.values()) * 1e-6:.3f} | {w * 1e-6:.3f} | {(sum(bk.values()) - w) * 1e-6:+.6f}")
        med = {x: sorted(bk[x] for bk, _ in its)[len(its) // 2] for x in keys}      # nsys_split.py:315 @ fefdf97
        mw = sorted(w for _, w in its)[len(its) // 2]
        print("per-key upper median (fefdf97) | " + " | ".join(f"{med[x] * 1e-6:.3f}" for x in keys)
              + f" | {sum(med.values()) * 1e-6:.3f} | {mw * 1e-6:.3f} | {(sum(med.values()) - mw) * 1e-6:+.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
