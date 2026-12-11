"""FA3 step 5 (nsys): the attention kernels of a trace of execute.py --profile or of a native baseline's profile action
(sqlite export; graph replays inside the NVTX range "graph replays"): per device, the replays cut into iterations as
h100_anchor/nsys_split.py buckets cuts them (execute.py: between consecutive barrier-kernel ends; a native graph: at
each start of the graph's first node), and per iteration the attention kernels (nsys_split.bucket == "attention":
FA3 / cuDNN / SDPA / flash names and runtime/merge's _lse_merge_k) -- their summed duration and their busy time (union)
-- plus the iteration wall; the median iteration per device, the per-kernel-name totals per iteration on every device,
and the critical (longest median wall) device.  Attention-kernel totals only (the four-bucket closure fix of
nsys_split.py was not committed when this ran).
usage: python attn_kernels.py TRACE.sqlite OUT.json"""
import json
import sqlite3
import statistics
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.nsys_split import bucket, union


def main(db, out):
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    ev = [(a, b, d, s.get(n, "?"), pid, node) for a, b, d, n, pid, node in
          c.execute("select start, end, deviceId, demangledName, globalPid, graphNodeId "
                    "from CUPTI_ACTIVITY_KIND_KERNEL")]
    dev_of_pid = {}
    for _, _, d, _, pid, _ in ev:
        dev_of_pid.setdefault(pid, d)
    windows = {}
    for a, b, txt, tid, gtid in c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS "
                                          "where end is not null"):
        if (txt if txt is not None else s.get(tid)) == "graph replays":
            windows[dev_of_pid.get(gtid >> 24 << 24)] = (a, b)
    per_dev = {}
    for d, (wa, wb) in sorted(windows.items()):
        es = sorted((a, b, n, node) for a, b, dd, n, _, node in ev if dd == d and wa <= a <= wb)
        bars = sorted(b for a, b, n, _ in es if "_k_kbar" in n)
        cuts, how = (bars, "barrier ends") if len(bars) >= 2 else \
            ([a for a, b, n, node in es if node == es[0][3]], "first graph node")
        its, names = [], defaultdict(float)
        for lo, hi in zip(cuts, cuts[1:]):
            att = [(a, b, n) for a, b, n, _ in es if lo <= a < hi and bucket(n) == "attention"]
            its.append(dict(wall=(hi - lo) * 1e-6, attention_sum=sum(b - a for a, b, _ in att) * 1e-6,
                            attention_busy=union([(max(a, lo), min(b, hi)) for a, b, _ in att]) * 1e-6,
                            attention_kernels=len(att)))
            for a, b, n in att:
                names[n] += (b - a) * 1e-6
        med = {k: statistics.median(r[k] for r in its) for k in its[0]} if its else {}
        per_dev[d] = dict(iterations=len(its), cut=how, median=med, per_iteration=its,
                          kernels_ms_per_iteration=sorted(([n, t / max(len(its), 1)] for n, t in names.items()),
                                                          key=lambda x: -x[1]))
    crit = max(per_dev, key=lambda d: per_dev[d]["median"].get("wall", 0))
    json.dump(dict(critical_device=crit, devices=per_dev), open(out, "w"), indent=1)
    print(f"{db}: devices {sorted(per_dev)}; critical {crit}")
    for d, r in sorted(per_dev.items()):
        m = r["median"]
        print(f"  dev {d}: {r['iterations']} iterations (cut at {r['cut']}); median wall {m['wall']:.3f} ms, "
              f"attention kernels sum {m['attention_sum']:.3f} ms, busy {m['attention_busy']:.3f} ms, "
              f"{m['attention_kernels']:.0f} kernels")
    for n, t in per_dev[crit]["kernels_ms_per_iteration"]:
        print(f"    critical dev {crit}: {t:.4f} ms/iteration | {n[:150]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
