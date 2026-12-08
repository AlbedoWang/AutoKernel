"""H100 anchor calibration: split an nsys trace of `execute.py --profile` (sqlite export) into components, next to S1.

Graph replays (the NVTX range "graph replays", 5 replays; an iteration ends with runtime/symm's barrier kernel _k_kbar):
per device and iteration (the 4 between consecutive barrier ends): wall; GPU work by class -- library compute kernels
(GEMM, attention, other), merge kernels (runtime/merge _lse_merge_k), NCCL kernels, the barrier -- as busy time (union of
intervals); local device-to-device memcpys on the compute stream (library output copies); copy-engine busy (union of the
device's peer-to-peer memcpy intervals: the CE copies it issues, i.e. into it) and how much of it overlaps SM work;
idle = wall - union of every kernel but the barrier and of the local memcpys.  The device with the longest S1 timeline
(S1's critical device) is reported next to S1's breakdown of it.
Eager iterations (NVTX "node k" ranges, the second of the two): the GPU time of every S1 node -- the kernels, memcpys and
memsets whose launching runtime call lies inside the node's range on the launching thread -- next to S1's node duration,
summed by node class (op kind / merge / ce / nccl) on every device.
IR-0 cross-check (`ir0` mode, a trace of autokernel.tools.run): the kernels CUDA graphs launched, per device and
kernel class, divided by the number of replays (the count of the attention kernel, one per replay), and the attention
kernel's median duration.
usage: python -m proto.ir_study.h100_anchor.nsys_split TRACE.sqlite PLAN.json OUT.json
       python -m proto.ir_study.h100_anchor.nsys_split ir0 TRACE.sqlite OUT.json"""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict

GEMM = ("gemm", "nvjet", "xmma", "cutlass", "cublas")
ATTN = ("cudnn", "fmha", "flash", "sdpa", "attention")


def kclass(name):
    n = name.lower()
    if n.startswith("nccl") or "nccl" in n:
        return "nccl"
    if "_k_kbar" in n:
        return "barrier"
    if "_lse_merge_k" in n:
        return "merge"
    if any(x in n for x in GEMM):
        return "gemm"
    if any(x in n for x in ATTN):
        return "attention"
    return "other"


def union(iv):
    tot, end = 0, None
    for a, b in sorted(iv):
        if end is None or a > end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot


def overlap(a, b):
    """total length of the intersection of two interval sets"""
    ua, ub = merged(a), merged(b)
    i = j = 0
    tot = 0
    while i < len(ua) and j < len(ub):
        lo, hi = max(ua[i][0], ub[j][0]), min(ua[i][1], ub[j][1])
        if lo < hi:
            tot += hi - lo
        if ua[i][1] < ub[j][1]:
            i += 1
        else:
            j += 1
    return tot


def merged(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def main(db, plan_path, out_path):
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    rec = json.load(open(plan_path))
    s1 = rec["s1"]
    nodes = s1["nodes"]
    kern = [(a, b, d, s.get(n, "?"), corr, pid) for a, b, d, n, corr, pid in
            c.execute("select start, end, deviceId, demangledName, correlationId, globalPid from CUPTI_ACTIVITY_KIND_KERNEL")]
    mcp = [(a, b, d, nb, corr, pid, kind) for a, b, d, nb, corr, pid, kind in
           c.execute("select start, end, deviceId, bytes, correlationId, globalPid, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY")]
    PTOP = 10                                            # ENUM_CUDA_MEMCPY_OPER: peer-to-peer (8: device-to-device)
    mst = [(a, b, d, nb, corr, pid) for a, b, d, nb, corr, pid in
           c.execute("select start, end, deviceId, bytes, correlationId, globalPid from CUPTI_ACTIVITY_KIND_MEMSET")]
    nvtx = [(a, b, txt if txt is not None else s.get(tid), gtid) for a, b, txt, tid, gtid in
            c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS where end is not null")]
    rt = [(a, b, gtid, corr) for a, b, gtid, corr in
          c.execute("select start, end, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME")]
    dev_of_pid = {}
    for _, _, d, _, _, pid in kern:
        dev_of_pid.setdefault(pid, d)
    pid_of = lambda gtid: gtid >> 24 << 24               # noqa: E731 (nsys globalTid: pid in the high bits)

    # ---- graph replays
    graph = {}
    for a, b, txt, gtid in nvtx:
        if txt == "graph replays":
            graph[dev_of_pid.get(pid_of(gtid))] = (a, b)
    rep = {}
    for d, (wa, wb) in sorted(graph.items()):
        ks = [(a, b, n) for a, b, dd, n, _, _ in kern if dd == d and wa <= a <= wb]
        ms = [(a, b, nb) for a, b, dd, nb, _, _, kind in mcp if dd == d and wa <= a <= wb and kind == PTOP]
        loc = [(a, b) for a, b, dd, nb, _, _, kind in mcp if dd == d and wa <= a <= wb and kind != PTOP]
        bar = sorted(b for a, b, n in ks if kclass(n) == "barrier")
        its = []
        for lo, hi in zip(bar, bar[1:]):
            inside = [(a, b, kclass(n)) for a, b, n in ks if lo < a < hi]
            ce = [(a, b) for a, b, _ in ms if lo < a < hi]
            sm = [(a, b) for a, b, k in inside if k != "barrier"]
            lc = [(a, b) for a, b in loc if lo < a < hi]
            row = dict(wall=hi - lo, sm_busy=union(sm), local_copies=union(lc), ce_busy=union(ce),
                       ce_bytes=sum(nb for a, b, nb in ms if lo < a < hi), ce_overlap_sm=overlap(ce, sm), copies=len(ce))
            for k in ("gemm", "attention", "other", "merge", "nccl", "barrier"):
                row[k] = union([(a, b) for a, b, kk in inside if kk == k])
            row["idle"] = row["wall"] - union(sm + lc)
            its.append(row)
        rep[d] = {k: sorted(r[k] for r in its)[len(its) // 2] * 1e-6 if k not in ("copies", "ce_bytes") else
                  sorted(r[k] for r in its)[len(its) // 2] for k in its[0]} if its else {}
        rep[d]["iterations"] = len(its)
    # ---- eager: GPU time per S1 node (second eager iteration)
    corr_gpu = defaultdict(lambda: [0, 0, 0])            # (pid, correlationId) -> [kernel ns, memcpy ns, memset ns]
    for a, b, _, _, corr, pid in kern:
        corr_gpu[(pid, corr)][0] += b - a
    for a, b, _, _, corr, pid, _ in mcp:
        corr_gpu[(pid, corr)][1] += b - a
    for a, b, _, _, corr, pid in mst:
        corr_gpu[(pid, corr)][2] += b - a
    calls = defaultdict(list)
    for a, b, gtid, corr in rt:
        calls[gtid].append((a, corr))
    for v in calls.values():
        v.sort()
    per_node = defaultdict(list)                         # (device, node) -> [ns of each eager iteration]
    import bisect
    for a, b, txt, gtid in nvtx:
        if not txt or not txt.startswith("node "):
            continue
        k = int(txt.split()[1])
        pid = pid_of(gtid)
        d = dev_of_pid.get(pid)
        lst = calls[gtid]
        lo = bisect.bisect_left(lst, (a, -1))
        hi = bisect.bisect_right(lst, (b, 1 << 62))
        tot = [0, 0, 0]
        for _, corr in lst[lo:hi]:
            g = corr_gpu.get((pid, corr))
            if g:
                tot = [x + y for x, y in zip(tot, g)]
        per_node[(d, k)].append(tot)
    eager = defaultdict(lambda: defaultdict(lambda: dict(n=0, s1=0.0, gpu=0.0, kernel=0.0, memcpy=0.0, memset=0.0)))
    cls_of = {}
    for k, nd in enumerate(nodes):
        if nd["kind"] == "compute":
            op = nd["name"].split()[1]
            cls_of[k] = "compute:" + "".join(ch for ch in op if not ch.isdigit())
        else:
            cls_of[k] = nd["kind"]
    node_rows = []
    for (d, k), vals in sorted(per_node.items()):
        kn, mc, ms_ = vals[-1]
        e = eager[d][cls_of[k]]
        e["n"] += 1
        e["s1"] += nodes[k]["dur"]
        e["kernel"] += kn * 1e-9
        e["memcpy"] += mc * 1e-9
        e["memset"] += ms_ * 1e-9
        e["gpu"] += (kn + mc + ms_) * 1e-9
        node_rows.append(dict(device=d, node=k, name=nodes[k]["name"], s1_us=nodes[k]["dur"] * 1e6,
                              kernel_us=kn * 1e-3, memcpy_us=mc * 1e-3, memset_us=ms_ * 1e-3,
                              all_iterations_us=[sum(v) * 1e-3 for v in vals]))
    crit = s1["critical"]
    out = dict(plan=rec["label"] + " " + rec["name"], s1_makespan_ms=s1["makespan"] * 1e3, s1_critical=crit,
               s1_breakdown=s1["breakdown"], graph=rep, eager={d: dict(v) for d, v in eager.items()}, nodes=node_rows)
    json.dump(out, open(out_path, "w"), indent=1)
    # ---- printed summary
    b = s1["breakdown"]
    print(f"## {out['plan']}: S1 {s1['makespan'] * 1e3:.3f} ms (critical device {crit})")
    print("\ngraph replays, median iteration per device (ms): wall | SM busy: gemm / attention / other / merge / nccl | "
          "local memcpy | barrier | idle | CE busy (overlapping SM) | CE copies")
    for d, r in sorted(rep.items()):
        if r.get("iterations"):
            print(f"  dev {d}: {r['wall']:.3f} | {r['sm_busy']:.3f}: {r['gemm']:.3f} / {r['attention']:.3f} / "
                  f"{r['other']:.3f} / {r['merge']:.3f} / {r['nccl']:.3f} | {r['local_copies']:.3f} | "
                  f"{r['barrier']:.3f} | {r['idle']:.3f} | "
                  f"{r['ce_busy']:.3f} ({r['ce_overlap_sm']:.3f}) | {r['copies']}")
    print(f"  S1 (device {crit}): makespan {s1['makespan'] * 1e3:.3f} | compute {b['compute'] * 1e3:.3f} merge "
          f"{b['merge'] * 1e3:.3f} nccl {b['nccl'] * 1e3:.3f} | idle {b['idle'] * 1e3:.3f} (wait comm "
          f"{b['wait_comm'] * 1e3:.3f}, wait devices {b['wait_devices'] * 1e3:.3f}) | CE {b['ce'] * 1e3:.3f} | "
          f"launches {b['kernels']}")
    print(f"\neager, GPU time per node class on device {crit} (ms): class | nodes | S1 | measured (kernel + memcpy + memset)")
    for cl, e in sorted(eager.get(crit, {}).items()):
        print(f"  {cl} | {e['n']} | {e['s1'] * 1e3:.3f} | {e['gpu'] * 1e3:.3f} ({e['kernel'] * 1e3:.3f} + "
              f"{e['memcpy'] * 1e3:.3f} + {e['memset'] * 1e3:.3f})")


def ir0(db, out_path):
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    rows = defaultdict(list)
    for a, b, d, n in c.execute("select start, end, deviceId, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
                                "where graphId is not null and graphId != 0"):
        rows[d].append((b - a, s.get(n, "?")))
    out = {}
    for d, ks in sorted(rows.items()):
        att = sorted(t for t, n in ks if kclass(n) == "attention")
        reps = len(att)
        per = defaultdict(float)
        for t, n in ks:
            per[kclass(n)] += t
        out[d] = dict(replays=reps, attention_kernel_median_ms=att[reps // 2] * 1e-6 if reps else None,
                      per_replay_ms={k: v * 1e-6 / max(reps, 1) for k, v in per.items()})
        print(f"dev {d}: {reps} replays; attention kernel median {out[d]['attention_kernel_median_ms']:.3f} ms; per replay "
              + ", ".join(f"{k} {v:.3f}" for k, v in sorted(out[d]["per_replay_ms"].items())))
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "ir0":
        ir0(*sys.argv[2:4])
    else:
        main(*sys.argv[1:4])
