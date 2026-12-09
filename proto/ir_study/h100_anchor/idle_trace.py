"""H100 calibration step 2: what the compute stream waits for, from an nsys trace of `execute.py --profile` (sqlite).

Every GPU activity of one graph replay is labelled with its S1 node: per device, the compute-stream activities (kernels,
device-to-device memcpys, memsets) and the copy-stream activities (peer-to-peer memcpys) of the replay, in start order,
are matched to the nodes in the order the harness issued them (the device's compute / copy queues), each node taking as
many activities of each stream as it launched in the second eager iteration (its NVTX range).  Each node then has a
measured start / end on every device.  For every node of the compute queue of one device: the gap before it (the compute
stream idle since the previous activity ended) and its dependences (S1's node deps) with their measured ends; the latest
one is the wait that bound the start.  A gap that ends well after its binding dependence ended is not explained by the
plan's work (issue / synchronization overhead).
usage: python -m proto.ir_study.h100_anchor.idle_trace TRACE.sqlite PLAN.json DEVICE OUT.json [ITERATION (1..4)]"""
from __future__ import annotations

import bisect
import json
import sqlite3
import sys
from collections import defaultdict

PTOP = 10


def spans(c, nodes, it, W=8):
    """per device of the replay `it`: lo / hi (barrier ends), span = {node: (start, end, [activity names], [activities])}
    (an activity: (start, end, device, pid, corr, stream, name, (src device, dst device, bytes) of a memcpy else None)),
    unmatched activities per stream"""
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    acts = []                                            # (start, end, device, pid, corr, stream, name, memcpy info)
    for a, b, d, n, corr, pid in c.execute("select start, end, deviceId, shortName, correlationId, globalPid from "
                                           "CUPTI_ACTIVITY_KIND_KERNEL"):
        acts.append((a, b, d, pid, corr, "compute", s.get(n, "?"), None))
    for a, b, d, nb, corr, pid, kind, sd, dd in c.execute(
            "select start, end, deviceId, bytes, correlationId, globalPid, copyKind, srcDeviceId, dstDeviceId "
            "from CUPTI_ACTIVITY_KIND_MEMCPY"):
        acts.append((a, b, d, pid, corr, "copy" if kind == PTOP else "compute", f"memcpy {nb >> 10}K", (sd, dd, nb)))
    for a, b, d, nb, corr, pid in c.execute("select start, end, deviceId, bytes, correlationId, globalPid from "
                                            "CUPTI_ACTIVITY_KIND_MEMSET"):
        acts.append((a, b, d, pid, corr, "compute", f"memset {nb}", None))
    dev_of_pid = {}
    for a in acts:
        dev_of_pid.setdefault(a[3], a[2])
    pid_of = lambda g: g >> 24 << 24                     # noqa: E731
    nvtx = [(a, b, t, g) for a, b, t, g in c.execute("select start, end, text, globalTid from NVTX_EVENTS "
                                                     "where end is not null")]
    rt = defaultdict(list)
    for a, b, g, corr in c.execute("select start, end, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"):
        rt[g].append((a, corr))
    for v in rt.values():
        v.sort()
    by_corr = defaultdict(list)
    for x in acts:
        by_corr[(x[3], x[4])].append(x)
    # launches per node and stream, second eager iteration
    count = defaultdict(lambda: defaultdict(list))       # device -> node -> [(stream) per eager iteration]
    for a, b, t, g in nvtx:
        if not t or not t.startswith("node "):
            continue
        k, pid = int(t.split()[1]), pid_of(g)
        d = dev_of_pid[pid]
        lst = rt[g]
        lo, hi = bisect.bisect_left(lst, (a, -1)), bisect.bisect_right(lst, (b, 1 << 62))
        n = defaultdict(int)
        for _, corr in lst[lo:hi]:
            for x in by_corr.get((pid, corr), ()):
                n[x[5]] += 1
        count[d][k].append(dict(n))
    # the graph replays of every device: barrier ends delimit iterations
    times = {}
    for d in range(W):
        win = [(a, b) for a, b, t, g in nvtx if t == "graph replays" and dev_of_pid.get(pid_of(g)) == d]
        (wa, wb), = win
        mine = sorted(x for x in acts if x[2] == d and wa <= x[0] <= wb)
        bars = [x[1] for x in mine if "kbar" in x[6]]
        lo, hi = bars[it - 1], bars[it]
        seq = {e: [x for x in mine if lo < x[0] < hi and x[5] == e and "kbar" not in x[6]] for e in ("compute", "copy")}
        order = [(e, k) for e in ("compute", "copy") for k in sorted(
            (k for k, nd in enumerate(nodes) if [e, d] in nd["res"]), key=lambda k: nodes[k]["order"])]
        pos = {"compute": 0, "copy": 0}
        span = {}
        for e, k in order:
            n = count[d][k][-1].get(e, 0) if count[d][k] else 0
            xs = seq[e][pos[e]:pos[e] + n]
            pos[e] += n
            span[k] = (xs[0][0], xs[-1][1], [x[6] for x in xs], xs) if xs else None
        tail = {e: len(seq[e]) - pos[e] for e in seq}
        times[d] = dict(lo=lo, hi=hi, span=span, unmatched=tail)
    return times


def main(db, plan_path, dev, out_path, it=2):
    dev, it = int(dev), int(it)
    c = sqlite3.connect(db)
    rec = json.load(open(plan_path))
    nodes = rec["s1"]["nodes"]
    times = spans(c, nodes, it)
    # the compute queue of `dev`: gaps and binding dependences
    lo = times[dev]["lo"]
    rows, prev_end = [], lo
    q = sorted((k for k, nd in enumerate(nodes) if ["compute", dev] in nd["res"]), key=lambda k: nodes[k]["order"])
    for k in q:
        sp = times[dev]["span"].get(k)
        if sp is None:
            continue
        start, end, names, _ = sp
        deps = []
        for p in nodes[k]["deps"]:
            res = nodes[p]["res"]
            if nodes[p]["kind"] == "nccl":
                pd = dev if ["compute", dev] in res else res[0][1]
            else:
                pd = res[0][1]
            ps = times[pd]["span"].get(p)
            if ps:
                deps.append((ps[1] - (times[pd]["lo"] - lo), p, nodes[p]["name"], pd))
        bind = max(deps) if deps else None
        rows.append(dict(node=k, name=nodes[k]["name"], start_us=(start - lo) / 1e3, end_us=(end - lo) / 1e3,
                         gap_us=(start - prev_end) / 1e3, s1_start_us=nodes[k]["start"] * 1e6,
                         bound_by=None if bind is None else dict(node=bind[1], name=bind[2], device=bind[3],
                                                                 end_us=(bind[0] - lo) / 1e3),
                         launches=len(names)))
        prev_end = max(prev_end, end)
    copyq = sorted((k for k, nd in enumerate(nodes) if ["copy", dev] in nd["res"]), key=lambda k: nodes[k]["order"])
    crows = []
    for k in copyq:
        sp = times[dev]["span"].get(k)
        if sp:
            crows.append(dict(node=k, name=nodes[k]["name"], start_us=(sp[0] - lo) / 1e3, end_us=(sp[1] - lo) / 1e3,
                              ops=len(sp[2]), s1_us=nodes[k]["dur"] * 1e6,
                              deps=[nodes[p]["name"] for p in nodes[k]["deps"]]))
    json.dump(dict(plan=rec["label"], device=dev, iteration=it, wall_us=(times[dev]["hi"] - lo) / 1e3,
                   unmatched={d: t["unmatched"] for d, t in times.items()}, compute=rows, copy=crows),
              open(out_path, "w"), indent=1)
    print(f"plan {rec['label']} device {dev} iteration {it}: wall {(times[dev]['hi'] - lo) / 1e3:.1f} us; "
          f"unmatched activities per device {[t['unmatched'] for t in times.values()]}")
    print("\ncopy queue: node | start - end us | CE ops | S1 us")
    for r in crows:
        print(f"  {r['name'][:44]:44s} {r['start_us']:8.1f} - {r['end_us']:8.1f} | {r['ops']:3d} | {r['s1_us']:6.1f}")
    print("\ncompute queue, gaps > 5 us: node | gap | start | bound by (device): its end | start - that end")
    for r in rows:
        if r["gap_us"] > 5:
            b = r["bound_by"]
            print(f"  {r['name'][:40]:40s} gap {r['gap_us']:7.1f} start {r['start_us']:8.1f} | "
                  + (f"{b['name'][:44]} ({b['device']}): {b['end_us']:8.1f} | {r['start_us'] - b['end_us']:6.1f}"
                     if b else "no dependence"))
    tot = sum(r["gap_us"] for r in rows if r["gap_us"] > 0)
    print(f"\nsum of gaps before compute-queue nodes: {tot:.1f} us; barrier after the last node: "
          f"{(times[dev]['hi'] - lo) / 1e3 - max(r['end_us'] for r in rows):.1f} us")


if __name__ == "__main__":
    main(*sys.argv[1:])
