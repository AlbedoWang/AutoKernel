"""i_diag step 1: the critical path of one graph replay, measured and in S1, split by component.

Measured: every S1 node's start / end on its device (idle_trace.spans, replay 2, CUPTI's common clock).  Walking back
from the critical device's last node: a node's binding predecessor is, among its S1 dependences and the node before it
on the same queue of its device (compute queue; copy queue of its receiver), the one that ended last; the gap between
that end and the node's start is "wait" (issue / synchronization latency, nothing of the plan running for it).  S1: the
same walk on S1's own start / finish (its queues include the copy source, "copy_src", that measured copies do not have).
Each path is split by the class of its nodes (attention, einsum, elementwise / rowwise, merge, CE by tensor) and the
waits; a node's measured length counts from its first activity's start to its last's end.
usage: python proto/ir_study/ir_c/results/search/h100_calib/i_diag/cpath.py TRACE.sqlite PLAN.json DEVICE OUT.json"""
import json
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.idle_trace import spans


def cls(nd):
    if nd["kind"] == "ce":
        return "ce " + nd["name"].split()[1]
    if nd["kind"] != "compute":
        return nd["kind"]
    op = nd["name"].split()[1]
    for k in ("attention", "einsum", "elementwise", "rowwise"):
        if op.startswith(k):
            return k
    return "compute other"


def queues(nodes, key):
    """resource -> nodes in the order they run on it (measured: by the harness's issue order = S1's order key)"""
    q = defaultdict(list)
    for k, nd in enumerate(nodes):
        for r in nd["res"]:
            q[tuple(r)].append(k)
    return {r: sorted(ks, key=key) for r, ks in q.items()}


def walk(nodes, start, end, prev, last):
    path, k = [], last
    while k is not None:
        cands = [p for p in nodes[k]["deps"] if end.get(p) is not None] + [p for p in prev[k] if end.get(p) is not None]
        b = max(cands, key=lambda p: end[p]) if cands else None
        gap = start[k] - end[b] if b is not None else 0.0
        path.append((k, end[k] - start[k], max(gap, 0.0), b))
        k = b
    return path[::-1]


def summarize(nodes, path):
    by = defaultdict(float)
    for k, dur, gap, _ in path:
        by[cls(nodes[k])] += dur
        by["wait (gap before the node)"] += gap
    return dict(by)


def main(db, plan_path, dev, out):
    dev = int(dev)
    rec = json.load(open(plan_path))
    nodes = rec["s1"]["nodes"]
    times = spans(sqlite3.connect(db), nodes, 2)
    t0 = times[dev]["lo"]
    mstart, mend = {}, {}
    for d, tm in times.items():
        for k, sp in tm["span"].items():
            if sp is not None:
                mstart[k], mend[k] = (sp[0] - t0) / 1e3, (sp[1] - t0) / 1e3
    # measured queues: the harness issues each resource's nodes in S1's order; copy_src is S1's only
    mq = queues(nodes, lambda k: nodes[k]["order"])
    mprev = {k: [] for k in range(len(nodes))}
    for r, ks in mq.items():
        if r[0] == "copy_src":
            continue
        for a, b in zip(ks, ks[1:]):
            mprev[b].append(a)
    sq = queues(nodes, lambda k: nodes[k]["start"])
    sprev = {k: [] for k in range(len(nodes))}
    for r, ks in sq.items():
        for a, b in zip(ks, ks[1:]):
            sprev[b].append(a)
    sstart = {k: nd["start"] * 1e6 for k, nd in enumerate(nodes)}
    send = {k: nd["finish"] * 1e6 for k, nd in enumerate(nodes)}
    mine = [k for k, nd in enumerate(nodes) if any(r[1] == dev for r in nd["res"] if r[0] in ("compute", "copy"))]
    mlast = max((k for k in mine if k in mend), key=lambda k: mend[k])
    slast = max(mine, key=lambda k: send[k])
    mp, sp = walk(nodes, mstart, mend, mprev, mlast), walk(nodes, sstart, send, sprev, slast)
    ms, ss = summarize(nodes, mp), summarize(nodes, sp)
    wall = (times[dev]["hi"] - times[dev]["lo"]) / 1e3
    print(f"plan {rec['label']} device {dev}: measured wall {wall:.1f} us, last node ends {mend[mlast]:.1f} us "
          f"({nodes[mlast]['name']}); S1 makespan {rec['s1']['makespan'] * 1e6:.1f} us, last node {nodes[slast]['name']}")
    print("\ncritical path by component (us): component | measured | S1 | measured - S1")
    keys = sorted(set(ms) | set(ss), key=lambda c: -(ms.get(c, 0) - ss.get(c, 0)))
    for c in keys:
        print(f"  {c:40s} {ms.get(c, 0):8.1f} {ss.get(c, 0):8.1f} {ms.get(c, 0) - ss.get(c, 0):+8.1f}")
    print(f"  {'total':40s} {sum(ms.values()):8.1f} {sum(ss.values()):8.1f} {sum(ms.values()) - sum(ss.values()):+8.1f}")
    for name, p, st in (("measured", mp, mstart), ("S1", sp, sstart)):
        print(f"\n{name} path: node (device) | start | length | wait before | bound by")
        for k, dur, gap, b in p:
            devs = sorted({r[1] for r in nodes[k]["res"] if r[0] in ("compute", "copy")})
            print(f"  {nodes[k]['name'][:46]:46s} ({','.join(map(str, devs))}) {st[k]:8.1f} {dur:7.1f} {gap:7.1f} | "
                  f"{nodes[b]['name'][:40] if b is not None else '-'}")
    json.dump(dict(plan=rec["label"], device=dev, wall_us=wall, measured=ms, s1=ss,
                   measured_path=[(nodes[k]["name"], d, g) for k, d, g, _ in mp],
                   s1_path=[(nodes[k]["name"], d, g) for k, d, g, _ in sp]), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
