"""i_diag step 2: does the harness's flag signalling delay cross-device dependences (head-of-line blocking)?

execute.py signals a node's remote consumers from ONE signal stream per device: in the device's issue order (build:
the compute and copy queues interleaved by S1 start), the signal stream waits for the node's event, then writes the
consumers' flags.  A stream runs in order, so a node's flags go out only after every earlier-issued node with remote
consumers has finished, also one on the other queue.  The plan and S1 have no such coupling: a consumer may start when
its producer has finished.  From the measured node ends (idle_trace.spans, replay 2) this replays the issue order and
the signal stream: per remote dependence, the earliest time its flag can be written = max(the producer's end, the flag
time of the node signalled before it on that device); the delay = that - the producer's end.  And per consumer whose
binding predecessor (cpath.py) is a remote producer: its measured start against the producer's end and the flag time.
usage: python proto/ir_study/ir_c/results/search/h100_calib/i_diag/signal_hol.py TRACE.sqlite PLAN.json OUT.json"""
import json
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.idle_trace import spans


def issue_order(nodes, r):
    """execute.Executor.build's order of device r: (engine, node)"""
    where = {k: tuple(nd["res"][0])[::-1] for k, nd in enumerate(nodes) if nd["kind"] != "nccl"}
    q = {e: sorted((k for k, nd in enumerate(nodes) if [e, r] in nd["res"]), key=lambda k: nodes[k]["order"])
         for e in ("compute", "copy")}
    engine = {k: e for e in q for k in q[e]}
    pos, issued, order = {e: 0 for e in q}, set(), []
    while any(pos[e] < len(q[e]) for e in q):
        ready = []
        for e in q:
            if pos[e] < len(q[e]):
                k = q[e][pos[e]]
                if all(p in issued for p in nodes[k]["deps"] if where.get(p, (None,))[0] == r and engine[p] != e):
                    ready.append((nodes[k]["start"], nodes[k]["order"], e, k))
        _, _, e, k = min(ready)
        order.append((e, k))
        issued.add(k)
        pos[e] += 1
    return order, where


def main(db, plan_path, out):
    rec = json.load(open(plan_path))
    nodes = rec["s1"]["nodes"]
    times = spans(sqlite3.connect(db), nodes, 2)
    t0 = min(tm["lo"] for tm in times.values())
    start, end = {}, {}
    for d, tm in times.items():
        for k, sp in tm["span"].items():
            if sp is not None:
                start[k], end[k] = (sp[0] - t0) / 1e3, (sp[1] - t0) / 1e3
    flag, rows = {}, []
    for r in sorted(times):
        order, where = issue_order(nodes, r)
        consumers = defaultdict(set)
        for k, nd in enumerate(nodes):
            for p in nd["deps"]:
                if nd["kind"] != "nccl" and nodes[p]["kind"] != "nccl" and where[p][0] != where[k][0] \
                        and where[p][0] == r:
                    consumers[p].add(where[k][0])
        head = 0.0
        for e, k in order:
            if consumers.get(k) and k in end:
                head = max(head, end[k])
                flag[k] = head
    for k, nd in enumerate(nodes):
        for p in nd["deps"]:
            if p in flag and k in start and nodes[p]["res"][0][1] != nd["res"][0][1]:
                rows.append(dict(producer=nodes[p]["name"], consumer=nd["name"], producer_end=end[p], flag=flag[p],
                                 delay=flag[p] - end[p], consumer_start=start[k], after_flag=start[k] - flag[p]))
    rows.sort(key=lambda x: -x["delay"])
    tot = [x["delay"] for x in rows]
    print(f"plan {rec['label']}: {len(rows)} remote dependences; flag delayed by an earlier-signalled node (> 5 us): "
          f"{sum(d > 5 for d in tot)}; delay sum {sum(tot):.1f} us, max {max(tot, default=0):.1f} us")
    print("largest: producer -> consumer | producer end | flag time (signal stream) | delay | consumer start | start - flag")
    for x in rows[:15]:
        print(f"  {x['producer'][:38]:38s} -> {x['consumer'][:38]:38s} | {x['producer_end']:8.1f} | {x['flag']:8.1f} | "
              f"{x['delay']:7.1f} | {x['consumer_start']:8.1f} | {x['after_flag']:6.1f}")
    json.dump(dict(plan=rec["label"], deps=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
