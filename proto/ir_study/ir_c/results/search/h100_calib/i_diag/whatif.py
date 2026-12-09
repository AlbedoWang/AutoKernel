"""i_diag step 1: how much of the measured makespan do the measured node durations explain under S1's own scheduling?

S1's timeline (common/cost.schedule, re-implemented here on the plan JSON's nodes: in-order queues per resource -- the
compute stream and copy engine of every device and the copy source "copy_src" -- ordered by the node order key, and the
nodes' dependences; start = the latest finish of the predecessors) is replayed with each node's duration taken from S1
or from the measurement (idle_trace.spans, replay 2: first activity start to last activity end), per component:
attention, einsum, elementwise / rowwise, merge, CE.  The gap between the measured makespan (last node end, common clock
from the earliest iteration start) and the replay with every duration measured is what S1's scheduling does not see
(waits between nodes: flag / event latency, issue gaps; nothing of the plan running).  A second replay drops "copy_src"
(the harness does not queue copies by source; the measured CE durations carry the source sharing).
usage: python proto/ir_study/ir_c/results/search/h100_calib/i_diag/whatif.py TRACE.sqlite PLAN.json OUT.json"""
import json
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.idle_trace import spans


def comp(nd):
    if nd["kind"] in ("ce", "merge", "nccl"):
        return nd["kind"]
    op = nd["name"].split()[1]
    return next((k for k in ("attention", "einsum") if op.startswith(k)), "elementwise")


def replay(nodes, dur, copy_src=True):
    queues = defaultdict(list)
    for k, nd in enumerate(nodes):
        for r in nd["res"]:
            if copy_src or r[0] != "copy_src":
                queues[tuple(r)].append(k)
    preds = [set(nd["deps"]) for nd in nodes]
    for q in queues.values():
        q.sort(key=lambda k: nodes[k]["order"])
        for a, b in zip(q, q[1:]):
            preds[b].add(a)
    succ, left = defaultdict(list), [len(p) for p in preds]
    for k, ps in enumerate(preds):
        for p in ps:
            succ[p].append(k)
    ready, fin = [k for k, n in enumerate(left) if n == 0], {}
    while ready:
        k = ready.pop()
        fin[k] = max((fin[p] for p in preds[k]), default=0.0) + dur[k]
        for s in succ[k]:
            left[s] -= 1
            if left[s] == 0:
                ready.append(s)
    assert len(fin) == len(nodes)
    return max(fin.values())


def main(db, plan_path, out):
    rec = json.load(open(plan_path))
    nodes = rec["s1"]["nodes"]
    times = spans(sqlite3.connect(db), nodes, 2)
    t0 = min(tm["lo"] for tm in times.values())
    mdur, mend = {}, {}
    for d, tm in times.items():
        for k, sp in tm["span"].items():
            if sp is not None:
                mdur[k], mend[k] = (sp[1] - sp[0]) / 1e3, (sp[1] - t0) / 1e3
    s1 = {k: nd["dur"] * 1e6 for k, nd in enumerate(nodes)}
    meas = {k: mdur.get(k, s1[k]) for k in s1}
    comps = sorted({comp(nd) for nd in nodes})
    tot = defaultdict(lambda: [0.0, 0.0])
    for k, nd in enumerate(nodes):
        tot[comp(nd)][0] += s1[k]
        tot[comp(nd)][1] += meas[k]
    res = dict(measured_last_end_us=max(mend.values()), s1_makespan_us=rec["s1"]["makespan"] * 1e6,
               replay_s1=replay(nodes, s1), replay_measured=replay(nodes, meas),
               replay_measured_no_copy_src=replay(nodes, meas, copy_src=False),
               only={c: replay(nodes, {k: meas[k] if comp(nodes[k]) == c else s1[k] for k in s1}) for c in comps},
               all_but={c: replay(nodes, {k: s1[k] if comp(nodes[k]) == c else meas[k] for k in s1}) for c in comps},
               only_no_copy_src={c: replay(nodes, {k: meas[k] if comp(nodes[k]) == c else s1[k] for k in s1}, False)
                                 for c in comps},
               all_but_no_copy_src={c: replay(nodes, {k: s1[k] if comp(nodes[k]) == c else meas[k] for k in s1}, False)
                                    for c in comps},
               node_time_sums={c: dict(s1=v[0], measured=v[1]) for c, v in tot.items()})
    print(f"plan {rec['label']}: measured makespan (last node end) {res['measured_last_end_us']:.1f} us; S1 "
          f"{res['s1_makespan_us']:.1f} us (S1's schedule replayed here: {res['replay_s1']:.1f})")
    print(f"S1's schedule with every node's measured duration: {res['replay_measured']:.1f} us (without copy_src "
          f"{res['replay_measured_no_copy_src']:.1f}); not explained by node durations: "
          f"{res['measured_last_end_us'] - res['replay_measured']:.1f} us")
    print("per component: node time S1 -> measured (all devices, us) | S1 schedule with only this component measured | "
          "with all but this one measured | the same two without copy_src")
    for c in comps:
        print(f"  {c:12s} {tot[c][0]:9.1f} -> {tot[c][1]:9.1f} | {res['only'][c]:8.1f} | {res['all_but'][c]:8.1f} | "
              f"{res['only_no_copy_src'][c]:8.1f} | {res['all_but_no_copy_src'][c]:8.1f}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
