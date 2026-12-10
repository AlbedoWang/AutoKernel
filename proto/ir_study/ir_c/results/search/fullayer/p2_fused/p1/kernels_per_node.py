"""P1 acceptance (c): the GPU work of every S1 compute node of several tasks (a fused group) in an nsys trace of
`execute.py --profile` (sqlite export): per device, the kernels / memcpys / memsets whose launching runtime call lies
inside the node's NVTX range ("node k") of the second eager iteration (the correlation of h100_anchor/nsys_split.py),
with their names.  Prints per distinct member sequence and device 0: the kernel count and names; and the totals over
all devices (kernels, memcpys, memsets of fused nodes).
usage: python kernels_per_node.py TRACE.sqlite PLAN.json OUT.json"""
import bisect
import json
import sqlite3
import sys
from collections import defaultdict


def main(db, plan_path, out_path):
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    rec = json.load(open(plan_path))
    nodes, tasks = rec["s1"]["nodes"], rec["plan"]["tasks"]
    fused = {k for k, nd in enumerate(nodes) if nd["kind"] == "compute" and len(nd["tasks"]) > 1}
    work = defaultdict(list)                     # (pid, correlationId) -> [(kind, name, ns)]
    dev_of_pid = {}
    for a, b, d, n, corr, pid in c.execute("select start, end, deviceId, demangledName, correlationId, globalPid "
                                           "from CUPTI_ACTIVITY_KIND_KERNEL"):
        work[(pid, corr)].append(("kernel", s.get(n, "?"), b - a))
        dev_of_pid.setdefault(pid, d)
    for a, b, corr, pid, kind in c.execute("select start, end, correlationId, globalPid, copyKind "
                                           "from CUPTI_ACTIVITY_KIND_MEMCPY"):
        work[(pid, corr)].append(("memcpy", f"copyKind {kind}", b - a))
    for a, b, corr, pid in c.execute("select start, end, correlationId, globalPid from CUPTI_ACTIVITY_KIND_MEMSET"):
        work[(pid, corr)].append(("memset", "memset", b - a))
    calls = defaultdict(list)
    for a, gtid, corr in c.execute("select start, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"):
        calls[gtid].append((a, corr))
    for v in calls.values():
        v.sort()
    ranges = defaultdict(list)
    for a, b, txt, tid, gtid in c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS "
                                          "where end is not null"):
        txt = txt if txt is not None else s.get(tid)
        if txt and txt.startswith("node ") and int(txt.split()[1]) in fused:
            ranges[(gtid, int(txt.split()[1]))].append((a, b))
    rows = []
    for (gtid, k), rs in sorted(ranges.items()):
        a, b = sorted(rs)[-1]                    # the second eager iteration
        pid = gtid >> 24 << 24
        lst = calls[gtid]
        got = [w for _, corr in lst[bisect.bisect_left(lst, (a, -1)):bisect.bisect_right(lst, (b, 1 << 62))]
               for w in work.get((pid, corr), [])]
        ops = [tasks[i]["op"] for i in nodes[k]["tasks"]]
        rows.append(dict(device=dev_of_pid.get(pid), node=k, ops=ops, iterations=len(rs),
                         kernels=[n for kind, n, _ in got if kind == "kernel"],
                         kernel_us=[ns * 1e-3 for kind, _, ns in got if kind == "kernel"],
                         memcpys=sum(1 for kind, _, _ in got if kind == "memcpy"),
                         memsets=sum(1 for kind, _, _ in got if kind == "memset"), s1_us=nodes[k]["dur"] * 1e6))
    json.dump(rows, open(out_path, "w"), indent=1)
    print(f"{rec['name']} (fused={rec.get('fused')}): {len(rows)} fused nodes traced on "
          f"{len({r['device'] for r in rows})} devices; totals: kernels {sum(len(r['kernels']) for r in rows)}, "
          f"memcpys {sum(r['memcpys'] for r in rows)}, memsets {sum(r['memsets'] for r in rows)}")
    seen = set()
    for r in sorted(rows, key=lambda r: (r["device"], r["node"])):
        key = tuple(r["ops"])
        if key in seen:
            continue
        seen.add(key)
        per_dev = sorted({len(x["kernels"]) for x in rows if tuple(x["ops"]) == key})
        print(f"  {len(r['ops'])} ops {r['ops'][0]}..{r['ops'][-1]}: kernels per launch {per_dev} (all devices); "
              f"device {r['device']}: {len(r['kernels'])} kernels {r['kernels']} "
              f"{[round(x, 1) for x in r['kernel_us']]} us (S1 {r['s1_us']:.1f} us), memcpys {r['memcpys']}, "
              f"memsets {r['memsets']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
