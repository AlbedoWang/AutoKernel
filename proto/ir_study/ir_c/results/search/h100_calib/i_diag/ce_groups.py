"""i_diag step 3: the copy-engine moves of a plan, measured (nsys, one graph replay) against S1.

Every peer-to-peer memcpy of the replay is labelled with its S1 CE node (idle_trace.spans: the device's copy queue in S1's
order, as many copies per node as it issued in the eager NVTX range).  Per copy: source / receiver (CUPTI's src / dst
device), bytes, measured start / end relative to the receiver's iteration start, S1's start / finish and duration of the
node (S1's duration = the peer_ce_2d price of the move alone; contention appears in S1 as queueing on ("copy", dst) and
("copy_src", src)), the copies the harness issued for it (execute's ce_log: row bytes x rows), and the concurrency while
it ran: time-weighted mean number of other copies active anywhere, of them pulling from the same source, and of them
into the same receiver; and the fraction of it during which the source / the receiver ran a kernel (nsys_split.kclass:
attention, gemm, merge, other), i.e. how much of the copy shared HBM with compute.  Effective bandwidth = bytes / measured duration, against the contiguous peer_ce_2d row at those
bytes (the single-copy price) and against fan.json's "k receivers pulling one source at once" at the observed sharing.
Per source and phase: the source's outgoing bytes over the union of its busy time (aggregate source bandwidth).
usage: python proto/ir_study/ir_c/results/search/h100_calib/i_diag/ce_groups.py TRACE.sqlite PLAN.json PROFILE_RUNS.jsonl
       LABEL CRITICAL_DEVICE PEER_CE_2D.jsonl FAN.json OUT.json [TOP]"""
import bisect
import json
import math
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.idle_trace import spans
from proto.ir_study.h100_anchor.nsys_split import kclass


def loglog(pts, x):
    xs = [a for a, _ in pts]
    i = min(max(bisect.bisect_left(xs, x), 1), len(xs) - 1)
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    a = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return math.exp((1 - a) * math.log(y0) + a * math.log(y1))


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def main(db, plan_path, runs, label, crit, table, fan_path, out, top=3):
    crit, top = int(crit), int(top)
    rec = json.load(open(plan_path))
    nodes, groups = rec["s1"]["nodes"], rec["s1"]["groups"]
    run = next(json.loads(ln) for ln in open(runs) if json.loads(ln)["label"] == label)
    times = spans(sqlite3.connect(db), nodes, 2)
    contig = sorted((r["bytes"], r["us"]) for r in map(json.loads, (ln for ln in open(table) if ln.startswith("{")))
                    if r["row_bytes"] == 0)
    fan = defaultdict(dict)
    for r in json.load(open(fan_path))["rows"]:
        fan[(r["mode"], r["bytes"])][r["k"]] = r["us"]
    group_of = {}
    for gi, g in enumerate(groups):
        for t in g["moves"]:
            group_of[t] = gi
    con = sqlite3.connect(db)
    names = {i: v for i, v in con.execute("select id, value from StringIds")}
    kern = defaultdict(list)                         # device -> [(start, end, class)] of the replay's kernels
    lo_all, hi_all = min(tm["lo"] for tm in times.values()), max(tm["hi"] for tm in times.values())
    for a, b, d, n in con.execute("select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
        if lo_all <= a <= hi_all and kclass(names.get(n, "?")) != "barrier":
            kern[d].append((a, b, kclass(names.get(n, "?"))))
    copies = []                                      # every P2P memcpy of the replay, labelled
    for d, tm in times.items():
        lo = tm["lo"]
        for k, sp in tm["span"].items():
            if sp is None or nodes[k]["kind"] != "ce":
                continue
            ops = [x for x in sp[3] if x[5] == "copy"]
            for x in ops:
                sd, dd, nb = x[7]
                copies.append(dict(node=k, name=nodes[k]["name"], group=group_of[nodes[k]["tasks"][0]], src=sd, dst=dd,
                                   bytes=nb, t0=x[0], t1=x[1], start_us=(x[0] - lo) / 1e3, end_us=(x[1] - lo) / 1e3,
                                   s1_start_us=nodes[k]["start"] * 1e6, s1_finish_us=nodes[k]["finish"] * 1e6,
                                   s1_dur_us=nodes[k]["dur"] * 1e6, n_ops=len(ops)))
    for c in copies:
        dur = c["t1"] - c["t0"]
        others = [o for o in copies if o is not c]
        w = lambda pred: sum(overlap(c["t0"], c["t1"], o["t0"], o["t1"]) for o in others if pred(o)) / dur  # noqa
        for side in ("src", "dst"):
            ov = defaultdict(float)
            for a, b, kc in kern[c[side]]:
                ov[kc] += overlap(c["t0"], c["t1"], a, b)
            c[f"kernels_on_{side}"] = {k: v / dur for k, v in ov.items()}
        c.update(dur_us=dur / 1e3, gbps=c["bytes"] / dur, any_active=w(lambda o: True),
                 same_src=w(lambda o: o["src"] == c["src"]), same_dst=w(lambda o: o["dst"] == c["dst"]),
                 table_us=loglog(contig, c["bytes"]))
        k = max(1, min(7, round(1 + c["same_src"])))
        near = min({b for _, b in fan}, key=lambda b: abs(math.log(b / c["bytes"])))
        c["fan_k"], c["fan_us"] = k, fan[("into_one_source", near)][k] * c["bytes"] / near
    log = {}
    for d, lst in enumerate(run["ce_log_per_rank"]):
        for node, task, src, wb, h in lst:
            log.setdefault((d, node), []).append((wb, h))
    # per S1 group: measured into every receiver; the top groups by their copy into the critical device
    per_group = defaultdict(list)
    for c in copies:
        per_group[c["group"]].append(c)
    into_crit = sorted((c for c in copies if c["dst"] == crit), key=lambda c: -c["dur_us"])
    print(f"plan {label}: {len(copies)} P2P copies in replay 2; into device {crit}: {len(into_crit)}, measured busy "
          f"{sum(c['dur_us'] for c in into_crit):.1f} us vs S1 {sum(c['s1_dur_us'] for c in into_crit):.1f} us")
    print("\nper tensor into the critical device: copies | measured us (sum) | S1 us (sum) | measured / S1 | mean other "
          "copies on the same source")
    by_t = defaultdict(list)
    for c in into_crit:
        by_t[c["name"].split()[1]].append(c)
    for t, cs in sorted(by_t.items(), key=lambda kv: -sum(c["dur_us"] for c in kv[1])):
        m, s = sum(c["dur_us"] for c in cs), sum(c["s1_dur_us"] for c in cs)
        print(f"  {t:32s} {len(cs):3d} | {m:8.1f} | {s:8.1f} | {m / s:5.2f} | "
              f"{sum(c['same_src'] for c in cs) / len(cs):.2f}")
    chosen = []
    for c in into_crit:
        if c["group"] not in chosen:
            chosen.append(c["group"])
        if len(chosen) == top:
            break
    rows = []
    for gi in chosen:
        g = groups[gi]
        print(f"\ngroup {gi}: {g['tensor']} {g['kind']} step {g['step']} -> {g['chosen']}; S1 ce_into per receiver (us): "
              + ", ".join(f"{d}: {v * 1e6:.1f}" for d, v in sorted(g["ce_into"].items(), key=lambda kv: int(kv[0]))))
        print("  src->dst | bytes | issued copies (row bytes x rows) | measured start-end (dur) us | S1 start-finish (dur) "
              "us | GB/s | table us | fan k / us | other copies active: any / same src / same dst")
        for c in sorted(per_group[gi], key=lambda c: c["dst"]):
            iss = log.get((c["dst"], c["node"]), [])
            print(f"  {c['src']}->{c['dst']} | {c['bytes'] >> 10} KiB | {iss} | {c['start_us']:.1f}-{c['end_us']:.1f} "
                  f"({c['dur_us']:.1f}) | {c['s1_start_us']:.1f}-{c['s1_finish_us']:.1f} ({c['s1_dur_us']:.1f}) | "
                  f"{c['gbps']:.0f} | {c['table_us']:.1f} | {c['fan_k']} / {c['fan_us']:.1f} | {c['any_active']:.2f} / "
                  f"{c['same_src']:.2f} / {c['same_dst']:.2f}")
            rows.append(dict({k: v for k, v in c.items() if k not in ("t0", "t1")}, issued=iss))
    print("\nlarge copies (>= 16 MiB), all devices: measured / table duration by the share of the copy with a kernel "
          "running on the source and on the receiver, and by other copies on the same source")
    big = [c for c in copies if c["bytes"] >= 16 << 20]
    for name, f in (("no other copy on the same source (< 0.1)", lambda c: c["same_src"] < 0.1),
                    ("other copies on the same source (>= 0.1)", lambda c: c["same_src"] >= 0.1)):
        sub = [c for c in big if f(c)]
        for lab, g in (("source and receiver both computing >= 80% of it", lambda c: sum(c["kernels_on_src"].values())
                        >= 0.8 and sum(c["kernels_on_dst"].values()) >= 0.8),
                       ("either side computing < 80%", lambda c: not (sum(c["kernels_on_src"].values()) >= 0.8 and
                                                                     sum(c["kernels_on_dst"].values()) >= 0.8))):
            ss = sorted(c["dur_us"] / c["table_us"] for c in sub if g(c))
            if ss:
                print(f"  {name}, {lab}: n {len(ss)}, measured / table median {ss[len(ss) // 2]:.2f}, min {ss[0]:.2f}, "
                      f"max {ss[-1]:.2f}")
    # aggregate per source over the replay: outgoing bytes over the union of its busy intervals
    print("\nper source over the replay: copies out | MiB out | busy us (union) | aggregate GB/s | the contiguous table's "
          "GB/s at the mean copy size")
    src_rows = {}
    for s in sorted({c["src"] for c in copies}):
        cs = sorted((c for c in copies if c["src"] == s), key=lambda c: c["t0"])
        busy, cur = 0, None
        for c in cs:
            if cur is None or c["t0"] > cur[1]:
                if cur:
                    busy += cur[1] - cur[0]
                cur = [c["t0"], c["t1"]]
            else:
                cur[1] = max(cur[1], c["t1"])
        busy += cur[1] - cur[0]
        nb = sum(c["bytes"] for c in cs)
        mean = nb / len(cs)
        src_rows[s] = dict(copies=len(cs), bytes=nb, busy_us=busy / 1e3, gbps=nb / busy, table_gbps=mean / (loglog(
            contig, mean) * 1e3))
        print(f"  {s}: {len(cs)} | {nb / 2**20:.0f} | {busy / 1e3:.1f} | {nb / busy:.0f} | {src_rows[s]['table_gbps']:.0f}")
    json.dump(dict(plan=label, critical=crit, copies=[{k: v for k, v in c.items() if k not in ("t0", "t1")}
                                                       for c in copies], top_groups=chosen, top_rows=rows,
                   sources=src_rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
