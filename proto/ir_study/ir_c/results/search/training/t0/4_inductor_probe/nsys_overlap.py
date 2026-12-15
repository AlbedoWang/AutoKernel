"""T0.4 nsys overlap audit of probe.py --action profile traces (3 steps, NVTX "step k" with "fwd" / "bwd" inside, on
the main thread of each rank's process), extending h100_anchor/nsys_split.py's closed, mutually exclusive buckets
(imported, unchanged since ead924e: bucket(), exclusive(), union(), overlap()).
Phase of a GPU activity (kernel, memcpy, memset): the phase whose NVTX range contains the runtime call that launched
it (matched by correlation id, on any thread of the process -- the backward launches from autograd's thread); fwd =
the forward, bwd = recompute (full remat) + backward.  Per device, step and phase: the span from the phase's first
activity start to its last activity end, split exclusively (attention = FA3 kernels > GEMM + relayout > elementwise /
fused > unclassified > communication + sync, no work = idle; buckets sum to the span exactly); NCCL total = the union
of the NCCL kernels' intervals; NCCL exposed = that union minus its overlap with the union of compute kernels
(attention, GEMM + relayout, elementwise); overlap ratio = 1 - exposed / total.  Reported: the device whose steps are
longest (critical), the median over the 3 steps per phase, and every device's step spans.
Per layer (traces with probe.py's N1 ranges "L<k> fwd" / "L<k> bwd"): layer k's compute = the kernels on the compute
stream (the stream that runs the FA3 kernels) launched inside its range; FSDP's stream = the NCCL stream that runs
AllGather kernels but no ReduceScatter in the forward and ReduceScatter kernels in the backward (TP's stream runs both
in the forward, Ulysses' runs SendRecv); its forward all-gathers in order are W_0..W_{L-1}, its backward all-gathers and
reduce-scatters are matched to layers from the last one (the last is W_0 / dW_0).  Reported per layer and step: the
fraction of AG(W_{k+1}) overlapped by Fwd_k's compute, and of AG(W_{k-1}) and RS(dW_{k+1}) overlapped by Bwd_k's.
usage: PYTHONPATH=<repository root> python3 nsys_overlap.py TRACE.sqlite OUT.json   (any python with sqlite3)"""
import json
import sqlite3
import sys
from collections import defaultdict

from proto.ir_study.h100_anchor.nsys_split import bucket, exclusive, overlap, union

COMPUTE = ("attention", "gemm_relayout", "elementwise")


def main(db, out):
    c = sqlite3.connect(db)
    s = {i: v for i, v in c.execute("select id, value from StringIds")}
    tables = {t for t, in c.execute("select name from sqlite_master where type = 'table'")}
    act = [(a, b, d, s.get(n, "?"), corr, pid) for a, b, d, n, corr, pid in c.execute(
        "select start, end, deviceId, demangledName, correlationId, globalPid from CUPTI_ACTIVITY_KIND_KERNEL")]
    stream = {(pid, corr): st for corr, pid, st in c.execute(
        "select correlationId, globalPid, streamId from CUPTI_ACTIVITY_KIND_KERNEL")}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        act += [(a, b, d, "memcpy peer-to-peer" if k == 10 else "memcpy local", corr, pid) for a, b, d, k, corr, pid
                in c.execute("select start, end, deviceId, copyKind, correlationId, globalPid "
                             "from CUPTI_ACTIVITY_KIND_MEMCPY")]
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
        act += [(a, b, d, "memset", corr, pid) for a, b, d, corr, pid in c.execute(
            "select start, end, deviceId, correlationId, globalPid from CUPTI_ACTIVITY_KIND_MEMSET")]
    launch = {}
    for a, gtid, corr in c.execute("select start, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME"):
        launch[(gtid >> 24 << 24, corr)] = a
    ranges = defaultdict(list)                   # pid -> [(start, end, phase, step)]
    steps = defaultdict(list)
    layer_rng = defaultdict(list)                # pid -> [(start, end, "fwd" / "bwd", layer)]
    for a, b, txt, tid, gtid in c.execute("select start, end, text, textId, globalTid from NVTX_EVENTS "
                                          "where end is not null"):
        t = txt if txt is not None else s.get(tid)
        pid = gtid >> 24 << 24
        if t and t.startswith("step "):
            steps[pid].append((a, b, int(t.split()[1])))
        elif t in ("fwd", "bwd"):
            ranges[pid].append((a, b, t))
        elif t and t.startswith("L") and t.endswith((" fwd", " bwd")):
            layer_rng[pid].append((a, b, t.split()[1], int(t.split()[0][1:])))
    phase_of = {}
    for pid, rs in ranges.items():
        for a, b, t in rs:
            k = next(k for sa, sb, k in steps[pid] if sa <= a <= sb)
            phase_of.setdefault(pid, []).append((a, b, t, k))
    kind = {"memcpy peer-to-peer": "comm_sync", "memcpy local": "gemm_relayout", "memset": "comm_sync"}
    per = defaultdict(list)                      # (device, step, phase) -> [(start, end, bucket, name)]
    per_layer = defaultdict(list)                # (device, step, phase) -> [(start, end, bucket, name, stream, layer)]
    for a, b, d, n, corr, pid in act:
        t = launch.get((pid, corr))
        if t is None:
            continue
        hit = next(((ph, k) for sa, sb, ph, k in phase_of.get(pid, ()) if sa <= t <= sb), None)
        if hit:
            per[(d, hit[1], hit[0])].append((a, b, kind.get(n) or bucket(n), n))
            lay = next((k for sa, sb, ph, k in layer_rng.get(pid, ()) if ph == hit[0] and sa <= t <= sb), None)
            per_layer[(d, hit[1], hit[0])].append((a, b, kind.get(n) or bucket(n), n, stream.get((pid, corr)), lay))
    res = defaultdict(dict)
    for (d, k, ph), ev in per.items():
        lo, hi = min(a for a, _, _, _ in ev), max(b for _, b, _, _ in ev)
        part = exclusive([(a, b, kk) for a, b, kk, _ in ev], lo, hi)
        assert sum(part.values()) == hi - lo
        nccl = [(a, b) for a, b, _, n in ev if "nccl" in n.lower()]
        comp = [(a, b) for a, b, kk, _ in ev if kk in COMPUTE]
        tot = union(nccl)
        exp_ = tot - overlap(nccl, comp)
        row = {x: v * 1e-6 for x, v in part.items()}
        row.update(span=(hi - lo) * 1e-6, nccl_total=tot * 1e-6, nccl_exposed=exp_ * 1e-6,
                   overlap_ratio=(1 - exp_ / tot) if tot else None,
                   nccl_kernels=len(nccl), fa3_kernels=sorted({n for _, _, kk, n in ev if kk == "attention"}))
        res[d][f"{k}/{ph}"] = row
    spans = {d: sum(r["span"] for r in v.values()) for d, v in res.items()}
    crit = max(spans, key=spans.get)
    summ = {}
    for ph in ("fwd", "bwd"):
        rows = [res[crit][f"{k}/{ph}"] for k in range(3) if f"{k}/{ph}" in res[crit]]
        summ[ph] = {x: sorted(r[x] for r in rows)[len(rows) // 2] for x in rows[0]
                    if isinstance(rows[0][x], (int, float)) and rows[0][x] is not None}
        summ[ph]["fa3_kernels"] = rows[0]["fa3_kernels"]
    layers = layer_audit(per_layer) if any(layer_rng.values()) else None
    json.dump(dict(critical_device=crit, step_spans_ms={d: v * 1e-6 for d, v in spans.items()}, summary=summ,
                   devices=res, layers=layers), open(out, "w"), indent=1)
    if layers:
        print(f"per-layer FSDP overlap (fraction of the collective's time under the layer's compute; device "
              f"{crit}, median of 3 steps; min over devices in brackets); FSDP stream kernels per phase: "
              f"{layers['fsdp_kernels'].get(str(crit))}; errors {layers['errors'] or 'none'}")
        for k, r in layers["summary"].get(str(crit), {}).items():
            mins = layers["min_over_devices"][k]
            print(f"  layer {k}: " + ", ".join(f"{x} {v:.1%} [{mins[x]:.1%}]" for x, v in r.items() if v is not None))
    for ph, r in summ.items():
        print(f"{ph} (device {crit}, median of 3 steps): span {r['span']:.3f} ms = FA3 {r['attention']:.3f} + GEMM / "
              f"relayout {r['gemm_relayout']:.3f} + elementwise {r['elementwise']:.3f} + unclassified "
              f"{r['unclassified']:.3f} + comm / sync {r['comm_sync']:.3f} + idle {r['idle']:.3f}; NCCL total "
              f"{r['nccl_total']:.3f}, exposed {r['nccl_exposed']:.3f}, overlap "
              + (f"{r['overlap_ratio']:.1%}" if r.get('overlap_ratio') is not None else "n/a"))


def ncclkind(n):
    n = n.lower()
    return next((k for k, w in (("ag", "allgather"), ("rs", "reducescatter"), ("a2a", "sendrecv"), ("a2a", "alltoall"),
                                ("ar", "allreduce")) if w in n), "other")


def layer_audit(per_layer):
    """per device, step and layer: overlap fractions of FSDP's prefetch all-gathers / reduce-scatters (see module doc)"""
    out, fsdp_kernels, errors = defaultdict(lambda: defaultdict(list)), {}, {}
    devices = sorted({d for d, _, _ in per_layer})
    for d in devices:
        stepsd = sorted({k for dd, k, _ in per_layer if dd == d})
        for k in stepsd:
            fw, bw = per_layer.get((d, k, "fwd"), []), per_layer.get((d, k, "bwd"), [])
            comp_stream = max({st for *_, st, _ in fw}, key=lambda st: sum(1 for _, _, kk, _, s2, _ in fw
                                                                         if s2 == st and kk == "attention"))
            by_stream = defaultdict(lambda: defaultdict(list))
            for ph, ev in (("fwd", fw), ("bwd", bw)):
                for a, b, _, n, st, _ in ev:
                    if "nccl" in n.lower():
                        by_stream[st][(ph, ncclkind(n))].append((a, b))
            cand = [st for st, kk in by_stream.items() if kk.get(("fwd", "ag")) and not kk.get(("fwd", "rs"))
                    and kk.get(("bwd", "rs"))]
            if len(cand) != 1:
                errors[f"{d}/{k}"] = f"FSDP stream not unique: {cand}"
                continue
            f = by_stream[cand[0]]
            ag_f, ag_b, rs_b = (sorted(f[x]) for x in (("fwd", "ag"), ("bwd", "ag"), ("bwd", "rs")))
            fsdp_kernels[str(d)] = dict(fwd_ag=len(ag_f), bwd_ag=len(ag_b), bwd_rs=len(rs_b),
                                        other={f"{ph}/{x}": len(v) for (ph, x), v in f.items()
                                               if (ph, x) not in (("fwd", "ag"), ("bwd", "ag"), ("bwd", "rs"))})
            n_lay = 1 + max(lay for *_, lay in fw if lay is not None)
            comp = {(ph, lay): [(a, b) for a, b, kk, _, st, l2 in ev if st == comp_stream and l2 == lay
                                and kk in COMPUTE] for ph, ev in (("fwd", fw), ("bwd", bw)) for lay in range(n_lay)}
            ag_fwd = dict(enumerate(ag_f)) if len(ag_f) == n_lay else {}
            ag_bwd = {n_lay - 1 - j: iv for j, iv in enumerate(reversed(ag_b))}      # last one = W_0
            rs_bwd = {n_lay - 1 - j: iv for j, iv in enumerate(reversed(rs_b))}      # last one = dW_0

            def frac(iv, layer_comp):
                return overlap([iv], layer_comp) / (iv[1] - iv[0]) if iv and iv[1] > iv[0] else None
            for lay in range(n_lay):
                out[d][lay].append({"AG(W_k+1) under Fwd_k": frac(ag_fwd.get(lay + 1), comp[("fwd", lay)]),
                                    "AG(W_k-1) under Bwd_k": frac(ag_bwd.get(lay - 1), comp[("bwd", lay)]),
                                    "RS(dW_k+1) under Bwd_k": frac(rs_bwd.get(lay + 1), comp[("bwd", lay)])})
    summary = {}
    for d in devices:
        summary[str(d)] = {}
        for lay, rows in out[d].items():
            summary[str(d)][str(lay)] = {x: (sorted(v for r in rows if (v := r[x]) is not None)[
                len([1 for r in rows if r[x] is not None]) // 2] if any(r[x] is not None for r in rows) else None)
                for x in rows[0]}
    lays = sorted({lay for d in summary for lay in summary[d]})
    mins = {lay: {x: min((summary[d][lay][x] for d in summary if lay in summary[d]
                          and summary[d][lay][x] is not None), default=None)
                  for x in ("AG(W_k+1) under Fwd_k", "AG(W_k-1) under Bwd_k", "RS(dW_k+1) under Bwd_k")}
            for lay in lays}
    return dict(summary=summary, min_over_devices=mins, fsdp_kernels=fsdp_kernels, errors=errors,
                per_step={str(d): {str(k): v for k, v in out[d].items()} for d in devices})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
