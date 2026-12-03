"""Fit the probe jsonl files of one run directory into a machine-JSON fragment; print fit quality
(ported from autokernel/v3/profile/hw_probe.py, same models and machine-JSON paths).
Model for every SM-driven mover: Little's law with a soft min,
    bw(n) = (peak^-p + (n / L)^-p)^(-1/p),   n = bytes in flight
          = min(grid, resident CTAs) x (bytes one CTA keeps in flight)
A CTA keeps c x (tile bytes x pipeline depth) in flight; c in (0, 1] is a per-(warps, elements per
thread, stages) codegen factor (Triton serializes some vector loads), fitted per config.
The CUDA probes' rules are in event_probe.py, mma_ring.py and cp_async.py.
Inputs: <run dir>/<probe>.jsonl and <probe>.command (run.sh writes both; the first line of .command, date, host,
settings and run.sh invocation, becomes the parameter's source note). The seed machine JSON supplies what no probe
measures: the residency limits gpu.max_ctas_sm / max_warps_sm of the in-flight model, and memories.hbm when the run
has no hbm_sweep (the cp.async cap is fitted on top of memories.hbm).
Output: a fragment holding only the fitted parameters at their machine-JSON paths, plus source[<dotted path>] = the
probe script and the exact command (date, host) of its run.
usage: python hw_probe.py <run dir> <seed machine json> <out fragment json>"""
import copy
import json
import math
import os
import statistics
import sys

import numpy as np


def load(d, probe):
    p = os.path.join(d, f"{probe}.jsonl")
    if not os.path.exists(p):
        return []
    rows = []
    for line in open(p):
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def softmin(peak, lin, p):
    return (peak ** -p + lin ** -p) ** (-1.0 / p)


def r2_log(pred, meas):
    a, b = np.log(np.asarray(pred)), np.log(np.asarray(meas))
    return 1 - np.sum((a - b) ** 2) / np.sum((b - b.mean()) ** 2)


def fit_curve(rows, sms, resident, depth_of=lambda r: 1):
    """rows: dicts with grid, warps, blk, GBs (and st). Returns peak, L, p, per-config c, R2 (fitted c), R2 (c=1).
    Config key: (warps, elements per thread, pipeline stages as requested, 0 = none)."""
    cfg = {}
    for r in rows:
        k = (r["warps"], r["blk"] // (32 * r["warps"]), r.get("st", 0))
        cfg.setdefault(k, []).append(r)
    bw = {k: np.array([x["GBs"] * 1e9 for x in v]) for k, v in cfg.items()}
    ctas = {k: np.array([min(x["grid"], sms * resident(x["warps"])) for x in v], float) for k, v in cfg.items()}
    tile = {k: np.array([x["blk"] * 2 * depth_of(x) for x in v], float) for k, v in cfg.items()}
    best = None
    for p in (2.0, 3.0, 4.0, 6.0, 8.0):
        for peak in np.linspace(max(b.max() for b in bw.values()) * 0.95, max(b.max() for b in bw.values()) * 1.15, 9):
            rate, err = {}, 0.0
            for k in cfg:
                cands = np.exp(np.linspace(np.log(1e8), np.log(1e11), 241))
                e = [np.sum((np.log(softmin(peak, ctas[k] * c, p)) - np.log(bw[k])) ** 2) for c in cands]
                i = int(np.argmin(e))
                rate[k], err = cands[i], err + e[i]
            if best is None or err < best[0]:
                best = (err, p, peak, rate)
    _, p, peak, rate = best
    # loaded latency from the configs that reach the highest rate per tile byte (taken as c = 1)
    per_byte = {k: rate[k] / tile[k][0] for k in cfg}
    L = 1.0 / max(per_byte.values())
    c = {k: min(1.0, rate[k] * L / tile[k][0]) for k in cfg}
    pred = np.concatenate([softmin(peak, ctas[k] * rate[k], p) for k in cfg])
    meas = np.concatenate([bw[k] for k in cfg])
    naive = np.concatenate([softmin(peak, ctas[k] * tile[k] / L, p) for k in cfg])
    return dict(peak=float(peak), latency=float(L), p=float(p), c={f"w{k[0]}_e{k[1]}_s{k[2]}": round(v, 3)
                                                                    for k, v in sorted(c.items())},
                r2=float(r2_log(pred, meas)), r2_naive=float(r2_log(naive, meas)), n=len(meas))


def fit_affine(xs, ts):
    """t = a + x / rate (least squares); returns a, rate"""
    A = np.vstack([np.ones(len(xs)), np.asarray(xs, float)]).T
    (a, b), *_ = np.linalg.lstsq(A, np.asarray(ts, float), rcond=None)
    return float(a), float(1.0 / b) if b > 0 else math.inf


def main():
    d, seed, out = sys.argv[1:4]
    m = json.load(open(seed))
    frag, src, report = {}, {}, {}

    def put(path, value, probe):
        """record a fitted parameter in the working machine (later fits read it) and in the fragment"""
        for tree in (m, frag):
            *head, last = path.split(".")
            node = tree
            for k in head:
                node = node.setdefault(k, {})
            node[last] = copy.deepcopy(value)
        with open(os.path.join(d, f"{probe}.command")) as f:
            src[path] = f"autokernel/probes/{probe}.py, fit hw_probe.py; {f.readline().strip()}"

    g = m["gpu"]

    def resident(w):
        return min(g["max_ctas_sm"], g["max_warps_sm"] // w)
    hb = load(d, "hbm_sweep")
    if hb:
        P = "hbm_sweep"
        dev = next(r for r in hb if r["probe"] == "device")
        sms = dev["sms"]
        put("gpu.sms", sms, P)
        put("gpu.l2_bytes", dev["l2"], P)
        put("gpu.hbm_bytes", dev["mem"], P)
        reads = [r for r in hb if r["probe"] == "hbm" and r["op"] == "read"]
        reads += [dict(r, warps=4) for r in hb if r["probe"] == "stages" and "GBs" in r]
        fr = fit_curve(reads, sms, resident, depth_of=lambda r: max(1, r.get("st", 0) - 1))
        put("memories.hbm", dict(peak=fr["peak"], latency=fr["latency"], p=fr["p"]), P)
        put("movers.hbm_ldst.curve", m["memories"]["hbm"], P)
        put("cta_concurrency", fr["c"], P)
        report["hbm_read"] = {k: v for k, v in fr.items() if k != "c"}
        wr = [r for r in hb if r["probe"] == "hbm" and r["op"] == "write"]
        if wr:
            fw = fit_curve(wr, sms, resident)
            put("memories.hbm_write", dict(peak=fw["peak"], latency=fw["latency"], p=fw["p"]), P)
            report["hbm_write"] = {k: v for k, v in fw.items() if k != "c"}
        l2 = [r for r in hb if r["probe"] == "l2" and r["ws_MB"] * 2**20 <= 0.6 * dev["l2"]]
        if l2:
            put("memories.l2.peak", max(r["GBs"] for r in l2) * 1e9, P)
            report["l2_peak_TBs"] = m["memories"]["l2"]["peak"] / 1e12
        lat = [r for r in hb if r["probe"] == "lat"]
        if lat:
            report["idle_latency_ns"] = {r["ws_MB"]: round(r["ns"], 1) for r in lat}
        la = [r for r in hb if r["probe"] == "launch"]
        if la:
            a, rate = fit_affine([r["grid"] for r in la], [r["graph_us"] * 1e-6 for r in la])
            put("gpu.launch.graph", max(a, min(r["graph_us"] for r in la) * 1e-6), P)
            put("gpu.launch.eager", float(np.median([r["eager_us"] for r in la if r["grid"] <= 1056])) * 1e-6, P)
            put("gpu.cta_rate", rate, P)
            report["launch"] = dict(graph_us=g["launch"]["graph"] * 1e6, eager_us=g["launch"]["eager"] * 1e6,
                                    cta_per_us=rate / 1e6)
    # ---- links: SM movers (Little's law per op), copy engine (fixed + bytes/peak)
    lk = load(d, "link_sweep")
    if lk:
        P = "link_sweep"
        sms = g["sms"]
        for op, mover in (("pull_read", "peer_ldst"), ("pull_copy", "peer_sm_copy"), ("push_copy", "peer_push")):
            uni = [dict(r, GBs=r["bytes"] / r["ms"] / 1e6) for r in lk if r["probe"] == "sm" and r["op"] == op
                   and r["dir"] == "uni"]
            bi = [r["bytes"] / r["ms"] / 1e6 for r in lk if r["probe"] == "sm" and r["op"] == op and r["dir"] == "bi"]
            if not uni:
                continue
            f = fit_curve(uni, sms, resident)
            duplex = 2 * max(bi) / max(x["GBs"] for x in uni) if bi else 1.0
            put(f"movers.{mover}.curve", dict(peak=f["peak"], latency=f["latency"], p=f["p"]), P)
            put(f"movers.{mover}.duplex", round(duplex, 3), P)
            report[f"link_{op}"] = {k: v for k, v in f.items() if k != "c"} | dict(duplex=duplex)
            if mover == "peer_ldst":
                put("memories.peer_hbm", m["movers"]["peer_ldst"]["curve"], P)
        lat = [r for r in lk if r["probe"] == "lat" and r["where"] == "peer"]
        if lat:
            report["peer_idle_latency_ns"] = min(r["ns"] for r in lat)
        for mode in ("graph", "eager"):
            ce = [r for r in lk if r["probe"] == "ce" and r["op"] == "ce_pull" and r["dir"] == "uni" and r["mode"] == mode]
            if ce:
                big = [r for r in ce if r["bytes"] >= (16 << 20)]
                peak = max(r["bytes"] / r["ms"] * 1e3 for r in big)
                a = float(np.median([r["ms"] * 1e-3 - r["bytes"] / peak for r in ce if r["bytes"] <= (1 << 20)]))
                if mode == "graph":
                    big_b = max(r["bytes"] for r in ce)
                    bi = [r for r in lk if r["probe"] == "ce" and r["op"] == "ce_pull" and r["dir"] == "bi"
                          and r["mode"] == "graph" and r["bytes"] == big_b]
                    uni_t = next(r["ms"] for r in ce if r["bytes"] == big_b)
                    duplex = 2 * uni_t / bi[0]["ms"] if bi else 1.97          # aggregate both-way / one-way
                    put("movers.peer_ce.curve.peak", peak, P)
                    put("movers.peer_ce.fixed", a, P)
                    put("movers.peer_ce.duplex", round(duplex, 3), P)
                    report["ce"] = dict(peak_GBs=peak / 1e9, fixed_us=a * 1e6, duplex=duplex)
                else:
                    put("gpu.launch.copy_eager", a, P)
                    report["ce_eager_fixed_us"] = a * 1e6
    # ---- syncs, NCCL (measured tables), stream-event hop
    sy = load(d, "sync_lat")
    if sy:
        P = "sync_lat"
        report["sync_errors"] = [r for r in sy if "error" in r]
        pp = {r["mode"]: r["oneway_us"] * 1e-6 for r in sy if r["probe"] == "pingpong" and "oneway_us" in r}
        mo = [r["oneway_us"] * 1e-6 for r in sy if r["probe"] == "memop" and "oneway_us" in r]
        kb = {r["mode"]: r["us"] * 1e-6 for r in sy if r["probe"] == "kbar" and "us" in r}
        hop = [r["hop_us"] * 1e-6 for r in sy if r["probe"] == "hop"]
        if "atomic" in pp:
            put("syncs.flag_poll.latency", pp["atomic"], P)
            put("syncs.cta_barrier.latency", 2 * pp["atomic"], P)
        if "plain" in pp:
            put("syncs.lamport.latency", pp["plain"], P)
        if mo:
            put("syncs.memop.latency", float(np.median(mo)), P)
        if "graph" in kb:
            put("syncs.barrier_kernel.latency", kb["graph"], P)
            put("gpu.launch.barrier_eager", kb.get("eager", kb["graph"]), P)
        if hop:
            put("gpu.launch.event_hop", max(0.0, float(np.median(hop))), P)
            put("syncs.stream_event.latency", g["launch"]["event_hop"], P)
        for op in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all"):
            for mode in ("graph", "eager"):
                tab = sorted((r["bytes"], r["us"] * 1e-6) for r in sy if r["probe"] == "nccl" and r["op"] == op
                             and r.get("mode") == mode and "us" in r)
                if not tab:
                    continue
                if mode == "graph":
                    put(f"movers.nccl_{op}.table", [list(x) for x in tab], P)
                    put(f"movers.nccl_{op}.fixed", tab[0][1], P)
                    put(f"movers.nccl_{op}.curve.peak", tab[-1][0] / tab[-1][1], P)
                else:
                    # first call is a warm-up outlier
                    put(f"gpu.launch.nccl_eager_{op}", float(np.median([t for _, t in tab[:8]])), P)
        report["sync"] = dict(flag_oneway_us=pp.get("atomic", 0) * 1e6, lamport_oneway_us=pp.get("plain", 0) * 1e6,
                              memop_oneway_us=float(np.median(mo)) * 1e6 if mo else None,
                              kbar_graph_us=kb.get("graph", 0) * 1e6, kbar_eager_us=kb.get("eager", 0) * 1e6)
    ct = load(d, "contention")
    if ct:
        cmap = {}
        for r in ct:
            if r["probe"] == "contention":
                cmap[f"{r['victim']}|{r['interferer']}"] = round(r["gamma_victim"], 3)
                cmap.setdefault(f"{r['interferer']}|{r['victim']}", round(r["gamma_interferer"], 3))
        put("contention", cmap, "contention")
        report["contention_n"] = len(cmap)
    # ---- task-runtime events: mean of the fit counts, the held-out count reported
    ev = [r for r in load(d, "event_probe") if r["kind"] in (0, 1)]
    if ev:
        def ns(kind, mode, count):
            return next(r["median"] for r in ev if r["kind"] == kind and r["mode"] == mode and r["count"] == count)
        fit = sorted({r["count"] for r in ev if not r["holdout"]})
        held = sorted({r["count"] for r in ev if r["holdout"]})
        hop = statistics.mean(ns(0, 0, c) for c in fit)
        disp = statistics.mean(ns(1, 1, c) - ns(1, 0, c) for c in fit)
        put("syncs.event_hop.latency", hop * 1e-9, "event_probe")
        put("syncs.task_dispatch.latency", disp * 1e-9, "event_probe")
        report["event"] = dict(fit_counts=fit, event_hop_ns=hop, task_dispatch_ns=disp,
                               holdout={c: dict(event_hop_ns=ns(0, 0, c), task_dispatch_ns=ns(1, 1, c) - ns(1, 0, c))
                                        for c in held})
    # ---- HMMA chain: 32-CTA rows
    mr = load(d, "mma_ring")
    if mr:
        at32 = {r["independent_accumulators"]: r for r in mr if r["ctas"] == 32}
        latency = at32[1]["median_us"] * 1e-6 / at32[1]["instructions_per_warp"]
        chains = min(at32, key=lambda c: (at32[c]["median_us"], c))
        put("gpu.compute.mma_sync_latency", latency, "mma_ring")
        put("gpu.compute.mma_sync_chains", chains, "mma_ring")
        report["mma_ring"] = dict(latency_ns=latency * 1e9, chains=chains,
                                  median_us={f"{r['ctas']}x{r['independent_accumulators']}": r["median_us"] for r in mr})
    # ---- cp.async per-SM cap on top of the hbm curve: 32-request rows, 16/64/132 CTAs fit, 32 held out
    ca = load(d, "cp_async")
    if ca:
        hbm, sms = m["memories"]["hbm"], g["sms"]

        def bandwidth(active, per_sm):
            p = hbm["p"]
            return (hbm["peak"] ** -p + (min(active, sms) * per_sm) ** -p) ** (-1 / p)
        rich = [r for r in ca if r["path"] == "cp.async.cg" and r["requests_per_worker"] == 32]
        training = [r for r in rich if r["ctas"] in (16, 64, 132)]
        per_sm_gbs = min(range(10, 200), key=lambda gbs: sum(
            math.log(bandwidth(r["ctas"], gbs * 1e9) / (r["bandwidth_gbs"] * 1e9)) ** 2 for r in training))
        put("movers.hbm_cp_async_per_sm.curve", dict(peak=per_sm_gbs * 1e9, latency=hbm["latency"], p=hbm["p"]),
            "cp_async")
        report["cp_async"] = dict(per_sm_gbs=per_sm_gbs, rows=[
            dict(ctas=r["ctas"], holdout=r["ctas"] not in (16, 64, 132), measured_gbs=r["bandwidth_gbs"],
                 cap_gbs=bandwidth(r["ctas"], per_sm_gbs * 1e9) / 1e9) for r in rich])
    frag["source"] = src
    with open(out, "w") as f:
        json.dump(frag, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
