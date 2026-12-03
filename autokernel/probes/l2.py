"""L2 capacity / TMA bandwidth / loop-floor / L2-prefetch probes (kernels in l2.cu) and their fit, on GPU 0.

  reread    usable L2. A persistent grid (2 CTAs x 512 threads per SM, ld.global.cg.v4) re-reads one buffer of W bytes
            (W = rows x the grid's 16-byte vectors), >= 2 GiB per timed launch after one warm pass, for W from 2 MiB to
            ~260 MiB, slices fixed per CTA (rotate 0) or moved to another CTA every pass (rotate 1).
            Fit: plateau = median bandwidth of 8 MiB <= W <= 32 MiB; the edge = the largest W (linear interpolation) whose
            bandwidth is still >= 0.9 x plateau; gpu.l2_usable_frac = edge / l2_bytes (the smaller of the two
            variants). Also fitted: C in the cost model's own form hit(W) = min(1, C / W), with hit derived from
            1 / bw = hit / bw_l2 + (1 - hit) / bw_hbm (bw_hbm = the largest W's bandwidth).
  tma       sm90 l2_tma_bw: bulk copies L2 -> shared memory from an L2-resident 16 MiB buffer, one issuing thread per
            CTA, {1, 2, 4} CTAs per SM, chunk {8, 16, 32} KiB (+64 KiB plain bulk), {2, 4} stages, plain cp.async.bulk and
            the 2-D tensor form (128-byte swizzled 64 x rows bf16 box). Fit: highest median B/s over tensor configs.
  ring      gpu.iter_latency: TMA producer / consumer handoff (l2.cu ring_k), depth {1, 2, 4, 8} x chunk
            {1, 4, 16, 32} KiB, one CTA on every SM (and one CTA alone). Seconds per iteration = CTA globaltimer delta /
            iterations (median over CTAs). Fit: the floor, the lowest per-iteration time over depths at 1 KiB with
            all SMs busy (depth 1 = the full round trip is reported in detail.ring).
  sync      cooperative-loop floor (l2.cu sync_k), 128 / 256 threads, all SMs / one CTA. Reported, not fitted.
  prefetch  movers.hbm_l2_prefetch. The runtime kernel (ak_l2_prefetch.cu launch shape) on a cold buffer of S bytes,
            S from 256 KiB (frag.PREFETCH_MIN_BYTES) to 48 MiB. Every timed sequence is stream ordered, CUDA-event
            timed, behind a 0.5 ms GPU delay kernel (no host launch gap inside it). prefetch.global.L2 retires before
            its data lands, so the probe asks when the data is in L2: flush (read 256 MiB), [pf](S), then a reader
            whose threads first spin D us in-kernel and then read the S bytes, D in 0 .. 48 us; t_cold / t_warm are
            the same reader on a flushed / just-read buffer; t_empty an empty kernel. hit(D) = (t_cold - t_read(D)) /
            (t_cold - t_warm), reported per size with its saturation hit_inf. Control t_xwarm: the buffer read once by
            a reader whose CTAs take other CTAs' slices (every line last touched from another SM), then the reader:
            hit_xwarm is the hit of a fully L2-resident buffer that the reading SMs did not bring in themselves. Curve fit in the consumer's form
            (search/prefetch.py mover.time(S) = S / bw(S), price/hw.BWCurve with inflight = S) on the prefetch
            kernel's duration t_pf - t_empty, S <= 0.8 x l2_bytes.
  pf_variant  reported: prefetch.global.L2::evict_last per line and cp.async.bulk.prefetch.L2 per 4 KiB, same sizes,
            read after a 0 / 16 us spin (compare with the runtime kernel's hit).
  overhead  k empty kernels between one event pair, k in 1 .. 16 (per-kernel boundary vs event-pair cost).
  pf_grid   the same instruction from a fixed grid over a cold 32 MiB buffer, {8 .. 2112} CTAs x 128 threads (the
            CTA-count sweep of the existing movers). Reported.
usage: python l2.py run <l2.so> <out_dir> [--reps N]      (measures, writes l2_raw.jsonl, then fits)
       python l2.py fit <out_dir>                         (fits l2_raw.jsonl into l2_fit.json)"""
import argparse
import ctypes
import json
import math
import os
from statistics import median, stdev

import torch

MiB = 1 << 20
TMA_SRC = 16 * MiB
FLUSH = 256 * MiB
REREAD_ROWS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 28, 30, 32,
               40, 48, 64, 128)
PF_SIZES = tuple(s * 1024 for s in (256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 40960, 49152))
PF_GRIDS = (8, 16, 33, 66, 132, 264, 528, 1056, 2112)
PF_SPIN_US = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)


class Probe:
    def __init__(self, so):
        torch.cuda.set_device(0)
        self.props = torch.cuda.get_device_properties(0)
        self.sms = self.props.multi_processor_count
        lib = self.lib = ctypes.CDLL(so)
        u, p, i, L = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_long
        lib.reread_run.argtypes = [p, i, i, i, i, i, p, u]
        lib.read_run.argtypes = [p, L, ctypes.c_uint64, i, i, i, p, u]
        lib.tma_bw_run.argtypes = [i, p, L, i, i, i, i, p, u]
        lib.ring_run.argtypes = [p, L, i, i, i, i, p, p, u]
        lib.sync_run.argtypes = [p, L, i, i, i, p, p, u]
        lib.pf_run.argtypes = [p, ctypes.c_uint64, u]
        lib.pf_grid_run.argtypes = [p, ctypes.c_uint64, i, u]
        lib.pf_variant_run.argtypes = [i, p, ctypes.c_uint64, u]
        lib.empty_run.argtypes = [u]
        lib.delay_run.argtypes = [ctypes.c_uint64, u]
        self.sink = torch.zeros(1 << 16, dtype=torch.int32, device="cuda").data_ptr()
        self.stream = torch.cuda.current_stream().cuda_stream
        self.flush_buf = torch.ones(FLUSH // 4, dtype=torch.int32, device="cuda")
        self.clk = torch.zeros(4 * self.sms, 4, dtype=torch.int64, device="cuda")

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA error {rc}")

    def read(self, ptr, nbytes, spin_ns=0, shift=0):
        self.check(self.lib.read_run(ptr, nbytes, spin_ns, shift, 4 * self.sms, 512, self.sink, self.stream))

    def flush(self):
        self.read(self.flush_buf.data_ptr(), FLUSH)

    def timed(self, *steps):
        """runs the steps in stream order with an event before the first and after each; returns ms per step.
        A 0.5 ms GPU-side delay kernel runs first, so every step is already queued when the GPU reaches it."""
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(steps) + 1)]
        self.check(self.lib.delay_run(500_000, self.stream))
        events[0].record()
        for step, ev in zip(steps, events[1:]):
            step()
            ev.record()
        torch.cuda.synchronize()
        return [a.elapsed_time(b) for a, b in zip(events, events[1:])]

    def span(self, *steps):
        """ms of the steps run back to back between one pair of events (after the same GPU delay)"""
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        self.check(self.lib.delay_run(500_000, self.stream))
        start.record()
        for step in steps:
            step()
        stop.record()
        torch.cuda.synchronize()
        return start.elapsed_time(stop)

    def cta_seconds(self, blocks):
        c = self.clk[:blocks].cpu()
        return [float(x) * 1e-9 for x in (c[:, 3] - c[:, 2])], [float(x) for x in (c[:, 1] - c[:, 0])]


def stats(xs):
    return dict(median=median(xs), min=min(xs), max=max(xs), cv=stdev(xs) / median(xs) if len(xs) > 1 else 0.0)


def run(so, out_dir, reps):
    pr = Probe(so)
    sms, lib, sink, stream = pr.sms, pr.lib, pr.sink, pr.stream
    os.makedirs(out_dir, exist_ok=True)
    raw = open(os.path.join(out_dir, "l2_raw.jsonl"), "w")

    def emit(**row):
        raw.write(json.dumps(row) + "\n")
        raw.flush()
        print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)

    emit(probe="device", name=pr.props.name, sms=sms, l2_bytes=pr.props.L2_cache_size, torch=torch.__version__,
         cuda=torch.version.cuda, reps=reps)
    pool = torch.ones(300 * MiB // 4, dtype=torch.int32, device="cuda")
    base = pool.data_ptr()

    # ---- usable L2
    blocks, threads = 2 * sms, 512
    row_bytes = blocks * threads * 16
    for rows in REREAD_ROWS:
        w = rows * row_bytes
        passes = max(8, 8 * math.ceil((2 << 30) / w / 8))
        for rotate in (0, 1):
            pr.check(lib.reread_run(base, rows, 8, rotate, blocks, threads, sink, stream))      # warm
            ms = [pr.timed(lambda: pr.check(lib.reread_run(base, rows, passes, rotate, blocks, threads, sink,
                                                            stream)))[0] for _ in range(reps)]
            bw = [w * passes / (t * 1e-3) for t in ms]
            emit(probe="reread", rotate=rotate, bytes=w, rows=rows, passes=passes, blocks=blocks, threads=threads,
                 samples_ms=ms, bw=stats(bw))

    # ---- TMA L2 -> shared bandwidth
    for tensor in (0, 1):
        for per_sm in (1, 2, 4):
            for chunk in (8192, 16384, 32768) + ((65536,) if not tensor else ()):
                for stages in (2, 4):
                    if stages * chunk * per_sm > 200 * 1024:
                        continue
                    g = sms * per_sm
                    iters = 256

                    def launch(it=None):
                        pr.check(lib.tma_bw_run(tensor, base, TMA_SRC, chunk, stages, it or iters, g,
                                                pr.clk.data_ptr(), stream))
                    pr.read(base, TMA_SRC)                                   # source L2-resident
                    launch()
                    t = pr.timed(launch)[0]
                    iters = max(256, int(iters * 20.0 / t))                   # ~20 ms per launch
                    ms = [pr.timed(launch)[0] for _ in range(reps)]
                    bw = [g * iters * chunk / (x * 1e-3) for x in ms]
                    emit(probe="tma", tensor=tensor, ctas_per_sm=per_sm, chunk=chunk, stages=stages, iters=iters,
                         samples_ms=ms, bw=stats(bw))

    # ---- loop floors
    for g in (sms, 1):
        for depth in (1, 2, 4, 8):
            for chunk in (1024, 4096, 16384, 32768):
                if depth * chunk > 200 * 1024:
                    continue
                iters = 20000
                pr.read(base, TMA_SRC)
                per_iter = []
                for _ in range(reps):
                    pr.check(lib.ring_run(base, TMA_SRC, chunk, depth, iters, g, sink, pr.clk.data_ptr(), stream))
                    torch.cuda.synchronize()
                    secs, _ = pr.cta_seconds(g)
                    per_iter.append(median(secs) / iters)
                emit(probe="ring", ctas=g, depth=depth, chunk=chunk, iters=iters, samples_s=per_iter,
                     per_iter=stats(per_iter))
        for threads in (128, 256):
            iters = 20000
            per_iter = []
            for _ in range(reps):
                pr.check(lib.sync_run(base, TMA_SRC, iters, g, threads, sink, pr.clk.data_ptr(), stream))
                torch.cuda.synchronize()
                secs, _ = pr.cta_seconds(g)
                per_iter.append(median(secs) / iters)
            emit(probe="sync", ctas=g, threads=threads, iters=iters, samples_s=per_iter, per_iter=stats(per_iter))

    # ---- event / kernel-boundary overhead: k empty kernels between two events
    empty = lambda: pr.check(lib.empty_run(stream))                        # noqa: E731
    for k in (1, 2, 4, 8, 16):
        ms = [pr.span(*([empty] * k)) for _ in range(reps)]
        emit(probe="overhead", kernels=k, ms=stats(ms), samples_ms=ms)

    # ---- L2 prefetch (runtime kernel), cold buffer of S bytes
    for size in PF_SIZES:
        rows = []
        for _ in range(reps):
            pr.flush()
            (t_cold,) = pr.timed(lambda: pr.read(base, size))
            pr.read(base, size)
            (t_warm,) = pr.timed(lambda: pr.read(base, size))
            pr.flush()
            pr.read(base, size, shift=2 * sms + 1)                         # every line touched from another CTA
            (t_xwarm,) = pr.timed(lambda: pr.read(base, size))
            (t_empty,) = pr.timed(empty)
            sweep = []
            for d in PF_SPIN_US:
                pr.flush()
                t_pf, t_after = pr.timed(lambda: pr.check(lib.pf_run(base, size, stream)),
                                         lambda: pr.read(base, size, int(d * 1000)))
                sweep.append(dict(spin_us=d, pf=t_pf, after=t_after - d * 1e-3))
            rows.append(dict(cold=t_cold, warm=t_warm, xwarm=t_xwarm, empty=t_empty, sweep=sweep))
        emit(probe="prefetch", bytes=size, ctas=-(-size // (128 * 128)), samples=rows,
             **{k: stats([r[k] for r in rows]) for k in ("cold", "warm", "xwarm", "empty")},
             pf=stats([x["pf"] for r in rows for x in r["sweep"]]),
             after={str(d): stats([r["sweep"][j]["after"] for r in rows]) for j, d in enumerate(PF_SPIN_US)})
    # reported variants: hit of the following read after a 0 / 16 us spin
    for mode, name in ((1, "prefetch.global.L2::evict_last"), (2, "cp.async.bulk.prefetch.L2 4KiB")):
        for size in PF_SIZES:
            rows = []
            for _ in range(reps):
                for d in (0, 16):
                    pr.flush()
                    t_pf, t_after = pr.timed(lambda: pr.check(lib.pf_variant_run(mode, base, size, stream)),
                                             lambda: pr.read(base, size, d * 1000))
                    rows.append(dict(spin_us=d, pf=t_pf, after=t_after - d * 1e-3))
            emit(probe="pf_variant", variant=name, bytes=size, samples=rows,
                 pf=stats([r["pf"] for r in rows]),
                 after={str(d): stats([r["after"] for r in rows if r["spin_us"] == d]) for d in (0, 16)})
    size = 32 * MiB
    for g in PF_GRIDS:
        rows = []
        for _ in range(reps):
            pr.flush()
            t_pf, t_after = pr.timed(lambda: pr.check(lib.pf_grid_run(base, size, g, stream)),
                                     lambda: pr.read(base, size))
            pr.read(base, size)
            (t_warm,) = pr.timed(lambda: pr.read(base, size))
            rows.append(dict(pf=t_pf, after=t_after, warm=t_warm, land=t_pf + t_after - t_warm))
        emit(probe="pf_grid", bytes=size, ctas=g, samples_ms=rows, **{k: stats([r[k] for r in rows]) for k in rows[0]})
    raw.close()
    fit(out_dir)


def softmin_time(size, peak, latency, p):
    return size / (peak ** -p + (size / latency) ** -p) ** (-1.0 / p)


def fit(out_dir):
    rows = [json.loads(line) for line in open(os.path.join(out_dir, "l2_raw.jsonl"))]
    dev = next(r for r in rows if r["probe"] == "device")
    l2_bytes = dev["l2_bytes"]
    out = {"detail": {}}

    # usable L2
    usable = {}
    for rotate in (0, 1):
        curve = sorted((r["bytes"], r["bw"]["median"]) for r in rows if r["probe"] == "reread" and r["rotate"] == rotate)
        plateau = median(bw for w, bw in curve if 8 * MiB <= w <= 32 * MiB)
        hbm = curve[-1][1]
        edge = None
        for (w0, b0), (w1, b1) in zip(curve, curve[1:]):
            if b0 >= 0.9 * plateau > b1:
                edge = w0 + (w1 - w0) * (b0 - 0.9 * plateau) / (b0 - b1)
                break
        hit = [(w, min(1.0, max(0.0, (1 / bw - 1 / hbm) / (1 / plateau - 1 / hbm)))) for w, bw in curve]
        cands = [c * MiB / 8 for c in range(8, 8 * 64)]
        cap = min(cands, key=lambda c: sum((h - min(1.0, c / w)) ** 2 for w, h in hit))
        usable[rotate] = edge
        out["detail"][f"reread_rotate{rotate}"] = dict(
            plateau_Bps=plateau, hbm_Bps=hbm, edge_bytes=edge, edge_frac=edge / l2_bytes if edge else None,
            hit_model_capacity_bytes=cap, hit_model_frac=cap / l2_bytes,
            curve=[dict(bytes=w, bw=bw, hit=h) for (w, bw), (_, h) in zip(curve, hit)])
    edges = [e for e in usable.values() if e]
    out["gpu.l2_usable_frac"] = round(min(edges) / l2_bytes, 4) if edges else None

    # TMA
    tma = [r for r in rows if r["probe"] == "tma"]
    if tma:
        best_t = max((r for r in tma if r["tensor"]), key=lambda r: r["bw"]["median"])
        best_b = max((r for r in tma if not r["tensor"]), key=lambda r: r["bw"]["median"])
        out["sm90.l2_tma_bw"] = best_t["bw"]["median"]
        out["detail"]["tma_best_tensor"] = {k: best_t[k] for k in ("ctas_per_sm", "chunk", "stages", "bw")}
        out["detail"]["tma_best_bulk"] = {k: best_b[k] for k in ("ctas_per_sm", "chunk", "stages", "bw")}

    # loop floors
    ring = [r for r in rows if r["probe"] == "ring"]
    if ring:
        sms = dev["sms"]
        floor = min((r for r in ring if r["ctas"] == sms and r["chunk"] == 1024), key=lambda r: r["per_iter"]["median"])
        out["gpu.iter_latency"] = floor["per_iter"]["median"]
        out["detail"]["iter_latency_config"] = dict(ctas=sms, depth=floor["depth"], chunk=1024)
        out["detail"]["ring"] = {f"ctas{r['ctas']}_d{r['depth']}_c{r['chunk']}": r["per_iter"] for r in ring}
        out["detail"]["sync"] = {f"ctas{r['ctas']}_t{r['threads']}": r["per_iter"]
                                 for r in rows if r["probe"] == "sync"}

    # event / kernel-boundary overhead: span(k empty kernels) = intercept + k x slope
    ov = sorted((r["kernels"], r["ms"]["median"]) for r in rows if r["probe"] == "overhead")
    if ov:
        n = len(ov)
        mk, mt = sum(k for k, _ in ov) / n, sum(t for _, t in ov) / n
        slope = sum((k - mk) * (t - mt) for k, t in ov) / sum((k - mk) ** 2 for k, _ in ov)
        out["detail"]["overhead"] = dict(per_kernel_ms=slope, event_pair_ms=mt - slope * mk, points=ov)

    # L2 prefetch mover. The curve is fitted on the prefetch kernel's duration beyond an empty kernel (what the stream
    # and the SMs spend on it), for S <= 0.8 x l2_bytes (frag.prefetch_bytes' cap). How much of S is in L2 for the
    # next reader is reported per size: hit(D) and its saturation hit_inf (median over spins >= 8 us); landed_spin_us
    # is the spin at which hit reaches 0.95 (None: never within the sweep).
    pf = sorted((r for r in rows if r["probe"] == "prefetch"), key=lambda r: r["bytes"])
    if pf:
        points = []
        for r in pf:
            cold, warm, empty = r["cold"]["median"], r["warm"]["median"], r["empty"]["median"]
            spins = sorted((float(d), a["median"]) for d, a in r["after"].items())
            gap = cold - warm                       # <= 0: the reader's buffer does not stay in L2, no hit reference
            hits = [(d, min(1.0, max(0.0, (cold - a) / gap))) for d, a in spins] if gap > 0 else []
            landed = None
            for (d0, h0), (d1, h1) in zip([(None, 0.0)] + hits, hits):
                if h1 >= 0.95:
                    landed = d1 if d0 is None else d0 + (d1 - d0) * (0.95 - h0) / (h1 - h0)
                    break
            points.append(dict(bytes=r["bytes"], ctas=r["ctas"], cold_ms=cold, warm_ms=warm, empty_ms=empty,
                               pf_ms=r["pf"]["median"], pf_cv=r["pf"]["cv"], issue_ms=r["pf"]["median"] - empty,
                               warm_reference=warm < 0.8 * cold, hits=hits,
                               hit_inf=median(h for d, h in hits if d >= 8) if hits else None, landed_spin_us=landed,
                               xwarm_ms=r["xwarm"]["median"],
                               hit_xwarm=min(1.0, max(0.0, (cold - r["xwarm"]["median"]) / gap)) if gap > 0 else None,
                               cold_read_Bps=r["bytes"] / ((cold - empty) * 1e-3)))
        pts = [(q["bytes"], q["issue_ms"] * 1e-3) for q in points if q["bytes"] <= 0.8 * l2_bytes]
        best = None
        top = max(b / t for b, t in pts)
        for p in (2.0, 3.0, 4.0, 6.0, 8.0):
            for peak in [top * f for f in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5)]:
                for lat in [x * 1e-8 for x in range(1, 300)]:
                    err = sum((math.log(softmin_time(b, peak, lat, p)) - math.log(t)) ** 2 for b, t in pts)
                    if best is None or err < best[0]:
                        best = (err, peak, lat, p)
        err, peak, lat, p = best
        for q in points:
            q["fit_issue_ms"] = softmin_time(q["bytes"], peak, lat, p) * 1e3
        variants = {}
        for r in rows:
            if r["probe"] == "pf_variant":
                ref = next(q for q in points if q["bytes"] == r["bytes"])
                variants.setdefault(r["variant"], []).append(dict(
                    bytes=r["bytes"], issue_ms=r["pf"]["median"] - ref["empty_ms"],
                    hit={d: min(1.0, max(0.0, (ref["cold_ms"] - a["median"]) / (ref["cold_ms"] - ref["warm_ms"])))
                         for d, a in r["after"].items()} if ref["cold_ms"] > ref["warm_ms"] else None))
        out["movers.hbm_l2_prefetch"] = dict(executor="ldst", src="hbm", dst="l2",
                                             curve=dict(peak=peak, latency=lat, p=p), fixed=0.0, occupies="sm",
                                             duplex=1.0)
        out["detail"]["prefetch"] = dict(fit_on="kernel duration beyond an empty kernel", fit_points=len(pts),
                                         fit_rms_log=math.sqrt(err / len(pts)), points=points, variants=variants)
        out["detail"]["pf_grid"] = [dict(ctas=r["ctas"], pf_ms=r["pf"]["median"], after_ms=r["after"]["median"],
                                         warm_ms=r["warm"]["median"])
                                    for r in rows if r["probe"] == "pf_grid"]
    json.dump(out, open(os.path.join(out_dir, "l2_fit.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "detail"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("so")
    r.add_argument("out_dir")
    r.add_argument("--reps", type=int, default=5)
    f = sub.add_parser("fit")
    f.add_argument("out_dir")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.so, args.out_dir, args.reps)
    else:
        fit(args.out_dir)


if __name__ == "__main__":
    main()
