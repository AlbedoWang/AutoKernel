"""Library-call timing tables of one GPU (device 0) for the cost model.  Standalone: imports only torch, never another
autokernel module.  Every timed call is a library call (cuBLAS through torch, ATen kernels); no kernel of our own.

Parts (each writes its rows to <out_dir>; raw samples and the environment go to stdout as JSON lines):
  legacy    leaf_tables.jsonl, the schema and shape sets of data/tables/<host>/leaf_tables.jsonl (price/leaf_tables.py):
            device   GPU name, SMs, L2 bytes, memory bytes, compute capability.
            gemm     cuBLAS bf16 torch.mm(A[M,K], B[K,N], out=C), B row-major, M in V3_MS, (N, K) in V3_NK (the shapes of
                     autokernel/v3/profile/leaf_tables.py).  graph_ms: median of 5 replays of one CUDA graph holding 50
                     calls (10 when M*N*K >= 2**34), per call; cold_ms: upper median of 10 eager calls between CUDA
                     events, each after add_(1) over a 256 MiB fp32 buffer; tflops from graph_ms.
            rmsnorm  residual add + RMSNorm over H at M rows, with the library calls the runtime issues for them
                     (runtime/lib.py: torch.add(x, r, out=y); aten._fused_rms_norm(y, [H], gain, 1e-6); the result
                     copied into the destination as _put does).  The earlier rows timed a Triton kernel of v2 (a
                     fused add_rmsnorm), not a library call; same timers as gemm; bytes = 4*M*H*2 as before.
            gemm     cuBLAS bf16 torch.matmul(x[M,K], W[N,K].t(), out=y) (b_layout NK_transpose) for M in NODE_MS,
                     N in NODE_NS, K in NODE_KS (two blocks), two weight residencies: warm = the same W in every call,
                     rotation = one call per distinct W of a bank covering 2x L2 (at least 8).  graph_ms: median of 7
                     replays of one CUDA graph holding one call per bank entry, per call (the earlier
                     decode-node-pricing probe_nodes.py method).  Rows sorted by (M, N, K, residency) per K block.
  measured  leaf_measured.jsonl, the exact-key rows of data/tables/<host>/leaf_measured.jsonl (price/leaf.py measured):
            the same torch / ATen calls runtime/lib.py issues for each key (_run_elementwise fn expr view and _put,
            _run_scatter index_copy_, _attention_batched + _aten_flash_prefix full-KV decode without the statistic).
            us: one CUDA graph holding 12 calls (a step), 3 warm replays, median of 7 trials of 20 back-to-back
            replays, per call (the earlier ranking-gates leaf_probe.py method).  The flash step rotates 4 KV banks
            (2x L2) and computes the visible lengths once per step, as a decode layer reuses them.
  copy      copy.jsonl: torch.Tensor.copy_ of bf16 on one GPU, `bytes` from 4 KiB to 1 GiB (powers of two and 3x them):
            contiguous  dst.copy_(src), both contiguous;
            permuted    dst[B, A, 128].copy_(src[A, B, 128].permute(1, 0, 2)), the strided read of runtime/lib.py _put
                        and runtime/local_map.py _put_local (a permuted view copied into a contiguous destination).
            Timers of warm_cold (below).
Timers of the new tables (copy here, attention_tables.py):
  warm_cold  graph_us: one CUDA graph holding R back-to-back calls (R so that a replay takes about 200 us, 1..64),
             3 warm replays, then 20 timed replays, per call (operands stay in L2 when they fit).
             cold_us: L2 flushed by zero_() over a 256 MiB buffer right before each call: one CUDA graph holding
             R x [flush, call] and one holding R x [flush] (R so that a replay takes about 2 ms, 1..20), 20 timed
             replays of each, interleaved; per call = (paired difference) / R.  The difference cancels the replay start
             latency that a single timed replay carries (about 5 us on H100: see REPORT.md), so cold_us and graph_us
             both count a call as one node inside a graph.
             Medians; iqr_us = [[graph p25, p75], [cold p25, p75]].  A call that cannot be captured is timed with the
             same protocol on eager calls and labelled (graph false).
usage: python libtables.py OUT_DIR [--parts legacy measured copy]"""
import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

import torch

V3_MS = (16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
V3_NK = ((5120, 8192), (14336, 8192), (8192, 4096), (8192, 14336), (2560, 8192), (7168, 8192), (4096, 4096))
NORM_HS = (8192, 4096)
NORM_MS = (1, 8, 32, 128, 512, 1024, 2048, 4096, 8192, 16384)
NODE_MS = (1, 2, 4, 8, 16, 32)
NODE_NS = (128, 256, 512, 768, 1024, 1536, 2048, 4096)
NODE_KS = ((1024, 2048, 4096, 8192), (512, 1792))
FLUSH_BYTES = 256 << 20
REPS = 20


def log(**row):
    print(json.dumps(row), flush=True)


def quartiles(xs):
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return [q[0], q[2]]


# ---------------------------------------------------------------- timers of the new tables (copy, attention_decode)
def flush_buffer():
    return torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")


def _capture(fn, calls):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    return graph


def _timed(runs, reps):
    """per-run us of each of `runs`, `reps` rounds, the runs interleaved within a round, between CUDA events"""
    events = []
    for _ in range(reps):
        for run in runs:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            run()
            b.record()
            events.append((a, b))
    torch.cuda.synchronize()
    us = [a.elapsed_time(b) * 1e3 for a, b in events]
    return [us[i::len(runs)] for i in range(len(runs))]


def _runner(fn, calls, graph):
    """one run of `calls` back-to-back calls: a captured CUDA graph's replay, or an eager loop"""
    if graph:
        return _capture(fn, calls).replay

    def run():
        for _ in range(calls):
            fn()
    return run


def warm_cold(fn, flush, reps=REPS, warm_target_us=200.0, cold_target_us=2000.0):
    """dict(graph_us, cold_us, iqr_us, calls, cold_calls, graph, samples): see the module doc (warm_cold)"""
    graph, err = True, None
    try:
        one = _runner(fn, 1, True)
    except RuntimeError as e:          # not capturable: the same protocol on eager calls
        torch.cuda.synchronize()
        graph, err = False, f"{type(e).__name__}: {str(e)[:200]}"
        one = _runner(fn, 1, False)
    one()
    torch.cuda.synchronize()
    estimate = statistics.median(_timed([one], 5)[0])
    calls = max(1, min(64, math.ceil(warm_target_us / estimate)))
    warm_run = _runner(fn, calls, graph) if calls > 1 else one
    for _ in range(3):
        warm_run()
    torch.cuda.synchronize()
    warm = [t / calls for t in _timed([warm_run], reps)[0]]
    flush_us = statistics.median(_timed([_runner(flush.zero_, 1, graph)], 5)[0])
    cold_calls = max(1, min(20, math.ceil(cold_target_us / (statistics.median(warm) + flush_us))))

    def flushed():
        flush.zero_()
        fn()
    both, only = _runner(flushed, cold_calls, graph), _runner(flush.zero_, cold_calls, graph)
    both()
    only()
    torch.cuda.synchronize()
    with_call, flush_only = _timed([both, only], reps)
    cold = [(a - b) / cold_calls for a, b in zip(with_call, flush_only, strict=True)]
    return dict(graph_us=statistics.median(warm), cold_us=statistics.median(cold),
                iqr_us=[quartiles(warm), quartiles(cold)], calls=calls, cold_calls=cold_calls, graph=graph,
                capture_error=err, samples=dict(graph_us=warm, cold_us=cold,
                                                cold_flush_only_us=[b / cold_calls for b in flush_only]))


# ---------------------------------------------------------------- the earlier tables' timers (same method as their rows)
def v3_gtime(fn, reps, trials=5):
    """autokernel/v3/profile/common.py gtime: median per-call ms of one graph holding `reps` calls"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        res.append(a.elapsed_time(b) / reps)
    return statistics.median(res), res


def v3_cold(fn, flush, reps=10):
    """autokernel/v3/profile/leaf_tables.py cold_time: upper median ms of eager calls after a 256 MiB add_"""
    ts = []
    for _ in range(reps):
        flush.add_(1)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2], ts


def node_graph_times(call, count, trials=7):
    """decode-node-pricing probe_nodes.py graph_times: per-call ms of one graph holding call(0..count-1)"""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call(0)
        call(0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i in range(count):
            call(i)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
    for a, b in zip(starts, stops, strict=True):
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
    return [a.elapsed_time(b) / count for a, b in zip(starts, stops, strict=True)]


def step_time(step, calls, iters=20, trials=7, warm=3):
    """ranking-gates leaf_probe.py (tools/bench_llama_decode.benchmark + runtime/harness.time_graph): one graph holding
    step() (`calls` library calls), `warm` replays, then `trials` x `iters` back-to-back replays; per-call us samples"""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            step()
        graph.replay()
        torch.cuda.synchronize()
        for _ in range(warm):
            graph.replay()
        torch.cuda.synchronize()
        res = []
        for _ in range(trials):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(iters):
                graph.replay()
            b.record()
            b.synchronize()
            res.append(a.elapsed_time(b) / iters * 1e3 / calls)
    return res


# ---------------------------------------------------------------- parts
def environment():
    prop = torch.cuda.get_device_properties(0)
    smi = subprocess.check_output(["nvidia-smi", "-i", "0", "--format=csv,noheader", "--query-gpu="
                                   "index,uuid,name,driver_version,power.limit,clocks.max.sm,clocks.max.memory"],
                                  text=True).strip()
    log(probe="environment", gpu=smi, torch=torch.__version__, cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), cublas_lt=torch.backends.cuda.preferred_blas_library().name,
        sms=prop.multi_processor_count, l2=prop.L2_cache_size)


def legacy(out_dir):
    prop = torch.cuda.get_device_properties(0)
    rows = [dict(probe="device", name=prop.name, sms=prop.multi_processor_count, l2=prop.L2_cache_size,
                 mem=prop.total_memory, cc=f"{prop.major}.{prop.minor}")]
    flush = torch.zeros(FLUSH_BYTES // 4, device="cuda")
    for N, K in V3_NK:
        B = torch.randn(K, N, device="cuda").to(torch.bfloat16)
        for M in V3_MS:
            A = torch.randn(M, K, device="cuda").to(torch.bfloat16)
            C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

            def fn(A=A, B=B, C=C):
                torch.mm(A, B, out=C)
            g, gs = v3_gtime(fn, reps=50 if M * N * K < 2 ** 34 else 10)
            c, cs = v3_cold(fn, flush)
            rows.append(dict(probe="gemm", lib="cublas", M=M, N=N, K=K, graph_ms=g, cold_ms=c,
                             tflops=2 * M * N * K / g / 1e9))
            log(probe="raw_v3_gemm", M=M, N=N, K=K, graph_samples_ms=gs, cold_samples_ms=cs)
            del A, C
        del B
        torch.cuda.empty_cache()
    for H in NORM_HS:
        gain = torch.randn(H, device="cuda").to(torch.bfloat16)
        for M in NORM_MS:
            x = torch.randn(M, H, device="cuda").to(torch.bfloat16)
            r, y, o = torch.randn_like(x), torch.empty_like(x), torch.empty_like(x)

            def fn(x=x, r=r, y=y, o=o, gain=gain, H=H):
                torch.add(x, r, out=y)
                z, _ = torch.ops.aten._fused_rms_norm(y, [H], gain, 1e-6)
                o.copy_(z)
            g, gs = v3_gtime(fn, reps=50)
            c, cs = v3_cold(fn, flush)
            rows.append(dict(probe="rmsnorm", M=M, H=H, graph_ms=g, cold_ms=c, bytes=4 * M * H * 2))
            log(probe="raw_rmsnorm", M=M, H=H, graph_samples_ms=gs, cold_samples_ms=cs)
    rows.append(dict(probe="done"))
    del flush
    torch.cuda.empty_cache()
    lines = [json.dumps(row) for row in rows]
    torch.manual_seed(0)
    l2 = prop.L2_cache_size
    for ks in NODE_KS:
        block = {}
        for k in ks:
            for n in NODE_NS:
                distinct = max(8, math.ceil(2 * l2 / (2 * n * k)))
                weights = torch.empty((distinct, n, k), device="cuda", dtype=torch.bfloat16).normal_(std=0.1)
                right = tuple(w.t() for w in weights.unbind())
                for m in NODE_MS:
                    x = torch.empty((m, k), device="cuda", dtype=torch.bfloat16).normal_(std=0.1)
                    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                    for arm in ("warm", "rotation"):
                        rotate = arm == "rotation"
                        raw = node_graph_times(
                            lambda i, x=x, out=out, right=right, rotate=rotate: torch.matmul(
                                x, right[i if rotate else 0], out=out), distinct)
                        block[m, n, k, arm] = dict(probe="gemm", lib="cublas", M=m, N=n, K=k,
                                                   graph_ms=statistics.median(raw), weight_residency=arm,
                                                   b_layout="NK_transpose")
                        log(probe="raw_node_gemm", M=m, N=n, K=k, weight_residency=arm, calls_per_graph=distinct,
                            samples_ms=raw)
                del right, weights
        lines += [json.dumps(block[key], separators=(",", ":")) for key in sorted(block)]
    (out_dir / "leaf_tables.jsonl").write_text("".join(line + "\n" for line in lines))


def _v_slice_case():
    """runtime/lib.py _run_elementwise fn expr on the packed QKV value [token 8, kv head 1, width 6, d 128] (8x768
    storage): expression.py _evaluate reads it as fp32, narrows the width to the V part (offset 5, extent 1), reads
    that part's point, casts to the promoted bf16, and _put copies it into the [8, 128] destination"""
    key = "elementwise|expr|False|8x768:bf16|view:[(2, 6, 1, 5), (2, 1, 0, 0)]:(8, 128):bf16"
    x = torch.empty((8, 768), dtype=torch.bfloat16, device="cuda").normal_(std=.25)
    dst = torch.empty((8, 128), dtype=torch.bfloat16, device="cuda")

    def call():
        value = x.float().reshape(8, 1, 6, 128).narrow(2, 5, 1).select(2, 0)
        value = value.permute(0, 1, 2).reshape(8, 1, 128).to(torch.bfloat16).reshape(8, 128)
        dst.copy_(value.reshape(dst.shape))
    return key, [call], None


def _index_copy_case(src_shape):
    """runtime/lib.py _run_scatter fn index_copy (dim 2, point, in place) into the [8, 1, 8192, 128] cache at slot
    8191: the source viewed with the unit slot axis, one index_copy_"""
    key = f"scatter|index_copy|False|2||True|True|8x1x8192x128:bf16|:int64|{'x'.join(map(str, src_shape))}:bf16"
    dst = torch.zeros((8, 1, 8192, 128), dtype=torch.bfloat16, device="cuda")
    index = torch.full((), 8191, dtype=torch.int64, device="cuda")
    src = torch.empty(src_shape, dtype=torch.bfloat16, device="cuda").normal_(std=.25)

    def call():
        flat = index.reshape(-1)
        s = src.unsqueeze(2) if src.ndim == dst.ndim - 1 else src.view(dst.shape[:2] + (1,) + dst.shape[3:])
        dst.index_copy_(2, flat, s)
    return key, [call], None


def _disjoint(dst, *inputs):
    """runtime/lib.py _disjoint"""
    if not dst.is_contiguous() or not all(t.is_contiguous() and t.device == dst.device for t in inputs):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (dst, *inputs)):
        return False
    lo, hi = dst.data_ptr(), dst.data_ptr() + dst.nbytes
    return all(t.data_ptr() >= hi or t.data_ptr() + t.nbytes <= lo for t in inputs)


def aten_flash_prefix(q, k, v, query_pos, start, scale, offsets, omit_lse=False, lengths=None, paged=False, dst=None):
    """runtime/lib.py _aten_flash_prefix, call for call: one query per request over a statically consecutive key
    range; q (B, Hq, 1, D), k / v (B, Hk, keys, D); offsets / lengths are the caller's per-geometry / per-step caches"""
    batch, heads, _, width = q.shape
    _, kv_heads, keys, _ = k.shape
    geometry = (q.device, batch, keys, paged)
    ends = offsets.get(geometry)
    if ends is None:
        q_offsets = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        blocks = q_offsets[:-1].reshape(batch, 1) if paged else None
        ends = offsets[geometry] = q_offsets, q_offsets * keys, blocks
    key = (start, keys, batch)
    visible = lengths.get(key) if lengths is not None else None
    if visible is None:
        clipped = query_pos.to(torch.int64).clamp(start - 1, start + keys - 1)
        visible = torch.empty(batch, dtype=torch.int32, device=q.device)
        torch.sub(clipped.expand(batch), start - 1, out=visible)
        if lengths is not None:
            lengths[key] = visible
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    if not paged:
        k, v = (x.reshape(batch * keys, kv_heads, width) for x in (k, v))
    page_args = {"block_table": ends[2]} if paged else {}
    q = q.reshape(batch, heads, width)
    args = (q, k, v, *ends[:2], 1, keys, 0.0, False, False)
    kwargs = dict(scale=scale, seqused_k=visible, **page_args)
    direct = False
    if (dst is not None and not paged and (heads == kv_heads or kv_heads == 1)
            and dst.shape == q.shape and dst.dtype == q.dtype and _disjoint(dst, q, k, v, query_pos)):
        inplace = getattr(torch.ops.aten, "_flash_attention_forward_no_dropout_inplace", None)
        active_impl = getattr(torch.nn.attention, "current_flash_attention_impl", None)
        direct = (inplace is not None and (active_impl is None or active_impl() is None)
                  and torch._C._dispatch_has_kernel_for_dispatch_key(inplace.default.name(), "CUDA"))
    if direct:
        o = dst
        lse = inplace(o, *args, **kwargs)
    else:
        o, lse, *_ = torch.ops.aten._flash_attention_forward(*args, **kwargs)
    if omit_lse:
        return o.unsqueeze(-2), None
    lse.masked_fill_(visible == 0, -math.inf)
    return o.unsqueeze(-2), lse.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)


def _flash_prefix_case(l2):
    """runtime/lib.py _attention_batched + _aten_flash_prefix: q [8, 4, 128] (query axis elided, viewed as
    [8, 4, 1, 128]), K / V [8, 1, 8192, 128] head-major, query position 8191 at key start 0 (all 8192 keys visible),
    statistic omitted, the [8, 4, 128] destination passed as dst (written in place when the runtime's direct
    condition holds, else copied as _put does); offsets cached per geometry, visible lengths once per step"""
    key = ("attention||False|8x4x128:bf16|8x1x8192x128:bf16|8x1x8192x128:bf16|:int64|full_kv:bhhd,bhkd,bhkd"
           "|impl:aten_flash_prefix")
    batch, heads, kv_heads, keys, width = 8, 4, 1, 8192, 128
    q = torch.empty((batch, heads, width), dtype=torch.bfloat16, device="cuda").normal_(std=.25)
    kv_bytes = 2 * batch * kv_heads * keys * width * 2
    banks = [tuple(torch.zeros((batch, kv_heads, keys, width), dtype=torch.bfloat16, device="cuda") for _ in "kv")
             for _ in range(max(2, math.ceil(2 * l2 / kv_bytes)))]
    position = torch.full((), 8191, dtype=torch.int64, device="cuda")
    dst = torch.empty((batch, heads, width), dtype=torch.bfloat16, device="cuda")
    offsets, lengths = {}, {}

    def call_for(k, v):
        def call():
            o, _ = aten_flash_prefix(q.unsqueeze(-2), k, v, position.reshape(-1), 0, 1.0 / math.sqrt(width), offsets,
                                     omit_lse=True, lengths=lengths, dst=dst.view(batch, heads, width))
            if o.data_ptr() != dst.data_ptr():
                dst.copy_(o.reshape(dst.shape))
        return call
    return key, [call_for(k, v) for k, v in banks], lengths.clear


def measured(out_dir):
    l2 = torch.cuda.get_device_properties(0).L2_cache_size
    cases = (_v_slice_case, lambda: _index_copy_case((8, 1, 128)), lambda: _index_copy_case((8, 128)),
             lambda: _flash_prefix_case(l2))
    rows = []
    with torch.inference_mode():
        for make in cases:
            key, calls, per_step = make()
            count = max(12, len(calls))

            def step(calls=calls, per_step=per_step, count=count):
                if per_step is not None:
                    per_step()
                for i in range(count):
                    calls[i % len(calls)]()
            samples = step_time(step, count)
            rows.append(dict(probe="leaf", key=key, us=statistics.median(samples)))
            log(probe="raw_leaf", key=key, banks=len(calls), calls=count, samples_us=samples)
            del calls
            torch.cuda.empty_cache()
    (out_dir / "leaf_measured.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def copy_sizes():
    sizes = [1 << e for e in range(12, 31)] + [3 << e for e in range(12, 29)]
    return sorted(sizes)


def permuted_shape(nbytes):
    """[A, B, 128] bf16 holding nbytes: A = 2**floor(log2(p) / 2) for the power-of-two factor p of the 128-element rows"""
    rows = nbytes // 2 // 128
    a = 1 << ((rows & -rows).bit_length() - 1) // 2
    return a, rows // a, 128


def copy(out_dir):
    flush = flush_buffer()
    rows = []
    for nbytes in copy_sizes():
        n = nbytes // 2
        for kind in ("contiguous", "permuted"):
            if kind == "contiguous":
                src = torch.randn(n, device="cuda").to(torch.bfloat16)
                dst = torch.empty_like(src)
                view, shape, perm = src, [n], None
            else:
                shape = list(permuted_shape(nbytes))
                src = torch.randn(shape, device="cuda").to(torch.bfloat16)
                perm = [1, 0, 2]
                view = src.permute(perm)
                dst = torch.empty(view.shape, dtype=src.dtype, device="cuda")

            def fn(dst=dst, view=view):
                dst.copy_(view.reshape(dst.shape))
            t = warm_cold(fn, flush)
            assert torch.equal(dst, view), (kind, nbytes)
            rows.append(dict(probe="copy", kind=kind, bytes=nbytes, dtype="bf16", graph_us=t["graph_us"],
                             cold_us=t["cold_us"], iqr_us=t["iqr_us"], shape=shape, perm=perm))
            log(probe="raw_copy", kind=kind, bytes=nbytes, shape=shape, calls_per_graph=t["calls"],
                cold_calls_per_graph=t["cold_calls"], graph=t["graph"], **t["samples"])
            del src, dst, view
            torch.cuda.empty_cache()
    (out_dir / "copy.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--parts", nargs="+", default=["legacy", "measured", "copy"], choices=["legacy", "measured", "copy"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    environment()
    for part in args.parts:
        {"legacy": legacy, "measured": measured, "copy": copy}[part](args.out_dir)
        log(probe="part_done", part=part)


if __name__ == "__main__":
    main()
