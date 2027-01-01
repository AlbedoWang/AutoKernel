"""Single-token decode attention over a head-major KV cache, one row per library implementation and shape (device 0).
Standalone: imports torch, the attention libraries and the sibling libtables.py (its timers and its copy of
runtime/lib.py _aten_flash_prefix), never another autokernel module.

Op: q [B, Hq, D] (one query per request), K / V caches [B, Hk, Kmax, D] contiguous (head-major), every request's valid
length = keys = Kmax, query head h reads KV head h // (Hq / Hk), bf16, softmax scale 1 / sqrt(D); output [B, Hq, D],
plus the log-sum-exp where the call returns it (row field lse).  Each implementation reads these buffers as they are;
a layout copy is timed only where the call itself makes it.
  aten_flash_prefix        libtables.aten_flash_prefix(paged=False) = runtime/lib.py _aten_flash_prefix: K / V
                           transposed to [B, Kmax, Hk, D] and reshaped to [B * Kmax, Hk, D] (a copy when Hk > 1),
                           aten._flash_attention_forward varlen with seqused_k, written in place into a [B, Hq, D]
                           destination by aten._flash_attention_forward_no_dropout_inplace when the runtime's direct
                           condition holds (Hq == Hk or Hk == 1); layout bhkd.
  aten_flash_prefix_paged  the same function with paged=True: the transposed views read through block_table
                           arange(B)[:, None] (one page of Kmax keys per request), no copy; layout paged.
                           Both: the per-geometry offsets and the per-step visible lengths (cached by the runtime) are
                           computed before the timed call; lse true = omit_lse False (the call's masked_fill_ included),
                           lse false = omit_lse True (the runtime's full-KV decode setting).
  cudnn_sdpa               F.scaled_dot_product_attention(q[B, Hq, 1, D], K, V, scale, enable_gqa=Hq != Hk) inside
                           sdpa_kernel(SDPBackend.CUDNN_ATTENTION); no statistic; layout bhkd.
  fa3                      flash_attn_interface.flash_attn_with_kvcache(q[B, 1, Hq, D], K.transpose(1, 2),
                           V.transpose(1, 2) (strided [B, Kmax, Hk, D] views), num_splits=0 (the library's split
                           heuristic), return_softmax_lse=True); layout bhkd.  No cache_seqlens: the installed build is
                           compiled with FLASHATTENTION_DISABLE_VARLEN (it rejects cache_seqlens) and _DISABLE_SPLIT
                           (its heuristic returns 1 split); with keys = Kmax the whole cache is the valid range.
  flashinfer               flashinfer.BatchDecodeWithPagedKVCacheWrapper(256 MiB workspace, "HND", use_cuda_graph=True,
                           use_tensor_cores=Hq // Hk > 1, fixed indptr / indices / last-page buffers), page size = Kmax
                           (one page per request: K / V are [pages, Hk, page, D] as stored); run(q, (K, V), out, lse,
                           return_lse=True); the statistic is base 2.  plan() is timed apart (plan_us: host wall time
                           of plan() between device synchronizations, median of 20, iqr) and hoisted out of the timed
                           call; layout paged.  With one page per request the plan cannot split a request's keys.
  flashinfer_page16        the same wrapper over pages of 16 keys of the same buffers, no copy: page j of request b is
                           the view at element (b * Hk * Kmax / 16 + j) * 16 * D, its heads Kmax * D apart (K / V
                           viewed as [slots, Hk, 16, D] with strides (16 * D, Kmax * D, D, 1)); layout paged.
Timing: libtables.warm_cold (graph_us: a CUDA graph of back-to-back calls, warm L2; cold_us: a graph of
[zero_() of a 256 MiB buffer, call] pairs minus a graph of the zero_() alone, per call; medians of 20;
iqr_us = [[graph p25, p75], [cold p25, p75]]).  Every row's output is compared with the first implementation's output on
the same operands (note: max abs difference).
Modes:
  time    python attention_tables.py time OUT.jsonl --B 1 2 --Hk 1 2 --group 1 4 8 --keys 512 1024 [--impls ...]
  check   python attention_tables.py check OUT.jsonl: one shape per implementation against a float32 reference
          (max abs error of the output and of the natural-log statistic)
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from libtables import aten_flash_prefix, flush_buffer, log, quartiles, warm_cold

D = 128
IMPLS = ("aten_flash_prefix", "aten_flash_prefix_paged", "cudnn_sdpa", "fa3", "flashinfer", "flashinfer_page16")
LAYOUT = dict(aten_flash_prefix="bhkd", aten_flash_prefix_paged="paged", cudnn_sdpa="bhkd", fa3="bhkd",
              flashinfer="paged", flashinfer_page16="paged")


def operands(B, Hq, Hk, keys, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((B, Hq, D), generator=g, device="cuda", dtype=torch.bfloat16)
    k = torch.randn((B, Hk, keys, D), generator=g, device="cuda", dtype=torch.bfloat16)
    v = torch.randn((B, Hk, keys, D), generator=g, device="cuda", dtype=torch.bfloat16)
    return q, k, v


def build(impl, q, k, v, lse=True):
    """(call() -> (o [B, Hq, D], lse [B, Hq] or None), extra row fields, note, factor of the lse to natural log)"""
    B, Hq, _ = q.shape
    Hk, keys = k.shape[1], k.shape[2]
    scale = 1.0 / math.sqrt(D)
    if impl in ("aten_flash_prefix", "aten_flash_prefix_paged"):
        paged = impl.endswith("paged")
        offsets, lengths = {}, {}
        position = torch.full((1,), keys - 1, dtype=torch.int64, device="cuda")
        dst = None if paged else torch.empty_like(q)
        q4 = q.unsqueeze(-2)
        aten_flash_prefix(q4, k, v, position, 0, scale, offsets, lengths=lengths, paged=paged, dst=dst)

        def call():
            o, s = aten_flash_prefix(q4, k, v, position, 0, scale, offsets, omit_lse=not lse, lengths=lengths,
                                     paged=paged, dst=dst)
            return o.squeeze(-2), None if s is None else s.reshape(B, Hq)
        direct = dst is not None and call()[0].data_ptr() == dst.data_ptr()
        return call, {}, f"in-place destination: {direct}", 1.0
    if impl == "cudnn_sdpa":
        q4 = q.view(B, Hq, 1, D)

        def call():
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                o = F.scaled_dot_product_attention(q4, k, v, scale=scale, enable_gqa=Hq != Hk)
            return o.view(B, Hq, D), None
        return call, {}, "", 1.0
    if impl == "fa3":
        from flash_attn_interface import flash_attn_with_kvcache
        kc, vc = k.transpose(1, 2), v.transpose(1, 2)
        q4 = q.view(B, 1, Hq, D)

        def call():
            res = flash_attn_with_kvcache(q4, kc, vc, softmax_scale=scale, num_splits=0, return_softmax_lse=True)
            return res[0].view(B, Hq, D), res[1].reshape(B, Hq)
        return call, {}, "num_splits=0 (build without split-KV: 1 split); no cache_seqlens (build without varlen)", 1.0
    if impl in ("flashinfer", "flashinfer_page16"):
        import flashinfer
        tensor_cores = Hq // Hk > 1
        page = keys if impl == "flashinfer" else 16
        n = keys // page
        indptr = torch.arange(B + 1, dtype=torch.int32, device="cuda") * n
        last = torch.full((B,), page, dtype=torch.int32, device="cuda")
        if n == 1:
            indices = torch.arange(B, dtype=torch.int32, device="cuda")
            kp, vp = k, v
        else:
            first = torch.arange(B, device="cuda")[:, None] * Hk * n
            indices = (first + torch.arange(n, device="cuda")).flatten().to(torch.int32)
            slots = (B - 1) * Hk * n + n
            kp, vp = (x.as_strided((slots, Hk, page, D), (page * D, keys * D, D, 1)) for x in (k, v))
        workspace = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, "HND", use_cuda_graph=True, use_tensor_cores=tensor_cores, paged_kv_indptr_buffer=indptr,
            paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last)

        def plan():
            wrapper.plan(indptr, indices, last, Hq, Hk, D, page, q_data_type=torch.bfloat16,
                         kv_data_type=torch.bfloat16, sm_scale=scale)
        plan_samples = []
        for _ in range(20):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            plan()
            torch.cuda.synchronize()
            plan_samples.append((time.perf_counter() - t0) * 1e6)
        out = torch.empty_like(q)
        stat = torch.empty((B, Hq), dtype=torch.float32, device="cuda")

        def call():
            wrapper.run(q, (kp, vp), out=out, lse=stat, return_lse=True)
            return out, stat
        return call, dict(plan_us=statistics.median(plan_samples), plan_iqr_us=quartiles(plan_samples)), \
            f"page={page}; use_tensor_cores={tensor_cores}; lse base 2", math.log(2.0)
    raise ValueError(impl)


def time_mode(args):
    flush = flush_buffer()
    with open(args.out, "a") as fh, torch.inference_mode():
        for keys in args.keys:
            for B in args.B:
                for Hk in args.Hk:
                    for group in args.group:
                        Hq = Hk * group
                        q, k, v = operands(B, Hq, Hk, keys)
                        first = None
                        for impl in args.impls:
                            for lse in ((True, False) if impl.startswith("aten") else (True,)):
                                row = dict(probe="attention_decode", impl=impl, B=B, Hq=Hq, Hk=Hk, D=D, keys=keys,
                                           dtype="bf16", layout=LAYOUT[impl])
                                try:
                                    call, extra, note, _ = build(impl, q, k, v, lse)
                                    o, s = call()
                                except (RuntimeError, ValueError, AssertionError) as e:
                                    row.update(graph_us=None, cold_us=None, iqr_us=None, lse=None,
                                               note=f"not measured: {type(e).__name__}: {str(e)[:300]}")
                                    fh.write(json.dumps(row) + "\n")
                                    fh.flush()
                                    torch.cuda.synchronize()
                                    continue
                                if first is None:
                                    first = (impl, o.float().clone())
                                diff = (o.float() - first[1]).abs().max().item()
                                t = warm_cold(call, flush)
                                note += (f"; max|o - o[{first[0]}]|={diff:.3g}; calls/graph={t['calls']}"
                                         f"; cold pairs/graph={t['cold_calls']}")
                                if not t["graph"]:
                                    note += f"; EAGER (capture failed: {t['capture_error']})"
                                row.update(graph_us=t["graph_us"], cold_us=t["cold_us"], iqr_us=t["iqr_us"],
                                           lse=s is not None, note=note.lstrip("; "), **extra)
                                fh.write(json.dumps(row) + "\n")
                                fh.flush()
                                log(probe="raw_attention_decode", impl=impl, B=B, Hq=Hq, Hk=Hk, keys=keys,
                                    lse=s is not None, **t["samples"])
                                del call, o, s, t
                                torch.cuda.empty_cache()
                        del q, k, v, first
                        torch.cuda.empty_cache()


def reference(q, k, v):
    group = q.shape[1] // k.shape[1]
    kf, vf = (x.float().repeat_interleave(group, dim=1) for x in (k, v))
    s = torch.einsum("bhd,bhkd->bhk", q.float(), kf) / math.sqrt(D)
    return torch.einsum("bhk,bhkd->bhd", torch.softmax(s, -1), vf), torch.logsumexp(s, -1)


def check_mode(args):
    B, Hk, group, keys = 4, 2, 4, 2048
    q, k, v = operands(B, Hk * group, Hk, keys, seed=1)
    o_ref, lse_ref = reference(q, k, v)
    with open(args.out, "w") as fh, torch.inference_mode():
        for impl in args.impls:
            row = dict(probe="attention_decode_check", impl=impl, B=B, Hq=Hk * group, Hk=Hk, D=D, keys=keys,
                       dtype="bf16", reference="float32 softmax(q k^T / sqrt(D)) v of the same bf16 operands")
            try:
                call, _, note, factor = build(impl, q, k, v)
                o, s = call()
                torch.cuda.synchronize()
                row.update(max_abs_err_o=(o.float() - o_ref).abs().max().item(),
                           max_abs_o_ref=o_ref.abs().max().item(),
                           max_abs_err_lse=None if s is None else (s.float() * factor - lse_ref).abs().max().item(),
                           note=note)
            except (RuntimeError, ValueError, AssertionError) as e:
                row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
            fh.write(json.dumps(row) + "\n")
            log(**row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "check"])
    ap.add_argument("out", type=Path)
    ap.add_argument("--B", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--Hk", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--group", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--keys", type=int, nargs="+", default=[512 << i for i in range(9)])
    ap.add_argument("--impls", nargs="+", default=list(IMPLS), choices=IMPLS)
    args = ap.parse_args()
    torch.cuda.set_device(0)
    log(probe="environment", torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), args={k: str(v) for k, v in vars(args).items()})
    {"time": time_mode, "check": check_mode}[args.mode](args)


if __name__ == "__main__":
    main()
