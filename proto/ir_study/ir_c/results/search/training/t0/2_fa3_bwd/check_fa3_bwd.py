"""T0.2 numeric gate of FlashAttention-3's backward (flash_attn_interface.flash_attn_func, autograd) against a reference
by FlashAttention-3's own test rule (hopper/test_flash_attn.py:256-257, :286 and :344-349 at c3d14b2):
  max|lib - ref| <= 2 max|pt - ref| + atol,  atol = 2 max|(bf16(ref) + 0.3 - 0.3) - bf16(ref)|
for the forward output and dQ, dK, dV (the test keeps its reference in bf16, hence atol from the bf16-rounded
reference); the log-sum-exp by FlashInfer's MLA test rule |lse - ref| <= 1e-3 + 1e-3 |ref| (as the fa3_qv check,
h100_anchor/calib_micro.check_call).  Inputs: B = 1, causal, bf16, q (1, S, Hq, D), k (1, S, Hkv, D), v (1, S, Hkv,
Dv), dO, all torch.randn seeded per point; the same bf16 values feed every path.
  lib   FA3: out, lse = flash_attn_func(q, k, v, causal=True, return_attn_probs=True); dQ, dK, dV by autograd with dO
  ref   S <= 4096: the math path (scores, causal mask, softmax, P V) in fp64 with autograd; S = 8192: the same in fp32;
        both computed one K/V head at a time (its group of query heads; heads are independent, so this is the same
        math, chunked for memory).  S = 16384: fp32 torch SDPA autograd on the EFFICIENT_ATTENTION backend (a non-math
        backend, K / V repeated to the query heads) and its log-sum-exp from the same backend's aten op
  pt    FA3's "pt": the math path in bf16 without upcast (attention_ref(upcast=False, reorder_ops=True): q scaled
        first), autograd, one K/V head at a time
A point whose FA3 call raises is recorded with the error; for the (192, 128) probe points that fail on FA3, the same
shapes run torch SDPA's cuDNN and flash backends (forward + backward, median of 5 timed runs, or their error).
Every point: FA3 forward + backward time (median of 5 after 2 warm runs, CUDA events).
Points round-robin over the ranks (torchrun --nproc_per_node=8), largest first; rank 0 writes OUT.json (rows) and
prints the summary.  usage: torchrun --nproc_per_node=8 check_fa3_bwd.py OUT.json"""
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

REQUIRED = [dict(kind="required (Llama-3-70B width)", d=128, dv=128, hq=hq, hkv=hkv, s=s)
            for hq, hkv in ((8, 1), (16, 2), (64, 8)) for s in (1024, 4096, 8192, 16384)]
PROBE = [dict(kind="probe (DeepSeek-V3 MLA width)", d=192, dv=128, hq=h, hkv=h, s=s)
         for h in (16, 32) for s in (1024, 4096)]


def ref_path(s):
    return "math fp64, per K/V head" if s <= 4096 else "math fp32, per K/V head" if s <= 8192 else \
        "SDPA EFFICIENT_ATTENTION fp32 (autograd)"


def math_attention(q, k, v, scale, upcast_dtype=None):
    """q (1, S, G, D), k (1, S, 1, D), v (1, S, 1, Dv) of one K/V head; causal; in q's dtype (or upcast_dtype);
    -> (out (1, S, G, Dv), lse (1, G, S))"""
    if upcast_dtype is not None:
        q, k, v = (x.to(upcast_dtype) for x in (q, k, v))
    qs = q * scale                                                            # reorder_ops: q scaled first
    scores = torch.einsum("bthd,bshd->bhts", qs, k.expand(-1, -1, q.shape[2], -1))
    s = scores.shape[-1]
    mask = torch.ones(s, s, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(mask, float("-inf"))
    lse = torch.logsumexp(scores.float() if scores.dtype == torch.bfloat16 else scores, dim=-1)
    p = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.einsum("bhts,bshd->bthd", p, v.expand(-1, -1, q.shape[2], -1))
    return out, lse


def grouped(q, k, v, g, scale, dtype):
    """math path one K/V head at a time with autograd: (out, lse, dq, dk, dv) in `dtype` (None: q's dtype, bf16)"""
    hq, hkv = q.shape[2], k.shape[2]
    grp = hq // hkv
    outs, lses, dqs, dks, dvs = [], [], [], [], []
    for h in range(hkv):
        qh = q[:, :, h * grp:(h + 1) * grp].detach().clone().to(dtype or q.dtype).requires_grad_()
        kh = k[:, :, h:h + 1].detach().clone().to(dtype or k.dtype).requires_grad_()
        vh = v[:, :, h:h + 1].detach().clone().to(dtype or v.dtype).requires_grad_()
        out, lse = math_attention(qh, kh, vh, scale)
        dq, dk, dv = torch.autograd.grad(out, (qh, kh, vh), g[:, :, h * grp:(h + 1) * grp].to(out.dtype))
        outs.append(out.detach())
        lses.append(lse.detach())
        dqs.append(dq)
        dks.append(dk)
        dvs.append(dv)
        del out, lse
    return torch.cat(outs, 2), torch.cat(lses, 1), torch.cat(dqs, 2), torch.cat(dks, 2), torch.cat(dvs, 2)


def sdpa_reference(q, k, v, g, scale):
    """fp32 SDPA on the EFFICIENT_ATTENTION backend with autograd; K / V repeated to the query heads"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    hq, hkv = q.shape[2], k.shape[2]
    q32, k32, v32 = (x.detach().float().requires_grad_() for x in (q, k, v))
    qh = q32.transpose(1, 2)
    kh = k32.repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
    vh = v32.repeat_interleave(hq // hkv, dim=2).transpose(1, 2)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale)
    dq, dk, dv = torch.autograd.grad(out, (q32, k32, v32), g.float().transpose(1, 2))
    with torch.no_grad():
        res = torch.ops.aten._scaled_dot_product_efficient_attention(qh.detach(), kh.detach(), vh.detach(), None,
                                                                    True, 0.0, True, scale=scale)
    lse = res[1][..., :q.shape[1]]
    return out.transpose(1, 2).detach(), lse.detach(), dq, dk, dv


def judge(lib, ref, pt):
    r16 = ref.to(torch.bfloat16)
    atol = 2 * float(((r16 + 0.3) - 0.3 - r16).abs().max())
    d_lib, d_pt = float((lib.double() - ref.double()).abs().max()), float((pt.double() - ref.double()).abs().max())
    return dict(max_abs=d_lib, pt_max_abs=d_pt, atol=atol, bound=2 * d_pt + atol, ok=d_lib <= 2 * d_pt + atol,
                ratio=d_lib / max(d_pt, 1e-30))


def timed(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def alternatives(q, k, v, g, scale):
    """torch SDPA cuDNN / flash backends on the same shapes: forward + backward, or the error"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    out = {}
    hq, hkv = q.shape[2], k.shape[2]
    for name, be in (("cudnn", SDPBackend.CUDNN_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION)):
        try:
            qh = q.detach().transpose(1, 2).requires_grad_()
            kh = k.detach().repeat_interleave(hq // hkv, 2).transpose(1, 2).requires_grad_()
            vh = v.detach().repeat_interleave(hq // hkv, 2).transpose(1, 2).requires_grad_()
            gh = g.transpose(1, 2)

            def run():
                with sdpa_kernel([be]):
                    o = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale)
                torch.autograd.grad(o, (qh, kh, vh), gh)
            out[name] = dict(runs=True, fwd_bwd_ms=timed(run))
        except Exception as e:  # noqa: BLE001  (the error is the result)
            out[name] = dict(runs=False, error=f"{type(e).__name__}: {str(e)[:300]}")
    return out


def point(p, seed):
    from flash_attn_interface import flash_attn_func
    torch.manual_seed(seed)
    s, hq, hkv, d, dv = p["s"], p["hq"], p["hkv"], p["d"], p["dv"]
    q = torch.randn(1, s, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, s, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, s, hkv, dv, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(1, s, hq, dv, device="cuda", dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(d)
    row = dict(p, reference=ref_path(s), pt="math bf16 (no upcast), per K/V head", seed=seed)
    t0 = time.time()
    try:
        ql, kl, vl = (x.detach().clone().requires_grad_() for x in (q, k, v))
        out, lse = flash_attn_func(ql, kl, vl, causal=True, return_attn_probs=True)
        dq, dk, dvv = torch.autograd.grad(out, (ql, kl, vl), g)
        row["fa3_fwd_bwd_ms"] = timed(lambda: torch.autograd.grad(
            flash_attn_func(ql, kl, vl, causal=True), (ql, kl, vl), g))
    except Exception as e:  # noqa: BLE001
        row.update(fa3_error=f"{type(e).__name__}: {str(e)[:400]}", ok=False)
        if p["d"] != p["dv"]:
            row["alternatives"] = alternatives(q, k, v, g, scale)
        return row
    if s <= 8192:
        ref = grouped(q, k, v, g, scale, torch.float64 if s <= 4096 else torch.float32)
    else:
        ref = sdpa_reference(q, k, v, g, scale)
    pt = grouped(q, k, v, g, scale, None)
    names = ("out", "lse", "dq", "dk", "dv")
    lib = (out, lse, dq, dk, dvv)
    res = {}
    for n, a, r, b in zip(names, lib, ref, pt):
        if n == "lse":
            dlt = (a.double() - r.double()).abs()
            res[n] = dict(max_abs=float(dlt.max()), ok=bool((dlt <= 1e-3 + 1e-3 * r.double().abs()).all()))
        else:
            res[n] = judge(a, r, b)
    row.update(checks=res, ok=all(x["ok"] for x in res.values()), seconds=time.time() - t0)
    return row


def main(out_path):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    pts = sorted(REQUIRED + PROBE, key=lambda p: -p["s"] * p["s"] * p["hq"] * (p["d"] + p["dv"]))
    mine = []
    for j, p in enumerate(pts):
        if j % world == rank:
            try:
                mine.append(point(p, seed=j))
            except Exception as e:  # noqa: BLE001  (an OOM or other failure is recorded, not hidden)
                mine.append(dict(p, ok=False, error=f"{type(e).__name__}: {str(e)[:400]}"))
            torch.cuda.empty_cache()
    rows = [None] * world
    dist.all_gather_object(rows, mine)
    if rank == 0:
        rows = sorted((r for rs in rows for r in rs), key=lambda r: (r["d"], r["hq"], r["s"]))
        import flash_attn_interface, flash_attn_config, hashlib
        so = os.path.join(os.path.dirname(flash_attn_interface.__file__), "flash_attn_3", "_C.abi3.so")
        meta = dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    fa3_so_sha256=hashlib.sha256(open(so, "rb").read()).hexdigest(),
                    fa3_build_flags=flash_attn_config.CONFIG["build_flags"], device=torch.cuda.get_device_name())
        json.dump(dict(meta=meta, rows=rows), open(out_path, "w"), indent=1)
        print(json.dumps(meta))
        for r in rows:
            if "checks" in r:
                c = r["checks"]
                parts = [f"{n} {c[n]['max_abs']:.3e}" + (f" <= {c[n]['bound']:.3e}" if "bound" in c[n] else "")
                         + f" {c[n]['ok']}" for n in ("out", "lse", "dq", "dk", "dv")]
                print(f"{r['kind']} d {r['d']}/{r['dv']} Hq {r['hq']} Hkv {r['hkv']} S {r['s']}: ok {r['ok']} | "
                      + " | ".join(parts) + f" | FA3 fwd+bwd {r['fa3_fwd_bwd_ms']:.3f} ms | ref {r['reference']}",
                      flush=True)
            else:
                print(f"{r['kind']} d {r['d']}/{r['dv']} Hq {r['hq']} Hkv {r['hkv']} S {r['s']}: FAILED "
                      f"{r.get('fa3_error') or r.get('error')} alternatives {r.get('alternatives')}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1])
