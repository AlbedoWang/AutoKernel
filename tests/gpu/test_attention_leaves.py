"""G1 of the library attention leaves on one GPU (PLAN_next M5.1 / M5.2): every implementation runtime/dispatch.py can
name -- cuDNN / flash SDPA with the op's scale, FlashAttention-3 with soft-capping, FlashInfer's MLA decode kernel, the
exact key-chunked fallback for the variants no library has (sigmoid, soft-cap without FA3, causal pieces at global query
positions) -- in bf16 against the fp64 definition; and dispatch() names the implementation that ran.
usage (one GPU):  python -m tests.gpu.test_attention_leaves"""
import math
import os
import sys
from types import SimpleNamespace

import torch


def ref(q, k, v, scale, causal=False, cap=None, norm="softmax", bias=0.0, parts=(), q_pos=None):
    q, k, v = (x.double().cpu() for x in (q, k, v))
    s = torch.einsum("bhsd,bhkd->bhsk", q, k)
    for a, b in parts:
        s = s + torch.einsum("bhsd,bhkd->bhsk", a.double().cpu(), b.double().cpu())
    s = s * scale
    if cap:
        s = cap * torch.tanh(s / cap)
    S, K = s.shape[-2:]
    if causal:
        qp = torch.arange(K - S, K) if q_pos is None else q_pos.cpu()
        s = s.masked_fill(torch.arange(K)[None, :] > qp[:, None], -float("inf"))
    if norm == "sigmoid":
        return torch.einsum("bhsk,bhkd->bhsd", torch.sigmoid(s + bias), v), None
    lse = torch.logsumexp(s, -1, keepdim=True)
    return torch.einsum("bhsk,bhkd->bhsd", torch.exp(s - lse), v), lse


def rel(a, b):
    a, b = a.double().cpu(), b.double().cpu()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def main():
    from autokernel.runtime import lib
    dev = torch.device(os.environ.get("AK_TEST_DEVICE", "cuda:0"))     # (cpu: a plumbing smoke run, exact fallbacks)
    g = torch.Generator(device="cpu").manual_seed(0)
    bad = 0

    def case(name, spec, impl, shapes, causal=False, parts_shapes=(), q_pos=None, tol=2e-2):
        nonlocal bad
        (B, H, S, D), (K,) = shapes
        q = torch.randn(B, H, S, D, generator=g).to(dev, torch.bfloat16)
        k = torch.randn(B, H, K, D, generator=g).to(dev, torch.bfloat16)
        v = torch.randn(B, H, K, D, generator=g).to(dev, torch.bfloat16)
        parts = tuple((torch.randn(B, H, S, a, generator=g).to(dev, torch.bfloat16),
                       torch.randn(B, H, K, a, generator=g).to(dev, torch.bfloat16)) for a in parts_shapes)
        op = SimpleNamespace(spec=spec, kind="attention")
        try:
            o, lse = lib.attention_fwd4(op, q, k, v, causal, impl, parts, q_pos)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{name:34s} {impl:16s} ERROR {type(e).__name__}: {str(e)[:160]}")
            return
        scale = lib.attn_scale(op, D)
        wo, wl = ref(q, k, v, scale, causal, spec.get("softcap"), spec.get("norm", "softmax"), spec.get("sigmoid_bias", 0.0),
                     parts, q_pos)
        eo = rel(o, wo)
        el = rel(lse, wl) if wl is not None and lse is not None else 0.0
        ok = eo < tol and el < tol
        bad += not ok
        print(f"{name:34s} {impl:16s} {'OK  ' if ok else 'FAIL'} out {eo:.2e} lse {el:.2e}")

    for impl in ("cudnn", "flash"):
        # near-uniform weights (small scale, many keys): bf16 output; an ignored scale (1/sqrt(128)) errs by > 0.3
        case("softmax, op scale 0.05", dict(scale=0.05), impl, ((1, 8, 256, 128), (1024,)), tol=5e-2)
        case("softmax causal", dict(), impl, ((1, 8, 512, 128), (512,)), causal=True)
    case("softcap 50, causal (FA3)", dict(softcap=50.0), "fa3_softcap", ((1, 8, 512, 128), (512,)), causal=True)
    case("softcap 50 (FA3)", dict(softcap=50.0), "fa3_softcap", ((2, 8, 128, 128), (2048,)))
    case("softcap 50, chunked", dict(softcap=50.0), "torch_chunked", ((1, 8, 256, 128), (4096,)))
    case("sigmoid, bias -ln K", dict(norm="sigmoid", sigmoid_bias=-math.log(4096)), "torch_chunked", ((1, 8, 256, 128), (4096,)))
    qp = torch.cat([torch.arange(256, 384), torch.arange(1664, 1792)]).to(dev)
    case("softcap, zigzag rows (global pos)", dict(softcap=50.0), "torch_chunked", ((1, 8, 256, 128), (2048,)), causal=True, q_pos=qp)
    # absorbed MLA (DeepSeek-V2-Lite): one query token per request, 16 heads, latent 512 + rope 64; value = latent
    B, Hh, N = 32, 16, 4096
    for impl in ("flashinfer_mla", "sdpa_math_parts"):
        qn = torch.randn(1, B, Hh, 512, generator=g).to(dev, torch.bfloat16)
        c = torch.randn(1, B, N, 512, generator=g).to(dev, torch.bfloat16)
        qr = torch.randn(1, B, Hh, 64, generator=g).to(dev, torch.bfloat16)
        kr = torch.randn(1, B, N, 64, generator=g).to(dev, torch.bfloat16)
        op = SimpleNamespace(spec=dict(scale=1.0 / math.sqrt(192), score_parts=((3, 4),)), kind="attention")
        try:
            o, lse = lib.attention_fwd4(op, qn, c, c, False, impl, ((qr, kr),))
            wo, wl = ref(qn, c, c, 1.0 / math.sqrt(192), parts=((qr, kr),))
            eo, el = rel(o, wo), rel(lse, wl)
            ok = eo < 2e-2 and el < 2e-2
            print(f"{'MLA absorbed B32 H16 N4096':34s} {impl:16s} {'OK  ' if ok else 'FAIL'} out {eo:.2e} lse {el:.2e}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{'MLA absorbed B32 H16 N4096':34s} {impl:16s} ERROR {type(e).__name__}: {str(e)[:160]}")
        bad += not ok
    # the name dispatch() gives on this machine for the suite's library leaves
    from autokernel.runtime.dispatch import dispatch
    from autokernel.workloads import mla
    from autokernel.workloads.registry import workload
    gm = mla.build("abs", B=32, N=8192, mesh=(("u", 8),))
    print("dispatch: MLA absorbed ->", dispatch(gm, gm.op_by_name("attn"), 1, 8192))
    for kind in ("softcap", "sigmoid", "diff"):
        gv, _ = workload(dict(kind="variant", variant=kind, mode="prefill", S=4096, mesh=[8]))
        ops = [o for o in gv.ops if o.kind == "attention"]
        print(f"dispatch: {kind} ->", [dispatch(gv, o) for o in ops])
    print("FAIL" if bad else "PASS", f"({bad} failing)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
