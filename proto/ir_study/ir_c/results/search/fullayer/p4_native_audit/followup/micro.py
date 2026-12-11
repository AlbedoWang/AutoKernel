"""Follow-up D / F counterfactuals: library calls only, one GPU, bf16, each timed with CUDA events around single calls
(3 warm-ups, 10 calls, median and range).
D  C6 attention as each side of pair (1) calls it, per device: 16 heads (128 / 8), S = 32768 queries and keys, q / k
   head dim 192, v 128, causal, scale 192^-1/2, cuDNN SDPA (the kernel both traces ran):
     ours    our executor's operand layout (each tensor dense in its traced leaf-axis order, the per-device box:
             heads / 8) viewed to (B, H, S, D) by runtime/lib._to4, called as runtime/lib._sdpa_cudnn does
             (aten._scaled_dot_product_cudnn_attention, compute_log_sumexp=True)
     native  DeepSpeed-Ulysses' operands: [b, s, h, d] contiguous after the all-to-all, transposed to (B, H, S, D) by
             ulysses.py's local(), through transformers' sdpa path = F.scaled_dot_product_attention under
             sdpa_kernel(CUDNN_ATTENTION) in inference mode (no log-sum-exp)
   and the two crossings (our layout without the log-sum-exp; the native layout with it), to separate layout from the
   statistic.
F  C6 low-rank projections, F.linear(x[M, 7168], W[N, 7168]) for wq_a (N 1536) and wkv_a (N 576) at M = 32768 (the
   full sequence: TorchTitan, every rank) and M = 4096 (the sequence shard: ours).
usage: python -P micro.py OUT.json PLAN.json   (ak_env; one GPU; PYTHONPATH the repository; PLAN: our C6
       ulysses|sp fused plan, whose attention family gives the per-device cut)"""
import json
import statistics
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def timed(fn, warm=3, n=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return dict(ms=statistics.median(ts), min=min(ts), max=max(ts), samples=ts)


def ours_operands(plan):
    """q, k, v of the attention op `plan` (an export_plans.py record) computes, in our executor's layout: dense in the
    traced leaf-axis order at the per-device extent the op's family cuts (axis size / the product of its digits on
    it), viewed by lib._to4"""
    from autokernel.runtime import lib
    from autokernel.runtime.dispatch import attention_roles
    from proto.ir_study.common.cases import case
    rec = json.load(open(plan))
    cs = case(rec["case"], "full")
    g = cs.g
    fam = next(f for f in rec["program"]["families"] if g.op_by_name(f["op"]).kind == "attention")
    op = g.op_by_name(fam["op"])
    cut = {}
    for d in fam["digits"]:
        cut[d["axis"]] = cut.get(d["axis"], 1) * d["n"]
    out = []
    for t in op.inputs[:3]:
        axes, batch, head, seq, inner = attention_roles(g, op, t)
        sizes = [g.axes[a].size // cut.get(a, 1) for a in axes]
        x = torch.randn(sizes, device="cuda", dtype=torch.bfloat16)
        y = lib._to4(g, op, t, x)
        out.append((t, axes, (batch, head, seq, inner), sizes, y))
    return op, out


def main(path):
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    rec = {}
    from autokernel.runtime import lib
    op, ops = ours_operands(sys.argv[2])
    qh, kh, vh = (y for *_, y in ops)
    scale = 192 ** -0.5
    rec["ours_layout"] = [dict(tensor=t, leaf_axes=list(axes), roles=[list(r) for r in roles], storage_shape=sizes,
                               view_shape=list(y.shape), view_stride=list(y.stride()))
                          for t, axes, roles, sizes, y in ops]
    S, H = qh.shape[2], qh.shape[0] * qh.shape[1]     # per-device heads: ours may carry them as the library batch
    qn = torch.randn(1, S, H, 192, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    kn = torch.randn(1, S, H, 192, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    vn = torch.randn(1, S, H, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    rec["native_layout"] = [dict(view_shape=list(x.shape), view_stride=list(x.stride())) for x in (qn, kn, vn)]
    cudnn = torch.ops.aten._scaled_dot_product_cudnn_attention
    with torch.inference_mode():
        rec["D"] = {
            "ours (lib._sdpa_cudnn, LSE)": timed(lambda: lib._sdpa_cudnn(qh, kh, vh, True, scale)),
            "ours layout, no LSE": timed(lambda: cudnn(qh, kh, vh, None, False, 0.0, True, False, scale=scale)),
            "native (F.sdpa cuDNN, inference)": timed(lambda: _sdpa(qn, kn, vn, scale)),
            "native layout, LSE": timed(lambda: cudnn(qn, kn, vn, None, True, 0.0, True, False, scale=scale)),
        }
        rec["F"] = {}
        for name, n_out in (("wq_a", 1536), ("wkv_a", 576)):
            w = torch.randn(n_out, 7168, device="cuda", dtype=torch.bfloat16) / 84.7
            for m in (32768, 4096):
                x = torch.randn(m, 7168, device="cuda", dtype=torch.bfloat16)
                rec["F"][f"{name} M={m} N={n_out}"] = timed(lambda: F.linear(x, w))
    for part in ("D", "F"):
        for k, v in rec[part].items():
            print(f"{part} | {k} | {v['ms']:.3f} ms ({v['min']:.3f}-{v['max']:.3f})", flush=True)
    print("ours layout:", json.dumps(rec["ours_layout"]))
    print("native layout:", json.dumps(rec["native_layout"]))
    json.dump(rec, open(path, "w"), indent=1)


def _sdpa(q, k, v, scale):
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


if __name__ == "__main__":
    main(sys.argv[1])
