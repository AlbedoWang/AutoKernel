"""Llama-3 decode / prefill on one 8-GPU node with the best existing kernels -- the tier-3 baseline of EVAL_SPEC §6 for
l8b / l70b {decode_model_B{b}_N8192, prefill_model_T8192} (motivation-harness rules: the fastest library kernel per op,
CUDA graphs, the same model and shapes as our graphs).  Ported from motiv/sweep/llama_decode_plans.py (the plan sweep of the
motivation experiment) with its kernel table replaced:
  RMSNorm (+ residual add)   FlashInfer rmsnorm / fused_add_rmsnorm
  GEMMs                      cuBLAS (torch.mm)
  decode attention           FlashInfer BatchDecodeWithPagedKVCacheWrapper (paged NHD cache, tensor cores for GQA,
                             CUDA-graph mode)
  prefill attention          FlashAttention-3 (flash_attn_interface.flash_attn_func, causal)
  SwiGLU                     FlashInfer silu_and_mul
  all-reduce (--ar)          nccl | oneshot | twoshot | multimem (torch symmetric memory; NVSwitch multicast for multimem)
Plans (--plan): tp = Megatron tensor parallel (fused QKV and w1|w3 column-parallel, wo / w2 row-parallel + all-reduce,
vocab-parallel embedding + all-reduce, vocab-parallel LM head); tp_kvseq (decode only) = tp linear layers with the KV
cache split by sequence (q / new k, v all-gathered, partial attention with log-sum-exp, all-to-all to the head owners).
Decode: one token per request updates position N-1, reads the updated cache and returns the final hidden state.
Prefill: B x S tokens, causal, vocabulary-sharded logits. --check compares the same step with plain Torch kernels.
usage: torchrun --nproc_per_node=8 -m autokernel.baselines.llama_tp --model 8b --mode decode --batch 8 --ctx 8192 \
           [--plan tp] [--ar nccl] [--check] [--kernels best] [--out bl_llama.jsonl]
--kernels plain: time the step on the plain torch kernel table of --check (torch SDPA, torch rms_norm, cuBLAS, NCCL) --
the framework-native-kernels baseline strength (Mirage's end-to-end baseline), same plan, weights and CUDA graph."""
import argparse
import json
import os
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

MODELS = {"8b": dict(E=4096, L=32, Hq=32, Hkv=8, D=128, Fd=14336), "70b": dict(E=8192, L=80, Hq=64, Hkv=8, D=128, Fd=28672)}
VOCAB = 128256
EPS = 1e-5
THETA = 500000.0
PAGE = 16


def gen(shape, seed, scale=0.02):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape, generator=g, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)


# ------------------------------------------------------------------------------------------------ all-reduce
class AllReduce:
    """x [.., E] bf16 summed over the ranks, by --ar; symmetric-memory variants copy into a registered buffer"""

    def __init__(self, kind, n):
        self.kind, self.n, self.bufs = kind, n, {}
        if kind != "nccl":
            import torch.distributed._symmetric_memory as symm_mem
            self.symm = symm_mem
            self.group = dist.group.WORLD.group_name
            symm_mem.enable_symm_mem_for_group(self.group)

    def _buf(self, shape, dtype):
        key = (tuple(shape), dtype)
        if key not in self.bufs:
            b = self.symm.empty(shape, dtype=dtype, device="cuda")
            self.symm.rendezvous(b, self.group)
            self.bufs[key] = b
        return self.bufs[key]

    def __call__(self, x):
        if self.kind == "nccl":
            x = x.contiguous()
            dist.all_reduce(x)
            return x
        b = self._buf(x.shape, x.dtype)
        b.copy_(x)
        if self.kind == "oneshot":
            return torch.ops.symm_mem.one_shot_all_reduce(b, "sum", self.group)
        if self.kind == "twoshot":
            torch.ops.symm_mem.two_shot_all_reduce_(b, "sum", self.group)
        else:
            torch.ops.symm_mem.multimem_all_reduce_(b, "sum", self.group)
        return b.clone()


def ag_heads(x, n):
    """[B, h, D] -> [B, n*h, D]"""
    out = torch.empty((n,) + tuple(x.shape), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(out, x.contiguous())
    return out.permute(1, 0, 2, 3).reshape(x.shape[0], n * x.shape[1], x.shape[2])


# ------------------------------------------------------------------------------------------------ kernels
class Best:
    name = "best"

    def __init__(self, ar):
        import flashinfer
        self.fi, self.ar = flashinfer, ar

    def rmsnorm(self, x, g):
        return self.fi.norm.rmsnorm(x, g, EPS)

    def add_rmsnorm(self, x, res, g):                  # res += x; return rmsnorm(res) (FlashInfer: in place on x / res)
        x = x.contiguous()
        self.fi.norm.fused_add_rmsnorm(x, res, g, EPS)
        return x

    @staticmethod
    def mm(x, w):
        return x @ w

    def silu_mul(self, gu):
        return self.fi.activation.silu_and_mul(gu)

    @staticmethod
    def prefill_attn(q, k, v):                       # [B, S, h, D], causal
        from flash_attn_interface import flash_attn_func
        out = flash_attn_func(q, k, v, causal=True)
        return out[0] if isinstance(out, tuple) else out


class Plain:
    """the reference kernels of --check (torch / SDPA / NCCL)"""
    name = "plain"

    def __init__(self, ar):
        self.ar = ar

    @staticmethod
    def rmsnorm(x, g):
        return F.rms_norm(x, (x.shape[-1],), g, EPS)

    def add_rmsnorm(self, x, res, g):
        res.add_(x)
        return self.rmsnorm(res, g)

    @staticmethod
    def mm(x, w):
        return x @ w

    @staticmethod
    def silu_mul(gu):
        a, b = gu.chunk(2, -1)
        return F.silu(a) * b

    @staticmethod
    def prefill_attn(q, k, v):
        rep = q.shape[2] // k.shape[2]
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(rep, 2).transpose(1, 2),
                                           v.repeat_interleave(rep, 2).transpose(1, 2), is_causal=True)
        return o.transpose(1, 2)


def rope(x, pos, D):
    """x [T, h, D], pos [T] (interleaved pairs, Llama form)"""
    inv = 1.0 / THETA ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    ang = pos.float()[:, None] * inv[None]
    cos, sin = torch.cos(ang)[:, None], torch.sin(ang)[:, None]
    x2 = x.float().view(*x.shape[:-1], -1, 2)
    a, b = x2[..., 0], x2[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).to(x.dtype)


# ------------------------------------------------------------------------------------------------ weights / cache
class Model:
    """random weights drawn shard by shard (seeds per layer, matrix and rank: no full matrix is ever materialized -- a
    70B layer's full w1 alone is 0.9 GB in fp32, next to the 43 GB KV cache of B128 x N8192 on one GPU); decode: a paged
    KV cache (pages of PAGE positions, NHD) holding the local KV heads (tp) or a sequence slice of all (tp_kvseq).
    --check compares two kernel tables on the same Model, so the shards need not equal a TP split of one global draw."""

    def __init__(self, cfg, plan, mode, B, ctx, rank, n):
        E, Hq, Hkv, D, Fd = cfg["E"], cfg["Hq"], cfg["Hkv"], cfg["D"], cfg["Fd"]
        hq, hk, fd = Hq // n, Hkv // n, Fd // n

        def shard(shape, l, j, scale=0.02):
            return gen(shape, (1000 * l + j) * 64 + rank, scale)
        self.layers = []
        for l in range(cfg["L"]):
            d = dict(g1=torch.ones(E, dtype=torch.bfloat16, device="cuda"), g2=torch.ones(E, dtype=torch.bfloat16, device="cuda"))
            d["wqkv"] = shard((E, (hq + 2 * hk) * D), l, 0)
            d["wo"] = shard((hq * D, E), l, 3)
            d["w13"] = shard((E, 2 * fd), l, 4)
            d["w2"] = shard((fd, E), l, 6)
            if mode == "decode":
                heads, n_ctx = (Hkv, ctx // n) if plan == "tp_kvseq" else (hk, ctx)
                pages = B * ((n_ctx + PAGE - 1) // PAGE)
                d["kc"] = gen((pages, PAGE, heads, D), 500000 + 2 * l + 17 * rank, 1.0)
                d["vc"] = gen((pages, PAGE, heads, D), 500001 + 2 * l + 17 * rank, 1.0)
            self.layers.append(d)
        self.emb = gen((VOCAB // n, E), 7 * 64 + rank, 1.0)             # vocab-parallel embedding
        self.lm = gen((E, VOCAB // n), 8 * 64 + rank)                    # vocab-parallel LM head
        self.gf = torch.ones(E, dtype=torch.bfloat16, device="cuda")
        torch.cuda.empty_cache()

    def param_bytes(self):
        return sum(t.numel() * 2 for d in self.layers for k, t in d.items() if k not in ("kc", "vc")) + (self.emb.numel() + self.lm.numel()) * 2


# ------------------------------------------------------------------------------------------------ steps
def make_decode(cfg, plan, M, n, rank, B, ctx, K, fi_wrappers):
    E, Hq, Hkv, D = cfg["E"], cfg["Hq"], cfg["Hkv"], cfg["D"]
    hq, hk = Hq // n, Hkv // n
    pos = ctx - 1
    n_ctx = ctx // n if plan == "tp_kvseq" else ctx
    ppr = (n_ctx + PAGE - 1) // PAGE                  # pages per request
    owner = pos // n_ctx if plan == "tp_kvseq" else rank
    lpos = pos - owner * n_ctx if plan == "tp_kvseq" else pos
    slot = (torch.arange(B, device="cuda") * ppr * PAGE + lpos)           # flat cache row of position pos per request
    posv = torch.full((B,), pos, device="cuda", dtype=torch.int64)
    inv = THETA ** (-torch.arange(0, D, 2, device="cuda", dtype=torch.float32) / D)
    angles = torch.arange(ctx, device="cuda", dtype=torch.float32)[:, None] * inv
    cos, sin = angles.cos(), angles.sin()
    lo = rank * (VOCAB // n)

    def rotate(x, c, s):
        a, b = x.float().chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1).to(x.dtype)

    def attend(q, kc, vc, l):
        if isinstance(K, Best):
            return fi_wrappers.run(q, (kc, vc), return_lse=plan == "tp_kvseq")
        # plain: dense SDPA over the pages of each request
        k = kc.view(B, ppr * PAGE, kc.shape[2], D)[:, :n_ctx]
        v = vc.view(B, ppr * PAGE, vc.shape[2], D)[:, :n_ctx]
        rep = q.shape[1] // k.shape[2]
        if plan != "tp_kvseq":
            return F.scaled_dot_product_attention(q.unsqueeze(2), k.repeat_interleave(rep, 2).transpose(1, 2),
                                                  v.repeat_interleave(rep, 2).transpose(1, 2)).squeeze(2)
        kk, vv = k.repeat_interleave(rep, 2).float(), v.repeat_interleave(rep, 2).float()
        s = torch.einsum("bhd,bnhd->bhn", q.float(), kk) * D ** -0.5
        lse = torch.logsumexp(s, -1)
        o = torch.einsum("bhn,bnhd->bhd", torch.softmax(s, -1), vv)
        return o.to(q.dtype), lse

    def step(tokens):
        loc = tokens - lo
        ok = (loc >= 0) & (loc < VOCAB // n)
        h = K.ar(F.embedding(loc.clamp(0, VOCAB // n - 1), M.emb) * ok[:, None])            # [B, E]
        res = h
        x = K.rmsnorm(h, M.layers[0]["g1"])
        for l, Lw in enumerate(M.layers):
            qkv = K.mm(x, Lw["wqkv"])
            q, k, v = qkv.split([hq * D, hk * D, hk * D], -1)
            c, s = cos.index_select(0, posv)[:, None], sin.index_select(0, posv)[:, None]
            q, k = rotate(q.reshape(B, hq, D), c, s), rotate(k.reshape(B, hk, D), c, s)
            v = v.reshape(B, hk, D)
            if plan == "tp":
                Lw["kc"].view(-1, hk, D).index_copy_(0, slot, k)
                Lw["vc"].view(-1, hk, D).index_copy_(0, slot, v)
                o = attend(q, Lw["kc"], Lw["vc"], l)
            else:                                                              # tp_kvseq
                qa, ka, va = ag_heads(q, n), ag_heads(k, n), ag_heads(v, n)
                if rank == owner:
                    Lw["kc"].view(-1, Hkv, D).index_copy_(0, slot, ka)
                    Lw["vc"].view(-1, Hkv, D).index_copy_(0, slot, va)
                op, lse = attend(qa, Lw["kc"], Lw["vc"], l)                    # [B, Hq, D], [B, Hq]
                so = op.view(B, n, hq, D).permute(1, 0, 2, 3).contiguous()
                sl = lse.float().view(B, n, hq).permute(1, 0, 2).contiguous()
                ro, rl = torch.empty_like(so), torch.empty_like(sl)
                dist.all_to_all_single(ro, so)
                dist.all_to_all_single(rl, sl)
                if isinstance(K, Best):                  # FlashInfer's own merge (its lse convention)
                    o = K.fi.merge_states(ro.permute(1, 0, 2, 3).contiguous(), rl.permute(1, 0, 2).contiguous())[0]
                    o = o.to(torch.bfloat16)
                else:
                    m = rl.amax(0, keepdim=True)
                    w = torch.exp(rl - m)
                    o = ((w.unsqueeze(-1) * ro.float()).sum(0) / w.sum(0).unsqueeze(-1)).to(torch.bfloat16)
            y = K.ar(K.mm(o.reshape(B, hq * D), Lw["wo"]))
            x = K.add_rmsnorm(y, res, Lw["g2"])
            z = K.ar(K.mm(K.silu_mul(K.mm(x, Lw["w13"])), Lw["w2"]))
            x = K.add_rmsnorm(z, res, M.layers[l + 1]["g1"] if l + 1 < len(M.layers) else M.gf)
        return x                                                               # [B, E], as in vLLM bench forward
    return step


def make_prefill(cfg, M, n, rank, B, S, K):
    E, Hq, Hkv, D = cfg["E"], cfg["Hq"], cfg["Hkv"], cfg["D"]
    hq, hk = Hq // n, Hkv // n
    T = B * S
    posv = torch.arange(S, device="cuda").repeat(B)
    lo = rank * (VOCAB // n)

    def step(tokens):
        loc = tokens.reshape(-1) - lo
        ok = (loc >= 0) & (loc < VOCAB // n)
        h = K.ar(F.embedding(loc.clamp(0, VOCAB // n - 1), M.emb) * ok[:, None])            # [T, E]
        res = h
        x = K.rmsnorm(h, M.layers[0]["g1"])
        for l, Lw in enumerate(M.layers):
            qkv = K.mm(x, Lw["wqkv"])
            q, k, v = qkv.split([hq * D, hk * D, hk * D], -1)
            q, k = rope(q.reshape(T, hq, D), posv, D), rope(k.reshape(T, hk, D), posv, D)
            o = K.prefill_attn(q.view(B, S, hq, D), k.view(B, S, hk, D), v.reshape(B, S, hk, D))
            y = K.ar(K.mm(o.reshape(T, hq * D), Lw["wo"]))
            x = K.add_rmsnorm(y, res, Lw["g2"])
            z = K.ar(K.mm(K.silu_mul(K.mm(x, Lw["w13"])), Lw["w2"]))
            x = K.add_rmsnorm(z, res, M.layers[l + 1]["g1"] if l + 1 < len(M.layers) else M.gf)
        return K.mm(x, M.lm)                                                   # [T, V/n]
    return step


def decode_wrapper(cfg, plan, B, ctx, n):
    """FlashInfer's paged decode attention, planned once for the fixed shapes (CUDA-graph mode)"""
    import flashinfer
    Hq, Hkv, D = cfg["Hq"], cfg["Hkv"], cfg["D"]
    heads_q, heads_k, n_ctx = (Hq, Hkv, ctx // n) if plan == "tp_kvseq" else (Hq // n, Hkv // n, ctx)
    ppr = (n_ctx + PAGE - 1) // PAGE
    indptr = torch.arange(B + 1, device="cuda", dtype=torch.int32) * ppr
    indices = torch.arange(B * ppr, device="cuda", dtype=torch.int32)
    last = torch.full((B,), n_ctx - (ppr - 1) * PAGE, device="cuda", dtype=torch.int32)
    ws = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_cuda_graph=True, use_tensor_cores=heads_q != heads_k,
                                                      paged_kv_indptr_buffer=indptr, paged_kv_indices_buffer=indices,
                                                      paged_kv_last_page_len_buffer=last)
    w.plan(indptr, indices, last, heads_q, heads_k, D, PAGE, data_type=torch.bfloat16, q_data_type=torch.bfloat16)
    w._ak_keep = (ws, indptr, indices, last)
    return w


def timed(fn, iters=20, trials=7):
    from autokernel.runtime.harness import time_graph

    with torch.no_grad():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        res = []
        replay = SimpleNamespace(plan=SimpleNamespace(pred_us=0), replay=g.replay)
        stats = time_graph(replay, n_replays=iters, trials=trials, warm=3, samples=res)
    return stats["ms"], res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="8b", choices=sorted(MODELS))
    ap.add_argument("--mode", default="decode", choices=["decode", "prefill"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=8192, help="decode: KV-cache positions N")
    ap.add_argument("--seq", type=int, default=1024, help="prefill: tokens per sequence S")
    ap.add_argument("--plan", default="tp", choices=["tp", "tp_kvseq"])
    ap.add_argument("--ar", default="nccl", choices=["nccl", "oneshot", "twoshot", "multimem"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--kernels", default="best", choices=["best", "plain"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rank, n = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    cfg = MODELS[args.model]
    wl = (f"l{args.model}_decode_full_model_B{args.batch}_N{args.ctx}" if args.mode == "decode"
          else f"l{args.model}_prefill_model_T{args.batch * args.seq}")
    rec = dict(impl=f"{args.kernels}_kernels_tp", workload=wl, model=args.model, mode=args.mode, batch=args.batch, ctx=args.ctx,
               seq=args.seq, plan=args.plan, ar=args.ar, world=n)
    t0 = time.time()
    try:
        if args.mode == "prefill" and args.plan != "tp":
            raise ValueError("prefill: plan tp only")
        g = torch.Generator(device="cuda").manual_seed(3)
        shape = (args.batch,) if args.mode == "decode" else (args.batch, args.seq)
        tokens = torch.randint(0, VOCAB, shape, generator=g, device="cuda")
        M = Model(cfg, args.plan, args.mode, args.batch, args.ctx, rank, n)
        ar = AllReduce(args.ar, n)
        K = Best(ar) if args.kernels == "best" else Plain(ar)
        if args.mode == "decode":
            w = decode_wrapper(cfg, args.plan, args.batch, args.ctx, n) if args.kernels == "best" else None
            step = make_decode(cfg, args.plan, M, n, rank, args.batch, args.ctx, K, w)
        else:
            step = make_prefill(cfg, M, n, rank, args.batch, args.seq, K)
        snap = None
        if args.check and args.mode == "decode":      # the step writes one cache row per request (position N-1): keep those
            n_ctx = args.ctx // n if args.plan == "tp_kvseq" else args.ctx
            lpos = (args.ctx - 1) % n_ctx if args.plan == "tp_kvseq" else args.ctx - 1
            ppr = (n_ctx + PAGE - 1) // PAGE
            rows = torch.arange(args.batch, device="cuda") * ppr * PAGE + lpos
            heads = M.layers[0]["kc"].shape[2]
            snap = (rows, [(Lw["kc"].view(-1, heads, cfg["D"])[rows].clone(), Lw["vc"].view(-1, heads, cfg["D"])[rows].clone())
                           for Lw in M.layers])
        with torch.no_grad():
            out = step(tokens).float().clone()
        if args.check:                    # the same step, plain torch kernels, same weights and initial cache
            if snap is not None:
                rows, saved = snap
                for Lw, (kc, vc) in zip(M.layers, saved):
                    Lw["kc"].view(-1, kc.shape[1], kc.shape[2]).index_copy_(0, rows, kc)
                    Lw["vc"].view(-1, vc.shape[1], vc.shape[2]).index_copy_(0, rows, vc)
                del snap, saved
            P = Plain(AllReduce("nccl", n))
            ref_step = (make_decode(cfg, args.plan, M, n, rank, args.batch, args.ctx, P, None) if args.mode == "decode"
                        else make_prefill(cfg, M, n, rank, args.batch, args.seq, P))
            with torch.no_grad():
                ref = ref_step(tokens).float()
            e = torch.tensor([float((out - ref).norm() / ref.norm().clamp_min(1e-12))], device="cuda", dtype=torch.float64)
            dist.all_reduce(e, op=dist.ReduceOp.MAX)
            rec["relL2_vs_plain"] = e.item()
            del ref
        torch.cuda.reset_peak_memory_stats()
        ms, raw = timed(lambda: step(tokens))
        rec.update(status="OK", ms=ms, raw=raw, finite=bool(torch.isfinite(out).all().item()),
                   param_GB=M.param_bytes() / 2 ** 30, peak_GB=torch.cuda.max_memory_allocated() / 2 ** 30,
                   setup_s=time.time() - t0)
    except Exception as ex:  # noqa: BLE001 (an infeasible configuration is a row)
        rec.update(status="ERR", error=f"{type(ex).__name__}: {str(ex)[:300]}", setup_s=time.time() - t0)
        if rank == 0:
            import traceback
            traceback.print_exc()
    if rank == 0:
        print(json.dumps({k: v for k, v in rec.items() if k != "raw"}), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
