"""T0.4 I4 arms: the 4 decoder layers written on plain local tensors, every collective a PyTorch functional one, so that
torch.compile sees one graph in which Inductor can reorder cross-layer FSDP and in-layer TP / CP communication together
(what a future emit_inductor.py would output).  No DTensor, no spmd_types, no TorchTitan Linear modules.

Mesh (cp, tp), rank = c * tp + t (cp outer, as ParallelismContext orders it); rank r holds tokens [r S/8, (r+1) S/8).
  I4b  cp 1 x tp 8: TP + SP.  I4a  cp 2 x tp 4: TP + SP on the 4-rank groups, FSDP + 2-rank Ulysses on the 2-rank groups.
Parameters (TorchTitan's names and full shapes, the same deterministic values as every arm): the TP shard of each weight
(the contiguous block TorchTitan's TP gives it: wqkv rows = whole KV groups of QKVLinear's [n_kv, heads_per_kv + 2, dh]
layout, w13 rows dim 1, wo / w2 columns), and under I4a only its half along `dp_dim` -- every rank stores 1/8.
Per layer (inside torch.utils.checkpoint(use_reentrant=False): full activation remat, the block input saved):
  weights   I4a: _ShardedParam all-gathers the stored half over the cp group (bf16) -> the TP shard; its backward sums
            the gradient in fp32 (TorchTitan PrecisionConfig.reduce_dtype default) and reduce-scatters it over the cp
            group (the fp32 reduce-scatter moves twice the bytes of the bf16 all-gather).  Norm weights are
            TP-replicated (SP; under I4a also halved over the cp group): their fp32 gradient is all-reduced over the
            tp group first (I4b: over all 8 ranks, the tp group), then reduce-scattered over the cp group (I4a).
  attention RMSNorm -> ColumnParallel QKV: funcol.all_gather_tensor_autograd(x, gather_dim=1, tp) + F.linear
            [1, S/cp, rows/tp] -> QKVLinear's split -> RoPE (TorchTitan ComplexRoPE's cache, rotated by its compiled
            path _RotatePairs) -> I4a: all_to_all_single over the cp group (tokens -> heads, whole sequence, Hq 8 / Hkv
            1) -> varlen attention with FLASH_ATTENTION (FA3; TorchTitan VarlenInnerAttention's call) -> reverse
            all_to_all_single -> RowParallel wo: F.linear + funcol.reduce_scatter_tensor_autograd(sum, scatter_dim=1)
  MLP       RMSNorm -> ColumnParallel w13 (stacked gate / up) -> silu(gate) * up -> RowParallel w2; tp group only
  residuals as TorchTitan's Llama3 block: h = x + attn, out = h + ffn"""
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.varlen import varlen_attn
from torch.utils.checkpoint import checkpoint

from ulysses_funcol import heads_to_tokens, tokens_to_heads


_F = torch.ops._c10d_functional


class _ShardedParam(torch.autograd.Function):
    """use of a stored weight shard (SimpleFSDP's pattern, functional ops + wait_tensor only):
    forward  all_gather_into_tensor over `dp` (group name, `dp_size` ranks) along `dim`, bf16; identity without dp
    backward gradient to fp32 (PrecisionConfig.reduce_dtype), all_reduce(sum) over `tp` for a TP-replicated weight
             (norm weights under SP: each TP rank holds the gradient of its own tokens), reduce_scatter_tensor(sum)
             over `dp` along `dim`, back to the parameter dtype"""

    @staticmethod
    def forward(ctx, w, dim, dp, dp_size, tp):
        ctx.dim, ctx.dp, ctx.dp_size, ctx.tp, ctx.dtype = dim, dp, dp_size, tp, w.dtype
        if dp is None:
            return w.view_as(w)
        out = _F.wait_tensor(_F.all_gather_into_tensor(w.contiguous(), dp_size, dp))     # stacked along dim 0
        return out if dim == 0 else torch.cat(out.chunk(dp_size, 0), dim)

    @staticmethod
    def backward(ctx, g):
        g = g.float()
        if ctx.tp is not None:
            g = _F.wait_tensor(_F.all_reduce(g.contiguous(), "sum", ctx.tp))
        if ctx.dp is not None:
            if ctx.dim != 0:
                g = torch.cat(g.chunk(ctx.dp_size, ctx.dim), 0)
            g = _F.wait_tensor(_F.reduce_scatter_tensor(g.contiguous(), "sum", ctx.dp_size, ctx.dp))
        return g.to(ctx.dtype), None, None, None, None


def column_parallel(x, w, tp):
    """[1, T/tp, K] -> [1, T, N/tp]: all-gather the tokens (backward: reduce-scatter sum), local GEMM"""
    return F.linear(funcol.all_gather_tensor_autograd(x, gather_dim=1, group=tp), w)


def row_parallel(y, w, tp):
    """[1, T, K/tp] -> [1, T/tp, N]: local GEMM (partial sums), reduce-scatter the tokens (backward: all-gather)"""
    return funcol.reduce_scatter_tensor_autograd(F.linear(y, w), "sum", scatter_dim=1, group=tp)


class TPFuncolLlama(nn.Module):
    def __init__(self, cfg, cp, tp, seq, rank):
        super().__init__()
        from torch.distributed.device_mesh import init_device_mesh
        lay = cfg.layers[0]
        att = lay.attention
        self.n_layers, self.dim = len(cfg.layers), cfg.dim
        self.n_heads, self.n_kv, self.dh = att.n_heads, att.n_kv_heads, att.rope.dim
        self.heads_per_kv = self.n_heads // self.n_kv
        self.ffn = lay.feed_forward.w2.in_features
        self.eps = lay.attention_norm.eps
        self.cp, self.tp, self.seq = cp, tp, seq
        self.c, self.t = rank // tp, rank % tp
        mesh = init_device_mesh("cuda", (cp, tp), mesh_dim_names=("cp", "tp"))
        self.tp_pg = mesh.get_group("tp")
        self.cp_pg = mesh.get_group("cp") if cp > 1 else None
        self.tp_name = self.tp_pg.group_name
        self.cp_name = self.cp_pg.group_name if cp > 1 else None
        rows = (self.n_heads + 2 * self.n_kv) * self.dh
        # name -> (full shape, tp_dim (None: TP-replicated), dp_dim: the dim the TP shard is halved along under cp)
        self.spec = {}
        for i in range(self.n_layers):
            p = f"layers.{i}."
            self.spec.update({p + "attention.qkv_linear.wqkv.weight": ((rows, self.dim), 0, 0),
                              p + "attention.wo.weight": ((self.dim, self.n_heads * self.dh), 1, 0),
                              p + "feed_forward.w13.weight": ((2, self.ffn, self.dim), 1, 1),
                              p + "feed_forward.w2.weight": ((self.dim, self.ffn), 1, 0),
                              p + "attention_norm.weight": ((self.dim,), None, 0),
                              p + "ffn_norm.weight": ((self.dim,), None, 0)})
        self.names = list(self.spec)
        self.weights = nn.ParameterList(
            nn.Parameter(torch.empty(self.local_shape(n), dtype=torch.bfloat16, device="cuda")) for n in self.names)
        # RoPE: TorchTitan's ComplexRoPE cache (built on the device, as init_weights rebuilds it), rows of this rank's
        # CP shard, as cos / sin of its compiled path
        with torch.device("cuda"):
            rope = att.rope.build()
        m = seq // cp
        cache = torch.view_as_real(rope.cache).flatten(-2)[self.c * m:(self.c + 1) * m].view(m, 1, self.dh)
        cache = cache.unflatten(-1, (-1, 2))
        self.register_buffer("cos", cache[..., 0].contiguous(), persistent=False)
        self.register_buffer("sin", cache[..., 1].contiguous(), persistent=False)
        meta = att.inner_attention.build_attention_metadata(torch.arange(seq, device="cuda"), max_context_length=seq)
        self.cu_q, self.cu_k, self.max_q, self.max_k = meta.cu_seq_q, meta.cu_seq_k, meta.max_q, meta.max_k
        self.window = meta.window_size

    def local_shape(self, name):
        shape, tp_dim, dp_dim = self.spec[name]
        shape = list(shape)
        if tp_dim is not None:
            shape[tp_dim] //= self.tp
        if self.cp > 1:
            shape[dp_dim] //= self.cp
        return tuple(shape)

    def local_block(self, name, full):
        """this rank's stored block of a full tensor `full` of parameter `name`"""
        _, tp_dim, dp_dim = self.spec[name]
        if tp_dim is not None:
            full = full.chunk(self.tp, tp_dim)[self.t]
        if self.cp > 1:
            full = full.chunk(self.cp, dp_dim)[self.c]
        return full

    def owner(self, name):
        """one rank per distinct stored block (TP-replicated norms: tp rank 0)"""
        return self.spec[name][1] is not None or self.t == 0

    def unsharded_bytes(self, name):
        """bytes after the data-parallel (cp group) gather: the TP shard"""
        shape, tp_dim, _ = self.spec[name]
        n = torch.Size(shape).numel() // (self.tp if tp_dim is not None else 1)
        return n * 2

    def named_shards(self):
        return zip(self.names, self.weights)

    def weight(self, i, short):
        name = f"layers.{i}.{short}"
        w = self.weights[self.names.index(name)]
        _, tp_dim, dp_dim = self.spec[name]
        tp_rep = self.tp_name if tp_dim is None and self.tp > 1 else None
        if self.cp_name is None and tp_rep is None:
            return w
        return _ShardedParam.apply(w, dp_dim, self.cp_name, self.cp, tp_rep)

    def block(self, i, x):
        tp = self.tp_name
        h_in = F.rms_norm(x, (self.dim,), self.weight(i, "attention_norm.weight"), self.eps)
        qkv = column_parallel(h_in, self.weight(i, "attention.qkv_linear.wqkv.weight"), tp)
        n_tok = qkv.shape[1]
        qkv = qkv.view(n_tok, -1, self.heads_per_kv + 2, self.dh)                 # QKVLinear.forward's split
        q, k, v = torch.split(qkv, [self.heads_per_kv, 1, 1], dim=-2)
        q = q.reshape(n_tok, -1, self.dh).contiguous()
        k = k.reshape(n_tok, -1, self.dh).contiguous()
        v = v.reshape(n_tok, -1, self.dh).contiguous()
        from torchtitan.models.common.rope import _RotatePairs
        q, k = _RotatePairs.apply(q, self.cos, self.sin), _RotatePairs.apply(k, self.cos, self.sin)
        if self.cp_pg is not None:
            q, k, v = (tokens_to_heads(z, self.cp_pg) for z in (q, k, v))
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION], set_priority=True):
            o = varlen_attn(q, k, v, self.cu_q, self.cu_k, self.max_q, self.max_k, scale=None,
                            window_size=self.window, enable_gqa=True)
        if self.cp_pg is not None:
            o = heads_to_tokens(o, self.cp_pg)
        h = x + row_parallel(o.reshape(1, n_tok, -1), self.weight(i, "attention.wo.weight"), tp)
        g = F.rms_norm(h, (self.dim,), self.weight(i, "ffn_norm.weight"), self.eps)
        gu = column_parallel(g, self.weight(i, "feed_forward.w13.weight").flatten(0, -2), tp).unflatten(-1, (2, -1))
        a = F.silu(gu[..., 0, :]) * gu[..., 1, :]
        return h + row_parallel(a, self.weight(i, "feed_forward.w2.weight"), tp)

    def forward(self, x, positions=None, meta=None):
        del positions, meta                          # this rank's RoPE rows and the global metadata are buffers
        x = x.unsqueeze(0)
        for i in range(self.n_layers):
            x = checkpoint(self.block, i, x, use_reentrant=False)
        return x.squeeze(0)

    def groups(self):
        out = {"tp": dict(name=self.tp_name, ranks=dist.get_process_group_ranks(self.tp_pg))}
        if self.cp_pg is not None:
            out["cp"] = dict(name=self.cp_name, ranks=dist.get_process_group_ranks(self.cp_pg))
        return out
