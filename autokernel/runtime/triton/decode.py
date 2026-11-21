"""Decode attention template (flash-decoding): split-KV partials + merge.  The attention op in decode regime
(a handful of query rows per kv head, long K/V) is bandwidth-bound and needs parallelism along the key axis,
which the library SDPA kernels do not give at s <= 16.  q: [s, h, d] (s = query rows sharing the kv head,
GQA group), K/V: [h, k, d] (head-major, per-head contiguous; any strides accepted), outputs O: [s, h, d] bf16,
LSE: [s, h] fp32 (natural log).  Partials (acc, m, l) per (head, split) are merged by a second kernel."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def k_decode_split(Q, K, V, OP, MP, LP, R, KLEN, CHUNK, NSPLIT, sq_s, sq_h, sk_h, sk_k, sv_h, sv_k, scale_log2,
                   D: tl.constexpr, RP: tl.constexpr, BN: tl.constexpr):
    hi = tl.program_id(0)
    si = tl.program_id(1)
    rows = tl.arange(0, RP)
    dcols = tl.arange(0, D)
    rm = rows < R
    q = tl.load(Q + rows[:, None] * sq_s + hi * sq_h + dcols[None, :], mask=rm[:, None], other=0.0)
    k0 = si * CHUNK
    kend = tl.minimum(k0 + CHUNK, KLEN)
    m_i = tl.full([RP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([RP], dtype=tl.float32)
    acc = tl.zeros([RP, D], dtype=tl.float32)
    for kb in range(k0, kend, BN):
        kidx = kb + tl.arange(0, BN)
        km = kidx < kend
        kt = tl.load(K + hi * sk_h + kidx[:, None] * sk_k + dcols[None, :], mask=km[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)) * scale_log2
        s = tl.where(km[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vt = tl.load(V + hi * sv_h + kidx[:, None] * sv_k + dcols[None, :], mask=km[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt)
        m_i = m_new
    base = (hi * NSPLIT + si) * RP
    tl.store(OP + base * D + rows[:, None] * D + dcols[None, :], acc, mask=rm[:, None])
    tl.store(MP + base + rows, m_i, mask=rm)
    tl.store(LP + base + rows, l_i, mask=rm)


@triton.jit
def k_decode_merge(OP, MP, LP, O, LSE, NSPLIT, so_s, so_h, sl_s, sl_h, D: tl.constexpr, RP: tl.constexpr,
                   NSP: tl.constexpr):
    hi = tl.program_id(0)
    r = tl.program_id(1)
    sp = tl.arange(0, NSP)
    spm = sp < NSPLIT
    base = (hi * NSPLIT + sp) * RP + r
    m = tl.load(MP + base, mask=spm, other=float("-inf"))
    l = tl.load(LP + base, mask=spm, other=0.0)
    M = tl.max(m, 0)
    w = tl.exp2(m - M)
    L = tl.sum(l * w, 0)
    dcols = tl.arange(0, D)
    o = tl.load(OP + base[:, None] * D + dcols[None, :], mask=spm[:, None], other=0.0)
    out = tl.sum(o * w[:, None], 0) / L
    tl.store(O + r * so_s + hi * so_h + dcols, out.to(tl.bfloat16))
    tl.store(LSE + r * sl_s + hi * sl_h, (M + tl.log2(L)) * 0.6931471805599453)


def decode_attention(q, K, V, o=None, lse=None, nsplit=None, bn=64, scale=None):
    """q [s, h, d] bf16; K, V [h, k, d] bf16 (any strides); returns (o [s, h, d] bf16, lse [s, h] fp32)"""
    s, h, d = q.shape
    k = K.shape[1]
    assert s <= 16 and d in (64, 128) and K.stride(2) == 1 and V.stride(2) == 1
    rp = 16
    if nsplit is None:
        nsplit = max(1, min(math.ceil(512 / h), math.ceil(k / bn)))
    chunk = math.ceil(k / nsplit / bn) * bn
    nsplit = math.ceil(k / chunk)
    dev = q.device
    op = torch.empty(h * nsplit * rp * d, dtype=torch.float32, device=dev)
    mp = torch.empty(h * nsplit * rp, dtype=torch.float32, device=dev)
    lp = torch.empty(h * nsplit * rp, dtype=torch.float32, device=dev)
    if o is None:
        o = torch.empty(s, h, d, dtype=torch.bfloat16, device=dev)
    if lse is None:
        lse = torch.empty(s, h, dtype=torch.float32, device=dev)
    k_decode_split[(h, nsplit)](q, K, V, op, mp, lp, s, k, chunk, nsplit, q.stride(0), q.stride(1), K.stride(0), K.stride(1),
                                V.stride(0), V.stride(1), LOG2E * (scale if scale is not None else 1.0 / math.sqrt(d)), D=d, RP=rp, BN=bn, num_warps=4, num_stages=2)
    nsp = triton.next_power_of_2(nsplit)
    k_decode_merge[(h, s)](op, mp, lp, o, lse, nsplit, o.stride(0), o.stride(1), lse.stride(0), lse.stride(1), D=d, RP=rp,
                           NSP=nsp, num_warps=4)
    return o, lse
