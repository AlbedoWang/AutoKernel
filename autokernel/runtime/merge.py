"""Generated merge kernel of the serial executor:
one pass that folds a step's attention result (O_c, lse_c) into the carried state (O, lse) by log-sum-exp.

O: (B, H, S, D) fp32 normalized output, L: (B, H, S, 1) fp32; O_c any float dtype; every operand may be a strided
view (slices of the state along S, cuDNN's BSHD output) as long as D is contiguous.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _lse_merge_k(O, L, OC, LC, n_rows, H, S,
                 osb, osh, oss, lsb, lsh, lss, csb, csh, css, msb, msh, mss,
                 D: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = r < n_rows
    b = r // (H * S)
    h = (r // S) % H
    s = r % S
    l_ptr = L + b * lsb + h * lsh + s * lss
    l = tl.load(l_ptr, mask=m, other=float("-inf"))
    lc = tl.load(LC + b * msb + h * msh + s * mss, mask=m, other=float("-inf"))
    mx = tl.maximum(l, lc)
    mxs = tl.where(mx == float("-inf"), 0.0, mx)
    wa = tl.exp(l - mxs)
    wb = tl.exp(lc - mxs)
    tot = wa + wb
    inv = tl.where(tot > 0, 1.0 / tot, 0.0)
    newl = tl.where(tot > 0, mxs + tl.log(tl.where(tot > 0, tot, 1.0)), float("-inf"))
    d = tl.arange(0, D)
    o_ptr = O + (b * osb + h * osh + s * oss)[:, None] + d[None, :]
    c_ptr = OC + (b * csb + h * csh + s * css)[:, None] + d[None, :]
    o = tl.load(o_ptr, mask=m[:, None], other=0.0)
    oc = tl.load(c_ptr, mask=m[:, None], other=0.0).to(tl.float32)
    tl.store(o_ptr, o * (wa * inv)[:, None] + oc * (wb * inv)[:, None], mask=m[:, None])
    tl.store(l_ptr, newl, mask=m)


def lse_merge(o, l, oc, lc):
    """(o, l) <- log-sum-exp merge with (oc, lc) in place.  o: (B,H,S,D) fp32, l: (B,H,S,1) fp32 (views allowed)"""
    B, H, S, D = o.shape
    ok = (o.is_cuda and o.dtype == torch.float32 and l.dtype == torch.float32 and D & (D - 1) == 0 and D <= 256
          and o.stride(3) == 1 and oc.stride(3) == 1)
    if not ok:
        _torch_merge(o, l, oc, lc)
        return
    lc = lc.float() if lc.dtype != torch.float32 else lc
    n = B * H * S
    if n == 0:
        return
    BR = max(1, min(64, 4096 // D))
    _lse_merge_k[(triton.cdiv(n, BR),)](o, l, oc, lc, n, H, S,
                                        o.stride(0), o.stride(1), o.stride(2), l.stride(0), l.stride(1), l.stride(2),
                                        oc.stride(0), oc.stride(1), oc.stride(2), lc.stride(0), lc.stride(1), lc.stride(2),
                                        D=D, BLOCK_R=BR, num_warps=4)


def _torch_merge(o, l, oc, lc):
    L = torch.logaddexp(l, lc)
    Ls = torch.where(torch.isinf(L), torch.zeros_like(L), L)
    o.mul_(torch.exp(l - Ls)).add_(oc * torch.exp(lc - Ls))
    l.copy_(L)
