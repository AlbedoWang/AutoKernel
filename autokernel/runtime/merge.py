"""Host execution of contract merges with declared scratch and named-axis state fields.

Normalized library outputs are lifted to raw fields, folded and finalized. Older serial plans without a saved
contract retain their Triton merge leaf for (B,H,S,D) outputs and (B,H,S,1) log-normalizers.
"""
from __future__ import annotations

import torch

try:                                           # CPU hosts (search, unit tests) import the host merges without Triton
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _jit(fn):
    return triton.jit(fn) if triton is not None else None


@_jit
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


def lse_merge(o, l, oc, lc, workspace=None, contract=None):
    """(o, l) <- log-sum-exp merge with (oc, lc) in place.  o: (B,H,S,D) fp32, l: (B,H,S,1) fp32 (views allowed)"""
    if contract is not None:
        return lse_couple_(o, l.reshape(o.shape[:-1]), oc, lc.reshape(oc.shape[:-1]),
                           tuple(range(o.dim() - 1)), workspace, contract)
    B, H, S, D = o.shape
    ok = (triton is not None and o.is_cuda and o.dtype == torch.float32 and l.dtype == torch.float32 and D & (D - 1) == 0 and D <= 256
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


def _scratch(workspace, name, shape, like, dtype=None):
    import math
    dtype = dtype or like.dtype
    if workspace is None:                         # legacy plans without allocation declarations
        return torch.empty(shape, dtype=dtype, device=like.device)
    value = workspace[name]
    if dtype == torch.bool:
        value = value.view(torch.bool)
    elif value.dtype != dtype:
        raise ValueError(f"{name}: workspace dtype {value.dtype} differs from {dtype}")
    return value.reshape(-1).narrow(0, 0, math.prod(shape)).view(shape)


def _align(value, axes, target):
    present = tuple(a for a in target if a in axes)
    if set(present) != set(axes):
        raise ValueError("contract normalizer has axes absent from its value field")
    value = value.permute(tuple(axes.index(a) for a in present))
    sizes = dict(zip(present, value.shape))
    return value.reshape(tuple(sizes.get(a, 1) for a in target))


def sum_row_partials(own, received, out):
    """Sum the peer blocks in receive-slot order, then add the owner's partial."""
    if received.shape[0] != own.shape[0]:
        received = received.view(-1, *own.shape).sum(0)
    torch.add(own, received, out=out)


def merge_outputs(g, op, left, right, contract=None, workspace=None):
    """Fold finalized library outputs, using their named storage axes for a coupled normalizer."""
    if contract is None:
        for name, target in left.items():
            target.add_(right[name])
        return
    from autokernel.runtime.lib import _op_axes, _split
    value, = (o for o in op.outputs if o not in op.stats)
    stat, = (o for o in op.outputs if o in op.stats)
    value_axes, stat_axes = _op_axes(g, op, value), _op_axes(g, op, stat)
    keep = [a for a in value_axes if a in stat_axes]
    order = [stat_axes.index(a) for a in keep]
    lse_couple_(_split(g, value, left[value]), _split(g, stat, left[stat]).permute(order),
                _split(g, value, right[value]), _split(g, stat, right[stat]).permute(order),
                tuple(value_axes.index(a) for a in keep), workspace, contract)


def merge_fields(contract, left, right, axes, workspace):
    """Host backend: merge raw fields into left using declared scratch and named-axis broadcasting."""
    from autokernel.codegen.fold import merge_groups
    groups, independent = merge_groups(contract)
    for maximum, sums in groups:
        ml, mr = left[maximum.name], right[maximum.name]
        if not sums:
            torch.maximum(ml, mr, out=ml)
            continue
        merged = _scratch(workspace, "merge:m", ml.shape, ml, torch.float32)
        sa, sb = (_scratch(workspace, f"merge:{side}", ml.shape, ml, torch.float32) for side in ("a", "b"))
        empty = _scratch(workspace, "merge:mask", ml.shape, ml, torch.bool)
        torch.maximum(ml, mr, out=merged)
        for base in dict.fromkeys(a.g for a in sums):
            for old, scale in ((ml, sa), (mr, sb)):
                torch.sub(old, merged, out=scale)
                torch.eq(old, -float("inf"), out=empty)
                scale.masked_fill_(empty, -float("inf"))
                {"exp": scale.exp_, "exp2": scale.exp2_}[base]()
            for a in (a for a in sums if a.g == base):
                target = left[a.name]
                value = _scratch(workspace, "merge:value", target.shape, target, torch.float32)
                if isinstance(right[a.name], (int, float)):
                    value.fill_(right[a.name])
                else:
                    value.copy_(right[a.name])
                src_axes, dst_axes = axes[maximum.name], axes[a.name]
                torch.eq(ml, -float("inf"), out=empty)
                target.masked_fill_(_align(empty, src_axes, dst_axes), 0)
                target.mul_(_align(sa, src_axes, dst_axes))
                torch.eq(mr, -float("inf"), out=empty)
                value.masked_fill_(_align(empty, src_axes, dst_axes), 0)
                value.mul_(_align(sb, src_axes, dst_axes))
                target.add_(value)
        ml.copy_(merged)
    for a in independent:
        left[a.name].add_(right[a.name])


def _normalized_merge(contract, l_acc, l, workspace, o_acc=None, o=None, pos=()):
    """Lift finalized leaves to raw contract fields, merge, then finalize back to their public outputs."""
    import math
    from autokernel.codegen.fold import normalized_fields
    maximum, denominator, value = normalized_fields(contract)
    if (value is not None) != (o_acc is not None):
        raise ValueError("normalized merge operands differ from the contract's value fields")
    state = _scratch(workspace, "merge:state", l_acc.shape, l_acc, torch.float32).copy_(l_acc)
    total = _scratch(workspace, "merge:s", l_acc.shape, l_acc, torch.float32).fill_(1)
    incoming = _scratch(workspace, "merge:input", l_acc.shape, l_acc, torch.float32).copy_(l)
    base2 = denominator.g == "exp2"
    if base2:
        state.mul_(1 / math.log(2.0))
        incoming.mul_(1 / math.log(2.0))
    left = {maximum.name: state, denominator.name: total}
    right = {maximum.name: incoming, denominator.name: 1.0}
    stat_axes = tuple(pos) if value is not None else tuple(range(l_acc.dim()))
    axes = {maximum.name: stat_axes, denominator.name: stat_axes}
    if value is not None:
        left[value.name], right[value.name] = o_acc, o
        axes[value.name] = tuple(range(o_acc.dim()))
    merge_fields(contract, left, right, axes, workspace)
    empty = _scratch(workspace, "merge:mask", l_acc.shape, l_acc, torch.bool)
    torch.eq(total, 0, out=empty)
    total.masked_fill_(empty, 1)
    if value is not None:
        o_acc.div_(_align(total, stat_axes, axes[value.name]))
    if base2:
        state.mul_(math.log(2.0))
    state.add_(total.log_()).masked_fill_(empty, -float("inf"))
    l_acc.copy_(state)


def lse_fold_(dst, v, workspace=None, contract=None):
    if contract is not None:
        return _normalized_merge(contract, dst, v, workspace)
    a, b, m = (_scratch(workspace, f"merge:{name}", dst.shape, dst, torch.float32) for name in ("a", "b", "m"))
    a.copy_(dst)
    b.copy_(v)
    torch.maximum(a, b, out=m)
    m.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    a.sub_(m).exp_()
    b.sub_(m).exp_()
    a.add_(b).log_().add_(m)
    dst.copy_(a)


def lse_couple_(o_acc, l_acc, o, l, pos, workspace=None, contract=None):
    if contract is not None:
        return _normalized_merge(contract, l_acc, l, workspace, o_acc, o, pos)
    a, b, m, total = (_scratch(workspace, f"merge:{name}", l_acc.shape, l_acc, torch.float32)
                      for name in ("a", "b", "m", "s"))
    value = _scratch(workspace, "merge:value", o_acc.shape, o_acc, torch.float32)
    empty = _scratch(workspace, "merge:mask", l_acc.shape, l_acc, torch.bool)
    a.copy_(l_acc)
    b.copy_(l)
    torch.maximum(a, b, out=m)
    m.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    a.sub_(m).exp_()
    b.sub_(m).exp_()
    torch.add(a, b, out=total)
    torch.gt(total, 0, out=empty)
    empty.logical_not_()
    total.masked_fill_(empty, 1)
    a.div_(total)
    b.div_(total)
    shape = [o_acc.shape[d] if d in pos else 1 for d in range(o_acc.dim())]
    o_acc.mul_(a.reshape(shape))
    value.copy_(o).nan_to_num_().mul_(b.reshape(shape))
    o_acc.add_(value)
    l_acc.copy_(m).add_(total.log_()).masked_fill_(empty, -float("inf"))
