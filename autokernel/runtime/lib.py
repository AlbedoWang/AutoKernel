"""Library leaves: torch / cuBLAS / cuDNN implementations of every op kind on local
tiles.  The same functions evaluate the fp32 single-GPU reference (full tensors).

GEMM-shaped einsums go to one cuBLAS call on 2-D views (transposed operands are views, never copies);
elementwise / norm ops write straight into the destination buffer when `out` is given, so a step has no
extra copy passes.  Attention = cuDNN SDPA (forward returns the log-sum-exp the backward needs).
"""
from __future__ import annotations

import math
import os

import torch

from autokernel.mesh.semantics import _POINTWISE_UNARY
from autokernel.runtime.dispatch import _operand_size, attention_roles as _roles

EPS = 1e-6


def _lib_only(meta):
    """Use the fragment's library policy when executing a saved call."""
    if meta is not None and "lib_only" in meta:
        return meta["lib_only"]
    return os.environ.get("AK_LIB_ONLY") == "1"


def _ones(n, device, dtype, _c={}):
    k = (n, str(device), dtype)
    if k not in _c:
        _c[k] = torch.ones(n, device=device, dtype=dtype)
    return _c[k]
ATTN_BACKEND = "cudnn"           # cudnn: 2x the flash aten op on H200 (tests/probe_cudnn_bwd.py: 522 / 457 TF/s)


def _leaves(g, t):
    out = []
    for a in g.tensors[t].axes:
        out += list(g.axes[a].parts) if g.axes[a].parts else [a]
    return out


def _op_axes(g, op, t):
    """leaf axes of tensor t named as the op sees them (renames applied)"""
    ren = op.spec.get("rename", {}).get(t, {})
    return [ren.get(a, a) for a in _leaves(g, t)]


def _split(g, t, x):
    """view a tensor with composite axes as its leaf axes (the leading part absorbs any sharding)"""
    shp = []
    for k, a in enumerate(g.tensors[t].axes):
        if g.axes[a].parts:
            rest = [g.axes[p].size for p in g.axes[a].parts[1:]]
            shp += [x.shape[k] // math.prod(rest)] + rest
        else:
            shp.append(x.shape[k])
    return x.reshape(shp)


def _merge(g, t, x):
    shp, i = [], 0
    for a in g.tensors[t].axes:
        n = len(g.axes[a].parts) or 1
        shp.append(math.prod(x.shape[i:i + n]))
        i += n
    return x.reshape(shp)


def _axis_view(value, source, target):
    """Order the leaf dimensions by name and insert broadcast dimensions."""
    present = [axis for axis in target if axis in source]
    value = value.permute([source.index(axis) for axis in present])
    sizes = dict(zip(present, value.shape))
    return value.reshape([sizes.get(axis, 1) for axis in target])


# ----------------------------------------------------------------------------------------------- GEMM path
def _as_2d(x, axes, rows, cols):
    """view x (leaf axes `axes`) as a 2-D [prod(rows), prod(cols)] matrix if rows+cols or cols+rows are
    contiguous groups of its axes (a transposed view is fine); None otherwise"""
    if axes == rows + cols:
        return x.reshape(math.prod(x.shape[:len(rows)]) if rows else 1, -1)
    if axes == cols + rows:
        v = x.reshape(math.prod(x.shape[:len(cols)]) if cols else 1, -1)
        return v.t()
    return None


def gemm_view(g, op, ins, out=None, acc=False):
    """C = A @ B for a 2-operand einsum whose axes group as (m | k) x (k | n) -> (m | n) in some order;
    returns the output tensor (merged axes) or None if the op is not GEMM-shaped.  acc=True accumulates
    into `out` (C += A @ B, the cuBLAS beta=1 epilogue: a received partial block is summed for free)."""
    if len(op.inputs) != 2 or len(op.outputs) != 1:
        return None
    a_t, b_t = op.inputs
    o_t = op.outputs[0]
    A, B = _split(g, a_t, ins[a_t]), _split(g, b_t, ins[b_t])
    aa, ba, oa = _op_axes(g, op, a_t), _op_axes(g, op, b_t), _op_axes(g, op, o_t)
    k_axes = [a for a in aa if a in ba and a not in oa]
    m_axes = [a for a in aa if a not in ba]
    n_axes = [a for a in ba if a not in aa]
    batch = [a for a in aa if a in ba and a in oa]
    if batch or not k_axes or set(oa) != set(m_axes) | set(n_axes):
        return None
    A2 = _as_2d(A, aa, m_axes, k_axes)
    B2 = _as_2d(B, ba, k_axes, n_axes)
    if A2 is None or B2 is None:
        return None
    if oa == m_axes + n_axes:
        shape = [A.shape[aa.index(a)] for a in m_axes] + [B.shape[ba.index(a)] for a in n_axes]
        if out is not None and out.is_contiguous():
            if acc:
                out.view(A2.shape[0], B2.shape[1]).addmm_(A2, B2)
            else:
                torch.matmul(A2, B2, out=out.view(A2.shape[0], B2.shape[1]))
            return out
        assert not acc, "accumulate needs a contiguous destination"
        return _merge(g, o_t, torch.matmul(A2, B2).reshape(shape))
    if oa == n_axes + m_axes:
        shape = [B.shape[ba.index(a)] for a in n_axes] + [A.shape[aa.index(a)] for a in m_axes]
        if out is not None and out.is_contiguous():
            if acc:
                out.view(B2.shape[1], A2.shape[0]).addmm_(B2.t(), A2.t())
            else:
                torch.matmul(B2.t(), A2.t(), out=out.view(B2.shape[1], A2.shape[0]))
            return out
        assert not acc, "accumulate needs a contiguous destination"
        return _merge(g, o_t, torch.matmul(B2.t(), A2.t()).reshape(shape))
    return None


def gemm_acc32(g, op, ins, acc):
    """acc (fp32, the output's shape) += A @ B for a GEMM-shaped einsum: cuBLAS with beta = 1 and an fp32 output
    (no separate accumulate pass).  False if the op is not GEMM-shaped or the accumulator not contiguous."""
    if len(op.inputs) != 2 or len(op.outputs) != 1 or not acc.is_contiguous() or acc.dtype != torch.float32:
        return False
    a_t, b_t = op.inputs
    o_t = op.outputs[0]
    A, B = _split(g, a_t, ins[a_t]), _split(g, b_t, ins[b_t])
    aa, ba, oa = _op_axes(g, op, a_t), _op_axes(g, op, b_t), _op_axes(g, op, o_t)
    k_axes = [a for a in aa if a in ba and a not in oa]
    m_axes = [a for a in aa if a not in ba]
    n_axes = [a for a in ba if a not in aa]
    if [a for a in aa if a in ba and a in oa] or not k_axes or set(oa) != set(m_axes) | set(n_axes):
        return False
    A2, B2 = _as_2d(A, aa, m_axes, k_axes), _as_2d(B, ba, k_axes, n_axes)
    if A2 is None or B2 is None or A2.dtype == torch.float32:
        return False
    mm = torch.ops.aten.addmm.dtype_out
    if oa == m_axes + n_axes:
        C = acc.view(A2.shape[0], B2.shape[1])
        mm(C, A2, B2, torch.float32, out=C)
        return True
    if oa == n_axes + m_axes:
        C = acc.view(B2.shape[1], A2.shape[0])
        mm(C, B2.t(), A2.t(), torch.float32, out=C)
        return True
    return False


def _einsum_eq(g, op):
    sym = {}

    def L(a):
        if a not in sym:
            sym[a] = chr(ord("a") + len(sym))
        return sym[a]
    lhs = ["".join(L(a) for a in _op_axes(g, op, t)) for t in op.inputs]
    rhs = "".join(L(a) for a in _op_axes(g, op, op.outputs[0]))
    return ",".join(lhs) + "->" + rhs


def _put(res, name, value, out):
    """store value under name; into the destination buffer if one is given"""
    if out is not None and name in out:
        dst = out[name]
        if value.data_ptr() != dst.data_ptr():
            dst.copy_(value.reshape(dst.shape))
        res[name] = dst
    else:
        res[name] = value


def _id_positions(vid, ids):
    """(positions in this shard's id list, found) of every id in `ids` (flattened): a vocab shard holds the ids `vid`
    (block or zigzag pieces of arange), sorted once and looked up"""
    sv, perm = torch.sort(vid.reshape(-1).long())
    lb = ids.reshape(-1).long()
    p = torch.searchsorted(sv, lb).clamp(max=sv.numel() - 1)
    return perm[p], sv[p] == lb


def _align(g, name, arr, axes):
    """arr (the local tile of tensor `name`) viewed with size-1 dims for the axes of `axes` it does not have"""
    own = list(g.tensors[name].axes)
    shape, i = [], 0
    for a in axes:
        if i < len(own) and own[i] == a:
            shape.append(arr.shape[i])
            i += 1
        else:
            shape.append(1)
    if i != len(own):
        raise NotImplementedError(f"{name}: axes {own} not a subsequence of {list(axes)}")
    return arr.reshape(shape)


def run_op(g, op, ins: dict, out: dict = None, meta: dict = None, acc: bool = False):
    """ins: tensor -> local tile; out: optional tensor -> destination buffer.  Returns dict output -> tensor.
    meta (executor only): dict(lays={tensor: layout string}, rank, world) -- the operand layouts, needed by
    leaves whose work depends on *which* rows a unit holds (sequence-sharded causal attention). Constructed regional
    leaves supply regions={tensor: global intervals} and their merge contract/workspace instead of layouts.
    acc (GEMM-shaped einsum only): accumulate into the destination buffer instead of overwriting it."""
    from autokernel.runtime.dispatch import library_op
    return _run_bound_op(g, library_op(g, op), ins, out, meta, acc)


def _run_bound_op(g, op, ins, out=None, meta=None, acc=False):
    run = _LEAF_RUNNERS.get(op.kind)
    if run is None:
        raise NotImplementedError(op.kind)
    return run(g, op, ins, out or {}, meta, acc)


def _run_einsum(g, op, ins, out, meta, acc):
    res = {}
    o = op.outputs[0]
    if acc:
        y = gemm_view(g, op, ins, out.get(o), acc=True)
        if y is None:
            raise NotImplementedError(f"{op.name}: accumulate needs a GEMM-shaped einsum")
        res[o] = y
        return res
    if op.spec.get("fn") == "embed_dw":
        # dEmb[v, e] = sum_t dX[t, e] (tok[t] == vid[v]): the rows of the tokens whose ids this shard holds,
        # added into a zeroed table shard (index_add)
        dx, tok, vid = (ins[t] for t in op.inputs)
        pos, found = _id_positions(vid, tok)
        # every token's row, zero-weighted when its id is not in this shard (fixed shapes: CUDA-graph capturable)
        rows = dx.reshape(tok.numel(), -1).float() * found[:, None].float()
        dw = torch.zeros((vid.numel(), rows.shape[-1]), dtype=torch.float32, device=dx.device)
        dw.index_add_(0, pos, rows)
        _put(res, o, dw.to(dx.dtype).reshape([vid.numel()] + list(dx.shape[tok.dim():])), out)
        return res
    if op.spec.get("fn") == "rmsnorm_dgain":
        dy, x, rstd = (ins[t] for t in op.inputs)
        r = g.tensors[op.inputs[1]].axes.index(op.spec["reduce_axis"])
        if x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda and _lib_only(meta):
            N = x.shape[-1]
            _, dw = torch.ops.aten._fused_rms_norm_backward(dy.reshape(-1, N), x.reshape(-1, N), [N], rstd.reshape(-1, 1).float(),
                                                             _ones(N, x.device, x.dtype), [False, True])
            _put(res, o, dw.to(dy.dtype), out)
            return res
        if x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda:
            from autokernel.runtime.triton import rowwise as RW
            res[o] = RW.rmsnorm_dgain(dy.reshape(-1, x.shape[-1]), x.reshape(-1, x.shape[-1]), rstd.reshape(-1), out.get(o))
            return res
        dims = tuple(i for i in range(x.dim()) if i != r)
        val = (dy.float() * (x.float() * rstd.unsqueeze(r))).sum(dim=dims).to(dy.dtype)
        _put(res, o, val, out)
        return res
    dst = out.get(o)
    if dst is not None and dst.dtype == torch.float32 and ins[op.inputs[0]].dtype != torch.float32:
        dst.zero_()
        if gemm_acc32(g, op, ins, dst):
            res[o] = dst
            return res
        # A non-GEMM contraction retains its native result and copies into the declared output below.
        y = gemm_view(g, op, ins)
    else:
        y = gemm_view(g, op, ins, dst)
    if y is None:
        arrs = [_split(g, t, ins[t]) for t in op.inputs]
        y = _merge(g, o, torch.einsum(_einsum_eq(g, op), *arrs))
    _put(res, o, y, out)
    return res


def _run_rowwise(g, op, ins, out, meta, _acc):
    res = {}
    fn = op.spec["fn"]
    x = ins[op.inputs[0]]
    r = g.tensors[op.inputs[0]].axes.index(op.spec["reduce_axis"])
    if fn in ("sum", "max"):
        value = x.float().sum(dim=r) if fn == "sum" else x.float().amax(dim=r)
        _put(res, op.outputs[0], value.to(x.dtype), out)
    elif fn == "rmsnorm":
        gain = ins[op.inputs[1]] if len(op.inputs) > 1 else None
        if x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda and _lib_only(meta):
            N = x.shape[-1]
            y, rstd = torch.ops.aten._fused_rms_norm(x.reshape(-1, N), [N], gain, EPS)
            _put(res, op.outputs[0], y.reshape(x.shape), out)
            if len(op.outputs) > 1:
                _put(res, op.outputs[1], rstd.reshape(x.shape[:-1]).float(), out)
        elif x.dtype == torch.float32 or r != x.dim() - 1:
            xf = x.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=r, keepdim=True) + EPS)
            y = xf * rstd
            if gain is not None:
                y = y * gain.float()
            _put(res, op.outputs[0], y.to(x.dtype), out)
            if len(op.outputs) > 1:
                _put(res, op.outputs[1], rstd.squeeze(r), out)
        else:
            # one-pass Triton rowwise kernel: normalized output and rstd together (torch's fused rms_norm
            # does not return rstd; recomputing it cost three extra passes)
            from autokernel.runtime.triton import rowwise as RW
            N = x.shape[-1]
            y = out.get(op.outputs[0])
            if y is None:
                y = torch.empty_like(x)
            rstd = out.get(op.outputs[1]) if len(op.outputs) > 1 else None
            if rstd is None:
                rstd = torch.empty(x.numel() // N, device=x.device, dtype=torch.float32)
            RW.rmsnorm_fwd(x.reshape(-1, N), gain, y.reshape(-1, N), rstd.reshape(-1), eps=EPS)
            res[op.outputs[0]] = y
            if len(op.outputs) > 1:
                res[op.outputs[1]] = rstd
    elif fn == "rmsnorm_bwd":
        dy, x = (ins[t] for t in op.inputs[:2])
        gain = ins[op.inputs[2]] if len(op.inputs) == 4 else None
        rstd = ins[op.inputs[-1]]
        if gain is not None and x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda and _lib_only(meta):
            N = x.shape[-1]
            dx, _ = torch.ops.aten._fused_rms_norm_backward(dy.reshape(-1, N), x.reshape(-1, N), [N], rstd.reshape(-1, 1).float(),
                                                             gain, [True, False])
            _put(res, op.outputs[0], dx.reshape(x.shape), out)
        elif gain is not None and x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda:
            from autokernel.runtime.triton import rowwise as RW
            dst = out.get(op.outputs[0])
            if dst is None:
                dst = torch.empty_like(x)
            RW.rmsnorm_bwd(dy.reshape(-1, x.shape[-1]), x.reshape(-1, x.shape[-1]), gain, rstd.reshape(-1),
                           dst.reshape(-1, x.shape[-1]))
            res[op.outputs[0]] = dst
        else:
            rstd = rstd.unsqueeze(r)
            xhat = x.float() * rstd
            dxhat = dy.float()
            if gain is not None:
                if gain.dim() == 1 and r != x.dim() - 1:
                    gain_shape = [1] * x.dim()
                    gain_shape[r] = x.shape[r]
                    gain = gain.reshape(gain_shape)
                dxhat = dxhat * gain.float()
            n = x.shape[r]
            dx = rstd * (dxhat - xhat * (dxhat * xhat).sum(dim=r, keepdim=True) / n)
            _put(res, op.outputs[0], dx.to(x.dtype), out)
    elif fn == "logsumexp":
        _put(res, op.outputs[0], torch.logsumexp(x.float(), dim=r), out)
    elif fn == "embed":
        # X[t, e] = Emb[tok[t], e] for the ids this vocab shard holds, 0 for the others (a partial sum over v)
        tok, vid = ins[op.inputs[1]], ins[op.inputs[2]]
        pos, found = _id_positions(vid, tok)
        tab = x.movedim(r, 0).reshape(x.shape[r], -1)
        y = tab[pos] * found[:, None].to(x.dtype)
        _put(res, op.outputs[0], y.reshape(list(tok.shape) + [tab.shape[-1]]), out)
    elif fn == "pick":
        # sum_v x[.., v] (labels == vid[v]): the label's logit if this shard holds its id, else 0.  The shard's ids
        # (block or zigzag pieces of arange) are sorted once and each label is looked up (no [rows, v] mask)
        lab, vid = ins[op.inputs[1]], ins[op.inputs[2]]
        sv, perm = torch.sort(vid.reshape(-1).long())
        lb = lab.reshape(-1).long()
        pos = torch.searchsorted(sv, lb).clamp(max=sv.numel() - 1)
        found = sv[pos] == lb
        xm = x.movedim(r, -1).reshape(-1, x.shape[r])
        p = xm.gather(1, perm[pos][:, None]).squeeze(1).float() * found.float()
        _put(res, op.outputs[0], p.reshape(lab.shape), out)
    else:
        raise NotImplementedError(fn)
    return res


def _run_elementwise(g, op, ins, out, _meta, _acc):
    res = {}
    fn = op.spec.get("fn", "add")
    a = [ins[t] for t in op.inputs]
    o = op.outputs[0]
    dst = out.get(o)
    if fn == "concat":
        axis = op.spec["axis"]
        oa = _op_axes(g, op, o)
        values = []
        for name, part in zip(op.inputs, g.axes[axis].sum_of):
            axes = [axis if a == part else a for a in _op_axes(g, op, name)]
            values.append(_axis_view(_split(g, name, ins[name]), axes, oa))
        target = _split(g, o, dst) if dst is not None else None
        shape = [max(v.shape[i] for v in values) for i in range(len(oa))]
        values = [v.expand([v.shape[i] if oa[i] == axis else size for i, size in enumerate(shape)]) for v in values]
        value = torch.cat(values, dim=oa.index(axis), out=target)
        res[o] = dst if dst is not None else _merge(g, o, value)
    elif fn == "restrict":
        axis, part = op.spec["axis"], op.spec["part"]
        parts = g.axes[axis].sum_of
        offset = sum(g.axes[p].size for p in parts[:parts.index(part)])
        name = op.inputs[0]
        ia, oa = _op_axes(g, op, name), _op_axes(g, op, o)
        value = _split(g, name, ins[name]).narrow(ia.index(axis), offset, g.axes[part].size)
        ia = [part if a == axis else a for a in ia]
        value = value.permute([ia.index(a) for a in oa])
        _put(res, o, _merge(g, o, value), out)
    elif fn in ("add", "sub", "mul", "div", "neg", "scale", "copy", "silu", *_POINTWISE_UNARY):
        axes = _op_axes(g, op, o)
        source_axes = [_op_axes(g, op, name) for name in op.inputs]
        native = all(src == axes and g.tensors[name].axes == g.tensors[o].axes
                     for name, src in zip(op.inputs, source_axes))
        if not native:
            a = [_axis_view(_split(g, name, value), source, axes)
                 for name, value, source in zip(op.inputs, a, source_axes)]
        if fn == "add" and dst is not None and len(a) == 2:
            torch.add(*a, out=dst if native else _split(g, o, dst))
            res[o] = dst
            return res
        if fn == "copy":
            value = a[0]
        elif fn == "scale":
            value = a[0] * float(op.spec.get("c", 1.0))
        elif fn == "silu":
            value = torch.nn.functional.silu(a[0])
        elif fn in ("add", "mul"):
            apply = getattr(torch, fn)
            value = a[0]
            for b in a[1:]:
                value = apply(value, b)
        else:
            value = getattr(torch, fn)(*a)
        _put(res, o, value if native else _merge(g, o, value), out)
    elif fn == "lse_bwd":
        # dx = exp(x - L) dL, L / dL broadcast along the reduced axis
        x, L_, dL = a
        ax = g.tensors[op.inputs[0]].axes
        Lb, dLb = _align(g, op.inputs[1], L_, ax), _align(g, op.inputs[2], dL, ax)
        _put(res, o, (torch.exp(x.float() - Lb.float()) * dLb.float()).to(x.dtype), out)
    elif fn == "pick_bwd":
        # dx[.., v] = (labels == vid[v]) dP
        vid, lab, dP = a
        ax = g.tensors[o].axes
        eq = _align(g, op.inputs[1], lab.long(), ax) == _align(g, op.inputs[0], vid.long(), ax)
        _put(res, o, (eq.to(torch.float32) * _align(g, op.inputs[2], dP, ax).float()).to(dP.dtype), out)
    elif fn == "scale_bwd":
        _put(res, o, a[0] * float(op.spec.get("c", 1.0)), out)
    elif fn == "silu_bwd":
        dy, x = a
        sg = torch.sigmoid(x.float())
        _put(res, o, (dy.float() * sg * (1 + x.float() * (1 - sg))).to(dy.dtype), out)
    elif fn == "silu_mul":
        gte, h = a
        if dst is not None:
            torch.mul(torch.nn.functional.silu(gte), h, out=dst)
            res[o] = dst
        else:
            _put(res, o, torch.nn.functional.silu(gte) * h, out)
    elif fn == "mul_bwd":
        dy, left, right = a
        _put(res, op.outputs[0], dy * right, out)
        _put(res, op.outputs[1], dy * left, out)
    elif fn == "silu_mul_bwd":
        dy, gte, h = a
        sg = torch.sigmoid(gte)
        sil = gte * sg
        _put(res, op.outputs[0], dy * h * (sg + sil * (1 - sg)), out)      # d/dgate
        _put(res, op.outputs[1], dy * sil, out)                            # d/dh
    elif fn in ("adam", "sgd"):
        w, dw = a
        st = out.get("__states__") if out else None
        if fn == "adam":
            if st is None:                     # reference: fresh fp32 states, one Adam step from the weight
                master = w.float().clone()
                st = dict(master=master, m=torch.zeros_like(master), v=torch.zeros_like(master),
                          step=torch.zeros((), dtype=torch.float32, device=w.device))
                w_out = torch.empty_like(w)
            else:
                w_out = out.get(o)
            adam_step(w, dw, st["master"], st["m"], st["v"], w_out, step=st.get("step"))
            res[o] = w_out if w_out is not None else w
        else:
            _put(res, o, (w.float() - 1e-3 * dw.float()).to(w.dtype), out)
    else:
        raise NotImplementedError(fn)
    return res


def _run_grouped(g, op, ins, out, _meta, _acc):
    o = op.outputs[0]
    return {o: grouped_einsum(g, op, ins, out.get(o))}


def _run_attention(g, op, ins, out, meta, _acc):
    if meta and "regions" in meta:
        return _attention_region(g, op, ins, out, meta)
    if _batched(g, op):
        return _attention_batched(g, op, ins, out, meta, {})
    if op.kind == "attention_bwd":
        return _run_attention_backward(g, op, ins, out, meta)
    res = {}
    q, kk, v = (ins[t] for t in op.inputs[:3])
    qh = _view_hkd(q, g.tensors[op.inputs[0]].axes)                            # (1, h, s, d) view
    kh = _view_hkd(kk, g.tensors[op.inputs[1]].axes)                            # (1, h, k, d) view
    vh = _view_hkd(v, g.tensors[op.inputs[2]].axes)
    parts = [(_view_hkd(ins[op.inputs[a]], g.tensors[op.inputs[a]].axes), _view_hkd(ins[op.inputs[b]], g.tensors[op.inputs[b]].axes))
             for a, b in op.spec.get("score_parts", ())]
    o_hfirst = g.tensors[op.outputs[0]].axes[0] == "h"
    causal = bool(op.spec.get("causal", False))
    scale = attn_scale(op, qh.shape[-1])
    cp = _cp_ranges(g, op, meta, qh.shape[2]) if (meta and causal and not _REF[0]) else None
    from autokernel.runtime.dispatch import dispatch
    impl = (meta or {}).get("impl") or dispatch(g, op, qh.shape[2], kh.shape[2], cp is not None)
    if cp is not None:
        # context-parallel leaf: this unit's query rows (block / zigzag ranges) against the full keys --
        # per range a causal square piece plus a dense piece over the earlier keys, merged by lse (a variant: its
        # exact key-chunked form with the rows' global positions)
        if attn_variant(op):
            q_pos = torch.cat([torch.arange(g0, g0 + ln, device=q.device) for _, g0, ln in cp])
            o_, lse = attention_fwd4(op, qh, kh, vh, True, impl, parts, q_pos)
        else:
            o_, lse = _cp_attention(qh, kh, vh, cp, scale)
        _put_attention(g, op, res, out, o_, lse, o_hfirst)
        return res
    if impl == "triton_decode" and q.dtype == torch.bfloat16 and not _REF[0]:
        # decode regime: split-KV template (the library SDPA kernels have no key-axis parallelism at s <= 16)
        from autokernel.runtime.triton.decode import decode_attention
        q_shd = qh[0].transpose(0, 1)                                          # (s, h, d) view, any strides
        ob = out.get(op.outputs[0]) if out else None
        lb = out.get(op.outputs[1]) if out else None
        o_, lse = decode_attention(q_shd, kh[0], vh[0],
                                   o=(ob.transpose(0, 1) if (ob is not None and o_hfirst) else ob),
                                   lse=(lb.transpose(0, 1) if (lb is not None and o_hfirst) else lb), scale=scale)
        res[op.outputs[0]] = o_.transpose(0, 1) if o_hfirst else o_
        res[op.outputs[1]] = lse.transpose(0, 1) if o_hfirst else lse
        return res
    o_, lse = attention_fwd4(op, qh, kh, vh, causal, impl, parts)
    _put_attention(g, op, res, out, o_, lse, o_hfirst)
    return res


def _run_attention_backward(g, op, ins, out, meta):
    res = {}
    if attn_variant(op):
        raise NotImplementedError(f"{op.name}: backward of an attention variant (score parts / softcap / sigmoid)")
    q, kk, v, o_, do, lse = (ins[t] for t in op.inputs)
    causal = bool(op.spec.get("causal", False))
    scale = attn_scale(op, q.shape[-1])
    qh, kh, vh, oh, doh = (x.transpose(0, 1).unsqueeze(0) for x in (q, kk, v, o_, do))
    lh = lse.transpose(0, 1).unsqueeze(0)                                    # (1, h, s)
    cp = _cp_ranges(g, op, meta, qh.shape[2]) if (meta and causal and not _REF[0]) else None
    if cp is not None:
        dq, dk, dv = _cp_attention_bwd(qh, kh, vh, oh, doh, lh.unsqueeze(-1).contiguous(), cp, scale)
    elif q.dtype == torch.float32:
        dq, dk, dv = _sdpa_math_bwd(qh, kh, vh, doh, causal, scale)
    elif (meta or {}).get("impl", ATTN_BACKEND) == "cudnn":
        dq, dk, dv = _sdpa_cudnn_bwd(qh, kh, vh, oh, doh, lh.unsqueeze(-1).contiguous(), causal, scale)
    else:
        dq, dk, dv = _sdpa_flash_bwd(qh, kh, vh, oh, doh, lh, causal, scale)
    for name, val in zip(op.outputs, (dq, dk, dv)):
        _put(res, name, val.squeeze(0).transpose(0, 1), out)
    return res


# library_op supplies these tags after matching the stored expressions.
_LEAF_RUNNERS = {
    "einsum": _run_einsum,
    "rowwise": _run_rowwise,
    "elementwise": _run_elementwise,
    "grouped_einsum": _run_grouped,
    "attention": _run_attention,
    "attention_bwd": _run_attention,
}


# ----------------------------------------------------------------------------------------------- grouped GEMM
GROUP_ALIGN = 16                 # rows per expert group padded to this (grouped GEMM offset alignment)


def _grouped_mm(A, B, offs):
    """out[rows, N] = A[rows, K] @ B[group(row)] with B [E, K, N]; offs int32 [E] = cumulative group ends
    (offs[-1] == rows)"""
    if A.dtype == torch.bfloat16 and A.is_cuda and hasattr(torch, "_grouped_mm"):
        try:
            return torch._grouped_mm(A, B, offs=offs)
        except RuntimeError:
            return torch._grouped_mm(A, B.contiguous(), offs=offs)
    out = torch.zeros(A.shape[0], B.shape[2], dtype=A.dtype, device=A.device)
    o = offs.tolist()
    s0 = 0
    for e, s1 in enumerate(o):
        if s1 > s0:
            out[s0:s1] = (A[s0:s1].float() @ B[e].float()).to(A.dtype)
        s0 = s1
    return out


def _grouped_mm_dw(A, dY, offs, E):
    """out[E, K, N] = per group  A[rows_e, K]^T @ dY[rows_e, N]  (the weight gradient of a grouped GEMM)"""
    if A.dtype == torch.bfloat16 and A.is_cuda and hasattr(torch, "_grouped_mm"):
        try:
            return torch._grouped_mm(A.t(), dY, offs=offs)
        except (RuntimeError, NotImplementedError):
            pass
    out = torch.zeros(E, A.shape[1], dY.shape[1], dtype=A.dtype, device=A.device)
    o = offs.tolist()
    s0 = 0
    for e, s1 in enumerate(o):
        if s1 > s0:
            out[e] = (A[s0:s1].float().t() @ dY[s0:s1].float()).to(A.dtype)
        s0 = s1
    return out


_GROUP_CACHE = {}        # (stream, idx data_ptr, numel, E_loc, E, rows_max) -> (pos, offs): one grouping per step per routing


def reset_step_cache():
    """called by the interpreter at the start of every step: the routing is re-derived once per step (the
    tables computed by the first grouped op of a step are reused by the others, also inside a captured graph)"""
    _GROUP_CACHE.clear()


def _group_rows(eid, E, rows_max):
    """positions of the pair rows in an expert-sorted order with every group padded to GROUP_ALIGN rows,
    and the int32 group ends; the last group absorbs the remaining (zero) rows up to the static rows_max.
    No host synchronisation (CUDA-graph safe)."""
    dev = eid.device
    order = torch.argsort(eid)
    cnt = torch.zeros(E, dtype=torch.long, device=dev).scatter_add_(0, eid, torch.ones_like(eid))
    cnt_pad = (cnt + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN
    start = torch.cumsum(cnt, 0) - cnt
    start_pad = torch.cumsum(cnt_pad, 0) - cnt_pad
    sorted_e = eid[order]
    pos_sorted = torch.arange(eid.numel(), device=dev) - start[sorted_e] + start_pad[sorted_e]
    pos = torch.empty_like(pos_sorted)
    pos[order] = pos_sorted
    offs = start_pad + cnt_pad
    offs[-1] = rows_max
    return pos, offs.to(torch.int32)


def _local_eid(eid, E_loc, E):
    """local expert ids; routed rows carry global ids of one unit's experts, pads (zero rows) carry 0"""
    if E_loc == E:
        return eid.clamp(0, E - 1)
    base = (eid.max() // E_loc) * E_loc
    return (eid - base).clamp(0, E_loc - 1)


def _pair_rows(X, idx, has_tk):
    """(token, slot) pairs as rows: routed rows as they are (idx 1-D); [s, tk, f] flattened; [s, f] broadcast
    over the slots"""
    if idx.dim() == 1:
        return X.reshape(X.shape[0], -1)
    if has_tk:
        return X.reshape(X.shape[0] * X.shape[1], -1)
    topk = idx.shape[-1]
    X2 = X.reshape(X.shape[0], -1)
    return X2.unsqueeze(1).expand(X2.shape[0], topk, X2.shape[1]).reshape(-1, X2.shape[1])


def grouped_einsum(g, op, ins, out=None):
    """expert-grouped GEMM over (token, slot) pairs.  Operand forms:
      tokens  X[s, e] + idx[s, tk]            every slot of a token is one pair (token row broadcast)
      pairs   X[s, tk, e] + idx[s, tk]        or routed rows X[rows, e] + idx[rows]
    cases by the contraction: forward (contract the weight's input dim), dX (contract its output dim),
    dWe (contract the pairs -> [E_local, in, out]).  Padding / foreign rows are zero rows and drop out.
    Every shape is static (pairs padded per group to GROUP_ALIGN, the last group taking the rest)."""
    flt = [t for t in op.inputs if not g.tensors[t].dtype.startswith("int")]
    idx_t = next(t for t in op.inputs if g.tensors[t].dtype.startswith("int"))
    idx = ins[idx_t]
    ex, tk = op.spec["expert_axis"], op.spec.get("topk_axis")
    o_t = op.outputs[0]
    E = g.axes[ex].size
    eid = idx.reshape(-1).long()
    n_pairs = eid.numel()
    def grouping(E_loc, rows_max):
        if _REF[0]:
            # a reference evaluation (lib.reference, tools/check_ops.py) has no capture constraint, and its index
            # tensors come and go through the caching allocator: an address alone does not identify a routing
            return _group_rows(_local_eid(eid, E_loc, E), E_loc, rows_max)
        key = (torch.cuda.current_stream().cuda_stream, idx_t, idx.data_ptr(), n_pairs, E_loc, E, rows_max)   # per stream (interp.route_tables)
        r = _GROUP_CACHE.get(key)
        if r is None:
            r = _group_rows(_local_eid(eid, E_loc, E), E_loc, rows_max)
            _GROUP_CACHE[key] = r
        return r
    if ex in g.tensors[o_t].axes:
        # weight gradient: dWe[e] = X_e^T dY_e ; op inputs (X, dY, idx)
        x_t, dy_t = flt
        E_loc = out.shape[0] if out is not None else E
        Xr = _pair_rows(ins[x_t], idx, tk is not None and tk in g.tensors[x_t].axes)
        Yr = _pair_rows(ins[dy_t], idx, True)
        rows_max = n_pairs + GROUP_ALIGN * E_loc
        pos, offs = grouping(E_loc, rows_max)
        Xs = torch.zeros(rows_max, Xr.shape[1], dtype=Xr.dtype, device=Xr.device).index_copy_(0, pos, Xr)
        Ys = torch.zeros(rows_max, Yr.shape[1], dtype=Yr.dtype, device=Yr.device).index_copy_(0, pos, Yr)
        dWe = _grouped_mm_dw(Xs, Ys, offs, E_loc)                              # [E_loc, in(X), out(dY)]
        if g.tensors[o_t].axes[1] != g.tensors[x_t].axes[-1]:                  # weight stored (x, out, in)
            dWe = dWe.transpose(1, 2)
        if out is not None:
            out.copy_(dWe.reshape(out.shape))
            return out
        return dWe
    we_t = next(t for t in flt if ex in g.tensors[t].axes)
    x_t = next(t for t in flt if t != we_t)
    X, We = ins[x_t], ins[we_t]
    E_loc = We.shape[0]
    in_dim = g.tensors[we_t].axes[1]                                           # weight (x, in, out)
    Xr = _pair_rows(X, idx, tk is not None and tk in g.tensors[x_t].axes)
    rows_max = n_pairs + GROUP_ALIGN * E_loc
    pos, offs = grouping(E_loc, rows_max)
    Xs = torch.zeros(rows_max, Xr.shape[1], dtype=Xr.dtype, device=Xr.device).index_copy_(0, pos, Xr)
    B = We if in_dim in op.contract_axes else We.transpose(1, 2)               # forward | dX (W^T per expert)
    Ys = _grouped_mm(Xs, B, offs)
    Y = Ys.index_select(0, pos)                                                # pair order
    if out is not None:
        out.copy_(Y.reshape(out.shape))
        return out
    if idx.dim() == 1:
        return Y
    o_axes = g.tensors[o_t].axes
    shape = [idx.shape[0]] + ([idx.shape[1]] if tk in o_axes else []) + [Y.shape[1]]
    return Y.reshape(shape)


# ----------------------------------------------------------------------------------------------- optimizer
def adam_step(w, dw, master, m, v, w_out=None, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, wd=0.0, step=None):
    """fused Adam on the fp32 master copy (one multi-tensor kernel), then the bf16 weight is refreshed.
    `step` is the caller's fp32 scalar step counter (the interpreter owns one per parameter; the master is
    initialised from the weight when the interpreter's buffers are set up)."""
    if step is None:
        step = torch.zeros((), dtype=torch.float32, device=w.device)
    step += 1
    g32 = dw if dw.dtype == torch.float32 else dw.float()
    torch._fused_adam_([master], [g32], [m], [v], [], [step], lr=lr, beta1=betas[0], beta2=betas[1], weight_decay=wd,
                       eps=eps, amsgrad=False, maximize=False)
    (w_out if w_out is not None else w).copy_(master)


# ----------------------------------------------------------------------------------------------- attention
_REF = [False]            # set while lib.reference runs: library kernels only, never our templates


def _view_hkd(x, axes):
    """(1, h, len, d) view of a K/V tensor stored as (len, h, d) or (h, len, d)"""
    return x.unsqueeze(0) if axes[0] == "h" else x.transpose(0, 1).unsqueeze(0)


MATH_MAX_SCORES = 8192 * 8192      # above this many scores per head the fp32 reference uses the O(S) kernel


def _big(q, k):
    """the explicit fp32 score matrix of every (batch, head) would not fit comfortably: use the O(S) kernel"""
    return q.is_cuda and (q.shape[2] * k.shape[2] > MATH_MAX_SCORES or q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] > (1 << 28))


def _sdpa_math(q, k, v, causal, scale=None):
    if _big(q, k):
        # exact fp32 attention without the S x K score matrix (memory-efficient aten kernel)
        out = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, causal, scale=scale)
        return out[0], out[1][..., :q.shape[2]].contiguous()
    d = q.shape[-1]
    s = torch.matmul(q, k.transpose(-1, -2)) * (scale if scale is not None else 1.0 / math.sqrt(d))
    if causal:
        S, K = s.shape[-2], s.shape[-1]
        mask = torch.ones(S, K, dtype=torch.bool, device=s.device).tril(K - S)
        s = s.masked_fill(~mask, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.exp(s - lse.unsqueeze(-1))
    return torch.matmul(p, v), lse


def _sdpa_math_bwd(q, k, v, do, causal, scale=None):
    q = q.detach().requires_grad_(True)
    k = k.detach().requires_grad_(True)
    v = v.detach().requires_grad_(True)
    with torch.enable_grad():
        if _big(q, k):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
        else:
            o, _ = _sdpa_math(q, k, v, causal, scale)
        dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
    return dq, dk, dv


# ----------------------------------------------------------------------------------------------- attention variants
def attn_scale(op, d):
    """the op's softmax scale (spec "scale", else 1 / sqrt of the main q.k head dim)"""
    return float(op.spec["scale"]) if "scale" in op.spec else 1.0 / math.sqrt(d)


def attn_variant(op):
    return bool(op.spec.get("score_parts") or op.spec.get("softcap") or op.spec.get("norm", "softmax") != "softmax")


def _lse4(lse):
    """(B, H, S, 1) fp32 from a (B, H, S) or (B, H, S, 1) log-sum-exp"""
    lse = lse.float()
    return lse if lse.dim() == 4 else lse.unsqueeze(-1)


def attention_chunked(qh, kh, vh, causal, scale, cap=None, norm="softmax", bias=0.0, parts=(), q_pos=None, chunk=4096):
    """exact attention of any variant on 4-D (B, H, S, D) views, keys in chunks (fp32 accumulation, no S x K matrix):
    scores scale * (q . k + sum_j q_j . k_j), soft-capped (cap tanh(s / cap)), causally masked (key position <= query
    position; q_pos: the queries' global positions, default the last S of the K keys); softmax -> (o, lse (B,H,S,1)),
    sigmoid -> (o, None) with o = sum_k sigmoid(s + bias) v"""
    B, H, S, _ = qh.shape
    K = kh.shape[2]
    dev = qh.device
    dt = torch.promote_types(qh.dtype, torch.float32)          # fp32 accumulation (fp64 stays fp64: the references)
    # a key chunk's score block (and its few temporaries) within a memory budget: 32 heads x 32K rows fp32 is 512 MB per
    # 1K keys -- a fixed 4K chunk would not fit next to the plan's own buffers
    esz = torch.tensor([], dtype=dt).element_size()
    budget = float(os.environ.get("AK_ATTN_CHUNK_BYTES", 1 << 30))
    chunk = int(max(64, min(chunk, budget // max(1, 4 * B * H * S * esz))))
    if q_pos is None:
        q_pos = torch.arange(K - S, K, device=dev)
    acc = torch.zeros(B, H, S, vh.shape[-1], dtype=dt, device=dev)
    m = torch.full((B, H, S, 1), -math.inf, dtype=dt, device=dev)
    l = torch.zeros((B, H, S, 1), dtype=dt, device=dev)
    for c0 in range(0, K, chunk):
        c1 = min(K, c0 + chunk)
        sc = torch.matmul(qh.to(dt), kh[:, :, c0:c1].to(dt).transpose(-1, -2))
        for qj, kj in parts:
            sc = sc + torch.matmul(qj.to(dt), kj[:, :, c0:c1].to(dt).transpose(-1, -2))
        sc = sc * scale
        if cap:
            sc = cap * torch.tanh(sc / cap)
        if causal:
            kp = torch.arange(c0, c1, device=dev)
            sc = sc.masked_fill(kp[None, :] > q_pos[:, None], -math.inf)
        vc = vh[:, :, c0:c1].to(dt)
        if norm == "sigmoid":
            acc += torch.matmul(torch.sigmoid(sc + bias), vc)
            continue
        mc = torch.maximum(m, sc.amax(-1, keepdim=True))
        safe = torch.where(torch.isinf(mc), torch.zeros_like(mc), mc)
        p = torch.exp(sc - safe)
        corr = torch.exp(m - safe)
        acc = acc * corr + torch.matmul(p, vc)
        l = l * corr + p.sum(-1, keepdim=True)
        m = mc
    if norm == "sigmoid":
        return acc.to(qh.dtype), None
    lse = torch.where(l > 0, m + torch.log(l), torch.full_like(l, -math.inf))
    return (acc / torch.where(l > 0, l, torch.ones_like(l))).to(qh.dtype), lse


def _fa3_softcap(qh, kh, vh, causal, scale, cap):
    """FlashAttention-3 (Hopper, flash_attn_interface) with logit soft-capping; (o, lse (B,H,S,1))"""
    from flash_attn_interface import flash_attn_func
    q, k, v = (x.transpose(1, 2) for x in (qh, kh, vh))                # (B, S, H, D)
    try:
        res = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal, softcap=float(cap), return_attn_probs=True)
    except TypeError:                                                   # versions without return_attn_probs
        res = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal, softcap=float(cap))
    if not isinstance(res, tuple) or len(res) < 2:
        raise RuntimeError("flash_attn_interface.flash_attn_func returned no log-sum-exp (needed by the merges)")
    return res[0].transpose(1, 2), _lse4(res[1])


_FI_MLA = {}


def _flashinfer_mla(qh, kh, parts, scale):
    """FlashInfer's MLA decode kernel (BatchMLAPagedAttentionWrapper) for the absorbed form: scores q_nope . c + q_pe .
    k_pe, value c. Group query rows by their batch and KV head so each request uses one view of its cache."""
    import flashinfer
    (qpe, kpe), = parts
    batch, heads, rows, ckv = qh.shape
    kv_heads = kh.shape[1]
    if kh.shape[0] != batch or heads % kv_heads or qpe.shape[:3] != qh.shape[:3] or kpe.shape[:3] != kh.shape[:3]:
        raise ValueError("absorbed attention requires queries and both key parts to share their request groups")
    B, Hq = batch * kv_heads, (heads // kv_heads) * rows
    N, dpe = kh.shape[2], kpe.shape[3]
    page = 64 if N % 64 == 0 else 1
    dev = qh.device
    key = (str(dev), B, Hq, N, ckv, dpe, page, float(scale), qh.dtype)
    ent = _FI_MLA.get(key)
    if ent is None:
        ws = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
        w = flashinfer.mla.BatchMLAPagedAttentionWrapper(ws, backend="auto")
        ar = torch.arange(B + 1, dtype=torch.int32, device=dev)
        w.plan(ar, ar * (N // page), torch.arange(B * N // page, dtype=torch.int32, device=dev),
               torch.full((B,), N, dtype=torch.int32, device=dev), Hq, ckv, dpe, page, False, float(scale), qh.dtype, kh.dtype)
        ent = _FI_MLA[key] = (ws, w)
    w = ent[1]
    o, lse = w.run(qh.reshape(B, Hq, ckv).contiguous(), qpe.reshape(B, Hq, dpe).contiguous(),
                   kh.reshape(B * N // page, page, ckv), kpe.reshape(B * N // page, page, dpe), return_lse=True)
    # FlashInfer's MLA kernel returns the log-sum-exp in base 2 (it works in exp2): to natural log for the merges
    return o.reshape_as(qh), (lse.float() * math.log(2.0)).reshape(batch, heads, rows, 1)


def attention_fwd4(op, qh, kh, vh, causal, impl, parts=(), q_pos=None):
    """one attention (or a piece of one) on 4-D (B, H, S, D) views under the op's variant and the dispatched
    implementation (runtime/dispatch.py); returns (o in q's dtype, lse (B,H,S,1) fp32, or None for sigmoid)"""
    scale = attn_scale(op, qh.shape[-1])
    cap, norm = op.spec.get("softcap"), op.spec.get("norm", "softmax")
    if impl == "flashinfer_mla" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0]:
        return _flashinfer_mla(qh, kh, parts, scale)
    kh, vh = _gqa(qh, kh), _gqa(qh, vh)
    parts = tuple((q, _gqa(q, k)) for q, k in parts)
    if impl == "fa3_softcap" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0] and q_pos is None:
        return _fa3_softcap(qh, kh, vh, causal, scale, cap)
    if attn_variant(op) or q_pos is not None:
        return attention_chunked(qh, kh, vh, causal, scale, cap, norm, float(op.spec.get("sigmoid_bias", 0.0)), parts, q_pos)
    if qh.dtype in (torch.float32, torch.float64) or not qh.is_cuda:     # exact (references, checks, CPU)
        o, lse = _sdpa_math(qh, kh, vh, causal, scale)
    elif impl == "flash":
        o, lse = _sdpa_flash(qh, kh, vh, causal, scale)
    else:
        o, lse = _sdpa_cudnn(qh, kh, vh, causal, scale)
    return o, _lse4(lse)


# ----------------------------------------------------------------------------------------------- context parallel
def _parse_layout(s):
    """'u:S(s,zigzag)/v:R' -> {unit: (kind, axis, dist)}"""
    out = {}
    for part in s.split("/"):
        u, st = part.split(":", 1)
        if st == "R":
            out[u] = ("R", None, None)
        elif st.startswith("P("):
            out[u] = ("P", None, st[2:-1])
        else:
            inner = st[2:-1].split(",")
            out[u] = ("S", inner[0], inner[1] if len(inner) > 1 else "block")
    return out


def _cp_ranges(g, op, meta, s_local):
    """[(local start, global start, length)] of this unit's query rows when the query axis is sharded along a
    unit dim on which the keys are replicated (context parallelism); None otherwise"""
    if meta.get("lays_json"):
        return _cp_ranges_nd(g, op, meta)
    lays = meta.get("lays") or {}
    qa = op.spec.get("query_axis", "s")
    lq = _parse_layout(lays.get(op.inputs[0], "R")) if op.inputs[0] in lays else {}
    lk = _parse_layout(lays.get(op.inputs[1], "R")) if op.inputs[1] in lays else {}
    for u, (kind, axis, dist) in lq.items():
        if kind == "S" and axis == qa and lk.get(u, ("R",))[0] == "R":
            W = meta["world"]
            from autokernel.runtime.interp import owner_ranges
            out, off = [], 0
            for gs, ln in owner_ranges(s_local * W, W, meta["rank"], dist):
                out.append((off, gs, ln))
                off += ln
            return out
    return None


def _cp_attention(qh, kh, vh, ranges, scale=None):
    """(o (1,h,s_local,d), lse (1,h,s_local,1)) of causal attention for the query rows in `ranges` against the
    full keys: per range the causal square over its own keys plus the dense block over all earlier keys"""
    B, Hh, S_l, Dd = qh.shape
    o = torch.empty(B, Hh, S_l, Dd, dtype=qh.dtype, device=qh.device)
    lse = torch.empty(B, Hh, S_l, 1, dtype=torch.float32, device=qh.device)
    for l0, g0, ln in ranges:
        qc = qh[:, :, l0:l0 + ln]
        oB, lB = _sdpa_cudnn(qc, kh[:, :, g0:g0 + ln], vh[:, :, g0:g0 + ln], True, scale)
        if g0 > 0:
            oA, lA = _sdpa_cudnn(qc, kh[:, :, :g0], vh[:, :, :g0], False, scale)
            L = torch.logaddexp(lA, lB)
            oc = (oA.float() * torch.exp(lA - L) + oB.float() * torch.exp(lB - L)).to(qh.dtype)
        else:
            oc, L = oB, lB
        o[:, :, l0:l0 + ln].copy_(oc)
        lse[:, :, l0:l0 + ln].copy_(L)
    return o, lse


def _cp_attention_bwd(qh, kh, vh, oh, doh, lseh, ranges, scale=None):
    """dq (1,h,s_local,d), dk / dv (1,h,k_full,d) partial sums over this unit's query rows; each piece's
    backward uses the merged output and lse (the full-row softmax statistics), as ring attention does"""
    B, Hh, S_l, Dd = qh.shape
    Kf = kh.shape[2]
    dq = torch.empty(B, Hh, S_l, Dd, dtype=qh.dtype, device=qh.device)
    dk32 = torch.zeros(B, Hh, Kf, Dd, dtype=torch.float32, device=qh.device)
    dv32 = torch.zeros(B, Hh, Kf, Dd, dtype=torch.float32, device=qh.device)
    for l0, g0, ln in ranges:
        qc, oc, doc = qh[:, :, l0:l0 + ln], oh[:, :, l0:l0 + ln], doh[:, :, l0:l0 + ln]
        lc = lseh[:, :, l0:l0 + ln].contiguous()
        dqB, dkB, dvB = _sdpa_cudnn_bwd(qc, kh[:, :, g0:g0 + ln], vh[:, :, g0:g0 + ln], oc, doc, lc, True, scale)
        dk32[:, :, g0:g0 + ln] += dkB.float()
        dv32[:, :, g0:g0 + ln] += dvB.float()
        if g0 > 0:
            dqA, dkA, dvA = _sdpa_cudnn_bwd(qc, kh[:, :, :g0], vh[:, :, :g0], oc, doc, lc, False, scale)
            dk32[:, :, :g0] += dkA.float()
            dv32[:, :, :g0] += dvA.float()
            dq[:, :, l0:l0 + ln].copy_((dqA.float() + dqB.float()).to(qh.dtype))
        else:
            dq[:, :, l0:l0 + ln].copy_(dqB)
    return dq, dk32.to(qh.dtype), dv32.to(qh.dtype)


_RNG = {}


def _rng(device):
    if device not in _RNG:
        _RNG[device] = (torch.zeros(2, dtype=torch.uint64, device=device), torch.zeros((), dtype=torch.uint64, device=device),
                        torch.zeros((), dtype=torch.int64, device=device))
    return _RNG[device]


def _sdpa_cudnn(q, k, v, causal, scale=None):
    out = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, causal, False, scale=scale)
    return out[0], out[1]           # output, logsumexp (b, h, s, 1) fp32


def _sdpa_cudnn_bwd(q, k, v, o, do, lse, causal, scale=None):
    """lse: (b, h, s, 1) fp32 as the cuDNN forward returns it; dropout 0 so the philox state is unused"""
    z64 = _rng(q.device)[2]
    return torch.ops.aten._scaled_dot_product_cudnn_attention_backward(do, q, k, v, o, lse, z64, z64, None, None, None,
                                                                       q.shape[2], k.shape[2], 0.0, causal, scale=scale)


def _sdpa_flash(q, k, v, causal, scale=None):
    out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, causal, False, scale=scale)
    return out[0], out[1]           # output, logsumexp (b, h, s)


def _sdpa_flash_bwd(q, k, v, o, do, lse, causal, scale=None):
    seed, off, _ = _rng(q.device)
    return torch.ops.aten._scaled_dot_product_flash_attention_backward(
        do, q, k, v, o, lse, None, None, q.shape[2], k.shape[2], 0.0, causal, seed, off, scale=scale)


# ----------------------------------------------------------------------------------------------- reference
def reference(g, values: dict, dtype=torch.float32, device="cuda"):
    """single-GPU evaluation of the whole graph (fwd + bwd + opt) on full tensors"""
    vals = {k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device) for k, v in values.items()}
    _REF[0] = True
    try:
        for o in g.ops:
            ins = {t: vals[t] for t in o.inputs}
            outs = run_op(g, o, ins)
            for k_, v_ in outs.items():
                vals[k_] = v_ if (k_.startswith("rstd") or k_.startswith("L")) else v_.to(dtype)
    finally:
        _REF[0] = False
    return vals



# ----------------------------------------------------------------------------------------------- 2-D meshes, batch axes
def _cp_ranges_nd(g, op, meta):
    """This rank's owned query rows when Q is sharded and K holds every key."""
    from autokernel.mesh.regions import owned, ranges_of
    from autokernel.search.export import layout_from_json
    lj = meta["lays_json"]
    q_t, k_t = op.inputs[0], op.inputs[1]
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    q_ax = g.tensor_axis_containing(q_t, qa, op)[0]
    k_ax = g.tensor_axis_containing(k_t, ka, op)[0]
    qr = ranges_of(owned(g, layout_from_json(q_t, lj[q_t]), meta["rank"]), q_ax)
    kr = ranges_of(owned(g, layout_from_json(k_t, lj[k_t]), meta["rank"]), k_ax)
    n = g.axes[q_ax].size
    if qr == ((0, n),) or kr != ((0, g.axes[k_ax].size),):
        return None
    out, off = [], 0
    for lo, hi in qr:
        out.append((off, lo, hi - lo))
        off += hi - lo
    return out


def _gqa(qh, kh):
    """K / V heads repeated to the query heads (GQA): (B, Hkv, S, D) -> (B, Hq, S, D); query head index = kv * r + j"""
    Hq, Hk = qh.shape[1], kh.shape[1]
    if Hq == Hk:
        return kh
    return kh.unsqueeze(2).expand(kh.shape[0], Hk, Hq // Hk, *kh.shape[2:]).reshape(kh.shape[0], Hq, *kh.shape[2:])


def _gqa_sum(dk, Hk):
    """gradient of the repeated K / V: summed over each KV head's group"""
    if dk.shape[1] == Hk:
        return dk
    return dk.reshape(dk.shape[0], Hk, dk.shape[1] // Hk, *dk.shape[2:]).sum(2)


def _batched(g, op):
    """an attention whose operands carry axes besides seq / h / d (Llama: a batch axis)"""
    return any(_roles(g, op, t)[1] for t in op.inputs)


def _to4(g, op, t, x):
    """(B, H, S, D) [or (B, H, S) for statistics] view-or-copy of an attention operand"""
    axes, batch, head, seq, inner = _roles(g, op, t)
    xs = x.reshape([_lsize(x, g, op, t, a) for a in axes])
    order = batch + head + seq + inner
    y = xs.permute([axes.index(a) for a in order])
    nb, nh = len(batch), len(head)
    B = math.prod(y.shape[:nb])
    H = math.prod(y.shape[nb:nb + nh])                 # several head axes (GQA query heads (g r)) merge into one
    return y.reshape([B, H] + list(y.shape[nb + nh:]))


def _lsize(x, g, op, t, a):
    return _operand_size(x.shape, g, op, t, a)


def _from4(g, op, t, y4, like):
    """the operand-layout tensor of a (B, H, S, D) / (B, H, S) result, shaped like `like`"""
    axes, batch, head, seq, inner = _roles(g, op, t)
    order = batch + head + seq + inner
    sizes = {a: _lsize(like, g, op, t, a) for a in axes}
    y = y4.reshape([sizes[a] for a in order])
    return y.permute([order.index(a) for a in axes]).reshape(like.shape)


def _attention_pieces(rows, cols, causal):
    """Local rectangles of the visible query/key region, with square diagonal pieces."""
    if not causal:
        return ((0, sum(b - a for a, b in rows), 0, sum(b - a for a, b in cols), False),)
    pieces, row_offset = [], 0
    for r0, r1 in rows:
        col_offset = 0
        for c0, c1 in cols:
            lo, hi = max(r0, c0), min(r1, c1)
            if hi > lo:
                if lo > c0:
                    pieces.append((row_offset + lo - r0, hi - lo, col_offset, lo - c0, False))
                pieces.append((row_offset + lo - r0, hi - lo, col_offset + lo - c0, hi - lo, True))
            after = max(r0, c1)
            if r1 > after:
                pieces.append((row_offset + after - r0, r1 - after, col_offset, c1 - c0, False))
            col_offset += c1 - c0
        row_offset += r1 - r0
    return tuple(pieces)


def _attention_piece_bwd(q, k, v, o, do, lse, causal, scale, impl):
    """The supplied O/L describe the full row, including keys outside this library call."""
    if q.dtype in (torch.float32, torch.float64):
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if causal:
            rows, cols = scores.shape[-2:]
            scores.masked_fill_(~torch.ones(rows, cols, dtype=torch.bool, device=q.device).tril(cols - rows), -math.inf)
        probability = torch.exp(scores - lse)
        dv = torch.matmul(probability.transpose(-1, -2), do)
        dp = torch.matmul(do, v.transpose(-1, -2))
        ds = probability * (dp - (do * o).sum(-1, keepdim=True)) * scale
        return torch.matmul(ds, k), torch.matmul(ds.transpose(-1, -2), q), dv
    if impl == "flash":
        return _sdpa_flash_bwd(q, k, v, o, do, lse.squeeze(-1), causal, scale)
    return _sdpa_cudnn_bwd(q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous(),
                           lse.contiguous(), causal, scale)


def _attention_region(g, op, ins, out, meta):
    """A library leaf on explicit global input regions, returning outputs in their declared storage order."""
    from autokernel.mesh.regions import ranges_of
    from autokernel.runtime.merge import lse_merge
    qt, kt, vt = op.inputs[:3]
    qh, kh, vh = (_to4(g, op, t, ins[t]) for t in (qt, kt, vt))
    heads = kh.shape[1]
    kh, vh = _gqa(qh, kh), _gqa(qh, vh)
    qa = g.tensor_axis_containing(qt, op.spec.get("query_axis", "s"), op)[0]
    ka = g.tensor_axis_containing(kt, op.spec.get("key_axis", "k"), op)[0]
    pieces = _attention_pieces(ranges_of(meta["regions"][qt], qa), ranges_of(meta["regions"][kt], ka),
                               bool(op.spec.get("causal")))
    values = {o: _to4(g, op, o, out[o]) for o in op.outputs}
    for value in values.values():
        value.zero_()
    impl = meta["impl"]
    if op.kind == "attention":
        oo, = (o for o in op.outputs if o not in op.stats)
        normalized = op.spec.get("norm", "softmax") == "softmax"
        stat = None
        if normalized:
            lo, = (o for o in op.outputs if o in op.stats)
            stat = values[lo].unsqueeze(-1).fill_(-math.inf)
        parts = [(_to4(g, op, op.inputs[a], ins[op.inputs[a]]), _gqa(qh, _to4(g, op, op.inputs[b], ins[op.inputs[b]])))
                 for a, b in op.spec.get("score_parts", ())]
        for ro, rn, co, cn, causal in pieces:
            rows, cols = slice(ro, ro + rn), slice(co, co + cn)
            split_parts = [(q[:, :, rows], k[:, :, cols]) for q, k in parts]
            value, normalizer = attention_fwd4(op, qh[:, :, rows], kh[:, :, cols], vh[:, :, cols],
                                              causal, impl, split_parts)
            if normalized:
                lse_merge(values[oo][:, :, rows], stat[:, :, rows], value, normalizer,
                          meta.get("workspace"), meta.get("merge_contract"))
            else:
                values[oo][:, :, rows].add_(value)
    else:
        if attn_variant(op):
            raise NotImplementedError(f"{op.name}: backward of an attention variant (score parts / softcap / sigmoid)")
        oh, doh = (_to4(g, op, t, ins[t]) for t in op.inputs[3:5])
        lh = _to4(g, op, op.inputs[5], ins[op.inputs[5]]).unsqueeze(-1).float()
        dq, dk, dv = (values[o] for o in op.outputs)
        for ro, rn, co, cn, causal in pieces:
            rows, cols = slice(ro, ro + rn), slice(co, co + cn)
            a, b, c = _attention_piece_bwd(qh[:, :, rows], kh[:, :, cols], vh[:, :, cols], oh[:, :, rows],
                                          doh[:, :, rows], lh[:, :, rows], causal, attn_scale(op, qh.shape[-1]), impl)
            dq[:, :, rows].add_(a)
            dk[:, :, cols].add_(_gqa_sum(b, heads))
            dv[:, :, cols].add_(_gqa_sum(c, heads))
    result = {}
    for o, value in values.items():
        _put(result, o, _from4(g, op, o, value, out[o]), out)
    return result


def _attention_batched(g, op, ins, out, meta, res):
    """library attention (cuDNN SDPA) / its backward on operands with batch axes; context-parallel rows via the
    2-D layouts (causal pieces merged by lse, as _cp_attention)"""
    causal = bool(op.spec.get("causal", False))
    cp = _cp_ranges(g, op, meta, _lsize(ins[op.inputs[0]], g, op, op.inputs[0], op.spec.get("query_axis", "s"))) \
        if (meta and causal and not _REF[0]) else None
    if op.kind == "attention":
        q, kk, v = (ins[t] for t in op.inputs[:3])
        qh, kh, vh = _to4(g, op, op.inputs[0], q), _to4(g, op, op.inputs[1], kk), _to4(g, op, op.inputs[2], v)
        parts = [(_to4(g, op, op.inputs[a], ins[op.inputs[a]]), _to4(g, op, op.inputs[b], ins[op.inputs[b]]))
                 for a, b in op.spec.get("score_parts", ())]
        scale = attn_scale(op, qh.shape[-1])
        from autokernel.runtime.dispatch import dispatch
        impl = (meta or {}).get("impl") or dispatch(g, op, qh.shape[2], kh.shape[2], cp is not None)
        if cp is not None and attn_variant(op):
            q_pos = torch.cat([torch.arange(g0, g0 + ln, device=q.device) for _, g0, ln in cp])
            o_, lse = attention_fwd4(op, qh, kh, vh, True, impl, parts, q_pos)
        elif cp is not None:
            o_, lse = _cp_attention(qh, _gqa(qh, kh), _gqa(qh, vh), cp, scale)
        else:
            o_, lse = attention_fwd4(op, qh, kh, vh, causal, impl, parts)
        oo = op.outputs[0]
        o_like = out.get(oo) if out and out.get(oo) is not None else torch.empty(_shape_like(g, op, oo, q), dtype=q.dtype, device=q.device)
        _put(res, oo, _from4(g, op, oo, o_, o_like), out)
        if len(op.outputs) > 1 and lse is not None:
            lo = op.outputs[1]
            l_like = out.get(lo) if out and out.get(lo) is not None else torch.empty(_shape_like(g, op, lo, q), dtype=torch.float32, device=q.device)
            _put(res, lo, _from4(g, op, lo, lse.reshape(lse.shape[:3]), l_like), out)
        return res
    if attn_variant(op):
        raise NotImplementedError(f"{op.name}: backward of an attention variant (score parts / softcap / sigmoid)")
    scale = attn_scale(op, ins[op.inputs[0]].shape[-1])
    q, kk, v, o_, do, lse = (ins[t] for t in op.inputs)
    qh, kh, vh, oh, doh = (_to4(g, op, t, x) for t, x in zip(op.inputs[:5], (q, kk, v, o_, do)))
    Hk = kh.shape[1]
    kh, vh = _gqa(qh, kh), _gqa(qh, vh)
    lh = _to4(g, op, op.inputs[5], lse).unsqueeze(-1).contiguous().float()
    if cp is not None:
        dq, dk, dv = _cp_attention_bwd(qh, kh, vh, oh, doh, lh, cp, scale)
    elif q.dtype == torch.float32:
        dq, dk, dv = _sdpa_math_bwd(qh, kh, vh, doh, causal, scale)
    elif (meta or {}).get("impl") == "flash":
        dq, dk, dv = _sdpa_flash_bwd(qh, kh, vh, oh, doh, lh.squeeze(-1), causal, scale)
    else:
        dq, dk, dv = _sdpa_cudnn_bwd(qh, kh, vh, oh, doh, lh, causal, scale)
    dk, dv = _gqa_sum(dk, Hk), _gqa_sum(dv, Hk)
    for name, val, like in zip(op.outputs, (dq, dk, dv), (q, kk, v)):
        dst_like = out.get(name) if out and out.get(name) is not None else torch.empty_like(like)
        _put(res, name, _from4(g, op, name, val, dst_like), out)
    return res


def _put_attention(g, op, res, out, o_, lse, o_hfirst):
    """an unbatched attention's 4-D (1, h, s, d) output and (1, h, s, 1) statistic into its (h, s, ...) / (s, h, ...)
    destinations (a sigmoid attention has no statistic)"""
    o3 = o_.squeeze(0)                                                         # (h, s, d)
    _put(res, op.outputs[0], o3 if o_hfirst else o3.transpose(0, 1), out)
    if len(op.outputs) > 1 and lse is not None:
        l2 = lse.reshape(lse.shape[1], lse.shape[2])                           # (h, s) fp32
        _put(res, op.outputs[1], l2 if o_hfirst else l2.transpose(0, 1), out)


def _shape_like(g, op, t, ref):
    """shape of an output without a destination buffer: only the single-GPU reference runs so, on global tensors"""
    return tuple(g.axes[a].size for a in g.tensors[t].axes)
