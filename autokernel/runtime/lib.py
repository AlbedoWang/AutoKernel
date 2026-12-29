"""Library leaves: torch / cuBLAS / cuDNN implementations of every op kind on local
tiles.  The same functions evaluate the fp32 single-GPU reference (full tensors).

GEMM-shaped einsums go to one cuBLAS call on 2-D views (transposed operands are views, never copies);
elementwise / norm ops write straight into the destination buffer when `out` is given, so a step has no
extra copy passes.  Attention = cuDNN SDPA (forward returns the log-sum-exp the backward needs).
"""
from __future__ import annotations

import functools
import math
import os

import torch

from autokernel.mesh.semantics import _POINTWISE_UNARY
from autokernel.runtime.dispatch import _attention_pieces, _attention_ranges, _cp_triplets, _operand_size, attention_roles as _roles

EPS = 1e-6
_FA3_DETERMINISTIC = {"0": False, "1": True}[os.environ.get("AK_FA3_DETERMINISTIC", "0")]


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
    """View x as a matrix when the non-singleton row and column axes are contiguous groups."""
    sizes = dict(zip(axes, x.shape))
    rows = [axis for axis in rows if sizes[axis] != 1]
    cols = [axis for axis in cols if sizes[axis] != 1]
    axes = [axis for axis in axes if sizes[axis] != 1]
    m = math.prod(sizes[axis] for axis in rows)
    n = math.prod(sizes[axis] for axis in cols)
    if axes == rows + cols:
        return x.reshape(m, n)
    if axes == cols + rows:
        return x.reshape(n, m).t()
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
    sizes = {axis: A.shape[aa.index(axis)] for axis in m_axes}
    sizes.update({axis: B.shape[ba.index(axis)] for axis in n_axes})
    active_output = [axis for axis in oa if sizes[axis] != 1]
    rows = [axis for axis in m_axes if sizes[axis] != 1]
    cols = [axis for axis in n_axes if sizes[axis] != 1]
    if active_output == rows + cols:
        lhs, rhs = A2, B2
    elif active_output == cols + rows:
        lhs, rhs = B2.t(), A2.t()
    else:
        return None
    if out is not None and out.is_contiguous():
        dst = out.view(lhs.shape[0], rhs.shape[1])
        if acc:
            dst.addmm_(lhs, rhs)
        else:
            torch.matmul(lhs, rhs, out=dst)
        return out
    assert not acc, "accumulate needs a contiguous destination"
    return _merge(g, o_t, torch.matmul(lhs, rhs).reshape([sizes[a] for a in oa]))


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
    if A2 is None or B2 is None or A2.dtype == torch.float32 or not A2.is_cuda:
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


def _in_output_order(g, op, src, o, y):
    """y, laid out as the op's input src (a row normalization's output), in the storage order of its output o (the same
    leaf axes, possibly permuted: a traced graph's norm output follows the view its module reads)"""
    a, b = _op_axes(g, op, src), list(_leaves(g, o))
    if a == b:
        return y
    return _merge(g, o, _split(g, src, y).permute([a.index(x) for x in b]).contiguous())


def _put(res, name, value, out):
    """store value under name; into the destination buffer if one is given"""
    if out is not None and name in out:
        dst = out[name]
        if value.data_ptr() != dst.data_ptr():
            dst.copy_(value.reshape(dst.shape))
        res[name] = dst
    else:
        res[name] = value


def _disjoint(dst, *inputs):
    if not dst.is_contiguous() or not all(t.is_contiguous() and t.device == dst.device for t in inputs):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (dst, *inputs)):
        return False
    lo, hi = dst.data_ptr(), dst.data_ptr() + dst.nbytes
    return all(t.data_ptr() >= hi or t.data_ptr() + t.nbytes <= lo for t in inputs)


def _id_positions(vid, ids, pieces=None, total=None):
    """(positions in this shard's id list, found or None = every id found) of every id in `ids` (flattened): a vocab
    shard holds the ids `vid` (block or zigzag pieces of arange).  pieces, total (_id_pieces): those global ranges
    [(lo, hi)] in storage order and the id count -- the positions by arithmetic (a tile holding [0, total) needs none:
    a valid id is its own position); else `vid` sorted and looked up"""
    if pieces is not None and tuple(pieces) == ((0, total),):
        return ids.reshape(-1), None
    lb = ids.reshape(-1).long()
    if pieces is not None and len(pieces) == 1:
        (lo, hi), = pieces
        off = lb - lo
        found = (off >= 0) & (off < hi - lo)
        return off.clamp_(0, hi - lo - 1), found
    if pieces is not None:
        pos, found, off = torch.zeros_like(lb), torch.zeros_like(lb, dtype=torch.bool), 0
        for lo, hi in pieces:
            hit = (lb >= lo) & (lb < hi)
            pos = torch.where(hit, lb + (off - lo), pos)
            found |= hit
            off += hi - lo
        return pos, found
    sv, perm = torch.sort(vid.reshape(-1).long())
    p = torch.searchsorted(sv, lb).clamp(max=sv.numel() - 1)
    return perm[p], sv[p] == lb


def _id_pieces(g, op, meta):
    """(pieces, total): the global ranges [(lo, hi)] (storage order) of the ids this unit's tile of an id-matching op's
    id list holds (embed, pick, embed_dw: its last input) and the list's length, when the graph declares that list an
    arange (int_init, workloads/aten.py / head_tail.py; the looked-up ids are then valid rows, in [0, total)) and the
    tile holds it in block or zigzag pieces: its region from the interpreter's operand layout (meta["id_region"]) or a
    serial step's regions (meta["regions"]); (None, None) otherwise (the sort)"""
    meta, vid = meta or {}, op.inputs[-1]
    if ((getattr(g, "meta", None) or {}).get("int_init") or {}).get(vid) != "arange":
        return None, None
    region = meta.get("id_region") or (meta.get("regions") or {}).get(vid)
    pieces = None if region is None else region[0][1]
    if pieces is None or len(pieces) > 2:
        return None, None
    return pieces, g.axes[g.tensors[vid].axes[0]].size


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
        pos, found = _id_positions(vid, tok, *_id_pieces(g, op, meta))
        # every token's row, zero-weighted when its id is not in this shard (fixed shapes: CUDA-graph capturable)
        rows = dx.reshape(tok.numel(), -1).float()
        if found is not None:
            rows = rows * found[:, None].float()
        dw = torch.zeros((vid.numel(), rows.shape[-1]), dtype=torch.float32, device=dx.device)
        dw.index_add_(0, pos, rows)
        _put(res, o, dw.to(dx.dtype).reshape([vid.numel()] + list(dx.shape[tok.dim():])), out)
        return res
    if op.spec.get("fn") == "rmsnorm_dgain":
        dy, x, rstd = (ins[t] for t in op.inputs)
        r = g.tensors[op.inputs[1]].axes.index(op.spec["reduce_axis"])
        if x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda:
            N = x.shape[-1]
            _, dw = torch.ops.aten._fused_rms_norm_backward(dy.reshape(-1, N), x.reshape(-1, N), [N], rstd.reshape(-1, 1).float(),
                                                             _ones(N, x.device, x.dtype), [False, True])
            _put(res, o, dw.to(dy.dtype), out)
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
        # Compute a wide result even when the operands do not fit the fused GEMM view.
        wide = {t: ins[t].float() for t in op.inputs}
        y = gemm_view(g, op, wide, dst)
        if y is None:
            arrs = [_split(g, t, wide[t]) for t in op.inputs]
            y = _merge(g, o, torch.einsum(_einsum_eq(g, op), *arrs))
    else:
        y = gemm_view(g, op, ins, dst)
    if y is None:
        arrs = [_split(g, t, ins[t]) for t in op.inputs]
        y = _merge(g, o, torch.einsum(_einsum_eq(g, op), *arrs))
    _put(res, o, y, out)
    return res


def _norm_over_parts(g, op, ins, out):
    """a layernorm / rmsnorm whose reduce axis is a product axis the input stores as separate dimensions (an extracted
    alternative of a q / k norm across heads): the input's leaf axes with the parts last and flattened, normalized over
    them, then laid out as the output stores its leaf axes"""
    res = {}
    fn, ra, xn = op.spec["fn"], op.spec["reduce_axis"], op.inputs[0]
    parts = list(g.axes[ra].parts)
    leaves = _op_axes(g, op, xn)
    xl = _split(g, xn, ins[xn])
    idx = [leaves.index(p) for p in parts]
    rest = [i for i in range(len(leaves)) if i not in idx]
    xr = xl.permute(rest + idx)
    shape = xr.shape
    xf = xr.reshape(*shape[:len(rest)], -1).float()
    extra = [ins[t].reshape(-1).float() for t in op.inputs[1:]]
    if fn == "rmsnorm":
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(op.spec.get("eps", EPS)))
        if extra:
            y = y * extra[0]
    else:
        gain = extra.pop(0) if op.spec.get("gain") else None
        bias = extra.pop(0) if op.spec.get("bias") else None
        y = torch.nn.functional.layer_norm(xf, (xf.shape[-1],), gain, bias, float(op.spec.get("eps", EPS)))
    y = y.reshape(shape).to(ins[xn].dtype)
    order = [leaves[i] for i in rest + idx]
    want = list(_leaves(g, op.outputs[0]))
    _put(res, op.outputs[0], _merge(g, op.outputs[0], y.permute([order.index(a) for a in want]).contiguous()), out)
    return res


def _run_rowwise(g, op, ins, out, meta, _acc):
    fn, ra = op.spec["fn"], op.spec["reduce_axis"]
    axes = g.tensors[op.inputs[0]].axes
    if fn in ("rmsnorm", "layernorm") and ra not in axes and len(op.outputs) == 1 and g.axes[ra].parts:
        # a norm over a product axis whose parts the input stores as separate dimensions: as the trailing dimensions
        # (in order, contiguous, the output stored alike) they are one dimension of a view -- the one-axis leaf;
        # otherwise the general permutation
        parts, x0, o = list(g.axes[ra].parts), ins[op.inputs[0]], op.outputs[0]
        k = len(parts)
        dst = (out or {}).get(o)
        if (list(axes[-k:]) == parts and g.tensors[o].axes == axes and x0.is_contiguous()
                and (dst is None or dst.is_contiguous())):
            flat = dict(ins)
            flat[op.inputs[0]] = x0.reshape(*x0.shape[:-k], -1)
            fout = dict(out or {})
            if dst is not None:
                fout[o] = dst.reshape(*dst.shape[:-k], -1)
            res = _run_rowwise_impl(g, op, flat, fout, meta, _acc, flat[op.inputs[0]].dim() - 1)
            res[o] = dst if dst is not None else res[o].reshape(x0.shape)
            return res
        return _norm_over_parts(g, op, ins, out)
    return _run_rowwise_impl(g, op, ins, out, meta, _acc, axes.index(ra))


def _run_rowwise_impl(g, op, ins, out, meta, _acc, r):
    res = {}
    fn = op.spec["fn"]
    x = ins[op.inputs[0]]
    if fn in ("sum", "max"):
        value = x.float().sum(dim=r) if fn == "sum" else x.float().amax(dim=r)
        _put(res, op.outputs[0], value.to(x.dtype), out)
    elif fn == "rmsnorm":
        gain = ins[op.inputs[1]] if len(op.inputs) > 1 else None
        eps = float(op.spec.get("eps", EPS))
        same = _op_axes(g, op, op.inputs[0]) == list(_leaves(g, op.outputs[0]))
        if x.dtype in (torch.bfloat16, torch.float16) and r == x.dim() - 1 and x.is_cuda and same:
            N = x.shape[-1]
            y, rstd = torch.ops.aten._fused_rms_norm(x.reshape(-1, N), [N], gain, eps)
            _put(res, op.outputs[0], y.reshape(x.shape), out)
            if len(op.outputs) > 1:
                _put(res, op.outputs[1], rstd.reshape(x.shape[:-1]).float(), out)
        else:
            xf = x.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=r, keepdim=True) + eps)
            y = xf * rstd
            if gain is not None:
                if gain.dim() == 1 and r != x.dim() - 1:
                    gain = gain.reshape([x.shape[r] if i == r else 1 for i in range(x.dim())])
                y = y * gain.float()
            _put(res, op.outputs[0], _in_output_order(g, op, op.inputs[0], op.outputs[0], y.to(x.dtype)), out)
            if len(op.outputs) > 1:
                _put(res, op.outputs[1], rstd.squeeze(r), out)
    elif fn == "layernorm":
        rest = [ins[t] for t in op.inputs[1:]]
        gain = rest.pop(0) if op.spec.get("gain") else None
        bias = rest.pop(0) if op.spec.get("bias") else None
        xr = x.movedim(r, -1)
        y = torch.nn.functional.layer_norm(xr, (xr.shape[-1],), gain, bias, float(op.spec.get("eps", EPS)))
        _put(res, op.outputs[0], _in_output_order(g, op, op.inputs[0], op.outputs[0], y.movedim(-1, r).to(x.dtype)), out)
    elif fn == "rmsnorm_bwd":
        dy, x = (ins[t] for t in op.inputs[:2])
        gain = ins[op.inputs[2]] if len(op.inputs) == 4 else None
        rstd = ins[op.inputs[-1]]
        if gain is not None and x.dtype == torch.bfloat16 and r == x.dim() - 1 and x.is_cuda:
            N = x.shape[-1]
            dx, _ = torch.ops.aten._fused_rms_norm_backward(dy.reshape(-1, N), x.reshape(-1, N), [N], rstd.reshape(-1, 1).float(),
                                                             gain, [True, False])
            _put(res, op.outputs[0], dx.reshape(x.shape), out)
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
        pos, found = _id_positions(vid, tok, *_id_pieces(g, op, meta))
        tab = x.movedim(r, 0).reshape(x.shape[r], -1)
        y = tab.index_select(0, pos)
        if found is not None:
            y = y * found[:, None].to(x.dtype)
        _put(res, op.outputs[0], y.reshape(list(tok.shape) + [tab.shape[-1]]), out)
    elif fn == "pick":
        # sum_v x[.., v] (labels == vid[v]): the label's logit if this shard holds its id, else 0 (each label looked up
        # in the shard's ids: no [rows, v] mask)
        lab, vid = ins[op.inputs[1]], ins[op.inputs[2]]
        pos, found = _id_positions(vid, lab, *_id_pieces(g, op, meta))
        xm = x.movedim(r, -1).reshape(-1, x.shape[r])
        p = xm.gather(1, pos.long()[:, None]).squeeze(1).float()
        if found is not None:
            p = p * found.float()
        _put(res, op.outputs[0], p.reshape(lab.shape), out)
    else:
        raise NotImplementedError(fn)
    return res


def _run_elementwise(g, op, ins, out, _meta, _acc):
    res = {}
    fn = op.spec.get("fn", "add")
    a = [ins[t] for t in op.inputs]
    o = op.outputs[0]
    if g.numerics_version and fn == "add" and g.tensors[o].dtype == "fp32":
        a = [value.float() for value in a]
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
    elif fn in ("add", "sub", "mul", "div", "neg", "scale", "addc", "gelu", "copy", "silu", *_POINTWISE_UNARY):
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
        if fn == "mul" and dst is not None and len(a) == 2 and _disjoint(dst, *ins.values()):
            target = dst if native else _split(g, o, dst)
            if target.dtype == torch.result_type(*a) and target.shape == torch.broadcast_shapes(a[0].shape, a[1].shape):
                torch.mul(*a, out=target)
                return {o: dst}
        if fn == "copy":
            from autokernel.kernel.expr import Cast
            from autokernel.runtime.expression import TORCH_DT
            root = op.roots.get(o)
            if (isinstance(root, Cast) and native and dst is not None and dst.dtype == TORCH_DT[root.dst_dtype]
                    and _disjoint(dst, a[0])):
                dst.copy_(a[0].reshape(dst.shape))
                return {o: dst}
            value = a[0].to(TORCH_DT[root.dst_dtype]) if isinstance(root, Cast) else a[0]
        elif fn == "scale":
            value = a[0] * float(op.spec.get("c", 1.0))
        elif fn == "addc":
            value = a[0] + float(op.spec["c"])
        elif fn == "gelu":
            value = torch.nn.functional.gelu(a[0], approximate=op.spec.get("approximate", "none"))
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
    elif fn == "expr":
        # a chain of elementwise ops (fn expr, mesh/semantics): evaluated node by node in torch (fp32), one kernel each
        from autokernel.kernel.expr import from_json
        from autokernel.runtime.expression import _evaluate
        root = from_json(op.spec["expr"])[0]
        value = _evaluate(g, root, lambda t: ins[t], _op_axes(g, op, o), device=a[0].device)
        # the promoted dtype of its floating operands, as torch's pointwise ops: an fp32 operand keeps the result fp32
        # whatever the order of the inputs (a destination buffer then stores it in the output's declared dtype)
        floats = [x.dtype for x in a if x.is_floating_point()]
        dtype = functools.reduce(torch.promote_types, floats) if floats else torch.float32
        _put(res, o, _merge(g, o, value.to(dtype)), out)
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
        if g.numerics_version:
            from autokernel.runtime.expression import TORCH_DT
            value = torch.nn.functional.silu(gte.float()) * h.float()
            _put(res, o, value.to(TORCH_DT[g.tensors[o].dtype]), out)
        elif dst is not None:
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


def _run_local_map(g, op, ins, out, meta, _acc):
    from autokernel.runtime.local_map import run
    return run(g, op, ins, out, meta, reference=_REF[0])


def _run_gather(g, op, ins, out, meta, _acc):
    if op.spec["fn"] == "index_select":
        x, index = (ins[t] for t in op.inputs)
        o, = op.outputs
        dst = out.get(o)
        index = index.reshape(-1)
        dim = op.spec["dim"]
        point = op.spec["point"]
        shape = x.shape[:dim] + (index.numel(),) + x.shape[dim + 1:]
        expected = shape[:dim] + shape[dim + 1:] if point else shape
        if dst is not None and dst.shape == expected and dst.dtype == x.dtype and _disjoint(dst, x, index):
            torch.index_select(x, dim, index, out=dst.unsqueeze(dim) if point else dst)
            return {o: dst}
        selected = torch.index_select(x, dim, index)
        res = {}
        _put(res, o, selected.squeeze(dim) if point else selected, out)
        return res
    from autokernel.runtime.local_map import index_run

    return index_run(g, op, ins, out, meta)


def _run_scatter(g, op, ins, out, meta, _acc):
    state, index, src = (ins[t] for t in op.inputs)
    name, = op.outputs
    dst = out.get(name)
    if dst is None:
        dst = state.clone()
    elif dst.data_ptr() != state.data_ptr():
        if meta is not None and "tiling" in meta and op.spec["inplace"]:
            raise ValueError(f"{op.name}: in-place scatter lost its input alias")
        dst.copy_(state)
    dim = op.spec["dim"]
    if op.spec["fn"] == "index_copy":
        from autokernel.runtime.dispatch import _indexed_write_shard

        index = index.reshape(-1)
        if op.spec["point"]:
            if src.ndim == dst.ndim - 1:
                src = src.unsqueeze(dim)
            else:
                src = src.view(dst.shape[:dim] + (1,) + dst.shape[dim + 1:])
        tiling = (meta or {}).get("tiling")
        if tiling is not None and _indexed_write_shard(g, op, tiling):
            from autokernel.mesh.ir import layout_of
            from autokernel.mesh.regions import owned

            axis, ranges = owned(g, layout_of(g, op.inputs[0], tiling), meta["rank"])[dim]
            (lo, hi), = ranges
            local = index - lo
            length = hi - lo
            owned_slot = (local >= 0) & (local < length)
            safe = local.clamp(0, length - 1)
            # Keep the original row on non-owners. Retain index_copy_'s bounds check for invalid global slots.
            src = torch.where(owned_slot.reshape((1,) * dst.ndim), src, dst.index_select(dim, safe))
            index = torch.where((index < 0) | (index >= g.axes[axis].size), length, safe)
        dst.index_copy_(dim, index, src)
        return {name: dst}
    for axis in op.spec["index_broadcast"]:
        index = index.unsqueeze(axis)
    index = index.expand(src.shape)
    if op.spec["point"]:
        index, src = index.unsqueeze(dim), src.unsqueeze(dim)
    dst.scatter_(dim, index, src)
    return {name: dst}


def _run_attention(g, op, ins, out, meta, _acc):
    from autokernel.runtime.dispatch import dispatch

    if meta and meta.get("impl") == "sdpa_math_parts":
        from autokernel.mesh.ir import Unsupported
        raise Unsupported("sdpa_math_parts is retired")
    if meta and meta.get("impl") == "flashinfer_decode":
        return _flashinfer_decode(g, op, ins, out, meta)
    if meta and "regions" in meta:
        return _attention_region(g, op, ins, out, meta)
    reference = op.spec.get("score_parts") and (_REF[0] or not ins[op.inputs[0]].is_cuda)
    if meta is None and op.spec.get("causal"):
        qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
        if g.axes[qa].size != g.axes[ka].size:
            from autokernel.mesh.regions import full

            qt, kt = op.inputs[:2]
            if (_lsize(ins[qt], g, op, qt, qa), _lsize(ins[kt], g, op, kt, ka)) != (g.axes[qa].size, g.axes[ka].size):
                raise ValueError(f"{op.name}: sharded rectangular attention requires its global input regions")
            impl = "torch_chunked" if reference else dispatch(g, op)
            return _attention_region(g, op, ins, out, dict(regions={t: full(g, t) for t in (qt, kt)}, impl=impl))
    if reference:
        meta = dict(meta or {}, impl="torch_chunked")
    # (batch, head, sequence, inner) views of the operands from their roles (dispatch.attention_roles)
    return _attention_batched(g, op, ins, out, meta, {})


_LEAF_RUNNERS = {
    "einsum": _run_einsum,
    "rowwise": _run_rowwise,
    "elementwise": _run_elementwise,
    "grouped_einsum": _run_grouped,
    "gather": _run_gather,
    "scatter": _run_scatter,
    "local_map": _run_local_map,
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


def attention_chunked(qh, kh, vh, causal, scale, cap=None, norm="softmax", bias=0.0, parts=(), q_pos=None, chunk=4096,
                      k_pos=None, window_size=None):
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
    budget = float(1 << 30)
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
            kp = torch.arange(c0, c1, device=dev) if k_pos is None else k_pos[c0:c1]
            excluded = kp[None, :] > q_pos[:, None]
            if window_size is not None:
                excluded = excluded | (kp[None, :] <= q_pos[:, None] - window_size)
            sc = sc.masked_fill(excluded, -math.inf)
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


def _fa3(qh, kh, vh, causal, scale, cap=None, window_size=(-1, -1)):
    """FlashAttention-3 (Hopper, flash_attn_interface), plain or with logit soft-capping (cap); K / V may have fewer
    heads than Q (grouped, flash_api.cpp:781); causal and window_size: aligned to the bottom right; (o, lse (B,H,S,1))"""
    from flash_attn_interface import flash_attn_func
    q, k, v = (x.transpose(1, 2) for x in (qh, kh, vh))                # (B, S, H, D)
    try:
        res = flash_attn_func(q, k, v, softmax_scale=scale, window_size=window_size, causal=causal, softcap=float(cap or 0.0),
                              return_attn_probs=True)
    except TypeError:                                                   # versions without return_attn_probs
        res = flash_attn_func(q, k, v, softmax_scale=scale, window_size=window_size, causal=causal, softcap=float(cap or 0.0))
    if not isinstance(res, tuple) or len(res) < 2:
        raise RuntimeError("flash_attn_interface.flash_attn_func returned no log-sum-exp (needed by the merges)")
    return res[0].transpose(1, 2), _lse4(res[1])


def _fa3_bwd(qh, kh, vh, oh, doh, lse, causal, scale):
    """FlashAttention-3's backward (Hopper, flash_attn_interface._flash_attn_backward at c3d14b2) of a square call
    (runtime/dispatch.fa3_fits): (B, H, S, D) views, K / V grouped (fewer heads than Q: their gradients come back per
    K / V head), the forward's lse (B, H, S, 1) fp32; (dq, dk, dv) as (B, H, S, D)"""
    from flash_attn_interface import _flash_attn_backward
    q, k, v, o, do = (x.transpose(1, 2) for x in (qh, kh, vh, oh, doh))      # (B, S, H, D)
    dq, dk, dv = (torch.empty_like(x, memory_format=torch.contiguous_format) for x in (q, k, v))
    _flash_attn_backward(do, q, k, v, o, lse.squeeze(-1).contiguous(), dq=dq, dk=dk, dv=dv, softmax_scale=scale,
                         is_causal=causal, deterministic=_FA3_DETERMINISTIC)
    return dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2)


def _fa3_qv(qh, vh, parts, causal, scale, q_ranges=None):
    """FlashAttention-3's qv call (Hopper, flash_attn_interface at c3d14b2: scores softmax_scale * (q . k + qv . v),
    o = softmax . v, hopper/test_util.py:287-293) for a two-part score whose first key part is the value
    (runtime/dispatch.fa3_qv_fits): the second part is FA3's (q, k), the first part's query its qv; the K / V head
    is shared by the query heads as is (MQA / GQA).  Views only: FA3 needs the last dimension contiguous
    (hopper/flash_api.cpp:726-728, :1037).  Its causal mask is bottom-right (flash_attn_interface.py:832), so with
    q_ranges -- the queries as runs (local start, global start, length) of global positions -- each run is one call
    against the keys up to its last position.  (o, lse (B,H,S,1))"""
    from flash_attn_interface import flash_attn_func
    (q2, k2), = parts
    q, k, v, qv = (x.transpose(1, 2) for x in (q2, k2, vh, qh))        # (B, S, H, D)

    # Let FA3 choose KV parallelism when heads are distributed across hosts.
    world = int(os.environ.get("WORLD_SIZE", 1))
    splits = 0 if world > int(os.environ.get("LOCAL_WORLD_SIZE", world)) else 1

    def call(q, k, v, qv, causal):
        out, lse = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal, qv=qv,
                                   num_splits=splits, return_attn_probs=True)
        return out.transpose(1, 2), _lse4(lse)

    if q_ranges is None:
        return call(q, k, v, qv, causal)
    res = [call(q[:, l0:l0 + n], k[:, :g0 + n], v[:, :g0 + n], qv[:, l0:l0 + n], True) for l0, g0, n in q_ranges]
    return torch.cat([o for o, _ in res], 2), torch.cat([lse for _, lse in res], 2)


def _flashinfer_decode(g, op, ins, out, meta):
    """Paged GQA over dense [request, token, feature] cache views with one KV head per request."""
    import flashinfer

    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    aq, ak, av = (g.tensors[t].axes for t in op.inputs[:3])
    outputs = [g.tensors[t].axes for t in op.outputs]
    q, k, v = (ins[t] for t in op.inputs[:3])
    if (op.kind != "attention" or _REF[0] or op.spec.get("causal") or attn_variant(op) or "regions" in meta
            or len(aq) != 3 or aq[1] != qa or ak != (aq[0], ka, aq[2]) or av != ak
            or outputs not in ([aq], [aq, aq[:2]]) or not q.is_cuda
            or not all(x.is_contiguous() and x.dtype == torch.bfloat16 for x in (q, k, v))
            or k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]):
        raise ValueError(f"{op.name}: flashinfer_decode requires contiguous packed BF16 decode operands")

    batch, heads, dim = q.shape
    keys = k.shape[1]
    page = 16 if keys % 16 == 0 else 1
    pages = keys // page
    scale = attn_scale(op, dim)
    cache = meta.get("flashinfer_plans", {})
    key = (q.device, batch, heads, dim, keys, scale)
    wrapper = cache.get(key)
    if wrapper is None:
        ptr = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * pages
        indices = torch.arange(batch * pages, dtype=torch.int32, device=q.device)
        last = torch.full((batch,), page, dtype=torch.int32, device=q.device)
        ws = torch.empty(256 << 20, dtype=torch.uint8, device=q.device)
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", use_cuda_graph=True, use_tensor_cores=heads != 1,
            paged_kv_indptr_buffer=ptr, paged_kv_indices_buffer=indices, paged_kv_last_page_len_buffer=last,
        )
        wrapper.plan(ptr, indices, last, heads, 1, dim, page,
                     q_data_type=q.dtype, kv_data_type=k.dtype, sm_scale=scale)
        cache[key] = wrapper

    o = op.outputs[0]
    l = op.outputs[1] if len(op.outputs) == 2 else None
    pages_kv = (k.view(-1, page, 1, dim), v.view(-1, page, 1, dim))
    if l is None or meta.get("omit_lse"):
        return {o: wrapper.run(q, pages_kv, out=out.get(o))}
    value, lse = wrapper.run(q, pages_kv, out=out.get(o), lse=out.get(l), return_lse=True)
    # FlashInfer FA2 exposes base-2 LSE. The graph's FP32 statistic uses natural log.
    return {o: value, l: lse.mul_(math.log(2.0))}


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


def attention_fwd4(op, qh, kh, vh, causal, impl, parts=(), q_pos=None, *, omit_lse=False, q_ranges=None):
    """one attention (or a piece of one) on 4-D (B, H, S, D) views under the op's variant and the dispatched
    implementation (runtime/dispatch.py); returns (o in q's dtype, lse (B,H,S,1) fp32, or None for sigmoid).
    causal: boolean, or the two local window bounds of a regional call from dispatch._window_pieces.
    q_pos: the queries' global positions (causal; default the last S of the keys); q_ranges: the same positions as
    runs (local start, global start, length), for an implementation called per run (fa3_qv)"""
    scale = attn_scale(op, qh.shape[-1])
    cap, norm = op.spec.get("softcap"), op.spec.get("norm", "softmax")
    if "window_size" in op.spec:
        width = op.spec["window_size"]
        left, right = causal if isinstance(causal, tuple) else (width - 1, 0)
        if _REF[0] or not qh.is_cuda or qh.dtype in (torch.float32, torch.float64):
            if q_pos is None and right:
                q_pos = torch.arange(kh.size(2) - qh.size(2), kh.size(2), device=qh.device) + right
            return attention_chunked(qh, _gqa(qh, kh), _gqa(qh, vh), True, scale, q_pos=q_pos, window_size=width)
        if impl != "fa3" or parts or q_pos is not None or norm != "softmax" or cap:
            raise ValueError(f"{op.name}: local attention requires a plain FA3 region")
        return _fa3(qh, kh, vh, False, scale, window_size=(left, right))
    if impl == "flashinfer_mla" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0]:
        return _flashinfer_mla(qh, kh, parts, scale)
    if impl == "fa3_qv" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0]:
        if q_pos is not None and q_ranges is None:
            raise ValueError(f"{op.name}: fa3_qv takes query positions as runs (q_ranges)")
        return _fa3_qv(qh, vh, parts, causal, scale, q_ranges if q_pos is not None else None)
    if impl == "fa3" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0]:
        if q_pos is not None or parts or attn_variant(op):
            raise ValueError(f"{op.name}: fa3 runs a plain softmax attention over whole positions (dispatch.fa3_fits)")
        o, lse = _fa3(qh, kh, vh, causal, scale)
        return o, None if omit_lse else lse
    # cuDNN and static causal ATen Flash take grouped K/V heads directly.
    native_gqa = ((impl not in ("flash", "fa3_softcap") or (impl == "flash" and causal))
                  and not parts and q_pos is None and not attn_variant(op)
                  and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda)
    if not native_gqa:
        kh, vh = _gqa(qh, kh), _gqa(qh, vh)
        parts = tuple((q, _gqa(q, k)) for q, k in parts)
    if impl == "fa3_softcap" and qh.dtype not in (torch.float32, torch.float64) and qh.is_cuda and not _REF[0] and q_pos is None:
        return _fa3(qh, kh, vh, causal, scale, cap)
    if attn_variant(op) or q_pos is not None:
        return attention_chunked(qh, kh, vh, causal, scale, cap, norm, float(op.spec.get("sigmoid_bias", 0.0)), parts, q_pos)
    if qh.dtype in (torch.float32, torch.float64) or not qh.is_cuda:     # exact (references, checks, CPU)
        o, lse = _sdpa_math(qh, kh, vh, causal, scale)
    elif impl == "flash":
        o, lse = _sdpa_flash(qh, kh, vh, causal, scale)
    else:
        # Keep cuDNN's LSE-producing graph. An unused statistic need not be written back to the arena.
        o, lse = _sdpa_cudnn(qh, kh, vh, causal, scale)
    return o, None if omit_lse else _lse4(lse)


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
    if "cp_ranges" in meta:
        return meta["cp_ranges"]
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


def _cp_attention(qh, kh, vh, ranges, scale=None, impl="cp_cudnn"):
    """(o (1,h,s_local,d), lse (1,h,s_local,1)) of causal attention for the query rows in `ranges` against the
    full keys: per range the causal square over its own keys plus the dense block over all earlier keys"""
    B, Hh, S_l, _ = qh.shape
    o = torch.empty(B, Hh, S_l, vh.shape[-1], dtype=qh.dtype, device=qh.device)
    lse = torch.empty(B, Hh, S_l, 1, dtype=torch.float32, device=qh.device)
    for l0, g0, ln in ranges:
        qc = qh[:, :, l0:l0 + ln]
        hi = g0 + ln
        if impl == "flash":
            # Align the last query with the last key. Flash's lower-right mask then uses global k <= q.
            oc, L = _sdpa_flash(qc, kh[:, :, :hi], vh[:, :, :hi], True, scale)
            L = _lse4(L)
        else:
            oc, L = _sdpa_cudnn(qc, kh[:, :, g0:hi], vh[:, :, g0:hi], True, scale)
            if g0 > 0:
                oA, lA = _sdpa_cudnn(qc, kh[:, :, :g0], vh[:, :, :g0], False, scale)
                merged = torch.logaddexp(lA, L)
                oc = (oA.float() * torch.exp(lA - merged) + oc.float() * torch.exp(L - merged)).to(qh.dtype)
                L = merged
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
    try:
        out = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, causal, False, scale=scale)
    except (IndexError, RuntimeError) as e:     # which operand the library rejected
        raise type(e)(f"{e} [cudnn sdpa q {tuple(q.shape)} {q.stride()} k {tuple(k.shape)} {k.stride()} "
                      f"v {tuple(v.shape)} {v.stride()}]") from e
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
    return _reference(g, values, dtype, device, None)


def _reference(g, values, dtype, device, keep):
    """Optionally free intermediates after their last reader during full-size training validation."""
    from autokernel.runtime.expression import TORCH_DT
    last = {t: i for i, op in enumerate(g.ops) for t in op.inputs} if keep is not None else {}
    declared = dtype is None
    vals = {k: v.to(device=device, dtype=TORCH_DT[g.tensors[k].dtype] if declared else
                    dtype if v.is_floating_point() else v.dtype) for k, v in values.items()}
    _REF[0] = True
    try:
        for i, o in enumerate(g.ops):
            ins = {t: vals[t] for t in o.inputs}
            out = None
            if declared:
                out = {t: torch.empty(tuple(g.axes[a].size for a in g.tensors[t].axes),
                                      dtype=TORCH_DT[g.tensors[t].dtype], device=device) for t in o.outputs}
            outs = run_op(g, o, ins, out)
            for k_, v_ in outs.items():
                vals[k_] = v_ if declared or not v_.is_floating_point() or k_.startswith(("rstd", "L")) else v_.to(dtype)
            if keep is not None:
                for t in set(o.inputs) | set(o.outputs):
                    if last.get(t, i) == i and t not in keep:
                        vals.pop(t, None)
    finally:
        _REF[0] = False
    return vals



# ----------------------------------------------------------------------------------------------- 2-D meshes, batch axes
def _cp_ranges_nd(g, op, meta):
    """This rank's owned query rows when Q is sharded and K holds every key."""
    from autokernel.mesh.regions import owned
    from autokernel.search.export import layout_from_json
    lj = meta["lays_json"]
    q_t, k_t = op.inputs[0], op.inputs[1]
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    qr = _attention_ranges(g, op, q_t, qa, owned(g, layout_from_json(q_t, lj[q_t]), meta["rank"]))
    kr = _attention_ranges(g, op, k_t, ka, owned(g, layout_from_json(k_t, lj[k_t]), meta["rank"]))
    if qr == ((0, g.axes[qa].size),) or kr != ((0, g.axes[ka].size),):
        return None
    return _cp_triplets(qr)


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


def _to4(g, op, t, x):
    """(B, H, S, D) [or (B, H, S) for statistics] view-or-copy of an attention operand"""
    axes, batch, head, seq, inner = _roles(g, op, t)
    xs = x.reshape([_lsize(x, g, op, t, a) for a in axes])
    order = batch + head + seq + inner
    y = xs.permute([axes.index(a) for a in order])
    nb, nh = len(batch), len(head)
    B = math.prod(y.shape[:nb])
    H = math.prod(y.shape[nb:nb + nh])                 # several head axes (GQA query heads (g r)) merge into one
    # A single query position may be elided in storage, including in every additional score operand.
    return y.reshape([B, H] + ([] if seq else [1]) + list(y.shape[nb + nh:]))


def _lsize(x, g, op, t, a):
    return _operand_size(x.shape, g, op, t, a)


def _from4(g, op, t, y4, like):
    """the operand-layout tensor of a (B, H, S, D) / (B, H, S) result, shaped like `like`"""
    axes, batch, head, seq, inner = _roles(g, op, t)
    order = batch + head + seq + inner
    sizes = {a: _lsize(like, g, op, t, a) for a in axes}
    y = y4.reshape([sizes[a] for a in order])
    return y.permute([order.index(a) for a in axes]).reshape(like.shape)


def _aten_flash_prefix(q, k, v, query_pos, start, scale, offsets, omit_lse=False, lengths=None, paged=False, dst=None):
    """One query per request over a statically consecutive key range."""
    batch, heads, _, width = q.shape
    _, kv_heads, keys, _ = k.shape
    geometry = (q.device, batch, keys, paged)
    ends = offsets.get(geometry)
    if ends is None:
        q_offsets = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        blocks = q_offsets[:-1].reshape(batch, 1) if paged else None
        ends = offsets[geometry] = q_offsets, q_offsets * keys, blocks
    key = (start, keys, batch)
    visible = lengths.get(key) if lengths is not None else None
    if visible is None:
        clipped = query_pos.to(torch.int64).clamp(start - 1, start + keys - 1)
        visible = torch.empty(batch, dtype=torch.int32, device=q.device)
        torch.sub(clipped.expand(batch), start - 1, out=visible)
        if lengths is not None:
            lengths[key] = visible
    k, v = k.transpose(1, 2), v.transpose(1, 2)
    if not paged:
        k, v = (x.reshape(batch * keys, kv_heads, width) for x in (k, v))
    page_args = {"block_table": ends[2]} if paged else {}
    q = q.reshape(batch, heads, width)
    args = (q, k, v, *ends[:2], 1, keys, 0.0, False, False)
    kwargs = dict(scale=scale, seqused_k=visible, **page_args)
    direct = False
    # Multi-KV-head GQA can materialize a reordered out in the library's single-query path.
    if (dst is not None and not paged and (heads == kv_heads or kv_heads == 1)
            and dst.shape == q.shape and dst.dtype == q.dtype and _disjoint(dst, q, k, v, query_pos)):
        inplace = getattr(torch.ops.aten, "_flash_attention_forward_no_dropout_inplace", None)
        active_impl = getattr(torch.nn.attention, "current_flash_attention_impl", None)
        direct = (inplace is not None and (active_impl is None or active_impl() is None)
                  and torch._C._dispatch_has_kernel_for_dispatch_key(inplace.default.name(), "CUDA"))
    if direct:
        o = dst
        lse = inplace(o, *args, **kwargs)
    else:
        o, lse, *_ = torch.ops.aten._flash_attention_forward(*args, **kwargs)
    if omit_lse:
        return o.unsqueeze(-2), None
    # Flash uses +inf on an empty row for its backward. AK uses -inf to match its LSE merge identity.
    lse.masked_fill_(visible == 0, -math.inf)
    return o.unsqueeze(-2), lse.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)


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
    from autokernel.runtime.merge import lse_merge
    qt, kt, vt = op.inputs[:3]
    qh, kh, vh = (_to4(g, op, t, ins[t]) for t in (qt, kt, vt))
    heads = kh.shape[1]
    impl = meta["impl"]
    prefix = (impl == "flash" and op.kind == "attention" and op.spec.get("causal") and not attn_variant(op)
              and not op.spec.get("position_mask") and qh.is_cuda and qh.dtype in (torch.bfloat16, torch.float16)
              and not _REF[0])
    grouped = op.kind == "attention" and impl in ("cudnn", "fa3_qv", "fa3")       # calls taking grouped K / V heads
    if not prefix and not grouped:
        kh, vh = _gqa(qh, kh), _gqa(qh, vh)
    pieces = _attention_pieces(g, op, meta["regions"], prefix=prefix)
    if not out:
        out = {o: torch.empty(tuple(g.axes[a].size for a in g.tensors[o].axes), device=qh.device,
                              dtype=torch.float32 if o in op.stats else qh.dtype) for o in op.outputs}
    values = {o: _to4(g, op, o, out[o]) for o in op.outputs}
    clear = not prefix or sum(rn for _, rn, _, _, _ in pieces) != qh.shape[2]
    if clear:
        for name, value in values.items():
            if not prefix or name not in op.stats:
                value.zero_()
    if op.kind == "attention":
        oo, = (o for o in op.outputs if o not in op.stats)
        normalized = op.spec.get("norm", "softmax") == "softmax"
        stat = None
        if normalized and op.stats:
            lo, = (o for o in op.outputs if o in op.stats)
            stat = values[lo].unsqueeze(-1)
        elif normalized:
            stat = (meta.get("workspace") or {}).get("work:lse")
            if stat is None:
                stat = torch.empty((*qh.shape[:3], 1), dtype=torch.float32, device=qh.device)
        if clear and stat is not None:
            stat.fill_(-math.inf)
        parts = [(_to4(g, op, op.inputs[a], ins[op.inputs[a]]), _to4(g, op, op.inputs[b], ins[op.inputs[b]]))
                 for a, b in op.spec.get("score_parts", ())]
        parts = parts if grouped else [(q, _gqa(qh, k)) for q, k in parts]
        for ro, rn, co, cn, causal in pieces:
            rows, cols = slice(ro, ro + rn), slice(co, co + cn)
            if prefix:
                value, lse = _sdpa_flash(qh[:, :, rows], kh[:, :, cols], vh[:, :, cols], causal, attn_scale(op, qh.shape[-1]))
                values[oo][:, :, rows].copy_(value)
                stat[:, :, rows].copy_(_lse4(lse))
                continue
            split_parts = [(q[:, :, rows], k[:, :, cols]) for q, k in parts]
            value, normalizer = attention_fwd4(op, qh[:, :, rows], kh[:, :, cols], vh[:, :, cols],
                                              causal, impl, split_parts)
            if normalized and len(pieces) == 1 and not causal:
                # the only piece of an unmasked region: its merge into the empty state (0, -inf) is the piece itself
                values[oo][:, :, rows].copy_(value)
                stat[:, :, rows].copy_(normalizer.reshape(stat[:, :, rows].shape))
            elif normalized:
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
        from autokernel.runtime.dispatch import PREFIX_ATTN_IMPLS, dispatch
        impl = (meta or {}).get("impl") or dispatch(g, op, qh.shape[2], kh.shape[2], cp is not None)
        if op.spec.get("position_mask"):
            qp = ins[op.inputs[-1]].reshape(-1)
            start = op.spec.get("key_position_start")
            tiling = (meta or {}).get("tiling")
            ka = op.spec.get("key_axis", "k")
            if tiling is not None and any(a == ka and g.mesh.size(u) > 1 for u, a, _ in tiling.map):
                from autokernel.mesh.ir import layout_of
                from autokernel.mesh.regions import owned

                key = op.inputs[1]
                region = owned(g, layout_of(g, key, tiling), meta["rank"])
                (lo, _), = _attention_ranges(g, op, key, ka, region)
                start += lo
            if qp.numel() != qh.shape[2]:
                raise ValueError(f"{op.name}: position coordinates must cover their entire sequence axes")
            if impl in PREFIX_ATTN_IMPLS and q.is_cuda and not _REF[0]:
                dst = None
                name = op.outputs[0]
                buf = out.get(name) if out else None
                if impl == "aten_flash_prefix" and buf is not None and buf.is_contiguous() and buf.numel() == qh.numel():
                    axes, batch, heads, seq, inner = _roles(g, op, name)
                    if axes == batch + heads + seq + inner:
                        dst = buf.view(qh.shape[0], qh.shape[1], qh.shape[-1])
                o_, lse = _aten_flash_prefix(qh, kh, vh, qp, start, scale, (meta or {}).get("prefix_offsets", {}),
                                            omit_lse=(meta or {}).get("omit_lse", False),
                                            lengths=(meta or {}).get("prefix_lengths"),
                                            paged=impl == "aten_flash_prefix_paged", dst=dst)
            else:
                kp = ins[op.inputs[3]].reshape(-1) if start is None else torch.arange(
                    kh.shape[2], dtype=torch.int64, device=q.device) + start
                if kp.numel() != kh.shape[2]:
                    raise ValueError(f"{op.name}: key coordinates must cover the entire key axis")
                o_, lse = attention_chunked(qh, _gqa(qh, kh), _gqa(qh, vh), True, scale, q_pos=qp, k_pos=kp)
        elif cp is not None and attn_variant(op):
            q_pos = torch.cat([torch.arange(g0, g0 + ln, device=q.device) for _, g0, ln in cp])
            o_, lse = attention_fwd4(op, qh, kh, vh, True, impl, parts, q_pos, q_ranges=cp)
        elif cp is not None:
            o_, lse = _cp_attention(qh, kh, vh, cp, scale, impl)
        else:
            o_, lse = attention_fwd4(op, qh, kh, vh, causal, impl, parts, omit_lse=(meta or {}).get("omit_lse", False))
        oo = op.outputs[0]
        o_like = out.get(oo) if out and out.get(oo) is not None else torch.empty(_shape_like(g, op, oo, q), dtype=q.dtype, device=q.device)
        _put(res, oo, _from4(g, op, oo, o_, o_like), out)
        if len(op.outputs) > 1 and lse is not None and not (meta or {}).get("omit_lse", False):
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
    if cp is not None or q.dtype == torch.float32 or (meta or {}).get("impl") == "flash":
        kh, vh = _gqa(qh, kh), _gqa(qh, vh)        # (cuDNN's backward takes the grouped heads and returns their dK / dV)
    lh = _to4(g, op, op.inputs[5], lse).unsqueeze(-1).contiguous().float()
    if cp is not None:
        dq, dk, dv = _cp_attention_bwd(qh, kh, vh, oh, doh, lh, cp, scale)
    elif q.dtype == torch.float32:
        dq, dk, dv = _sdpa_math_bwd(qh, kh, vh, doh, causal, scale)
    elif (meta or {}).get("impl") == "flash":
        dq, dk, dv = _sdpa_flash_bwd(qh, kh, vh, oh, doh, lh.squeeze(-1), causal, scale)
    elif (meta or {}).get("impl") == "fa3":
        dq, dk, dv = _fa3_bwd(qh, kh, vh, oh, doh, lh, causal, scale)
    else:
        dq, dk, dv = _sdpa_cudnn_bwd(qh, kh, vh, oh, doh, lh, causal, scale)
    dk, dv = _gqa_sum(dk, Hk), _gqa_sum(dv, Hk)
    for name, val, like in zip(op.outputs, (dq, dk, dv), (q, kk, v)):
        dst_like = out.get(name) if out and out.get(name) is not None else torch.empty_like(like)
        _put(res, name, _from4(g, op, name, val, dst_like), out)
    return res


def _shape_like(g, op, t, ref):
    """shape of an output without a destination buffer: only the single-GPU reference runs so, on global tensors"""
    return tuple(g.axes[a].size for a in g.tensors[t].axes)
