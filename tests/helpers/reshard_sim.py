"""numpy simulator of a tiled Graph on f units.

Every unit holds, per tensor, a local tile with the *global index map* of each axis (so Block, Zigzag and
Routed shards are all just index sets; partial tiles hold full-shape partial sums).  Ops run on local
tiles; derived reshards move tiles between units by reconstructing from the index maps (this validates the
layout algebra, not a communication implementation).  After every op the reconstructed full tensor is
compared with an untiled fp64 reference."""
from __future__ import annotations

import numpy as np

from autokernel.mesh.ir import Graph, Layout, R, Tiling, layout_of, replicated
from autokernel.mesh.reshard import reshard
from autokernel.mesh.schedule import Assignment, effective_tiling, order


# ----------------------------------------------------------------------------------------------- index maps
def owner_indices(g: Graph, axis: str, dist, u: str, r: int):
    """global indices of `axis` held by unit r of mesh dim u"""
    n = g.axes[axis].size
    f = g.mesh.size(u)
    if dist.kind == "block":
        c = n // f
        return np.arange(r * c, (r + 1) * c)
    if dist.kind == "zigzag":
        c = n // (2 * f)
        a, b = r, 2 * f - 1 - r
        return np.concatenate([np.arange(a * c, (a + 1) * c), np.arange(b * c, (b + 1) * c)])
    if dist.kind == "cyclic":
        return np.arange(r, n, f)
    raise NotImplementedError(dist.kind)


def layout_indices(g: Graph, t: str, lay: Layout, r: int):
    """per tensor axis: the global indices unit r holds (None = whole axis)"""
    axes = g.tensors[t].axes
    idx = {a: None for a in axes}
    for u, st in lay.per_unit:
        if st.kind != "S":
            continue
        ax = next(a for a in axes if a == st.axis or (g.axes[a].parts and g.axes[a].parts[0] == st.axis))
        if g.axes[ax].parts:
            lead = g.axes[ax].parts[0]
            step = g.axes[ax].size // g.axes[lead].size
            sub = owner_indices(g, lead, st.dist, u, r)
            sel = np.concatenate([np.arange(i * step, (i + 1) * step) for i in sub])
        else:
            sel = owner_indices(g, ax, st.dist, u, r)
        idx[ax] = sel if idx[ax] is None else idx[ax][sel]
    return idx


class Tile:
    def __init__(self, arr, idx, layout):
        self.arr, self.idx, self.layout = arr, idx, layout


def to_tile(g: Graph, t: str, full: np.ndarray, lay: Layout, r: int):
    idx = layout_indices(g, t, lay, r)
    arr = full
    for u, st in lay.per_unit:
        if st.kind == "P":                 # a partial input: even split so that the units' tiles sum to it
            arr = arr / g.mesh.size(u)
    for k, a in enumerate(g.tensors[t].axes):
        if idx[a] is not None:
            arr = np.take(arr, idx[a], axis=k)
    return Tile(arr, idx, lay)


def reconstruct(g: Graph, t: str, tiles: list):
    """full tensor from the units' tiles: sum partials, assemble shards, check replicas agree"""
    lay = tiles[0].layout
    axes = g.tensors[t].axes
    shape = tuple(g.axes[a].size for a in axes)
    if all(st.kind == "R" for _, st in lay.per_unit):
        for tl in tiles[1:]:
            assert np.allclose(tl.arr, tiles[0].arr, atol=1e-6, rtol=1e-6), f"{t}: replicas differ"
        return tiles[0].arr
    if any(st.kind == "S" for _, st in lay.per_unit) and any(st.kind == "P" for _, st in lay.per_unit):
        raise NotImplementedError("mixed shard/partial (needs an N-D mesh)")
    if any(st.kind == "P" for _, st in lay.per_unit):
        return sum(tl.arr for tl in tiles)
    out = np.zeros(shape)
    for tl in tiles:
        sel = [tl.idx[a] if tl.idx[a] is not None else np.arange(n) for a, n in zip(axes, shape)]
        out[np.ix_(*sel)] = tl.arr
    return out


# ----------------------------------------------------------------------------------------------- op kernels
def _leaves(g, t):
    out = []
    for a in g.tensors[t].axes:
        out += list(g.axes[a].parts) if g.axes[a].parts else [a]
    return out


def _split_composites(g, t, arr):
    shp = []
    for k, a in enumerate(g.tensors[t].axes):
        if g.axes[a].parts:
            lead = g.axes[a].parts[0]
            rest = [g.axes[p].size for p in g.axes[a].parts[1:]]
            shp += [arr.shape[k] // int(np.prod(rest))] + rest
        else:
            shp.append(arr.shape[k])
    return arr.reshape(shp)


def run_op(g: Graph, op, ins: dict):
    """compute the op's outputs on local tiles (ins: tensor -> Tile in the required layout)"""
    k = op.kind
    outs = {}
    if k == "einsum":
        ren_all = op.spec.get("rename", {})
        sym = {}

        def L(a):
            if a not in sym:
                sym[a] = chr(ord("a") + len(sym))
            return sym[a]
        lhs, arrs = [], []
        for t in op.inputs:
            ren = ren_all.get(t, {})
            lhs.append("".join(L(ren.get(a, a)) for a in _leaves(g, t)))
            arrs.append(_split_composites(g, t, ins[t].arr))
        o = op.outputs[0]
        ren_o = ren_all.get(o, {})
        olv = [ren_o.get(a, a) for a in _leaves(g, o)]
        res = np.einsum(",".join(lhs) + "->" + "".join(L(a) for a in olv), *arrs)
        shp, i = [], 0
        for a in g.tensors[o].axes:
            n = len(g.axes[a].parts) or 1
            shp.append(int(np.prod(res.shape[i:i + n])))
            i += n
        outs[o] = res.reshape(shp)
    elif k == "rowwise":
        fn = op.spec["fn"]
        r = g.tensors[op.inputs[0]].axes.index(op.spec["reduce_axis"])
        x = ins[op.inputs[0]].arr
        if fn == "rmsnorm":
            gain = ins[op.inputs[1]].arr if len(op.inputs) > 1 else 1.0
            rstd = 1.0 / np.sqrt((x * x).mean(axis=r, keepdims=True) + 1e-6)
            outs[op.outputs[0]] = x * rstd * gain
            if len(op.outputs) > 1:
                outs[op.outputs[1]] = np.squeeze(rstd, axis=r)
        elif fn == "rmsnorm_bwd":
            dy, x, gain, rstd = (ins[t].arr for t in op.inputs)
            rstd = np.expand_dims(rstd, r)
            xhat = x * rstd
            dxhat = dy * gain
            n = x.shape[r]
            outs[op.outputs[0]] = rstd * (dxhat - xhat * (dxhat * xhat).sum(axis=r, keepdims=True) / n)
        else:
            raise NotImplementedError(fn)
    elif k == "elementwise":
        fn = op.spec.get("fn", "add")
        a = [ins[t].arr for t in op.inputs]
        if fn == "add":
            outs[op.outputs[0]] = sum(a)
        elif fn == "sub":
            outs[op.outputs[0]] = a[0] - a[1]
        elif fn == "neg":
            outs[op.outputs[0]] = -a[0]
        elif fn == "copy":
            outs[op.outputs[0]] = a[0]
        elif fn == "silu":
            outs[op.outputs[0]] = a[0] / (1 + np.exp(-a[0]))
        elif fn == "silu_bwd":
            dy, x = a
            sg = 1 / (1 + np.exp(-x))
            outs[op.outputs[0]] = dy * sg * (1 + x * (1 - sg))
        elif fn == "silu_mul":
            gte, h = a
            outs[op.outputs[0]] = gte / (1 + np.exp(-gte)) * h
        elif fn == "silu_mul_bwd":
            dy, gte, h = a
            sg = 1 / (1 + np.exp(-gte))
            outs[op.outputs[0]] = dy * h * (sg * (1 + gte * (1 - sg)))
            outs[op.outputs[1]] = dy * gte * sg
        elif fn in ("adam", "sgd"):
            outs[op.outputs[0]] = a[0] - 1e-3 * a[1]
        else:
            raise NotImplementedError(fn)
    elif k in ("attention", "attention_bwd"):
        q, kk, v = (ins[t] for t in op.inputs[:3])
        causal = op.spec.get("causal", False)
        s_ax = g.tensors[op.inputs[0]].axes[0]
        k_ax = g.tensors[op.inputs[1]].axes[0]
        s_idx = q.idx[s_ax] if q.idx[s_ax] is not None else np.arange(q.arr.shape[0])
        k_idx = kk.idx[k_ax] if kk.idx[k_ax] is not None else np.arange(kk.arr.shape[0])
        d = q.arr.shape[-1]
        sc = np.einsum("shd,khd->shk", q.arr, kk.arr) / np.sqrt(d)
        if causal:
            mask = k_idx[None, :] > s_idx[:, None]
            sc = np.where(mask[:, None, :], -np.inf, sc)
        if k == "attention":
            m = sc.max(axis=-1, keepdims=True)
            fin = np.isfinite(m)                                   # rows with no visible key (split-KV + causal)
            p = np.where(fin, np.exp(sc - np.where(fin, m, 0.0)), 0.0)
            l = p.sum(axis=-1, keepdims=True)
            outs[op.outputs[0]] = np.einsum("shk,khd->shd", np.where(l > 0, p / np.where(l > 0, l, 1.0), 0.0), v.arr)
            with np.errstate(divide="ignore"):
                outs[op.outputs[1]] = np.squeeze(np.where(fin, m + np.log(np.where(l > 0, l, 1.0)), -np.inf), -1)
        else:
            o, do, lse = (ins[t] for t in op.inputs[3:])
            L_ = lse.arr[..., None]
            p = np.where(np.isfinite(L_), np.exp(sc - np.where(np.isfinite(L_), L_, 0.0)), 0.0)
            dv = np.einsum("shk,shd->khd", p, do.arr)
            dp = np.einsum("shd,khd->shk", do.arr, v.arr)
            delta = (o.arr * do.arr).sum(-1, keepdims=True)
            ds = p * (dp - delta) / np.sqrt(d)
            outs[op.outputs[0]] = np.einsum("shk,khd->shd", ds, kk.arr)
            outs[op.outputs[1]] = np.einsum("shk,shd->khd", ds, q.arr)
            outs[op.outputs[2]] = dv
    else:
        raise NotImplementedError(k)
    return outs


# ----------------------------------------------------------------------------------------------- driver
def reference(g: Graph, values: dict):
    """untiled fp64 evaluation of every op; values: graph inputs and parameters"""
    vals = dict(values)
    for o in g.ops:
        ins = {t: Tile(vals[t], {a: None for a in g.tensors[t].axes}, replicated(g, t)) for t in o.inputs}
        vals.update(run_op(g, o, ins))
    return vals


def simulate(g: Graph, asg: Assignment, values: dict, atol=1e-6, verbose=False):
    """run the tiled program on g.mesh.world units, checking every produced tensor against the reference.
    Returns (reference values, number of non-identity reshards applied)."""
    W = g.mesh.world
    ref = reference(g, values)
    cur: dict = {}                    # tensor -> tiles in the layout it currently exists in
    cache: dict = {}                  # (tensor, layout str) -> tiles
    n_reshard = 0

    def is_lse_partial(lay):
        return any(st.kind == "P" and st.merge == "lse" for _, st in lay.per_unit)

    def merge_lse(o_t, l_t):
        """flash-decoding merge of per-unit (O_r, L_r) partial states into replicated full tensors"""
        Ls = np.stack([tl.arr for tl in cur[l_t]])
        Lm = np.logaddexp.reduce(Ls, axis=0)
        O = sum(np.where(np.isfinite(Ls[r]), np.exp(Ls[r] - Lm), 0.0)[..., None] * cur[o_t][r].arr for r in range(W))
        cur[o_t] = [to_tile(g, o_t, O, replicated(g, o_t), r) for r in range(W)]
        cur[l_t] = [to_tile(g, l_t, Lm, replicated(g, l_t), r) for r in range(W)]

    def get(t, lay):
        nonlocal n_reshard
        key = (t, str(lay))
        if key in cache:
            return cache[key]
        if t not in cur:
            src = asg.resident.get(t) if t in g.params else asg.input_layouts.get(t)
            src = src or replicated(g, t)
            cur[t] = [to_tile(g, t, values[t], src, r) for r in range(W)]
        if is_lse_partial(cur[t][0].layout):
            prod = g.producer(t)
            merge_lse(prod.outputs[0], prod.outputs[1])
            n_reshard += 1
        src = cur[t][0].layout
        rs = reshard(g, src, lay)
        if all(p.kind == "identity" for p in rs.steps):
            tiles = cur[t]
        elif any(p.kind == "embed" for p in rs.steps):
            # free view: unit 0 contributes the (reconstructed) value, the others zeros
            full = reconstruct(g, t, cur[t])
            tiles = [Tile(full if r == 0 else np.zeros_like(full), layout_indices(g, t, lay, r), lay) for r in range(W)]
        else:
            full = reconstruct(g, t, cur[t])
            tiles = [to_tile(g, t, full, lay, r) for r in range(W)]
            n_reshard += 1
        cache[key] = tiles
        return tiles

    for n in order(g):
        op = g.op_by_name(n)
        til = effective_tiling(g, asg, op)
        in_tiles = {t: get(t, layout_of(g, t, til, "in")) for t in op.inputs}
        outs_r = [run_op(g, op, {t: in_tiles[t][r] for t in op.inputs}) for r in range(W)]
        for o in op.outputs:
            lay = layout_of(g, o, til, "out")
            tiles = [Tile(outs_r[r][o], layout_indices(g, o, lay, r), lay) for r in range(W)]
            cur[o] = tiles
            cache[(o, str(lay))] = tiles
            if not is_lse_partial(lay):
                full = reconstruct(g, o, tiles)
                err = np.abs(full - ref[o]).max() / (np.abs(ref[o]).max() + 1e-12)
                if verbose:
                    print(f"{n:16s} {o:14s} {str(lay):16s} rel {err:.2e}")
                assert err < atol, (n, o, str(lay), err)
    return ref, n_reshard
