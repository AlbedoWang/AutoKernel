"""numpy reference evaluator for expression DAGs over named axes (fp64 / fp32), masks with tile position
offsets, overrides of node values (the simulator substitutes live reduces), random / stress inputs and the
equivalence check used by the rewrite system."""
from __future__ import annotations

import math

import numpy as np

from autokernel.kernel.expr import Cast, Binary, Concat, Const, Expr, Mask, Reduce, Restrict, Tensor, Unary, axes_of, walk


def _unary(fn, x):
    if fn == "exp":
        return np.exp(x)
    if fn == "exp2":
        return np.exp2(x)
    if fn == "log":
        return np.log(x)
    if fn == "log2":
        return np.log2(x)
    if fn == "sqrt":
        return np.sqrt(x)
    if fn == "rsqrt":
        return 1.0 / np.sqrt(x)
    if fn == "inv":
        return 1.0 / x
    if fn == "neg":
        return -x
    if fn == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if fn == "silu":
        return x / (1.0 + np.exp(-x))
    if fn == "tanh":
        return np.tanh(x)
    if fn == "relu":
        return np.maximum(x, 0.0)
    if fn == "erf":
        return np.vectorize(math.erf)(x)
    if fn == "cos":
        return np.cos(x)
    if fn == "sin":
        return np.sin(x)
    raise KeyError(fn)


def align(arr, axes, order):
    """view arr (dims in `axes` order) with one dim per axis of `order` (size 1 where absent)"""
    arr = np.asarray(arr)
    perm = sorted(range(len(axes)), key=lambda i: order.index(axes[i]))
    arr = np.transpose(arr, perm)
    present = [axes[i] for i in perm]
    shape = []
    j = 0
    for ax in order:
        if ax in present:
            shape.append(arr.shape[j])
            j += 1
        else:
            shape.append(1)
    return arr.reshape(shape)


def positions(mp, n, offset=0, dtype=np.int64):
    """global positions of local indices 0..n-1 under a Mask position map plus a tile offset"""
    idx = np.arange(n, dtype=dtype) + offset
    kind = mp[0]
    if kind == "block":
        return idx + int(mp[1])
    if kind == "zigzag":
        C, W, dev = int(mp[1]), int(mp[2]), int(mp[3])
        return np.where(idx < C, dev * C + idx, (2 * W - 1 - dev) * C + (idx - C))
    raise ValueError(mp)


def round_float(x, target):
    x = np.asarray(x, dtype=np.float32)
    if target == "fp16":
        with np.errstate(over="ignore"):
            return x.astype(np.float16).astype(np.float32)
    if target == "bf16":
        bits = x.view(np.uint32)
        rounded = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)
        return np.where(np.isfinite(x), rounded, x)
    return x


def evaluate(expr, env, order, dtype=np.float64, overrides=None, pos_offset=None, cache=None, sizes=None, pos_index=None):
    """env: tensor name -> ndarray (dims in the Tensor's declared axes order); order: global axis order.
    overrides: node id -> ndarray already aligned to `order` (live reduce values).  pos_offset: axis -> tile
    offset for Mask positions.  sizes: axis -> global size (for Mask rows/cols not present in x).  pos_index: axis ->
    explicit global positions of the local indices (a mesh tile holding several pieces of an axis, e.g. zigzag)."""
    cache = {} if cache is None else cache
    overrides = overrides or {}
    pos_offset = pos_offset or {}

    def rec(e):
        if e.id in cache:
            return cache[e.id]
        if e.id in overrides:
            v = np.asarray(overrides[e.id], dtype=dtype)
        elif isinstance(e, Tensor):
            v = align(np.asarray(env[e.name], dtype=dtype), e.axes, order)
        elif isinstance(e, Const):
            v = np.asarray(e.value, dtype=dtype)
        elif isinstance(e, Binary):
            a, b = rec(e.a), rec(e.b)
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                if e.op == "add":
                    v = a + b
                elif e.op == "sub":
                    v = a - b
                elif e.op == "mul":
                    v = a * b
                elif e.op == "eq":
                    v = (a == b).astype(dtype)
                else:
                    v = a / b
        elif isinstance(e, Unary):
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                v = _unary(e.fn, rec(e.x))
        elif isinstance(e, Cast):
            v = round_float(rec(e.x), e.dst_dtype).astype(dtype)
        elif isinstance(e, Reduce):
            x = rec(e.x)
            d = order.index(e.axis)
            if e.axis not in axes_of(e.x):
                # the operand does not depend on the axis: sum_a c = n_a * c, max_a c = c
                n = (sizes or {}).get(e.axis, 1)
                v = x * n if e.op == "sum" else x
            elif x.ndim == 0:
                v = x
            else:
                v = x.sum(axis=d, keepdims=True) if e.op == "sum" else x.max(axis=d, keepdims=True)
        elif isinstance(e, Mask):
            x = rec(e.x)
            ir, ic = order.index(e.row_axis), order.index(e.col_axis)
            x = np.broadcast_to(x, _full_shape(x, ir, ic, env, sizes, order, e))
            nr, nc = x.shape[ir], x.shape[ic]
            pidx = pos_index or {}
            rp = np.asarray(pidx[e.row_axis]) if e.row_axis in pidx else positions(e.row_map, nr, pos_offset.get(e.row_axis, 0))
            cp = np.asarray(pidx[e.col_axis]) if e.col_axis in pidx else positions(e.col_map, nc, pos_offset.get(e.col_axis, 0))
            vs = [1] * x.ndim
            vs[ir] = nr
            rp = rp.reshape(vs)
            vs = [1] * x.ndim
            vs[ic] = nc
            cp = cp.reshape(vs)
            ok = rp >= cp
            if e.window is not None:
                ok = ok & (rp - cp < e.window)
            v = np.where(ok, x, np.asarray(-np.inf, dtype=dtype))
        elif isinstance(e, Concat):
            # each component's own axis becomes a block of the direct-sum axis
            ia = order.index(e.axis)
            pieces = []
            for part, x in e.parts:
                ip = order.index(part)
                v_ = np.asarray(rec(x), dtype=dtype)
                if v_.ndim < len(order):
                    v_ = v_.reshape(v_.shape + (1,) * (len(order) - v_.ndim))
                pieces.append(np.swapaxes(v_, ip, ia))
            shape = np.broadcast_shapes(*(tuple(1 if d == ia else n for d, n in enumerate(p_.shape)) for p_ in pieces))
            pieces = [np.broadcast_to(p_, tuple(p_.shape[d] if d == ia else n for d, n in enumerate(shape)))
                      for p_ in pieces]
            v = np.concatenate(pieces, axis=ia)
        elif isinstance(e, Restrict) and e.part is None:
            # a point read: index offset of the axis, kept as a size-1 dimension of the global order
            index = [slice(None)] * len(order)
            index[order.index(e.axis)] = slice(e.offset, e.offset + 1)
            v = np.asarray(rec(e.x), dtype=dtype)[tuple(index)]
        elif isinstance(e, Restrict):
            ia, ip = order.index(e.axis), order.index(e.part)
            x = np.asarray(rec(e.x), dtype=dtype)
            n = (sizes or {}).get(e.part)
            if n is None:
                raise ValueError(f"restriction {e.part}: evaluate needs its size")
            index = [slice(None)] * x.ndim
            index[ia] = slice(e.offset, e.offset + n)
            v = np.swapaxes(x[tuple(index)], ia, ip)
        else:
            raise TypeError(e)
        cache[e.id] = v
        return v
    return rec(expr)


def _full_shape(x, ir, ic, env, sizes, order, e):
    shape = list(x.shape)
    if shape[ir] == 1 and sizes and e.row_axis in sizes:
        shape[ir] = sizes[e.row_axis]
    if shape[ic] == 1 and sizes and e.col_axis in sizes:
        shape[ic] = sizes[e.col_axis]
    return tuple(shape)


def squeeze_to(v, expr_axes, order):
    """drop the size-1 dims of axes the expression does not have; result dims follow `order`"""
    keep = [i for i, ax in enumerate(order) if ax in expr_axes]
    return np.squeeze(v, axis=tuple(i for i in range(v.ndim) if i not in keep)) if v.ndim == len(order) else v


def result(expr, env, order, dtype=np.float64, **kw):
    """evaluate and squeeze to the expression's own axes (in `order`)"""
    v = evaluate(expr, env, order, dtype, **kw)
    ax = axes_of(expr)
    if v.ndim < len(order):
        return v
    return squeeze_to(v, ax, order)


# ----------------------------------------------------------------------------------------------- inputs & checks
def random_env(inputs, sizes, seed=0, stress=False, dtype=np.float64, scales=None):
    """inputs: {name: axes}; stress uses explicit structural scales, or a uniform x30 scale."""
    rng = np.random.default_rng(seed)
    env = {}
    for name, axes in inputs.items():
        shp = tuple(sizes[a] for a in axes)
        v = rng.standard_normal(shp)
        s = (scales or {}).get(name, 1.0)
        if stress and scales is None:
            s *= 30.0
        env[name] = (v * s).astype(dtype)
    return env


def rel_err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    fin = np.isfinite(a) & np.isfinite(b)
    if not fin.all():
        if not (np.isfinite(a) == np.isfinite(b)).all():
            return float("inf")
        a, b = a[fin], b[fin]
    den = max(float(np.max(np.abs(b))) if b.size else 0.0, 1e-300)
    return float(np.max(np.abs(a - b)) / den) if a.size else 0.0


def _logit_inputs(target):
    """the inputs scaled up in the stress environment: those under an exp (the attention logits' operands)"""
    from autokernel.kernel.expr import Tensor, Unary, walk
    out = set()
    for n in walk([target]):
        if isinstance(n, Unary) and n.fn in ("exp", "exp2"):
            for m in walk([n.x]):
                if isinstance(m, Tensor):
                    out.add(m.name)
    return out


def equivalent(roots_a, roots_b, inputs, sizes, order, seeds=(0, 1, 2), tol64=1e-9, tol32=1e-3):
    """(fp64 equal within tol64 on normal and stress inputs, fp32 stable on stress inputs within tol32).
    roots are name -> Expr dicts with the same keys; mask rows/cols get full-size positions."""
    logits = set().union(*(_logit_inputs(root) for root in roots_a.values()))
    scales = {name: 30.0 if name in logits else 1.0 for name in inputs}
    indices = {}
    for root in roots_a.values():
        for red in walk(root):
            if not isinstance(red, Reduce):
                continue
            for node in walk(red.x):
                if isinstance(node, Binary) and node.op == "eq":
                    for ids, labels in ((node.a, node.b), (node.b, node.a)):
                        if isinstance(ids, Tensor) and ids.axes == (red.axis,) and isinstance(labels, Tensor) and red.axis not in labels.axes:
                            indices[ids.name] = (red.axis, True)
                            indices[labels.name] = (red.axis, False)

    def environment(seed, stress):
        env = random_env(inputs, sizes, seed, stress, scales=scales if stress else None)
        rng = np.random.default_rng(seed)
        for name, (axis, arange) in indices.items():
            env[name] = np.arange(sizes[axis]) if arange else rng.integers(0, sizes[axis], env[name].shape)
        return env

    ok64, ok32 = True, True
    worst64 = 0.0
    for seed in seeds:
        # exactness in R: fp64 on normal-range inputs (an exact-in-R but unstable form may overflow fp64 on
        # the stress set, which is what the fp32 stress test below is for)
        env = environment(seed, False)
        for name in roots_a:
            va = result(roots_a[name], env, order, np.float64, sizes=sizes)
            vb = result(roots_b[name], env, order, np.float64, sizes=sizes)
            e = rel_err(vb, va)
            worst64 = max(worst64, e)
            if not (e <= tol64):
                ok64 = False
        # stability: fp32 on large-magnitude inputs against the fp64 original (skipped where the original
        # itself is not finite in fp64)
        env_s = environment(seed, True)
        env32 = {k: v if np.issubdtype(v.dtype, np.integer) else v.astype(np.float32) for k, v in env_s.items()}
        for name in roots_b:
            v64 = result(roots_a[name], env_s, order, np.float64, sizes=sizes)
            if not np.all(np.isfinite(v64)):
                continue
            v32 = result(roots_b[name], env32, order, np.float32, sizes=sizes)
            if not (rel_err(v32, v64) <= tol32):
                ok32 = False
    return ok64, ok32, worst64


def input_tensors(roots):
    """{name: axes} of the Tensor leaves under the roots"""
    out = {}
    for n in walk(list(roots.values()) if isinstance(roots, dict) else roots):
        if isinstance(n, Tensor):
            out[n.name] = n.axes
    return out


def small_sizes(axes, lo=8, hi=16, tie=None):
    """small axis sizes for verification; `tie` maps axes that must be equal (e.g. causal row/col)"""
    rng = np.random.default_rng(1)
    sizes = {a: int(rng.integers(lo, hi + 1)) for a in axes}
    for a, b in (tie or {}).items():
        sizes[a] = sizes[b]
    return sizes
