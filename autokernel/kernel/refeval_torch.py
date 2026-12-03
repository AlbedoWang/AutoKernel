"""torch (GPU) twin of refeval.evaluate for gate G1 at real sizes: every node is a tensor aligned to the global
axis order (size-1 dims where an axis is absent), computed in fp32 (or fp64)."""
from __future__ import annotations

import torch

from autokernel.kernel.expr import Cast, Binary, Const, Mask, Reduce, Tensor, Unary


def _align(x, axes, order):
    perm = [axes.index(a) for a in order if a in axes]
    x = x.permute(*perm) if perm else x
    shape = []
    j = 0
    present = [a for a in order if a in axes]
    for a in order:
        if a in axes:
            shape.append(x.shape[j])
            j += 1
        else:
            shape.append(1)
    del present
    return x.reshape(shape)


UN = {
    "exp": torch.exp, "exp2": torch.exp2, "log": torch.log, "log2": torch.log2, "sqrt": torch.sqrt, "rsqrt": torch.rsqrt,
    "inv": torch.reciprocal, "neg": torch.neg, "sigmoid": torch.sigmoid, "silu": torch.nn.functional.silu, "tanh": torch.tanh,
    "relu": torch.relu, "erf": torch.erf, "cos": torch.cos, "sin": torch.sin,
}


LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _contract(a, b, red):
    """sum over the dims `red` of a * b (both aligned to the global order, size 1 where absent), result aligned"""
    nd = max(a.dim(), b.dim())
    a = a.reshape([1] * (nd - a.dim()) + list(a.shape))
    b = b.reshape([1] * (nd - b.dim()) + list(b.shape))
    da = [i for i in range(nd) if a.shape[i] > 1]
    db = [i for i in range(nd) if b.shape[i] > 1]
    do = [i for i in range(nd) if i not in red and (i in da or i in db)]
    spec = "".join(LETTERS[i] for i in da) + "," + "".join(LETTERS[i] for i in db) + "->" + "".join(LETTERS[i] for i in do)
    v = torch.einsum(spec, a.reshape([a.shape[i] for i in da]), b.reshape([b.shape[i] for i in db]))
    return v.reshape([max(a.shape[i], b.shape[i]) if i in do else 1 for i in range(nd)])


def _contract_many(factors, red):
    """sum over the dims `red` of the product of `factors` (aligned, size 1 where absent): one einsum; the factors over
    the summed dims go first, so a factor constant along them (sum_e (A B) c = c sum_e A B) never meets the full
    broadcast product (torch contracts left to right, summing a dim once no later operand has it)"""
    nd = max(f.dim() for f in factors)
    factors = [f.reshape([1] * (nd - f.dim()) + list(f.shape)) for f in factors]
    dims = [[i for i in range(nd) if f.shape[i] > 1] for f in factors]
    ordered = sorted(range(len(factors)), key=lambda j: not (set(dims[j]) & set(red)))
    present = sorted({i for d in dims for i in d})
    do = [i for i in present if i not in red]
    spec = ",".join("".join(LETTERS[i] for i in dims[j]) for j in ordered) + "->" + "".join(LETTERS[i] for i in do)
    v = torch.einsum(spec, *[factors[j].reshape([factors[j].shape[i] for i in dims[j]]) for j in ordered])
    sizes = {i: max(f.shape[i] for f in factors) for i in do}
    return v.reshape([sizes[i] if i in sizes else 1 for i in range(nd)])


def _positions(mp, n, device):
    """global positions of local indices 0..n-1 under a Mask position map (refeval.positions)"""
    idx = torch.arange(n, device=device)
    if mp[0] == "block":
        return idx + int(mp[1])
    if mp[0] == "zigzag":
        C, W, dev = int(mp[1]), int(mp[2]), int(mp[3])
        return torch.where(idx < C, dev * C + idx, (2 * W - 1 - dev) * C + (idx - C))
    raise ValueError(mp)


def _tensors(e):
    from autokernel.kernel.expr import walk
    return [x for x in walk(e) if isinstance(x, Tensor)]


def evaluate(e, env, order, dtype=torch.float32, cache=None):
    """env: name -> tensor in its declared axes order (e.axes of the Tensor leaves)"""
    cache = {} if cache is None else cache

    extents = {}

    def sizes_of(axis):
        if axis not in extents:
            for t in (t for t in _tensors(e) if axis in t.axes):
                extents[axis] = env[t.name].shape[list(t.axes).index(axis)]
                break
        return extents[axis]

    def rec(n):
        if n.id in cache:
            return cache[n.id]
        if isinstance(n, Tensor):
            v = _align(env[n.name].to(dtype), list(n.axes), order)
        elif isinstance(n, Const):
            v = torch.tensor(n.value, dtype=dtype, device=next(iter(env.values())).device)
        elif isinstance(n, Binary):
            a, b = rec(n.a), rec(n.b)
            v = (a == b).to(dtype) if n.op == "eq" else {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div}[n.op](a, b)
        elif isinstance(n, Cast):
            target = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[n.dst_dtype]
            v = rec(n.x).to(target).to(dtype)
        elif isinstance(n, Unary):
            v = UN[n.fn](rec(n.x))
        elif isinstance(n, Reduce) and n.op == "sum":
            # nested sums over a product: one einsum contraction (the broadcast product of a multi-axis contraction,
            # e.g. sum_h sum_d O[s,h,d] W[h,d,e], is never materialized)
            axes, inner = [n.axis], n.x
            while isinstance(inner, Reduce) and inner.op == "sum" and inner.id not in cache:
                axes.append(inner.axis)
                inner = inner.x
            if isinstance(inner, Binary) and inner.op == "mul":
                factors, stack = [], [inner]
                while stack:                                  # the product's factors (a mul tree, flattened)
                    x = stack.pop()
                    if isinstance(x, Binary) and x.op == "mul" and x.id not in cache:
                        stack += [x.b, x.a]
                    else:
                        factors.append(rec(x))
                v = _contract_many(factors, {order.index(a) for a in axes})
            else:
                v = rec(inner)
                for a in axes:
                    v = v.sum(dim=order.index(a), keepdim=True)
        elif isinstance(n, Reduce):
            x = rec(n.x)
            v = x.amax(dim=order.index(n.axis), keepdim=True)
        elif isinstance(n, Mask):
            # x where pos(row) >= pos(col) [and pos(row) - pos(col) < window] else -inf (refeval.evaluate); the
            # positions under each axis's map, the sizes from the env (an axis absent from x is broadcast to it)
            x = rec(n.x)
            ir, ic = order.index(n.row_axis), order.index(n.col_axis)
            nr, nc = sizes_of(n.row_axis), sizes_of(n.col_axis)
            dev = x.device
            rp = _positions(n.row_map, nr, dev).reshape([nr if i == ir else 1 for i in range(len(order))])
            cp = _positions(n.col_map, nc, dev).reshape([nc if i == ic else 1 for i in range(len(order))])
            ok = rp >= cp
            if n.window is not None:
                ok = ok & (rp - cp < n.window)
            v = torch.where(ok, x, torch.tensor(float("-inf"), dtype=x.dtype, device=dev))
        else:
            raise TypeError(type(n))
        cache[n.id] = v
        return v
    return rec(e)


def result(e, env, order, out_axes, sizes, dtype=torch.float32):
    """the value of root e laid out in out_axes order (broadcast dims expanded to the output shape)"""
    v = evaluate(e, env, order, dtype)
    shape = [sizes[a] if a in out_axes else 1 for a in order]
    v = v.expand(*shape)
    v = v.reshape([sizes[a] for a in order if a in out_axes] if out_axes else [])
    present = [a for a in order if a in out_axes]
    perm = [present.index(a) for a in out_axes]
    return v.permute(*perm).contiguous() if perm else v
