"""Generative variant enumeration (the Mirage kernel-graph superoptimizer form, on the
expression IR): the closure of the value set {inputs} under
typed operators, one value per equivalence class (fingerprint dedup: a value is its numbers on two random environments,
a unit-scale one and a large-logit one, so that forms equal in R but different in floating point -- exp(S-m) vs
exp(S)/exp(m) -- stay separate classes), each class keeping its smallest witness.  Every class whose axes are the
target's and whose unit-scale value equals the target's is a variant; it is verified like a rule rewrite (fp64 on fresh
inputs, fp32 on the stress inputs: `stable`) and goes into the VariantStore with trace ("generated",).

Operators (typed by axis sets): contract(a, x, y) = sum_a x*y (x, y both carrying a: the MMA form), exp, x - y, x / y,
x * y (y's axes within x's: a broadcast row factor), sum_a, max_a.  The budget counts operators."""
from __future__ import annotations


import numpy as np

from autokernel.kernel.expr import Const, Tensor, axes_of, exp, inv, rmax, rsum, struct_key
from autokernel.kernel.refeval import evaluate

STRESS = 30.0


class _Val:
    __slots__ = ("expr", "axes", "cost", "v1", "v2", "has_exp")

    def __init__(self, expr, axes, cost, v1, v2, has_exp):
        self.expr, self.axes, self.cost, self.v1, self.v2, self.has_exp = expr, axes, cost, v1, v2, has_exp


def _fp(x):
    if not np.isfinite(x).all():
        return ("inf",)
    y = x.ravel()
    y = y / (1.0 + np.abs(y).max())
    return tuple(np.round(y * 1e9).astype(np.int64).tolist())


def generate(target, inputs, sizes, order, budget=7, cap=200_000, seed=3):
    """target: Expr; inputs: {name: axes}; sizes: small axis sizes; order: global axis order.  Returns
    ([(Expr, cost, stable)], stats): every enumerated value equal to the target at unit scale (one witness per class;
    stable: its fp32 value on the large-logit inputs matches the fp64 target there within 1e-3).  Values are computed
    from their operands' arrays (aligned to `order`, size-1 dims for absent axes)."""
    rng = np.random.default_rng(seed)
    env1, env2 = {}, {}
    logits = _logit_inputs(target, inputs)
    for n, ax in inputs.items():
        x = rng.standard_normal([sizes[a] for a in ax])
        env1[n] = x
        env2[n] = x * (STRESS if n in logits else 1.0)
    t1 = evaluate(target, env1, order, sizes=sizes)
    t2 = evaluate(target, env2, order, sizes=sizes)
    t_axes = frozenset(axes_of(target))
    # typing from the target (the prototype's typed operators, derived): every value has the axis set of some
    # target node; exp applies at the target's exp-argument shapes; sums / maxes only over axes the target sums / maxes
    from autokernel.kernel.expr import Reduce, Unary, walk
    nodes = walk([target])
    shapes = {frozenset(axes_of(n)) for n in nodes}
    exp_args = {frozenset(axes_of(n.x)) for n in nodes if isinstance(n, Unary) and n.fn in ("exp", "exp2")}
    sum_axes = {n.axis for n in nodes if isinstance(n, Reduce) and n.op == "sum"}
    max_axes = {n.axis for n in nodes if isinstance(n, Reduce) and n.op == "max"}
    pos = {a: i for i, a in enumerate(order)}
    vals, seen = [], set()
    hits = []
    stats = dict(values=0, tried=0, final_pairs=0)
    levels = {}

    def add(make, axes, cost, v1, v2, has_exp):
        stats["tried"] += 1
        if axes not in shapes or not np.isfinite(v1).all() or cost > budget:
            return
        key = (axes, _fp(v1), _fp(v2))
        if key in seen:
            return
        seen.add(key)
        v = _Val(make(), axes, cost, v1, v2, has_exp)
        vals.append(v)
        levels.setdefault(cost, {}).setdefault(axes, []).append(v)
        if axes == t_axes and _close(v1, t1):
            hits.append(v)
    for n, ax in inputs.items():
        e0 = Tensor(n, tuple(ax))
        add(lambda e0=e0: e0, frozenset(ax), 0, evaluate(e0, env1, order), evaluate(e0, env2, order), False)
    with np.errstate(all="ignore"):
        for c in range(1, budget + 1):              # tree size (the prototype's node budget), one level at a time
            for ax_x, xs in list(levels.get(c - 1, {}).items()):
                for x in list(xs):
                    if not x.has_exp and x.axes in exp_args:
                        add(lambda x=x: exp(x.expr), x.axes, c, np.exp(x.v1), np.exp(x.v2), True)
                    for a in x.axes - t_axes:
                        i = pos[a]
                        if a in sum_axes:
                            add(lambda x=x, a=a: rsum(a, x.expr), x.axes - {a}, c, x.v1.sum(i, keepdims=True),
                                x.v2.sum(i, keepdims=True), x.has_exp)
                        if a in max_axes:
                            add(lambda x=x, a=a: rmax(a, x.expr), x.axes - {a}, c, x.v1.max(i, keepdims=True),
                                x.v2.max(i, keepdims=True), x.has_exp)
            for cx in range(c):
                for ax_x, xs in list(levels.get(cx, {}).items()):
                    for ax_y, ys in list(levels.get(c - 1 - cx, {}).items()):
                        small = ax_y < ax_x
                        contr = [a for a in ((ax_x & ax_y) - t_axes) & sum_axes if ((ax_x | ax_y) - {a}) in shapes]
                        if not (small or contr):
                            continue
                        for x in list(xs):
                            for y in list(ys):
                                he = x.has_exp or y.has_exp
                                for a in contr:
                                    if cx < c - 1 - cx or (cx == c - 1 - cx and id(x) <= id(y)):
                                        i = pos[a]
                                        add(lambda x=x, y=y, a=a: rsum(a, x.expr * y.expr), (x.axes | y.axes) - {a}, c,
                                            (x.v1 * y.v1).sum(i, keepdims=True), (x.v2 * y.v2).sum(i, keepdims=True), he)
                                if small:
                                    add(lambda x=x, y=y: x.expr + Const(-1.0) * y.expr, x.axes, c, x.v1 - y.v1, x.v2 - y.v2, he)
                                    add(lambda x=x, y=y: x.expr * inv(y.expr), x.axes, c, x.v1 / y.v1, x.v2 / y.v2, he)
                                    add(lambda x=x, y=y: x.expr * y.expr, x.axes, c, x.v1 * y.v1, x.v2 * y.v2, he)
                            if len(vals) > cap:
                                break
            if len(vals) > cap:
                break
        # final DAG round (the prototype's): every value of the target's shape divided by every value of a broadcast
        # shape, no budget -- the safe softmax shares its numerator's and denominator's subgraph (tree 13, DAG 7)
        num = [v for v in vals if v.axes == t_axes]
        den = [v for v in vals if v.axes < t_axes]
        stats["final_pairs"] = len(num) * len(den)
        if num and den:
            A = np.stack([np.broadcast_to(v.v1, t1.shape) for v in num])
            B = np.stack([v.v1 for v in den])
            tn = float(np.abs(t1).max())
            for i0 in range(0, len(num), 64):
                q = A[i0:i0 + 64, None] / B[None]
                err = np.abs(q - t1).reshape(q.shape[0], q.shape[1], -1).max(-1) / (1.0 + tn)
                for i, j in zip(*np.nonzero(err < 1e-9)):
                    x, y = num[i0 + i], den[j]
                    hits.append(_Val(x.expr * inv(y.expr), t_axes, x.cost + y.cost + 1, x.v1 / y.v1, x.v2 / y.v2, True))
    stats["values"] = len(vals)
    out = []
    for v in hits:
        with np.errstate(all="ignore"):
            env32 = {n: x.astype(np.float32) for n, x in env2.items()}
            v32 = evaluate(v.expr, env32, order, dtype=np.float32, sizes=sizes)
        stable = bool(np.isfinite(v32).all()) and _close(v32.astype(np.float64), t2, 1e-3)
        out.append((v.expr, v.cost, stable))
    return out, stats


def _has_exp(e):
    from autokernel.kernel.expr import Unary, walk
    return any(isinstance(n, Unary) and n.fn in ("exp", "exp2") for n in walk([e]))


def _close(a, b, tol=1e-9):
    a, b = np.broadcast_arrays(a, b)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return False
    return float(np.abs(a - b).max()) <= tol * (1.0 + float(np.abs(b).max()))


def _logit_inputs(target, inputs):
    """the inputs scaled up in the stress environment: those under an exp (the attention logits' operands)"""
    from autokernel.kernel.expr import Unary, walk
    out = set()
    for n in walk([target]):
        if isinstance(n, Unary) and n.fn in ("exp", "exp2"):
            for m in walk([n.x]):
                if isinstance(m, Tensor):
                    out.add(m.name)
    return out


def generate_variants(roots, sizes, order, budget=7, store=None, allow_unstable=False):
    """VariantStore integration: one Variant per generated witness (trace ("generated",)); unstable ones only with
    allow_unstable.  roots: {name: Expr} with one root."""
    from autokernel.kernel.refeval import input_tensors
    from autokernel.kernel.rewrite import Variant, roots_key
    (name, target), = roots.items()
    found, stats = generate(target, input_tensors(roots), sizes, order, budget=budget)
    out = []
    for e, cost, stable in found:
        if not stable and not allow_unstable:
            continue
        r = {name: e}
        out.append(Variant(r, roots_key(r), ("generated",), stable, True, stable))
    if store is not None and out:
        store.put(roots, out)
    return out, found, stats


def describe(e):
    from autokernel.kernel.expr import describe as d
    return d(e, depth=12)


def family(e):
    """'online-softmax' when the exp argument subtracts a max over the reduced axis, 'plain-exp' otherwise"""
    from autokernel.kernel.expr import Reduce, Unary, walk
    for n in walk([e]):
        if isinstance(n, Unary) and n.fn == "exp":
            if any(isinstance(m, Reduce) and m.op == "max" for m in walk([n.x])):
                return "max-shifted"
            return "plain-exp"
    return "no-exp"


__all__ = ["generate", "generate_variants", "family", "struct_key"]
