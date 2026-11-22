"""Algebraic rewrite system: explicit rules with side conditions, bounded enumeration of
equivalent forms, symbolic checks, numeric (fp64) verification with an fp32 stress test of stability, and a
shape-free cache of verified variants.  Rules act on the canonical form (expr.canon)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

from autokernel.kernel.contract import shift_parts
from autokernel.kernel.expr import (LOG2E, Binary, Const, Expr, Mask, Reduce, Tensor, Unary, add_chain, add_terms, axes_of, canon,
                  from_json, mul_chain, mul_factors, refs, replace, struct_key, to_json, walk)
from autokernel.kernel.refeval import equivalent, input_tensors, small_sizes


# ----------------------------------------------------------------------------------------------- rules
@dataclass
class Rule:
    name: str
    apply: callable                # (node, ctx) -> list[Expr] replacement candidates for this node
    stable: bool = True            # False: exact in R, unsafe in fp32 / bf16 (Mirage form)
    scope: str = "kernel"          # kernel | graph
    note: str = ""


@dataclass
class Ctx:
    cache: dict = field(default_factory=dict)
    live_max: dict = field(default_factory=dict)      # Reduce(max) id -> node (for shift detection)
    frozen: frozenset = frozenset()                   # tensor names that are frozen parameters


def _is_const(e, v=None):
    return isinstance(e, Const) and (v is None or e.value == v)


def _exp_of(e):
    """(fn, argument) if e = exp(arg) | exp2(arg)"""
    if isinstance(e, Unary) and e.fn in ("exp", "exp2"):
        return e.fn, e.x
    return None


def _inv_sum_exp(f):
    """if f = inv(Reduce(sum, a, g(arg))): (a, g, arg, the Reduce) else None"""
    if isinstance(f, Unary) and f.fn == "inv" and isinstance(f.x, Reduce) and f.x.op == "sum":
        ex = _exp_of(f.x.x)
        if ex is not None:
            return f.x.axis, ex[0], ex[1], f.x
    return None


def _subst_in_factors(fs, old, new):
    """the mul chain of fs with every occurrence of node `old` (inside any factor) replaced by `new`"""
    new_fs = replace(fs, {old.id: new})
    return mul_chain(new_fs)


def r_shift_fwd(node, ctx):
    """... * inv(sum_a g(y)) * [factors containing g(y)]  ->  the same with g(y) replaced by g(y - M),
    M = max_a y, inside this product (stable softmax form; the ratio is invariant to the shift)"""
    if not (isinstance(node, Binary) and node.op == "mul"):
        return []
    fs = mul_factors(node)
    outs = []
    for i, f in enumerate(fs):
        ise = _inv_sum_exp(f)
        if ise is None:
            continue
        a, g, arg, red = ise
        if _has_max_shift(arg):
            continue                                          # already shifted
        E = red.x                                             # the g(y) node shared by the ratio's factors
        others = [h for k, h in enumerate(fs) if k != i and refs(h, {E.id})]
        if not others:
            continue
        M = Reduce("max", a, arg)
        shifted = Unary(g, Binary("sub", arg, M))
        outs.append(_subst_in_factors(fs, E, shifted))
    return outs


def _has_max_shift(arg):
    return any(isinstance(t, Unary) and t.fn == "neg" and isinstance(t.x, Reduce) and t.x.op == "max" for t in add_terms(arg))


def r_shift_bwd(node, ctx):
    """... * inv(sum_a g(y - M)) * [factors containing g(y - M)], M = max_a y  ->  g(y) everywhere inside this
    product (no max subtraction; exact in R, UNSTABLE in fp32 / bf16 -- Mirage's form)"""
    if not (isinstance(node, Binary) and node.op == "mul"):
        return []
    fs = mul_factors(node)
    outs = []
    for i, f in enumerate(fs):
        ise = _inv_sum_exp(f)
        if ise is None:
            continue
        a, g, arg, red = ise
        sp = _shift_any(red.x)
        if sp is None:
            continue
        fn, y, M = sp
        if not (M.axis == a and struct_key(M.x) == struct_key(y)):
            continue
        E = red.x
        others = [h for k, h in enumerate(fs) if k != i and refs(h, {E.id})]
        if not others:
            continue
        outs.append(_subst_in_factors(fs, E, Unary(fn, y)))
    return outs


def _shift_any(f):
    """(fn, y, M) if f = g(y - M) with M any Reduce(max) (canonical or raw form)"""
    if not (isinstance(f, Unary) and f.fn in ("exp", "exp2")):
        return None
    x = f.x
    if isinstance(x, Binary) and x.op == "sub" and isinstance(x.b, Reduce) and x.b.op == "max":
        return f.fn, x.a, x.b
    terms = add_terms(x)
    negs = [t for t in terms if isinstance(t, Unary) and t.fn == "neg" and isinstance(t.x, Reduce) and t.x.op == "max"]
    if len(negs) != 1:
        return None
    rest = [t for t in terms if t is not negs[0]]
    if not rest:
        return None
    return f.fn, (rest[0] if len(rest) == 1 else add_chain(rest)), negs[0].x


def r_lse(node, ctx):
    """log(sum_a exp(y)) -> M + log(sum_a exp(y - M))   (stable);  the reverse is unstable (r_lse_bwd)"""
    if isinstance(node, Unary) and node.fn == "log" and isinstance(node.x, Reduce) and node.x.op == "sum":
        ex = _exp_of(node.x.x)
        if ex is None or _has_max_shift(ex[1]):
            return []
        a = node.x.axis
        M = Reduce("max", a, ex[1])
        shifted = Unary(ex[0], Binary("sub", ex[1], M))
        scale = Const(1.0) if ex[0] == "exp" else Const(1.0 / LOG2E)
        inner = Unary("log", Reduce("sum", a, shifted))
        return [Binary("add", Binary("mul", M, scale) if ex[0] == "exp2" else M, inner)] if ex[0] == "exp" else []
    return []


def r_defer_out(node, ctx):
    """sum_a (f * x) -> f * sum_a x   for a factor f without axis a"""
    if not (isinstance(node, Reduce) and node.op == "sum"):
        return []
    fs = mul_factors(node.x)
    if len(fs) < 2:
        return []
    outs = []
    for i, f in enumerate(fs):
        if node.axis in axes_of(f, ctx.cache):
            continue
        rest = [x for k, x in enumerate(fs) if k != i]
        outs.append(Binary("mul", f, Reduce("sum", node.axis, mul_chain(rest))))
    return outs


def r_defer_in(node, ctx):
    """f * sum_a x -> sum_a (f * x)   for a factor f without axis a"""
    if not (isinstance(node, Binary) and node.op == "mul"):
        return []
    fs = mul_factors(node)
    outs = []
    for i, r in enumerate(fs):
        if not (isinstance(r, Reduce) and r.op == "sum"):
            continue
        for j, f in enumerate(fs):
            if i == j or r.axis in axes_of(f, ctx.cache):
                continue
            rest = [x for k, x in enumerate(fs) if k not in (i, j)]
            outs.append(mul_chain(rest + [Reduce("sum", r.axis, Binary("mul", f, r.x))]))
    return outs


def r_fubini(node, ctx):
    """sum_a sum_b x -> sum_b sum_a x"""
    if isinstance(node, Reduce) and node.op == "sum" and isinstance(node.x, Reduce) and node.x.op == "sum" and node.x.axis != node.axis:
        return [Reduce("sum", node.x.axis, Reduce("sum", node.axis, node.x.x))]
    return []


def r_assoc(node, ctx):
    """sum_r (sum_k X A) B  ->  sum_k X (sum_r A B)   when k not in axes(B), r not in axes(X)   (and the reverse)"""
    if not (isinstance(node, Reduce) and node.op == "sum"):
        return []
    r = node.axis
    fs = mul_factors(node.x)
    outs = []
    for i, f in enumerate(fs):
        if not (isinstance(f, Reduce) and f.op == "sum"):
            continue
        k = f.axis
        inner = mul_factors(f.x)
        others = [x for j, x in enumerate(fs) if j != i]
        if not others or any(k in axes_of(o, ctx.cache) for o in others):
            continue
        for a_i, A in enumerate(inner):
            if r not in axes_of(A, ctx.cache):
                continue
            X = [x for j, x in enumerate(inner) if j != a_i]
            if not X or any(r in axes_of(x, ctx.cache) for x in X):
                continue
            new_inner = Reduce("sum", r, mul_chain([A] + others))
            outs.append(Reduce("sum", k, mul_chain(X + [new_inner])))
    return outs


def r_dist(node, ctx):
    """sum_k x a + sum_k x b -> sum_k x (a + b)"""
    if not (isinstance(node, Binary) and node.op == "add"):
        return []
    ts = add_terms(node)
    outs = []
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            p, q = ts[i], ts[j]
            if not (isinstance(p, Reduce) and isinstance(q, Reduce) and p.op == q.op == "sum" and p.axis == q.axis):
                continue
            fp, fq = mul_factors(p.x), mul_factors(q.x)
            kp = {struct_key(f): f for f in fp}
            common = [f for f in fq if struct_key(f) in kp]
            if not common:
                continue
            c = common[0]
            ck = struct_key(c)
            pr = [f for f in fp if struct_key(f) != ck] or [Const(1.0)]
            qr = [f for f in fq if struct_key(f) != ck] or [Const(1.0)]
            merged = Reduce("sum", p.axis, Binary("mul", c, Binary("add", mul_chain(pr), mul_chain(qr))))
            rest = [t for k, t in enumerate(ts) if k not in (i, j)]
            outs.append(add_chain(rest + [merged]))
    return outs


def r_exp2(node, ctx):
    """exp(x) -> exp2(log2e * x)   and   exp2(c * x) with c = log2e -> exp(x)"""
    if isinstance(node, Unary) and node.fn == "exp":
        return [Unary("exp2", Binary("mul", Const(LOG2E), node.x))]
    if isinstance(node, Unary) and node.fn == "exp2":
        fs = mul_factors(node.x)
        cs = [f for f in fs if isinstance(f, Const)]
        if cs and abs(cs[0].value - LOG2E) < 1e-12:
            rest = [f for f in fs if f is not cs[0]]
            return [Unary("exp", mul_chain(rest))]
    return []


def r_rms(node, ctx):
    """rsqrt(sum_e x^2 * (1/E) + eps) -> rsqrt((sum_e x^2 + E eps) * (1/E))   (finalize form)"""
    if not (isinstance(node, Unary) and node.fn == "rsqrt" and isinstance(node.x, Binary) and node.x.op == "add"):
        return []
    ts = add_terms(node.x)
    cs = [t for t in ts if isinstance(t, Const)]
    rest = [t for t in ts if not isinstance(t, Const)]
    if len(cs) != 1 or len(rest) != 1:
        return []
    fs = mul_factors(rest[0])
    scal = [f for f in fs if isinstance(f, Const)]
    red = [f for f in fs if isinstance(f, Reduce) and f.op == "sum"]
    if len(scal) != 1 or len(red) != 1 or len(fs) != 2:
        return []
    inv_e = scal[0].value
    return [Unary("rsqrt", Binary("mul", Binary("add", red[0], Const(cs[0].value / inv_e)), Const(inv_e)))]


def r_silu(node, ctx):
    """silu(x) -> x * sigmoid(x) -> x * inv(1 + exp(-x))   (and back)"""
    if isinstance(node, Unary) and node.fn == "silu":
        return [Binary("mul", node.x, Unary("sigmoid", node.x))]
    if isinstance(node, Unary) and node.fn == "sigmoid":
        return [Unary("inv", Binary("add", Const(1.0), Unary("exp", Unary("neg", node.x))))]
    return []


RULES = [
    Rule("R-SHIFT", r_shift_fwd, True, note="softmax max subtraction"),
    Rule("R-SHIFT-inv", r_shift_bwd, False, note="Mirage form: no max subtraction"),
    Rule("R-LSE", r_lse, True),
    Rule("R-DEFER-out", r_defer_out, True, note="row scale after the contraction (a normalization is a region atom, so this stays window-local)"),
    Rule("R-DEFER-in", r_defer_in, True),
    Rule("R-FUBINI", r_fubini, True),
    Rule("R-ASSOC", r_assoc, True, scope="graph", note="matmul re-association (LoRA / absorb)"),
    Rule("R-DIST", r_dist, True, scope="graph"),
    Rule("R-EXP2", r_exp2, True),
    Rule("R-RMS", r_rms, True),
    Rule("R-SILU", r_silu, True),
]
RULE_BY_NAME = {r.name: r for r in RULES}


# ----------------------------------------------------------------------------------------------- enumeration
@dataclass
class Variant:
    roots: dict                    # name -> Expr (canonical)
    key: str                       # struct key of the roots
    trace: tuple                   # rule names applied, in order
    stable_rules: bool             # no unstable rule used
    fp64_ok: bool = None
    fp32_stress_ok: bool = None
    worst64: float = None

    def describe(self):
        return "+".join(self.trace) or "original"


def roots_key(roots):
    memo = {}
    return hashlib.sha1(repr(tuple((n, struct_key(e, memo)) for n, e in sorted(roots.items()))).encode()).hexdigest()[:16]


def symbolic_ok(orig, new, cache=None):
    """static checks after a rewrite: every output keeps its axis set and its mask structure (the number of
    Mask nodes and their row/col axes), i.e. no rule may create or drop a causal mask"""
    cache = {} if cache is None else cache
    for n in orig:
        if axes_of(orig[n], cache) != axes_of(new[n], cache):
            return False
        mo = sorted((m.row_axis, m.col_axis) for m in walk(orig[n]) if isinstance(m, Mask))
        mn = sorted((m.row_axis, m.col_axis) for m in walk(new[n]) if isinstance(m, Mask))
        if mo != mn:
            return False
    return True


def enumerate_variants(roots, rules=None, depth=3, cap=64, allow_unstable=False, frozen=(), verify=True,
                       sizes=None, tie=None, order=None):
    """Canonical forms reachable in <= depth applications (<= cap). Defaults to kernel stability rules;
    numerical verification is an explicit option for legacy callers, not a proof used by mesh search."""
    rules = [r for r in (rules if rules is not None else RULES) if
             (rules is not None or r.scope == "kernel") and (allow_unstable or r.stable)]
    ctx = Ctx(frozen=frozenset(frozen))
    base = dict(zip(roots.keys(), canon(list(roots.values()))))
    base_key = roots_key(base)
    seen = {base_key: Variant(base, base_key, (), True)}
    frontier = [seen[base_key]]
    for _ in range(depth):
        nxt = []
        for var in frontier:
            nodes = walk(list(var.roots.values()))
            for rule in rules:
                for node in nodes:
                    for new_node in rule.apply(node, ctx):
                        new_roots_list = replace(list(var.roots.values()), {node.id: new_node})
                        new_roots = dict(zip(var.roots.keys(), canon(new_roots_list)))
                        k = roots_key(new_roots)
                        if k in seen:
                            continue
                        if not symbolic_ok(base, new_roots, ctx.cache):
                            continue
                        v = Variant(new_roots, k, var.trace + (rule.name,), var.stable_rules and rule.stable)
                        seen[k] = v
                        nxt.append(v)
                        if len(seen) >= cap:
                            break
                    if len(seen) >= cap:
                        break
                if len(seen) >= cap:
                    break
            if len(seen) >= cap:
                break
        frontier = nxt
        if not frontier or len(seen) >= cap:
            break
    variants = list(seen.values())
    if verify:
        inputs = input_tensors(base)
        axes = set()
        for e in base.values():
            for n in walk(e):
                if isinstance(n, Tensor):
                    axes |= set(n.axes)
                if isinstance(n, Reduce):
                    axes.add(n.axis)
                if isinstance(n, Mask):
                    axes |= {n.row_axis, n.col_axis}
        order = order or sorted(axes)
        sizes = sizes or small_sizes(sorted(axes), tie=tie)
        for v in variants:
            ok64, ok32, worst = equivalent(base, v.roots, inputs, sizes, order)
            v.fp64_ok, v.fp32_stress_ok, v.worst64 = ok64, ok32, worst
            if v.stable_rules and not ok32:
                v.stable_rules = False                     # declared stable but measured unstable: demote
        variants = [v for v in variants if v.fp64_ok]
    return variants


def kernel_distinct(variants):
    """Keep the shortest witness of each expression; rule names do not identify a contraction tree."""
    best = {}
    for v in variants:
        k = roots_key(dict(zip(v.roots, canon(list(v.roots.values())))))
        if k not in best or len(v.trace) < len(best[k].trace):
            best[k] = v
    return sorted(best.values(), key=lambda v: (len(v.trace), v.trace))


# ----------------------------------------------------------------------------------------------- cache
class VariantStore:
    """Shape-free rewrite cache, including optional numerical records from legacy callers."""

    def __init__(self, path=None):
        self.path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "variants.jsonl")
        self.rows = {}
        if os.path.exists(self.path):
            for ln in open(self.path):
                if ln.startswith("{"):
                    r = json.loads(ln)
                    self.rows.setdefault(r["orig"], []).append(r)

    def get(self, roots):
        k = roots_key(dict(zip(roots.keys(), canon(list(roots.values())))))
        rows = self.rows.get(k)
        if not rows:
            return None
        out = []
        for r in rows:
            names = r["names"]
            exprs = from_json(r["dag"])
            v = Variant(dict(zip(names, exprs)), r["key"], tuple(r["trace"]), r["stable"], r["fp64_ok"], r["fp32_ok"], r.get("worst64"))
            out.append(v)
        return out

    def put(self, roots, variants):
        k = roots_key(dict(zip(roots.keys(), canon(list(roots.values())))))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as f:
            for v in variants:
                names = list(v.roots.keys())
                row = dict(orig=k, key=v.key, names=names, dag=to_json([v.roots[n] for n in names]), trace=list(v.trace),
                           stable=v.stable_rules, fp64_ok=v.fp64_ok, fp32_ok=v.fp32_stress_ok, worst64=v.worst64)
                f.write(json.dumps(row) + "\n")
                self.rows.setdefault(k, []).append(row)
