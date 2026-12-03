"""Expression DAG over named-axis tensors (torch-free).
A kernel graph's outputs are roots of this DAG; the rewrite system, the contract derivation,
the numpy reference evaluator and the tile simulator all work on it.

Canonical form (`canon`): sub -> add(neg), div -> mul(inv), n-ary mul / add chains flattened and sorted by
structural key, constants folded, structurally equal subtrees shared (hash-consing).  Rules match on the
canonical form only.
"""
from __future__ import annotations

import math
import random

UNARY_FNS = ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "inv", "neg", "sigmoid", "silu", "tanh", "relu", "erf", "cos",
             "sin")
HOMOMORPHISMS = {"exp": math.exp, "exp2": lambda v: 2.0 ** v}     # g(u + v) = g(u) g(v)


LOG2E = 1.4426950408889634


class Expr:
    # node ids identify nodes (walk, memo tables, contract maps keyed by node id: never renumbered).  Every process draws
    # them from its own random 64-bit range, so entries priced by another process (a pricing pool worker, the
    # cross-process price cache of kernel/api.plan_kernels) never share an id with this process's nodes
    _ids = random.SystemRandom().getrandbits(64) << 40

    def __init__(self):
        Expr._ids += 1
        self.id = Expr._ids

    def __add__(self, o): return Binary("add", self, const(o))
    def __radd__(self, o): return Binary("add", const(o), self)
    def __sub__(self, o): return Binary("sub", self, const(o))
    def __mul__(self, o): return Binary("mul", self, const(o))
    def __rmul__(self, o): return Binary("mul", const(o), self)
    def __truediv__(self, o): return Binary("div", self, const(o))


def const(x):
    return x if isinstance(x, Expr) else Const(float(x))


class Tensor(Expr):
    def __init__(self, name, axes):
        super().__init__()
        self.name = name
        self.axes = tuple(axes)

    def __repr__(self):
        return f"{self.name}[{','.join(self.axes)}]"


class Const(Expr):
    def __init__(self, value):
        super().__init__()
        self.value = float(value)

    def __repr__(self):
        return f"{self.value:g}"


class Binary(Expr):
    def __init__(self, op, a, b):
        super().__init__()
        assert op in ("add", "sub", "mul", "div", "eq"), op        # eq: 1 where a == b else 0 (ids: label picks)
        self.op, self.a, self.b = op, a, b

    def __repr__(self):
        sym = dict(add="+", sub="-", mul="*", div="/", eq="==")[self.op]
        return f"({self.a}{sym}{self.b})"


class Unary(Expr):
    def __init__(self, fn, x):
        super().__init__()
        assert fn in UNARY_FNS, fn
        self.fn, self.x = fn, x

    def __repr__(self):
        return f"{self.fn}({self.x})"


class Reduce(Expr):
    def __init__(self, op, axis, x):
        super().__init__()
        assert op in ("sum", "max"), op
        self.op, self.axis, self.x = op, axis, x

    def __repr__(self):
        return f"{self.op}_{self.axis}({self.x})"


FLOAT_DTYPES = frozenset(("fp32", "bf16", "fp16"))


class Cast(Expr):
    """A value conversion with an observable rounding boundary and unchanged axes."""

    def __init__(self, x, src_dtype, dst_dtype):
        super().__init__()
        if src_dtype not in FLOAT_DTYPES or dst_dtype not in FLOAT_DTYPES:
            raise ValueError(f"unsupported floating cast {src_dtype} -> {dst_dtype}")
        self.x, self.src_dtype, self.dst_dtype = x, src_dtype, dst_dtype

    def __repr__(self):
        return f"cast[{self.src_dtype}->{self.dst_dtype}]({self.x})"


class Mask(Expr):
    """x where pos(row) >= pos(col) [and pos(row) - pos(col) < window] else -inf.  Position maps per axis:
    ("block", base) or ("zigzag", C, W, dev); the simulator supplies tile offsets through the evaluator."""

    def __init__(self, x, row_axis, col_axis, row_map=("block", 0), col_map=("block", 0), window=None):
        super().__init__()
        self.x, self.row_axis, self.col_axis = x, row_axis, col_axis
        self.row_map, self.col_map, self.window = tuple(row_map), tuple(col_map), window

    def __repr__(self):
        return f"mask[{self.row_axis}>={self.col_axis}]({self.x})"


class Concat(Expr):
    """Concatenate (component axis, expression) pairs into a direct-sum axis.  A component's expression may lack its
    component axis when that axis has size 1 (a point component: the value placed at that one index; sizes are the
    graph's, checked where they are known -- mesh/semantics)."""

    def __init__(self, axis, parts):
        super().__init__()
        self.axis, self.parts = axis, tuple(parts)
        names = [a for a, _ in self.parts]
        if not names or len(set(names)) != len(names) or axis in names:
            raise ValueError("concat requires distinct component axes")
        for part, value in self.parts:
            axes = axes_of(value)
            if axis in axes or (set(names) - {part}) & axes:
                raise ValueError(f"concat component {part} has incompatible axes {axes}")

    def __repr__(self):
        return f"concat_{self.axis}({', '.join(str(x) for _, x in self.parts)})"


class Restrict(Expr):
    """Read a sub-range of an axis (a direct-sum component, a window): index i of `part` reads axis index offset + i.
    part None: a point read -- index `offset` of the axis, which the result does not have."""

    def __init__(self, x, axis, part, offset):
        super().__init__()
        if axis not in axes_of(x) or part is not None and part in axes_of(x) or offset < 0:
            raise ValueError("restriction requires a source axis, a distinct component axis and nonnegative offset")
        self.x, self.axis, self.part, self.offset = x, axis, part, int(offset)

    def __repr__(self):
        return f"restrict_{self.axis}:{self.part}@{self.offset}({self.x})"


def exp(x): return Unary("exp", const(x))
def exp2(x): return Unary("exp2", const(x))
def log(x): return Unary("log", const(x))
def sqrt(x): return Unary("sqrt", const(x))
def rsqrt(x): return Unary("rsqrt", const(x))
def inv(x): return Unary("inv", const(x))
def neg(x): return Unary("neg", const(x))
def sigmoid(x): return Unary("sigmoid", const(x))
def silu(x): return Unary("silu", const(x))
def tanh(x): return Unary("tanh", const(x))
def rsum(axis, x): return Reduce("sum", axis, const(x))
def rmax(axis, x): return Reduce("max", axis, const(x))


# ----------------------------------------------------------------------------------------------- traversal
def children(e):
    if isinstance(e, Concat):
        return [x for _, x in e.parts]
    if isinstance(e, Binary):
        return [e.a, e.b]
    if isinstance(e, (Unary, Reduce, Mask, Restrict, Cast)):
        return [e.x]
    return []


def walk(roots, seen=None):
    """topological (children first) list of distinct nodes under one root or an iterable of roots"""
    if isinstance(roots, Expr):
        roots = [roots]
    out, s = [], set() if seen is None else seen

    def rec(x):
        if x.id in s:
            return
        s.add(x.id)
        for c in children(x):
            rec(c)
        out.append(x)
    for r in roots:
        rec(r)
    return out


def axes_of(e, cache=None):
    if cache is None:
        cache = {}
    if e.id in cache:
        return cache[e.id]
    if isinstance(e, Tensor):
        r = frozenset(e.axes)
    elif isinstance(e, Const):
        r = frozenset()
    elif isinstance(e, Binary):
        r = axes_of(e.a, cache) | axes_of(e.b, cache)
    elif isinstance(e, (Unary, Cast)):
        r = axes_of(e.x, cache)
    elif isinstance(e, Reduce):
        r = axes_of(e.x, cache) - {e.axis}
    elif isinstance(e, Mask):
        r = axes_of(e.x, cache) | {e.row_axis, e.col_axis}
    elif isinstance(e, Concat):
        r = frozenset().union(*(axes_of(value, cache) - {part} for part, value in e.parts)) | {e.axis}
    elif isinstance(e, Restrict):
        r = (axes_of(e.x, cache) - {e.axis}) | ({e.part} if e.part is not None else set())
    else:
        raise TypeError(e)
    cache[e.id] = r
    return r


def refs(e, ids):
    """node ids among `ids` referenced anywhere inside e (search stops at hits)"""
    found = set()

    def rec(x):
        if x.id in ids:
            found.add(x.id)
            return
        for c in children(x):
            rec(c)
    rec(e)
    return found


def mul_factors(e, stop=()):
    if e.id in stop:
        return [e]
    if isinstance(e, Binary) and e.op == "mul":
        return mul_factors(e.a, stop) + mul_factors(e.b, stop)
    return [e]


def add_terms(e, stop=()):
    if e.id in stop:
        return [e]
    if isinstance(e, Binary) and e.op == "add":
        return add_terms(e.a, stop) + add_terms(e.b, stop)
    return [e]


def mul_chain(fs):
    if not fs:
        return Const(1.0)
    out = fs[0]
    for f in fs[1:]:
        out = Binary("mul", out, f)
    return out


def add_chain(ts):
    if not ts:
        return Const(0.0)
    out = ts[0]
    for t in ts[1:]:
        out = Binary("add", out, t)
    return out


def struct_key(e, memo=None):
    """structural key: equal keys <=> structurally identical subtrees"""
    if memo is None:
        memo = {}
    if e.id in memo:
        return memo[e.id]
    if isinstance(e, Tensor):
        k = ("T", e.name, e.axes)
    elif isinstance(e, Const):
        k = ("C", e.value)
    elif isinstance(e, Binary):
        k = ("B", e.op, struct_key(e.a, memo), struct_key(e.b, memo))
    elif isinstance(e, Unary):
        k = ("U", e.fn, struct_key(e.x, memo))
    elif isinstance(e, Cast):
        k = ("CAST", e.src_dtype, e.dst_dtype, struct_key(e.x, memo))
    elif isinstance(e, Mask):
        k = ("M", e.row_axis, e.col_axis, e.row_map, e.col_map, e.window, struct_key(e.x, memo))
    elif isinstance(e, Concat):
        k = ("CAT", e.axis, tuple((a, struct_key(x, memo)) for a, x in e.parts))
    elif isinstance(e, Restrict):
        k = ("AT", e.axis, e.part, e.offset, struct_key(e.x, memo))
    else:
        k = ("R", e.op, e.axis, struct_key(e.x, memo))
    memo[e.id] = k
    return k


def rebuild(e, kids):
    """copy of e with its children replaced (kids in children() order); leaves are returned as-is"""
    if isinstance(e, Binary):
        return Binary(e.op, kids[0], kids[1])
    if isinstance(e, Unary):
        return Unary(e.fn, kids[0])
    if isinstance(e, Cast):
        return Cast(kids[0], e.src_dtype, e.dst_dtype)
    if isinstance(e, Reduce):
        return Reduce(e.op, e.axis, kids[0])
    if isinstance(e, Mask):
        return Mask(kids[0], e.row_axis, e.col_axis, e.row_map, e.col_map, e.window)
    if isinstance(e, Concat):
        return Concat(e.axis, tuple((a, x) for (a, _), x in zip(e.parts, kids)))
    if isinstance(e, Restrict):
        return Restrict(kids[0], e.axis, e.part, e.offset)
    return e


def replace(roots, mapping):
    """new roots with every node whose id is in `mapping` replaced by mapping[id] (subtrees shared)"""
    single = isinstance(roots, Expr)
    if single:
        roots = [roots]
    memo = {}

    def rec(x):
        if x.id in memo:
            return memo[x.id]
        if x.id in mapping:
            r = mapping[x.id]
        else:
            kids = [rec(c) for c in children(x)]
            r = rebuild(x, kids) if any(k is not c for k, c in zip(kids, children(x))) else x
        memo[x.id] = r
        return r
    out = [rec(r) for r in roots]
    return out[0] if single else out


def subst_axes(root, mapping):
    """Simultaneously rename axes in a DAG, including reductions and mask coordinates.

    Distinct axes must stay distinct: identifying them would capture a reduction or create a diagonal.
    """
    if not mapping:
        return root
    nodes = walk(root)
    axes = set()
    for node in nodes:
        if isinstance(node, Tensor):
            axes.update(node.axes)
        elif isinstance(node, Reduce):
            axes.add(node.axis)
        elif isinstance(node, Mask):
            axes.update((node.row_axis, node.col_axis))
        elif isinstance(node, Concat):
            axes.update((node.axis, *(a for a, _ in node.parts)))
        elif isinstance(node, Restrict):
            axes.update(a for a in (node.axis, node.part) if a is not None)
    if len({mapping.get(a, a) for a in axes}) != len(axes):
        from autokernel.mesh.ir import Illegal
        raise Illegal(f"axis substitution {mapping} identifies distinct axes in {sorted(axes)}")
    memo = {}
    for node in nodes:
        if isinstance(node, Tensor):
            value = Tensor(node.name, tuple(mapping.get(a, a) for a in node.axes))
        elif isinstance(node, Reduce):
            value = Reduce(node.op, mapping.get(node.axis, node.axis), memo[node.x.id])
        elif isinstance(node, Mask):
            value = Mask(memo[node.x.id], mapping.get(node.row_axis, node.row_axis), mapping.get(node.col_axis, node.col_axis),
                         node.row_map, node.col_map, node.window)
        elif isinstance(node, Concat):
            value = Concat(mapping.get(node.axis, node.axis), tuple((mapping.get(a, a), memo[x.id]) for a, x in node.parts))
        elif isinstance(node, Restrict):
            value = Restrict(memo[node.x.id], mapping.get(node.axis, node.axis), mapping.get(node.part, node.part), node.offset)
        else:
            value = rebuild(node, [memo[c.id] for c in children(node)])
        memo[node.id] = value
    return memo[root.id]


# ----------------------------------------------------------------------------------------------- canonical form
def _key_str(k):
    return repr(k)


def canon(roots):
    """canonical form of one root or a list of roots (shared DAG preserved via hash-consing)"""
    single = isinstance(roots, Expr)
    if single:
        roots = [roots]
    cons = {}          # struct key -> node
    memo = {}          # old id -> canonical node

    def intern(n):
        k = struct_key(n)
        if k in cons:
            return cons[k]
        cons[k] = n
        return n

    def rec(x):
        if x.id in memo:
            return memo[x.id]
        if isinstance(x, (Tensor, Const)):
            r = intern(x)
        elif isinstance(x, Binary):
            a, b = rec(x.a), rec(x.b)
            if x.op == "sub":
                r = rec(Binary("add", a, Unary("neg", b)))
            elif x.op == "div":
                r = rec(Binary("mul", a, Unary("inv", b)))
            elif x.op == "eq":                     # commutative: operands in a canonical order
                p, q = sorted((a, b), key=lambda n: repr(struct_key(n)))
                r = intern(Binary("eq", p, q))
            elif x.op == "mul":
                fs = []
                for f in mul_factors(Binary("mul", a, b)):
                    fs.append(rec(f) if f.id not in memo and not _is_canon_leaf(f, cons) else memo.get(f.id, f))
                r = _build_mul(fs, intern)
            else:   # add
                ts = []
                for t in add_terms(Binary("add", a, b)):
                    ts.append(rec(t) if t.id not in memo and not _is_canon_leaf(t, cons) else memo.get(t.id, t))
                r = _build_add(ts, intern)
        elif isinstance(x, Unary):
            c = rec(x.x)
            r = _fold_unary(x.fn, c, intern)
        elif isinstance(x, Reduce):
            c = rec(x.x)
            r = intern(Reduce(x.op, x.axis, c))
        elif isinstance(x, Mask):
            c = rec(x.x)
            r = intern(Mask(c, x.row_axis, x.col_axis, x.row_map, x.col_map, x.window))
        elif isinstance(x, (Concat, Restrict, Cast)):
            r = intern(rebuild(x, [rec(c) for c in children(x)]))
        else:
            raise TypeError(x)
        memo[x.id] = r
        return r

    out = [rec(r) for r in roots]
    return out[0] if single else out


def _is_canon_leaf(n, cons):
    return cons.get(struct_key(n)) is n


def _fold_unary(fn, c, intern):
    if isinstance(c, Const):
        v = c.value
        table = dict(exp=math.exp, exp2=lambda t: 2.0 ** t, log=math.log, log2=math.log2, sqrt=math.sqrt,
                     rsqrt=lambda t: 1.0 / math.sqrt(t), inv=lambda t: 1.0 / t, neg=lambda t: -t,
                     sigmoid=lambda t: 1.0 / (1.0 + math.exp(-t)), silu=lambda t: t / (1.0 + math.exp(-t)), tanh=math.tanh,
                     relu=lambda t: max(t, 0.0), erf=math.erf, cos=math.cos, sin=math.sin)
        try:
            return intern(Const(table[fn](v)))
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    if fn == "neg" and isinstance(c, Unary) and c.fn == "neg":
        return c.x
    if fn == "inv" and isinstance(c, Unary) and c.fn == "inv":
        return c.x
    return intern(Unary(fn, c))


def _build_mul(fs, intern):
    flat = []
    for f in fs:
        flat += mul_factors(f)
    cval = 1.0
    rest = []
    for f in flat:
        if isinstance(f, Const):
            cval *= f.value
        else:
            rest.append(f)
    if cval == 0.0:
        return intern(Const(0.0))
    rest.sort(key=lambda n: _key_str(struct_key(n)))
    if cval != 1.0:
        rest = [intern(Const(cval))] + rest
    if not rest:
        return intern(Const(1.0))
    out = rest[0]
    for f in rest[1:]:
        out = intern(Binary("mul", out, f))
    return out


def _build_add(ts, intern):
    flat = []
    for t in ts:
        flat += add_terms(t)
    cval = 0.0
    rest = []
    for t in flat:
        if isinstance(t, Const):
            cval += t.value
        else:
            rest.append(t)
    rest.sort(key=lambda n: _key_str(struct_key(n)))
    if cval != 0.0:
        rest = [intern(Const(cval))] + rest
    if not rest:
        return intern(Const(0.0))
    out = rest[0]
    for t in rest[1:]:
        out = intern(Binary("add", out, t))
    return out


def describe(e, depth=6):
    """short human-readable form"""
    if depth == 0:
        return "…"
    if isinstance(e, Tensor):
        return e.name
    if isinstance(e, Const):
        return f"{e.value:g}"
    if isinstance(e, Binary):
        sym = dict(add="+", sub="-", mul="*", div="/", eq="==")[e.op]
        return f"({describe(e.a, depth - 1)}{sym}{describe(e.b, depth - 1)})"
    if isinstance(e, Unary):
        return f"{e.fn}({describe(e.x, depth - 1)})"
    if isinstance(e, Reduce):
        return f"{e.op}_{e.axis}({describe(e.x, depth - 1)})"
    if isinstance(e, Concat):
        return f"concat_{e.axis}({', '.join(describe(x, depth - 1) for _, x in e.parts)})"
    if isinstance(e, Restrict):
        return f"restrict_{e.axis}:{e.part}({describe(e.x, depth - 1)})"
    return f"mask({describe(e.x, depth - 1)})"


# ----------------------------------------------------------------------------------------------- serialization
def to_json(roots):
    """JSON-able description of a list of roots (shared nodes kept shared)"""
    nodes = []
    index = {}
    for n in walk(roots):
        if isinstance(n, Tensor):
            d = dict(k="T", name=n.name, axes=list(n.axes))
        elif isinstance(n, Const):
            d = dict(k="C", v=n.value)
        elif isinstance(n, Binary):
            d = dict(k="B", op=n.op, a=index[n.a.id], b=index[n.b.id])
        elif isinstance(n, Unary):
            d = dict(k="U", fn=n.fn, x=index[n.x.id])
        elif isinstance(n, Cast):
            d = dict(k="CAST", src=n.src_dtype, dst=n.dst_dtype, x=index[n.x.id])
        elif isinstance(n, Reduce):
            d = dict(k="R", op=n.op, axis=n.axis, x=index[n.x.id])
        elif isinstance(n, Concat):
            d = dict(k="CAT", axis=n.axis, parts=[(a, index[x.id]) for a, x in n.parts])
        elif isinstance(n, Restrict):
            d = dict(k="AT", axis=n.axis, part=n.part, offset=n.offset, x=index[n.x.id])
        else:
            d = dict(k="M", x=index[n.x.id], row=n.row_axis, col=n.col_axis, rm=list(n.row_map), cm=list(n.col_map), w=n.window)
        index[n.id] = len(nodes)
        nodes.append(d)
    return dict(nodes=nodes, roots=[index[r.id] for r in roots])


def from_json(d):
    built = []
    for n in d["nodes"]:
        k = n["k"]
        if k == "T":
            e = Tensor(n["name"], n["axes"])
        elif k == "C":
            e = Const(n["v"])
        elif k == "B":
            e = Binary(n["op"], built[n["a"]], built[n["b"]])
        elif k == "U":
            e = Unary(n["fn"], built[n["x"]])
        elif k == "CAST":
            e = Cast(built[n["x"]], n["src"], n["dst"])
        elif k == "R":
            e = Reduce(n["op"], n["axis"], built[n["x"]])
        elif k == "CAT":
            e = Concat(n["axis"], tuple((a, built[x]) for a, x in n["parts"]))
        elif k == "AT":
            e = Restrict(built[n["x"]], n["axis"], n["part"], n["offset"])
        elif k == "M":
            e = Mask(built[n["x"]], n["row"], n["col"], tuple(n["rm"]), tuple(n["cm"]), n["w"])
        else:
            raise ValueError(f"unknown expression node {k}")
        built.append(e)
    return [built[i] for i in d["roots"]]
