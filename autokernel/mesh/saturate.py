"""Graph-level rewrites (PLAN_redesign §4.3-4.4): bounded multilinear regions of the stored op expressions.

A region is the multilinear part of the graph between nonlinear op outputs. An op whose expression is a sum of
products of its inputs (einsum, concat / restrict, add / sub / scale, a product of tensors) is inlined into its
consumers of the same phase. Every other op output (normalizations, activations, attention, index ops), every
graph input, parameter and state tensor, and every value read across phases is a leaf of the regions that read it;
nonlinear atoms are never inlined, so their arguments are regions of their own.

Every graph tensor has one class, and every op keeps its own expression as a node of it (the declared cut, named
after the op). A region adds, as further nodes of the same classes:

  R1  every binary contraction of every connected factor subset that sums an axis (search/space.MAX_REGION_FACTORS, and the
      intermediate size bound search/space.MAX_INTERMEDIATE_RATIO x the region's largest factor);
  R2  direct sums: a contraction over a Concat axis splits into its components (mesh/egraph.direct_sum);
  R3  distribution over a static sum (mesh/egraph.distribute_static).

A region without a contraction (an elementwise op's own expression: a modulation, a gate, a rotary embedding) keeps
its declared cut only: its other cuts compute the same elementwise function through other intermediates (EGraph.expand).
Likewise inside a contraction, a factor subset that sums no axis (an elementwise product such as dXn * rstd under the
RMSNorm gain gradient sum_{b,s} dXn X rstd) is not a class of its own: it is available inside any window containing
its consumer, so R1 cuts only at subsets that contract (EGraph._r1).

R4 (a static class kept resident) is chosen by the extraction (mesh/extract.py).

An attention op (recognized from its expression, mesh/classify._attention_expression) is one coupled op whose
operand slots are chosen here (§4.4): for every score term, every split of its inlined factors into a query side
and a key side (the key side holds every factor over the key axis), and for its value, every key-side factor subset
whose remaining factors are applied after the attention (value pull-out: O = sum Att(P, V_k) U). A pulled-out
attention output is a class of its own; the consumers of O see the pulled-out factors in their regions, so R1 can
contract them with what follows (e.g. MLA: W_UV Wo, static, resident). Nothing here depends on a particular model.
"""
from __future__ import annotations

from dataclasses import replace as replace_record
import hashlib
import itertools
import math

from autokernel.kernel.expr import (Cast, Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, add_chain, add_terms,
                                   axes_of, canon, children, inv, log, mul_chain, mul_factors, rebuild, replace, rmax, rsum,
                                   tanh, walk)
from autokernel.mesh.egraph import (EClass, ENode, _rename_free, _rename_free_many, direct_sum, distribute_static,
                                    is_static, to_sp)
from autokernel.mesh.ir import DTYPE_BYTES
from autokernel.search.space import MAX_INTERMEDIATE_RATIO, MAX_REGION_FACTORS

_LINEAR_UNARY = ("neg",)
NARROW = ("bf16", "fp16")         # storage narrower than the fp32 computation: storing such a value rounds it


def _exact(root):
    """Data movement only -- reads, concatenations, restrictions, negation -- exact in any dtype."""
    return all(isinstance(n, (Tensor, Concat, Restrict)) or (isinstance(n, Unary) and n.fn == "neg") for n in walk(root))


def multilinear(root):
    """A sum of products of tensor reads (and constants): no nonlinear node anywhere."""
    for node in walk(root):
        if isinstance(node, Binary) and node.op not in ("add", "sub", "mul"):
            return False
        if isinstance(node, Unary) and node.fn not in _LINEAR_UNARY:
            return False
        if isinstance(node, Reduce) and node.op != "sum":
            return False
        if isinstance(node, (Mask, Cast)):
            return False
    return True


def _digest(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


class EGraph:
    """Classes, nodes and the declared cuts of one graph's bounded regions (see the module docstring)."""

    def __init__(self, g):
        self.g = g
        self.sizes = {a: ax.size for a, ax in g.axes.items() if not ax.parts}
        self.axis_origins = {}
        self.classes, self.nodes, self.roots = {}, {}, {}
        self.phase, self.phases, self.templates = "fwd", {}, {}
        self.statistics = set()
        self._class_phases = {}
        self._by_sig = {}
        self._node_keys = {}
        self._expanded = set()
        self._vals = {}
        self._tensor_maps = {}             # graph tensor -> {tensor storage axis: class storage axis}
        self._pullouts = {}                # class -> [expression in the class's storage naming]
        self._tensor_numbers = {name: i for i, name in enumerate(g.tensors)}
        self._sig_memo, self._axes_cache = {}, {}
        self._sig_memo_chains = {}
        self._node_chain_keys = {}         # node key with reduction runs order-free -> the node first made for it
        self._serial = itertools.count()
        self.new_axes = {}                 # axes a rule introduces (R2 merge: the direct sum and its components)

    # ------------------------------------------------------------------------------------------ identities
    def _signature(self, root, chains=False):
        """Names-free digest of an expression: bound axes by binder distance, free axes by name, commutative
        products and sums order-free; graph tensors by number, classes by name.  chains: a run of directly nested
        reductions of one commutative operator (sum, max) is also order-free -- the least digest over the orders of
        its axes (runs of at most 4 axes; a longer run keeps its order)."""
        memo, cache = (self._sig_memo_chains if chains else self._sig_memo), self._axes_cache

        def rec(node, bound, depth):
            fa = axes_of(node, cache)
            rel = tuple(sorted((a, depth - bound[a]) for a in fa if a in bound))
            key = (node.id, rel)
            hit = memo.get(key)
            if hit is not None:
                return hit

            def axis(a):
                return f"b{depth - bound[a]}" if a in bound else f"f:{a}"

            def scoped(a, child):
                return rec(child, {**bound, a: depth + 1}, depth + 1)

            if isinstance(node, Tensor):
                if node.name in self._tensor_numbers:
                    s = _digest("T", self._tensor_numbers[node.name], *map(axis, node.axes))
                else:
                    s = _digest("K", node.name, *map(axis, node.axes))
            elif isinstance(node, Const):
                s = _digest("C", repr(node.value))
            elif isinstance(node, Reduce) and chains and node.op in ("sum", "max") \
                    and isinstance(node.x, Reduce) and node.x.op == node.op:
                run, body = [], node
                while isinstance(body, Reduce) and body.op == node.op:
                    run.append(body.axis)
                    body = body.x
                orders = itertools.permutations(run) if len(run) <= 4 else (tuple(run),)
                s = None
                for order in orders:
                    inner = {**bound, **{a: depth + 1 + i for i, a in enumerate(order)}}
                    digest = rec(body, inner, depth + len(order))
                    for a in reversed(order):
                        digest = _digest("R", node.op, self.sizes[a], digest)
                    s = digest if s is None or digest < s else s
            elif isinstance(node, Reduce):
                s = _digest("R", node.op, self.sizes[node.axis], scoped(node.axis, node.x))
            elif isinstance(node, Binary) and node.op in ("mul", "add"):
                terms = _flatten(node, node.op)
                s = _digest("B", node.op, *sorted(rec(x, bound, depth) for x in terms))
            elif isinstance(node, Binary):
                s = _digest("B", node.op, rec(node.a, bound, depth), rec(node.b, bound, depth))
            elif isinstance(node, Cast):
                s = _digest("CAST", node.src_dtype, node.dst_dtype, rec(node.x, bound, depth))
            elif isinstance(node, Unary):
                s = _digest("U", node.fn, rec(node.x, bound, depth))
            elif isinstance(node, Mask):
                s = _digest("M", axis(node.row_axis), axis(node.col_axis), node.row_map, node.col_map, node.window,
                            rec(node.x, bound, depth))
            elif isinstance(node, Concat):
                s = _digest("CAT", axis(node.axis), *((self.sizes[a], scoped(a, x)) for a, x in node.parts))
            elif isinstance(node, Restrict):
                part = (None, 0) if node.part is None else (axis(node.part), self.sizes[node.part])
                s = _digest("AT", *part, self.sizes[node.axis], node.offset, scoped(node.axis, node.x))
            else:
                raise TypeError(type(node))
            memo[key] = s
            return s

        return rec(root, {}, 0)

    def _origin(self, a):
        while a in self.axis_origins:
            a = self.axis_origins[a]
        return a

    def _record_axes(self, sizes, origins):
        self.sizes.update(sizes)
        for a, b in origins.items():
            if a != b:
                self.axis_origins[a] = self._origin(b)

    def _storage_names(self, free):
        """Class storage names for a region's free axes: a renamed axis takes its origin's name when unambiguous."""
        names, used = {}, set()
        for a in free:
            o = self._origin(a)
            if o != a and o not in used and o not in free:
                names[a] = o
            else:
                names[a] = a
            used.add(names[a])
        return names

    def _class(self, reference, axes, dtype, name=None):
        """The class of a value (its reference expression, free axes `axes` in storage order); `name` for a leaf
        graph tensor, which is its own class."""
        static = is_static(self.g, reference)
        key = ("static" if static else self.phase, dtype, self._signature(reference))
        found = self._by_sig.get(key)
        if found is not None:
            return found
        if name is None:
            # creation order first: canonical forms (kernel/expr.canon) order commutative operands by name, and a
            # content hash alone would order a layer's operands differently from an isomorphic layer's, which
            # subgraph clustering (search/repeated.py) binds port by port
            name = f"E_{len(self.classes):06d}_" + hashlib.sha256(repr(key).encode()).hexdigest()[:10]
            if name in self.g.tensors:
                raise ValueError(f"class name collides with graph tensor {name}")
        if name not in self.classes:
            self.classes[name] = EClass(name, tuple(axes), dtype, reference, static)
            self._class_phases[name] = self.phase
            self._by_sig[key] = name
        return name

    def _alias(self, reference, dtype, name):
        """Register another reference expression of an existing class (an equality found by a rule)."""
        static = self.classes[name].static
        key = ("static" if static else self.phase, dtype, self._signature(reference))
        self._by_sig.setdefault(key, name)

    def _inner(self, dtype):
        """The dtype of a class a rewrite introduces inside a region whose declared result is `dtype`.  Under numeric
        semantics v1 a rewrite adds no rounding: an introduced intermediate keeps the fp32 computation's precision."""
        return "fp32" if self.g.numerics_version and dtype in NARROW else dtype

    def _rounds(self, t, root):
        """Under numeric semantics v1, whether storing graph tensor t (expression `root`) is a declared rounding point:
        an arithmetic value stored narrower than fp32.  A rewrite never removes or moves such a point, so a region does
        not inline across it."""
        return bool(self.g.numerics_version) and self.g.tensors[t].dtype in NARROW and not _exact(root)

    def _movement_dtype(self, expr, dtype):
        """An exact data movement of values of one dtype is stored in that dtype (no rounding either way)."""
        dtypes = {self.classes[n.name].dtype if n.name in self.classes else self.g.tensors[n.name].dtype
                  for n in walk(expr) if isinstance(n, Tensor) and (n.name in self.classes or n.name in self.g.tensors)}
        return dtypes.pop() if len(dtypes) == 1 else dtype

    def _node(self, out, root, stats=(), template=None):
        """A node of class `out` (its root in the class's storage naming); duplicates are merged."""
        # one hash-consing for the root and its statistics: their common subexpressions (an attention's scores and
        # normalizer under both the output and its lse) stay shared, as in the specification
        root, *values = canon([root, *(v for _, v in stats)])
        stats = tuple((c, v) for (c, _), v in zip(stats, values))
        used = [n.name for n in walk([root, *(v for _, v in stats)]) if isinstance(n, Tensor) and n.name in self.classes]
        inputs = tuple(dict.fromkeys(used))
        if out in inputs or any(c in inputs for c, _ in stats):
            return None                    # an identity (a view of its own class) defines nothing
        if axes_of(root) != set(self.classes[out].axes):
            raise ValueError(f"node of {out}: free axes {sorted(axes_of(root))} != {self.classes[out].axes}")
        key = (out, inputs, self._signature(root), tuple((c, self._signature(v)) for c, v in stats))
        # a node that differs from an existing one only in the order of a run of nested sums / maxes computes the same
        # value from the same classes: the first one made (a declared operation before any rewrite) stands for both
        chain_key = (out, inputs, self._signature(root, chains=True),
                     tuple((c, self._signature(v, chains=True)) for c, v in stats))
        hit = self._node_keys.get(key) or self._node_chain_keys.get(chain_key)
        if hit is not None:
            if template is not None:
                self.templates.setdefault(hit, template)
            return hit
        name = "N_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        self.nodes[name] = ENode(name, out, inputs, root, stats)
        self.phases[name] = self.phase
        self.classes[out].nodes.append(name)
        self._node_keys[key] = name
        self._node_chain_keys[chain_key] = name
        if template is not None:
            self.templates[name] = template
        return name

    # ------------------------------------------------------------------------------------------ tensors
    def tensor_class(self, t):
        """The class of graph tensor t: set when its producer was processed, else a leaf (input, parameter, state,
        or an op without an expression)."""
        if t not in self.roots:
            axes = _leaf_axes(self.g, t)
            self.roots[t] = self._class(Tensor(t, axes), axes, self.g.tensors[t].dtype, name=t)
            self._tensor_maps[t] = {a: a for a in axes}
        return self.roots[t]

    def tensor_read(self, t, axes):
        """Read graph tensor t (axes positional to its storage) as a class read."""
        cls = self.tensor_class(t)
        storage = _leaf_axes(self.g, t)
        view = dict(zip((self._tensor_maps[t][a] for a in storage), axes))
        return Tensor(cls, tuple(view[a] for a in self.classes[cls].axes))

    def _bind(self, t, cls, names):
        """t's storage axes `names` (its producer's view) are the class's axes of the same names."""
        storage = _leaf_axes(self.g, t)
        if set(names) != set(self.classes[cls].axes):
            raise ValueError(f"{t}: class axes {self.classes[cls].axes} differ from its value's {names}")
        self.roots[t] = cls
        self._tensor_maps[t] = dict(zip(storage, names))

    def value(self, t, axes):
        """t read with `axes` inside a region of the current phase: its producer's inlined expression when that
        producer is multilinear in this phase, else the tensor itself (a leaf)."""
        v = self._vals.get((self.phase, t))
        if v is None:
            return Tensor(t, tuple(axes))
        expr, names = v
        return _rename_free(expr, dict(zip(names, axes)), self.sizes, self.axis_origins, f"v{next(self._serial)}")

    def inline(self, root):
        reads = {n.id: self.value(n.name, n.axes) for n in walk(root)
                 if isinstance(n, Tensor) and n.name in self.g.tensors and (self.phase, n.name) in self._vals}
        return replace(root, reads)

    def class_reads(self, root):
        """Replace graph tensor reads by class reads (a declared cut)."""
        reads = {n.id: self.tensor_read(n.name, n.axes) for n in walk(root)
                 if isinstance(n, Tensor) and n.name in self.g.tensors}
        return replace(root, reads)

    # ------------------------------------------------------------------------------------------ regions
    def region(self, expr, dtype, free=None, cuts=True):
        """(class, read) of a multilinear expression; adds its R1-R3 nodes once per (class, expression).  cuts=False:
        the expression as one node of the class (a hoisted loop invariant, EGraph._hoisted)."""
        if isinstance(expr, Tensor):
            if expr.name in self.g.tensors:
                return self.tensor_read(expr.name, expr.axes)
            return expr
        if self.g.numerics_version and _exact(expr):
            dtype = self._movement_dtype(expr, dtype)
        cache = {}
        free = free or [a for a in self.sizes if a in axes_of(expr, cache)]
        names = self._storage_names(free)
        storage = tuple(names[a] for a in free)
        reference = _rename_free(expr, names, self.sizes, self.axis_origins, f"s{next(self._serial)}")
        cls = self._class(reference, storage, dtype)
        inverse = {b: a for a, b in names.items()}
        read = Tensor(cls, tuple(inverse[b] for b in self.classes[cls].axes))
        if cuts:
            self.expand(cls, names, expr, dtype)
        elif not self.classes[cls].nodes:
            leaves = {n.id: self.region(n, dtype) for n in walk(expr) if isinstance(n, Tensor)}
            self._node(cls, self._to_storage(cls, names, replace(expr, leaves)))
        return read

    def expand(self, cls, names, expr, dtype):
        """Nodes of `cls` from one of its expressions (region naming, `names`: region -> storage names).  A
        contraction-free expression of a class that already has a node (an elementwise op's declared cut) adds one
        other cut only, the one hoisting its loop invariants (EGraph._hoisted): R1-R3 choose how contractions are
        formed; without one, the other cuts compute the same elementwise function through full-size intermediates,
        and the declared node fuses with its neighbours in any window.  (Such an expression inlined into a
        contraction's region -- a rotary embedding into the attention scores, a modulation into a projection -- is cut
        there.)"""
        if self.classes[cls].nodes and not any(isinstance(n, Reduce) for n in walk(expr)):
            hoisted = self._hoisted(expr, dtype)
            if hoisted is not None:
                self._node(cls, self._to_storage(cls, names, hoisted))
            return
        key = (cls, self._signature(expr))
        if key in self._expanded:
            return
        self._expanded.add(key)
        alternatives = [expr]
        ns = f"sum{next(self._serial)}"
        for alternative in (direct_sum(self.g, expr, self.sizes, self.axis_origins, ns),
                            distribute_static(self.g, expr)):
            if self._signature(alternative) != key[1]:
                alternatives.append(alternative)
        for alternative in alternatives:
            self._cuts(cls, names, alternative, dtype)

    def _hoisted(self, expr, dtype):
        """A contraction-free expression with its loop invariants -- the operations over fewer axes than the expression
        (Wan's adaLN factor 1 + table + timestep projection, over the features only) -- read from classes of their own,
        the rest one node over class reads; None when nothing is hoisted.  The invariant terms of a sum (factors of a
        product) are hoisted as one sum (product), so every association of the expression gives the same node."""
        cache = {}
        full = axes_of(expr, cache)
        hoisted = []

        def invariant(n):
            return axes_of(n, cache) < full and any(isinstance(x, Tensor) for x in walk(n))

        def hoist(n):
            hoisted.append(n)
            return self.region(n, dtype, cuts=False)

        def rec(n):
            if isinstance(n, Tensor):
                return self.region(n, dtype)
            if isinstance(n, Const):
                return n
            if invariant(n):
                return hoist(n)
            if isinstance(n, Binary) and n.op in ("add", "mul"):
                parts = _flatten(n, n.op)
                inv = [p for p in parts if axes_of(p, cache) < full]
                rest = [rec(p) for p in parts if not axes_of(p, cache) < full]
                chain = add_chain if n.op == "add" else mul_chain
                if any(isinstance(x, Tensor) for p in inv for x in walk(p)):
                    rest.append(hoist(chain(inv)))
                else:
                    rest.extend(inv)
                return chain(rest)
            return rebuild(n, [rec(c) for c in children(n)])

        out = rec(expr)
        return out if hoisted else None

    def _to_storage(self, cls, names, root):
        return _rename_free(root, {a: b for a, b in names.items() if a != b}, self.sizes, self.axis_origins,
                            f"n{next(self._serial)}")

    def _cuts(self, cls, names, expr, dtype):
        root = canon(expr)
        if isinstance(root, Binary) and root.op == "add":
            # (a constant term stays in the node's expression: it is not a tensor -- DiT's modulate, x (1 + scale))
            reads = [term if isinstance(term, Const) else self.region(term, dtype) for term in add_terms(root)]
            self._node(cls, self._to_storage(cls, names, add_chain(reads)))
            return
        sp = to_sp(root, self.sizes, f"r{next(self._serial)}")
        self._record_axes(sp.sizes, sp.origins)
        scale = math.prod(f.value for f in sp.factors if isinstance(f, Const))
        factors = [f for f in sp.factors if not isinstance(f, Const)]
        for i, f in enumerate(factors):
            for pulled in self._pulled(f):
                rest = factors[:i] + factors[i + 1:]
                alternative = mul_chain([*([Const(scale)] if scale != 1.0 else []), *rest, pulled])
                for axis in reversed(sp.bound):
                    alternative = Reduce("sum", axis, alternative)
                self.expand(cls, names, alternative, dtype)
        if not factors:
            return
        if len(factors) == 1 and not sp.bound:
            f = factors[0]
            if isinstance(f, Tensor):
                body = self.region(f, dtype)
            else:
                body = rebuild(f, [self.region(x, dtype) for x in children(f)])
            root = body if scale == 1.0 else Const(scale) * body
            self._node(cls, self._to_storage(cls, names, root))
            return
        self._r1(cls, names, factors, sp.bound, scale, dtype, axes_of(root))

    def _pulled(self, factor):
        """Pulled-out forms of a factor that reads an attention output (see the module docstring)."""
        if not isinstance(factor, Tensor) or factor.name not in self.g.tensors:
            return []
        cls = self.roots.get(factor.name)
        if cls is None or self._class_phases.get(cls) != self.phase:
            return []
        out = []
        for expr in self._pullouts.get(cls, ()):
            view = dict(zip(self.classes[cls].axes, self.tensor_read(factor.name, factor.axes).axes))
            out.append(_rename_free(expr, view, self.sizes, self.axis_origins, f"p{next(self._serial)}"))
        return out

    def _factor_read(self, f, dtype):
        if isinstance(f, Tensor):
            return self.region(f, dtype)
        return self.region(f, dtype)

    def _subset(self, factors, contracted, dtype):
        expr = mul_chain(list(factors))
        for axis in contracted:
            expr = Reduce("sum", axis, expr)
        return expr

    def _bytes(self, axes, dtype):
        return math.prod(self.sizes[a] for a in axes) * DTYPE_BYTES[dtype]

    def _r1(self, cls, names, factors, bound, scale, dtype, final):
        """R1: every binary contraction of every connected factor subset that sums an axis (an elementwise sub-product
        is no cut: see the module docstring); where no binary split is left, the product as one node."""
        n = len(factors)
        full = (1 << n) - 1
        cache = {}
        axes = [axes_of(f, cache) for f in factors]
        reads = [self._factor_read(f, dtype) for f in factors]

        def contracted_of(mask):
            present = set().union(*(axes[i] for i in range(n) if mask & (1 << i)))
            external = set().union(*(axes[i] for i in range(n) if not mask & (1 << i)))
            return present, [a for a in bound if a in present and a not in external and a not in final]

        def top(root):
            return root if scale == 1.0 else Const(scale) * root

        if n > MAX_REGION_FACTORS:
            root = mul_chain(reads)
            for axis in bound:
                root = Reduce("sum", axis, root)
            self._node(cls, self._to_storage(cls, names, top(root)))
            return
        largest = max(self._bytes(ax, dtype) for ax in axes)

        bound_set = set(bound)

        def connected(ids):
            return _connected(axes, list(ids), bound_set)

        table = {1 << i: reads[i] for i in range(n)}
        elementwise = False
        for count in range(2, n + 1):
            for ids in itertools.combinations(range(n), count):
                mask = sum(1 << i for i in ids)
                if mask != full and not connected(ids):
                    continue
                present, contracted = contracted_of(mask)
                if mask != full and not contracted:
                    elementwise = True
                    continue
                free = present - set(contracted)
                if mask != full and self._bytes(free, dtype) > largest * MAX_INTERMEDIATE_RATIO:
                    continue
                if mask == full:
                    target, target_names = cls, names
                else:
                    order = [a for a in self.sizes if a in free]
                    target_names = self._storage_names(order)
                    reference = _rename_free(self._subset([factors[i] for i in ids], contracted, dtype), target_names,
                                             self.sizes, self.axis_origins, f"s{next(self._serial)}")
                    target = self._class(reference, tuple(target_names[a] for a in order), dtype)
                made = False
                left = (mask - 1) & mask
                while left:
                    right = mask ^ left
                    if left & (1 << ids[0]) and left in table and right in table:
                        a, b = table[left], table[right]
                        root = a * b
                        inner = set(a.axes) | set(b.axes)
                        for axis in contracted:
                            if axis in inner:
                                root = Reduce("sum", axis, root)
                        if mask == full:
                            root = top(root)
                        self._node(target, self._to_storage(target, target_names, root))
                        made = True
                    left = (left - 1) & mask
                if made:
                    inverse = {v: k for k, v in target_names.items()}
                    table[mask] = Tensor(target, tuple(inverse[x] for x in self.classes[target].axes))
        if elementwise and full not in table:
            root = mul_chain(reads)
            for axis in bound:
                root = Reduce("sum", axis, root)
            self._node(cls, self._to_storage(cls, names, top(root)))

    # ------------------------------------------------------------------------------------------ ops
    def op(self, op):
        """Add one op: its outputs' classes, its declared cut, and (rewrites on) its region / operand choices."""
        g = self.g
        self.phase = op.phase
        main = [t for t in op.outputs if t in op.roots and t not in op.stats]
        if not main:
            # an op whose outputs are all statistics (a log-sum-exp over the vocabulary): the first is the node's output
            main = [t for t in op.outputs if t in op.roots]
            if not main:
                return
        if not op.stats and len(main) == 1 and multilinear(op.roots[main[0]]):
            t = main[0]
            names = _leaf_axes(g, t, op)
            expr = self.inline(op.roots[t])
            if not self._rounds(t, op.roots[t]):
                self._vals[(self.phase, t)] = (expr, names)
            free = list(names)
            mapping = self._storage_names(free)
            reference = _rename_free(expr, mapping, self.sizes, self.axis_origins, f"s{next(self._serial)}")
            cls = self._class(reference, tuple(mapping[a] for a in free), g.tensors[t].dtype)
            self._bind(t, cls, tuple(mapping[a] for a in free))
            # the declared cut first: it keeps the op's name
            declared = self._to_storage(cls, mapping, self.class_reads(op.roots[t]))
            self._node(cls, declared, template=self._template(op))
            self.expand(cls, mapping, expr, self._inner(g.tensors[t].dtype))
            return
        # a nonlinear op: its outputs are leaves of the regions that read them
        outputs = {}
        for t in op.outputs:
            if t not in op.roots:
                continue
            names = _leaf_axes(g, t, op)
            cls = self._class(op.roots[t], names, g.tensors[t].dtype)
            self._bind(t, cls, names)
            outputs[t] = cls
            if t in op.stats:
                self.statistics.add(cls)
        first, *rest = main
        roots = {t: self.class_reads(op.roots[t]) for t in outputs}
        stats = [(outputs[t], roots[t]) for t in dict.fromkeys((*rest, *op.stats)) if t in outputs and t != first]
        self._node(outputs[first], roots[first], stats, template=self._template(op))
        self._attention_slots(op, outputs)

    def _template(self, op):
        """The op record with its inputs named by their classes (extract keeps a library operand order)."""
        return replace_record(op, inputs=tuple(self.tensor_class(t) for t in op.inputs))

    # ------------------------------------------------------------------------------------------ attention
    def _view_names(self, t, op):
        """op's view names of t -> the class storage names"""
        return {v: self._tensor_maps[t][s] for v, s in zip(_leaf_axes(self.g, t, op), _leaf_axes(self.g, t))}

    def _attention_slots(self, op, outputs):
        from autokernel.mesh.classify import _attention_expression
        roots = dict(zip(op.roots, canon(list(op.roots.values()))))
        form = _attention_expression(op, roots)
        if form is None:
            return
        parts, value, kaxis, norm, bias, scale, cap, mask = form
        out_t = next(t for t in op.outputs if t in op.roots and t not in op.stats)
        stat_t = next((t for t in op.stats if t in outputs), None)
        dtype = self.g.tensors[out_t].dtype
        inner = self._inner(dtype)
        out_cls, out_names = outputs[out_t], self._view_names(out_t, op)
        # the inlined score (one sum over every score part) and its direct-sum terms
        dots = add_chain([Reduce("sum", axis, self.inline(q) * self.inline(k)) for q, k, axis in parts])
        dots = canon(direct_sum(self.g, canon(dots), self.sizes, self.axis_origins, f"att{next(self._serial)}"))
        term_choices = []
        for term in add_terms(dots):
            choices = self._score_cuts(term, kaxis, inner)
            if not choices:
                return
            term_choices.append(choices)
        for kv_read, pulled in self._value_cuts(self.inline(value), kaxis, inner):
            if pulled is None:
                target, names, ref_target = out_cls, out_names, None
            else:
                u_expr, shared = pulled
                ref_o, _ = _attention_root(dots, kv_read, kaxis, norm, bias, scale, cap, mask)
                free = [a for a in self.sizes if a in axes_of(ref_o)]
                names = self._storage_names(free)
                reference = _rename_free(ref_o, names, self.sizes, self.axis_origins, f"s{next(self._serial)}")
                target = self._class(reference, tuple(names[a] for a in free), inner)
                inverse = {b: a for a, b in names.items()}
                inner_read = Tensor(target, tuple(inverse[b] for b in self.classes[target].axes))
                # O = sum_shared Att(P, V_k) U: a node of O; the consumers of O see the pulled-out factors
                node = inner_read * self.region(u_expr, inner)
                expr = inner_read * u_expr
                for axis in shared:
                    node, expr = Reduce("sum", axis, node), Reduce("sum", axis, expr)
                if set(axes_of(node)) != set(out_names):
                    continue
                self._node(out_cls, self._to_storage(out_cls, out_names, node))
                expr = self._to_storage(out_cls, out_names, expr)
                self._alias(_reference(self, expr), dtype, out_cls)
                self._pullouts.setdefault(out_cls, []).append(expr)
            for score_terms in itertools.product(*term_choices):
                o_root, l_root = _attention_root(add_chain(list(score_terms)), kv_read, kaxis, norm, bias, scale, cap,
                                                 mask)
                if pulled is None and set(axes_of(o_root)) != set(out_names):
                    break
                stats = []
                if stat_t is not None and l_root is not None:
                    stat_names = self._view_names(stat_t, op)
                    stats = [(outputs[stat_t], self._to_storage(outputs[stat_t], stat_names, l_root))]
                self._node(target, self._to_storage(target, names, o_root), stats)

    def _score_cuts(self, term, kaxis, dtype):
        """Each split of one score term's factors into a query side and a key side, as sum_c Q[.., c] K[.., c]."""
        sp = to_sp(canon(term), self.sizes, f"q{next(self._serial)}")
        self._record_axes(sp.sizes, sp.origins)
        if any(isinstance(f, Const) for f in sp.factors) or len(sp.factors) > MAX_REGION_FACTORS:
            return []
        factors = list(sp.factors)
        n = len(factors)
        cache = {}
        axes = [axes_of(f, cache) for f in factors]
        keyed = {i for i in range(n) if kaxis in axes[i]}
        if not keyed or len(keyed) == n:
            return []
        largest = max(self._bytes(ax, dtype) for ax in axes)
        out = []
        for count in range(len(keyed), n):
            for ids in itertools.combinations(range(n), count):
                kside = set(ids)
                if not keyed <= kside:
                    continue
                qside = set(range(n)) - kside
                if not _connected(axes, sorted(kside), set(sp.bound)) or not _connected(axes, sorted(qside), set(sp.bound)):
                    continue
                kax = set().union(*(axes[i] for i in kside))
                qax = set().union(*(axes[i] for i in qside))
                shared = [a for a in sp.bound if a in kax and a in qax]
                if not shared:
                    continue
                reads = []
                for side in (qside, kside):
                    contracted = [a for a in sp.bound if a not in shared and any(a in axes[i] for i in side)]
                    free = set().union(*(axes[i] for i in side)) - set(contracted)
                    if len(side) > 1 and self._bytes(free, dtype) > largest * MAX_INTERMEDIATE_RATIO:
                        break
                    expr = mul_chain([factors[i] for i in sorted(side)])
                    for axis in contracted:
                        expr = Reduce("sum", axis, expr)
                    reads.append(self.region(expr, dtype))
                else:
                    term_root = reads[0] * reads[1]
                    for axis in shared:
                        term_root = Reduce("sum", axis, term_root)
                    out.append(term_root)
        return out

    def _value_cuts(self, value, kaxis, dtype):
        """(value read, pull-out) pairs: the whole value (pull-out None), and every key-side factor subset V_k with
        the rest U applied after the attention (pull-out (U expression, axes contracted between V_k and U))."""
        root = canon(value)
        out = [(self.region(root, dtype), None)]
        if isinstance(root, Tensor) or (isinstance(root, Binary) and root.op == "add"):
            return out
        sp = to_sp(root, self.sizes, f"v{next(self._serial)}")
        self._record_axes(sp.sizes, sp.origins)
        factors = list(sp.factors)
        if any(isinstance(f, Const) for f in factors) or len(factors) > MAX_REGION_FACTORS:
            return out
        n = len(factors)
        cache = {}
        axes = [axes_of(f, cache) for f in factors]
        keyed = {i for i in range(n) if kaxis in axes[i]}
        largest = max(self._bytes(ax, dtype) for ax in axes)
        for count in range(max(1, len(keyed)), n):
            for ids in itertools.combinations(range(n), count):
                kside = set(ids)
                if not keyed <= kside:
                    continue
                uside = set(range(n)) - kside
                if not _connected(axes, sorted(kside), set(sp.bound)) or not _connected(axes, sorted(uside), set(sp.bound)):
                    continue
                kax = set().union(*(axes[i] for i in kside))
                uax = set().union(*(axes[i] for i in uside))
                shared = [a for a in sp.bound if a in kax and a in uax]
                kv = mul_chain([factors[i] for i in sorted(kside)])
                for axis in sp.bound:
                    if axis in kax and axis not in uax:
                        kv = Reduce("sum", axis, kv)
                if self._bytes(axes_of(kv), dtype) > largest * MAX_INTERMEDIATE_RATIO:
                    continue
                u = mul_chain([factors[i] for i in sorted(uside)])
                for axis in sp.bound:
                    if axis in uax and axis not in kax:
                        u = Reduce("sum", axis, u)
                out.append((self.region(kv, dtype), (u, tuple(shared))))
        return out

    # ------------------------------------------------------------------------------------------ naming
    def gemm_storage(self):
        """Store each derived static class -- materialized once at load as its resident alternative -- in the order its
        per-step two-operand contractions read as a plain GEMM operand: the axes it contracts in the other operand's
        order, then its free axes in the output's order (runtime/lib.gemm_view reads that in place; any other order is
        re-laid out on every call).  A contraction whose output is static runs at load and does not count; the order
        most contractions read in place wins, the current one on a tie."""
        fixed = set(self.g.tensors) | set(self.roots.values())
        wants = {}
        for node in self.nodes.values():
            if self.classes[node.out].static or node.stats:
                continue
            root, bound = node.root, set()
            while isinstance(root, Reduce) and root.op == "sum":
                bound.add(root.axis)
                root = root.x
            reads = _flatten(root, "mul")
            if len(reads) != 2 or not all(isinstance(r, Tensor) for r in reads):
                continue
            for x, other in (reads, reads[::-1]):
                cls = self.classes.get(x.name)
                if cls is None or not cls.static or x.name in fixed or len(set(x.axes)) != len(x.axes):
                    continue
                k = [a for a in other.axes if a in bound and a in x.axes]
                n = [a for a in self.classes[node.out].axes if a in x.axes]
                if len(k) + len(n) != len(x.axes) or set(n) & set(other.axes):
                    continue                   # a batched product or an axis summed inside one operand: no GEMM
                storage = dict(zip(x.axes, cls.axes))
                wants.setdefault(x.name, []).append((tuple(storage[a] for a in k), tuple(storage[a] for a in n)))
        perm = {}
        for name, groups in wants.items():
            def served(order):
                return sum(order in (k + n, n + k) for k, n in groups)
            current = self.classes[name].axes
            best = max((k + n for k, n in groups), key=served)
            if served(best) > served(current):
                perm[name] = best
        if not perm:
            return
        prior = {name: self.classes[name].axes for name in perm}
        for name, order in perm.items():
            self.classes[name] = replace_record(self.classes[name], axes=order)
        # every read names the class's storage dims positionally: re-order the reads of the re-stored classes
        for key, node in list(self.nodes.items()):
            exprs = [node.root, *(v for _, v in node.stats)]
            reads = {}
            for n in walk(exprs):
                if isinstance(n, Tensor) and n.name in perm:
                    view = dict(zip(prior[n.name], n.axes))
                    reads[n.id] = Tensor(n.name, tuple(view[a] for a in perm[n.name]))
            if reads:
                root, *values = canon(replace(exprs, reads))
                self.nodes[key] = replace_record(node, root=root,
                                                 stats=tuple((c, v) for (c, _), v in zip(node.stats, values)))

    def merge_siblings(self):
        """R2, merge direction: contractions of one class X with distinct static classes W_1 .. W_n over the same axes of
        X are one contraction of X with the direct sum of the W_i, restricted: X W_1 | ... | X W_n = X [W_1 | ... | W_n]
        (PLAN_redesign 4.3).  The free axes every W_i has (same origin and size) stay outside the sum, so a mesh tiling
        can split them; the one other free axis of a W_i is its component of the sum (a point component when it has
        none).  The packed class P = X [W_1 | ... | W_n] gets that one node (its static operand a class of its own, a
        resident alternative), and each member class a node restricting P to its component.  Exact under any numeric
        semantics: each element is the same dot product, rounded once where its member rounds it."""
        from autokernel.mesh.ir import INNER, Axis
        from autokernel.search.space import MAX_WINDOW_OPS
        groups = {}
        for node in list(self.nodes.values()):
            if node.stats or self.classes[node.out].static:
                continue
            root, bound = node.root, []
            while isinstance(root, Reduce) and root.op == "sum":
                bound.append(root.axis)
                root = root.x
            factors = mul_factors(root) if bound else []
            if len(factors) != 2 or not all(isinstance(f, Tensor) and f.name in self.classes for f in factors):
                continue
            static = [f for f in factors if self.classes[f.name].static]
            if len(static) != 1:
                continue
            w = static[0]
            x = factors[1] if factors[0] is w else factors[0]
            if not set(bound) <= set(x.axes) & set(w.axes):
                continue
            contracted = tuple(sorted(x.axes.index(a) for a in bound))
            key = (self._class_phases[node.out], x.name, contracted, self.classes[node.out].dtype)
            members = groups.setdefault(key, {})
            members.setdefault(w.name, (node, x, w, tuple(bound)))
        for (phase, _, contracted, dtype), members in groups.items():
            members = list(members.values())
            if not 2 <= len(members) <= MAX_WINDOW_OPS or len({m[0].out for m in members}) != len(members):
                continue
            self._merge(phase, contracted, dtype, members, INNER, Axis)

    def _merge(self, phase, contracted, dtype, members, INNER, Axis):
        """One packed class for `members` (see merge_siblings).  The members' W free axes correspond to those of the
        member with the fewest (the shared axes): an axis of the same origin first, else the next one of the same
        extent in storage order; what is left of a member (at most one axis) is its component of the sum."""
        w_free = [[a for a in w.axes if a not in bound] for _, _, w, bound in members]
        ref = min(range(len(members)), key=lambda j: len(w_free[j]))
        shared = w_free[ref]
        maps, comps = [], []
        for free in w_free:
            m = {}
            for same_origin in (True, False):
                for a in shared:
                    if a in m:
                        continue
                    b = next((b for b in free if b not in m.values() and self.sizes[b] == self.sizes[a]
                              and (not same_origin or self._origin(b) == self._origin(a))), None)
                    if b is not None:
                        m[a] = b
            rest = [b for b in free if b not in m.values()]
            if len(m) != len(shared) or len(rest) > 1:
                return                         # no correspondence, or a component of more than one axis
            maps.append(m)
            comps.append(rest[0] if rest else None)
        # named by the structure of the sum (its components, the shared and the contracted axes): isomorphic layers'
        # packed classes have the same axes, so subgraph clustering (search/repeated.py) matches them
        _, x_ref, _, _ = members[ref]
        structure = (tuple((self._origin(c), self.sizes[c]) if c else None for c in comps),
                     tuple(self._origin(a) for a in shared), tuple(self._origin(x_ref.axes[i]) for i in contracted))
        base = "_m" + hashlib.sha256(repr(structure).encode()).hexdigest()[:10]
        parts = [f"{base}_{i}" for i in range(len(members))]
        width = f"{base}_w"
        if width in self.new_axes:
            assert [self.sizes[p] for p in self.new_axes[width].sum_of] == [
                self.sizes[c] if c else 1 for c in comps], width
        for part, comp in zip(parts, comps):
            self.sizes[part] = self.sizes[comp] if comp else 1
            self.new_axes[part] = Axis(part, self.sizes[part], (), frozenset({INNER}), ())
        self.sizes[width] = sum(self.sizes[p] for p in parts)
        self.new_axes[width] = Axis(width, self.sizes[width], (), frozenset({INNER}), tuple(parts))
        # the packed value: X's free axes, then the shared axes with the sum where the first member that has a
        # component holds it (after them when none has)
        free_pos = [i for i in range(len(x_ref.axes)) if i not in contracted]
        holder = next((j for j, comp in enumerate(comps) if comp is not None), None)
        at = len(shared)
        if holder is not None:
            free = w_free[holder]
            before = set(free[:free.index(comps[holder])])
            at = sum(1 for a in shared if maps[holder][a] in before)
        w_out = shared[:at] + [width] + shared[at:]
        sums = [x_ref.axes[i] for i in contracted]
        pieces = []
        for (_, x, w, bound), part, m, comp in zip(members, parts, maps, comps):
            rename = {x.axes[i]: x_ref.axes[i] for i in contracted}
            rename.update((b, a) for a, b in m.items())
            if comp is not None:
                rename[comp] = part
            pieces.append((part, Tensor(w.name, tuple(rename.get(a, a) for a in w.axes))))
        self.phase = phase
        packed_w = self.region(Concat(width, tuple(pieces)), dtype, free=w_out + sums)
        value = Tensor(x_ref.name, x_ref.axes) * packed_w
        for axis in reversed(sums):
            value = Reduce("sum", axis, value)
        packed = self.region(value, dtype, free=[x_ref.axes[i] for i in free_pos] + w_out, cuts=False)
        offset = 0
        for (node, x, _, _), part, m, comp in zip(members, parts, maps, comps):
            names = {x_ref.axes[i]: x.axes[i] for i in free_pos}
            names.update(m)
            read = Tensor(packed.name, tuple(names.get(a, a) for a in packed.axes))
            self._node(node.out, Restrict(read, width, comp, offset))
            offset += self.sizes[part]

    def finish(self):
        """Name each op's declared cut after the op (when unique), so plans keep the specification's names."""
        self.gemm_storage()
        self.axis_origins = {a: self._origin(a) for a in self.axis_origins}
        rename, used = {}, set()
        for name, template in self.templates.items():
            if template.name not in used and template.name not in self.nodes:
                rename[name] = template.name
                used.add(template.name)
        if not rename:
            return
        self.nodes = {rename.get(k, k): replace_record(v, name=rename.get(k, k)) for k, v in self.nodes.items()}
        self.phases = {rename.get(k, k): v for k, v in self.phases.items()}
        self.templates = {rename.get(k, k): v for k, v in self.templates.items()}
        for cls in self.classes.values():
            cls.nodes = [rename.get(k, k) for k in cls.nodes]


def _flatten(node, op):
    out, stack = [], [node]
    while stack:
        x = stack.pop()
        if isinstance(x, Binary) and x.op == op:
            stack.extend((x.b, x.a))
        else:
            out.append(x)
    return out


def _adjacent(a, b, bound):
    """Factors combine in one step when they share a contracted axis, or one only broadcasts over the other's axes
    (a product over a shared batch axis alone is an outer product: it never shrinks what follows)."""
    return bool(a & b & bound) or a <= b or b <= a


def _connected(axes, ids, bound):
    if not ids:
        return False
    have, todo = {ids[0]}, set(ids[1:])
    while todo:
        reached = {i for i in todo if any(_adjacent(axes[i], axes[j], bound) for j in have)}
        if not reached:
            return False
        have.update(reached)
        todo -= reached
    return True


def _leaf_axes(g, t, op=None):
    from autokernel.mesh.semantics import _leaf_axes as leaf
    return leaf(g, t, op)


def _reference(eg, expr):
    """The reference form of an expression over class reads (classes of graph tensors read as those tensors)."""
    reads = {}
    for n in walk(expr):
        if isinstance(n, Tensor) and n.name in eg.classes:
            ref = eg.classes[n.name].reference
            if isinstance(ref, Tensor) and ref.name in eg.g.tensors:
                view = dict(zip(eg.classes[n.name].axes, n.axes))
                reads[n.id] = Tensor(ref.name, tuple(view.get(a, a) for a in ref.axes))
    return replace(expr, reads)


def _attention_root(score, value, kaxis, norm, bias, scale, cap, mask):
    """The attention expression of mesh/semantics.expr_of for a given score and value (and its lse statistic)."""
    s = score * Const(scale)
    if cap:
        s = Const(float(cap)) * tanh(s * Const(1.0 / float(cap)))
    if mask is not None:
        s = Mask(s, mask.row_axis, mask.col_axis, mask.row_map, mask.col_map, mask.window)
    if norm == "sigmoid":
        from autokernel.kernel.expr import sigmoid
        return rsum(kaxis, sigmoid(s + Const(float(bias))) * value), None
    M = rmax(kaxis, s)
    from autokernel.kernel.expr import exp
    p = exp(s - M)
    l = rsum(kaxis, p)
    return rsum(kaxis, p * value) * inv(l), M + log(l)


def saturate(g):
    """Classes and nodes of every op with an expression (fixed ops -- the optimizer and indexed leaves -- excluded)."""
    eg = EGraph(g)
    for op in g.ops:
        if not op.roots:
            # an op without an expression (a local function): each output is a leaf, its own class -- registered
            # before any op reads it, so that a read of it elsewhere (an identity copy of a traced model's output) is
            # this class rather than a class of its own with no source
            eg.phase = op.phase
            for t in op.outputs:
                eg.tensor_class(t)
            continue
        if op.phase == "opt":
            continue
        eg.op(op)
    eg.merge_siblings()
    eg.finish()
    return eg
