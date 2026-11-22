"""Graph-level rewrites (PLAN_redesign §4.3-4.4): bounded multilinear regions of the stored op expressions.

A region is the multilinear part of the graph between nonlinear op outputs. An op whose expression is a sum of
products of its inputs (einsum, concat / restrict, add / sub / scale, a product of tensors) is inlined into its
consumers of the same phase. Every other op output (normalizations, activations, attention, index ops), every
graph input, parameter and state tensor, and every value read across phases is a leaf of the regions that read it;
nonlinear atoms are never inlined, so their arguments are regions of their own.

Every graph tensor has one class, and every op keeps its own expression as a node of it (the declared cut, named
after the op). A region adds, as further nodes of the same classes:

  R1  every binary contraction of every connected factor subset (Space.max_region_factors, and the intermediate
      size bound Space.max_intermediate_ratio x the region's largest factor);
  R2  direct sums: a contraction over a Concat axis splits into its components (mesh/egraph.direct_sum);
  R3  distribution over a static sum (mesh/egraph.distribute_static).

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

from autokernel.kernel.expr import (Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, add_chain, add_terms,
                                   axes_of, canon, children, inv, log, mul_chain, rebuild, replace, rmax, rsum, tanh,
                                   walk)
from autokernel.mesh.egraph import (EClass, ENode, _rename_free, _rename_free_many, direct_sum, distribute_static,
                                    is_static, to_sp)
from autokernel.mesh.ir import DTYPE_BYTES

_LINEAR_UNARY = ("neg",)


def multilinear(root):
    """A sum of products of tensor reads (and constants): no nonlinear node anywhere."""
    for node in walk(root):
        if isinstance(node, Binary) and node.op not in ("add", "sub", "mul"):
            return False
        if isinstance(node, Unary) and node.fn not in _LINEAR_UNARY:
            return False
        if isinstance(node, Reduce) and node.op != "sum":
            return False
        if isinstance(node, Mask):
            return False
    return True


def _digest(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


class EGraph:
    """Classes, nodes and the declared cuts of one graph's bounded regions (see the module docstring)."""

    def __init__(self, g, space):
        self.g, self.space = g, space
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
        self._serial = itertools.count()

    # ------------------------------------------------------------------------------------------ identities
    def _signature(self, root):
        """Names-free digest of an expression: bound axes by binder distance, free axes by name, commutative
        products and sums order-free; graph tensors by number, classes by name."""
        memo, cache = self._sig_memo, self._axes_cache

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
            elif isinstance(node, Reduce):
                s = _digest("R", node.op, self.sizes[node.axis], scoped(node.axis, node.x))
            elif isinstance(node, Binary) and node.op in ("mul", "add"):
                terms = _flatten(node, node.op)
                s = _digest("B", node.op, *sorted(rec(x, bound, depth) for x in terms))
            elif isinstance(node, Binary):
                s = _digest("B", node.op, rec(node.a, bound, depth), rec(node.b, bound, depth))
            elif isinstance(node, Unary):
                s = _digest("U", node.fn, rec(node.x, bound, depth))
            elif isinstance(node, Mask):
                s = _digest("M", axis(node.row_axis), axis(node.col_axis), node.row_map, node.col_map, node.window,
                            rec(node.x, bound, depth))
            elif isinstance(node, Concat):
                s = _digest("CAT", axis(node.axis), *((self.sizes[a], scoped(a, x)) for a, x in node.parts))
            elif isinstance(node, Restrict):
                s = _digest("AT", axis(node.part), self.sizes[node.part], self.sizes[node.axis], node.offset,
                            scoped(node.axis, node.x))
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
            name = "E_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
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
        hit = self._node_keys.get(key)
        if hit is not None:
            if template is not None:
                self.templates.setdefault(hit, template)
            return hit
        name = "N_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        self.nodes[name] = ENode(name, out, inputs, root, stats)
        self.phases[name] = self.phase
        self.classes[out].nodes.append(name)
        self._node_keys[key] = name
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
    def region(self, expr, dtype, free=None):
        """(class, read) of a multilinear expression; adds its R1-R3 nodes once per (class, expression)."""
        if isinstance(expr, Tensor):
            if expr.name in self.g.tensors:
                return self.tensor_read(expr.name, expr.axes)
            return expr
        cache = {}
        free = free or [a for a in self.sizes if a in axes_of(expr, cache)]
        names = self._storage_names(free)
        storage = tuple(names[a] for a in free)
        reference = _rename_free(expr, names, self.sizes, self.axis_origins, f"s{next(self._serial)}")
        cls = self._class(reference, storage, dtype)
        inverse = {b: a for a, b in names.items()}
        read = Tensor(cls, tuple(inverse[b] for b in self.classes[cls].axes))
        self.expand(cls, names, expr, dtype)
        return read

    def expand(self, cls, names, expr, dtype):
        """Nodes of `cls` from one of its expressions (region naming, `names`: region -> storage names)."""
        key = (cls, self._signature(expr))
        if key in self._expanded:
            return
        self._expanded.add(key)
        alternatives = [expr]
        if self.space.rewrites:
            ns = f"sum{next(self._serial)}"
            for alternative in (direct_sum(self.g, expr, self.sizes, self.axis_origins, ns),
                                distribute_static(self.g, expr)):
                if self._signature(alternative) != key[1]:
                    alternatives.append(alternative)
        for alternative in alternatives:
            self._cuts(cls, names, alternative, dtype)

    def _to_storage(self, cls, names, root):
        return _rename_free(root, {a: b for a, b in names.items() if a != b}, self.sizes, self.axis_origins,
                            f"n{next(self._serial)}")

    def _cuts(self, cls, names, expr, dtype):
        root = canon(expr)
        if isinstance(root, Binary) and root.op == "add":
            reads = [self.region(term, dtype) for term in add_terms(root)]
            self._node(cls, self._to_storage(cls, names, add_chain(reads)))
            return
        sp = to_sp(root, self.sizes, f"r{next(self._serial)}")
        self._record_axes(sp.sizes, sp.origins)
        scale = math.prod(f.value for f in sp.factors if isinstance(f, Const))
        factors = [f for f in sp.factors if not isinstance(f, Const)]
        if self.space.rewrites:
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
        """R1: every binary contraction of every connected factor subset."""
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

        if not self.space.rewrites or n > self.space.max_region_factors:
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
        for count in range(2, n + 1):
            for ids in itertools.combinations(range(n), count):
                mask = sum(1 << i for i in ids)
                if mask != full and not connected(ids):
                    continue
                present, contracted = contracted_of(mask)
                free = present - set(contracted)
                if mask != full and self._bytes(free, dtype) > largest * self.space.max_intermediate_ratio:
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
            self._vals[(self.phase, t)] = (expr, names)
            free = list(names)
            mapping = self._storage_names(free)
            reference = _rename_free(expr, mapping, self.sizes, self.axis_origins, f"s{next(self._serial)}")
            cls = self._class(reference, tuple(mapping[a] for a in free), g.tensors[t].dtype)
            self._bind(t, cls, tuple(mapping[a] for a in free))
            # the declared cut first: it keeps the op's name
            declared = self._to_storage(cls, mapping, self.class_reads(op.roots[t]))
            self._node(cls, declared, template=self._template(op))
            self.expand(cls, mapping, expr, g.tensors[t].dtype)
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
        if self.space.rewrites:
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
        out_cls, out_names = outputs[out_t], self._view_names(out_t, op)
        # the inlined score (one sum over every score part) and its direct-sum terms
        dots = add_chain([Reduce("sum", axis, self.inline(q) * self.inline(k)) for q, k, axis in parts])
        dots = canon(direct_sum(self.g, canon(dots), self.sizes, self.axis_origins, f"att{next(self._serial)}"))
        term_choices = []
        for term in add_terms(dots):
            choices = self._score_cuts(term, kaxis, dtype)
            if not choices:
                return
            term_choices.append(choices)
        for kv_read, pulled in self._value_cuts(self.inline(value), kaxis, dtype):
            if pulled is None:
                target, names, ref_target = out_cls, out_names, None
            else:
                u_expr, shared = pulled
                ref_o, _ = _attention_root(dots, kv_read, kaxis, norm, bias, scale, cap, mask)
                free = [a for a in self.sizes if a in axes_of(ref_o)]
                names = self._storage_names(free)
                reference = _rename_free(ref_o, names, self.sizes, self.axis_origins, f"s{next(self._serial)}")
                target = self._class(reference, tuple(names[a] for a in free), dtype)
                inverse = {b: a for a, b in names.items()}
                inner_read = Tensor(target, tuple(inverse[b] for b in self.classes[target].axes))
                # O = sum_shared Att(P, V_k) U: a node of O; the consumers of O see the pulled-out factors
                node = inner_read * self.region(u_expr, dtype)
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
        if any(isinstance(f, Const) for f in sp.factors) or len(sp.factors) > self.space.max_region_factors:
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
                    if len(side) > 1 and self._bytes(free, dtype) > largest * self.space.max_intermediate_ratio:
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
        if any(isinstance(f, Const) for f in factors) or len(factors) > self.space.max_region_factors:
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
                if self._bytes(axes_of(kv), dtype) > largest * self.space.max_intermediate_ratio:
                    continue
                u = mul_chain([factors[i] for i in sorted(uside)])
                for axis in sp.bound:
                    if axis in uax and axis not in kax:
                        u = Reduce("sum", axis, u)
                out.append((self.region(kv, dtype), (u, tuple(shared))))
        return out

    # ------------------------------------------------------------------------------------------ naming
    def finish(self):
        """Name each op's declared cut after the op (when unique), so plans keep the specification's names."""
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


def saturate(g, space):
    """Classes and nodes of every op with an expression (fixed ops -- the optimizer and indexed leaves -- excluded)."""
    eg = EGraph(g, space)
    for op in g.ops:
        if not op.roots or op.phase == "opt":
            continue
        eg.op(op)
    eg.finish()
    return eg
