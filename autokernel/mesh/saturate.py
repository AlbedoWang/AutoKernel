"""The e-graph of a graph's stored op expressions (BRAINSTORM_egraph.md): classes, the declared cut of every op, and
the alternatives of its multilinear regions -- contraction trees (C1), static precomputation (C2), sibling packing (C3,
mesh/pack.py) and the direct-sum split of an attention's score (C4).

Every graph tensor has a class, and every op keeps its own expression as a node of its output's class (the declared
cut, named after the op).  An op is multilinear when its expression is a product of reads and constants under sums,
direct sums and restrictions, with no product of two tensors outside a sum: an elementwise product is a region
boundary -- of two activations opaque, TASO-style; by a static tensor (a norm gain) fused into its producer's kernel
anyway, so folding it into a weight would only add residents and alternatives.  Its output is inlined into the region of its consumer when that consumer is
multilinear too (or an attention reading it as an operand), it is the only reader (or its readers restrict it to
disjoint ranges), they run in the same phase, neither it nor its reader is a plain copy (a v2 float conversion), it is
not a graph output, and -- under numeric semantics v1 -- its store is not a rounding point (a bf16 / fp16 store of an
inexact value).  Every other value is a leaf of the
regions that read it.  A region is a contraction network (mesh/network.py) over its leaves, rooted at a value no
consumer inlines.  Its trees (mesh/trees.py) are cut by eps-Pareto; every kept tree other than the declared one adds
its joins as nodes: a joined subset is a class (hash-consed by its canonical form), a static one a static class (a
resident alternative, mesh/extract.py).

An attention (recognized from its expression, mesh/classify._attention_expression) is a softmax between a score
network and a value network.  Each score term q . k is a network whose trees end in one contraction, over one label,
of a query-side class (every non-static factor without the key axis, and any static ones) with a key-side class (every
factor over the key axis, and any static ones); a term over a direct sum is split into one term per component when
some component is a network of its own (C4).  The output is the network of the softmax P times the value's factors (and,
when the output is inlined, its consumers' factors): P joins once, at the attention, with a subset holding every
factor over the key axis, as an attention node per combination of the kept score lowerings.  Its contracted and value
axes are INNER (a copy of a non-INNER axis), as the attention library needs.  Nothing here depends on a model."""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import replace as replace_record

from autokernel.kernel.expr import (Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, Binary, add_chain, axes_of,
                                   canon, exp, inv, log, mul_chain, replace as replace_expr, rmax, rsum, sigmoid,
                                   struct_key, subst_axes, tanh, walk)
from autokernel.mesh import network as N
from autokernel.mesh import trees as T
from autokernel.mesh.classify import _attention_expression
from autokernel.mesh.egraph import EClass, ENode, is_static
from autokernel.mesh.ir import INNER, Axis
from autokernel.mesh.pack import pack
from autokernel.mesh.semantics import _leaf_axes
from autokernel.search.space import MAX_WINDOW_OPS

NARROW = ("bf16", "fp16")         # under numeric semantics v1, storing an inexact value this narrow rounds it
SOFTMAX = "softmax:"              # the factor name of an attention's softmax (never a class)


def _exact(root):
    """data movement only -- reads, concatenations, restrictions, negation -- exact in any dtype"""
    return all(isinstance(n, (Tensor, Concat, Restrict)) or (isinstance(n, Unary) and n.fn == "neg") for n in walk(root))


def _axis_names(expr):
    names = set()
    for n in walk(expr):
        if isinstance(n, Tensor):
            names.update(n.axes)
        elif isinstance(n, Reduce):
            names.add(n.axis)
        elif isinstance(n, Mask):
            names.update((n.row_axis, n.col_axis))
        elif isinstance(n, Concat):
            names.update((n.axis, *(a for a, _ in n.parts)))
        elif isinstance(n, Restrict):
            names.update(a for a in (n.axis, n.part) if a is not None)
    return names


def attention_root(parts, value, kaxis, norm, bias, scale, cap, mask):
    """an attention's output and lse statistic (mesh/semantics.expr_of) for score parts [(q, k, contracted axis)]"""
    s = add_chain([rsum(d, q * k) for q, k, d in parts]) * Const(scale)
    if cap:
        s = Const(float(cap)) * tanh(s * Const(1.0 / float(cap)))
    if mask is not None:
        s = Mask(s, mask.row_axis, mask.col_axis, mask.row_map, mask.col_map, mask.window)
    if norm == "sigmoid":
        return rsum(kaxis, sigmoid(s + Const(float(bias))) * value), None
    peak = rmax(kaxis, s)
    p = exp(s - peak)
    total = rsum(kaxis, p)
    return rsum(kaxis, p * value) * inv(total), peak + log(total)


class EGraph:
    """Classes and nodes of one graph (the module docstring); `pruned` lists every tree the eps-Pareto choice removed:
    (where, network, tree, reason, the tree that removed it)."""

    def __init__(self, g):
        self.g = g
        self.labels = N.Labels(g.axes)
        self.sizes = dict(self.labels.size)
        self.axis_origins, self.new_axes = {}, {}
        self.classes, self.nodes, self.roots = {}, {}, {}
        self.templates, self.phases, self.statistics = {}, {}, set()
        self.pruned, self.candidates = [], []
        self.phase = "fwd"
        self._keys, self._ids, self._order, self._node_keys = {}, {}, {}, {}
        self._perm = {}                    # graph tensor -> its class's storage axes as positions in its leaf storage
        self._values = {}                  # inlined graph tensor -> (its Net or Sum, its producer's view names)
        self._softmax = {}                 # softmax factor -> its attention (mesh/saturate.EGraph._attention)
        self._reads, self._fixed, self._static = {}, set(), set()
        for t in g.tensors:
            if g.producer(t) is None and is_static(g, Tensor(t, ())):
                self._static.add(t)
        self._forms = {}
        for op in g.ops:
            if not op.roots or op.phase == "opt":
                self._fixed.update(op.inputs)
                continue
            if op.inputs and all(t in self._static for t in op.inputs):
                self._static.update(op.outputs)
            for n in walk(op.roots.values()):
                if isinstance(n, Tensor) and n.name in g.tensors:
                    self._reads.setdefault(n.name, []).append((op, n))
            form = _attention_expression(op, dict(zip(op.roots, canon(list(op.roots.values())))))
            if form is not None:
                self._forms[op.name] = form

    # ------------------------------------------------------------------------------------------ classes and nodes
    def _class(self, key, axes, dtype, static, reference, ids=None, name=None):
        found = self._keys.get(key)
        if found is not None:
            return found
        if name is None:
            # creation order first: kernel/expr.canon orders operands by name, and an isomorphic layer's classes must
            # come in the same order (subgraph clustering binds them port by port, search/repeated.py)
            name = f"E_{len(self.classes):06d}_" + hashlib.sha256(repr(key).encode()).hexdigest()[:10]
            if name in self.g.tensors:
                raise ValueError(f"class name collides with graph tensor {name}")
        self.classes[name] = EClass(name, tuple(axes), dtype, reference, static)
        self._keys[key] = name
        self._order[name] = len(self._order)
        if ids is not None:
            self._ids[name] = ids
        return name

    def _node(self, out, root, stats=(), views=(), template=None):
        """a node of class `out` (root over class reads, in the class's storage names but for `views`: (storage axis,
        node axis)), stored in canonical form (kernel/expr.canon: the form contracts and merges are derived from) with
        its statistics, so their common subexpressions stay shared; duplicates are merged"""
        exprs = canon([root, *(v for _, v in stats)])
        root, stats = exprs[0], tuple((c, v) for (c, _), v in zip(stats, exprs[1:]))
        inputs = tuple(dict.fromkeys(n.name for n in walk(exprs) if isinstance(n, Tensor) and n.name in self.classes))
        if out in inputs or any(c in inputs for c, _ in stats):
            return None                    # a view of its own class defines nothing
        view = dict(views)
        if axes_of(root) != {view.get(a, a) for a in self.classes[out].axes}:
            raise ValueError(f"node of {out}: free axes {sorted(axes_of(root))} != {self.classes[out].axes} {view}")
        key = (out, tuple(c for c, _ in stats), tuple(views), tuple(struct_key(x) for x in exprs))
        hit = self._node_keys.get(key)
        if hit is None:
            hit = "N_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
            self.nodes[hit] = ENode(hit, out, inputs, root, tuple(stats), tuple(views))
            self.phases[hit] = self.phase
            self.classes[out].nodes.append(hit)
            self._node_keys[key] = hit
        if template is not None:
            self.templates.setdefault(hit, template)
        return hit

    def tensor_class(self, t):
        """the class of graph tensor t: set when its producer was processed, else a leaf (input, parameter, state, or
        the output of an op without an expression), its own class"""
        if t not in self.roots:
            axes = _leaf_axes(self.g, t)
            cls = self._class(("tensor", t), axes, self.g.tensors[t].dtype, t in self._static, Tensor(t, axes), name=t)
            self._bind(t, cls, range(len(axes)))
        return self.roots[t]

    def _bind(self, t, cls, perm):
        self.roots[t] = cls
        self._perm[t] = tuple(perm)

    def _class_read(self, read):
        cls = self.tensor_class(read.name)
        return Tensor(cls, tuple(read.axes[p] for p in self._perm[read.name]))

    def _net_class(self, net, dtype, names=None):
        """(class, the net's labels of its storage axes) of a Net, hash-consed by its canonical form; names: label ->
        storage name of a new class, in storage order (default: the free labels' axes, in order)"""
        f = net.factors
        if (len(f) == 1 and net.scale == 1 and len(f[0].labels) == len(net.out) and set(f[0].labels) == set(net.out)
                and f[0].cls in self.classes and self.classes[f[0].cls].dtype == dtype):
            return f[0].cls, f[0].labels
        static = bool(f) and all(x.cls in self.classes and self.classes[x.cls].static for x in f)
        key, ids = N.canonical(net, self._order, self.labels.size)
        full = ("net", dtype, "static" if static else self.phase, key)
        cls = self._keys.get(full)
        if cls is None:
            storage = self._storage(names or {l: None for l in net.out})
            reference = self._net_reference(net, storage) if static else None
            cls = self._class(full, tuple(storage.values()), dtype, static, reference, tuple(ids.index(l) for l in storage))
        return cls, tuple(ids[i] for i in self._ids[cls])

    # ------------------------------------------------------------------------------------------ axis names
    def _origin(self, name):
        return self.axis_origins.get(name, name)

    def _binder(self, origin, taken):
        """a fresh axis name standing for `origin`, outside `taken` (the same name for the same binder of isomorphic
        regions, which subgraph clustering compares by name)"""
        name = next(n for n in (f"_{origin}_{k}" for k in itertools.count()) if n not in taken and n not in self.g.axes)
        if name not in self.sizes:
            if origin in self.new_axes:
                self.new_axes[name] = replace_record(self.new_axes[origin], name=name)
            else:
                self.axis_origins[name] = origin
            self.sizes[name] = self.labels.size[name] = self.sizes[origin]
        return name

    def _name(self, origin, taken):
        return origin if origin not in taken else self._binder(self._origin(origin), taken)

    def _storage(self, wanted):
        names = {}
        for label, name in wanted.items():
            names[label] = self._name(name or self.labels.name(label), set(names.values()))
        return names

    def _inner(self, label):
        """the name of an attention's contracted or value axis: the label's axis if INNER, else an INNER copy"""
        origin = self.labels.name(label)
        axis = self.new_axes.get(origin) or self.g.axes[self._origin(origin)]
        if axis.has(INNER):
            return origin
        name = f"_att_{origin}"
        if name not in self.new_axes:
            self.new_axes[name] = Axis(name, axis.size, flags=frozenset({INNER}))
            self.sizes[name] = self.labels.size[name] = axis.size
        return name

    def _rename(self, expr, mapping, avoid=()):
        """expr with its free axes renamed by `mapping` and its bound axes renamed away from the new names and `avoid`"""
        free = axes_of(expr)
        names = _axis_names(expr)
        targets = {mapping.get(a, a) for a in free} | set(avoid)
        full = {a: b for a, b in mapping.items() if a in free and a != b}
        taken = targets | names
        for a in sorted(names - free):
            if a in targets:
                full[a] = self._binder(self._origin(a), taken)
                taken.add(full[a])
        return subst_axes(expr, full) if full else expr

    def class_expr(self, cls, axes, avoid=()):
        """the reference expression of a static class read with `axes`"""
        c = self.classes[cls]
        return self._rename(c.reference, dict(zip(c.axes, axes)), avoid)

    def _net_reference(self, net, names):
        names = dict(names)
        for l in N.bound(net):
            names[l] = self._name(self.labels.name(l), set(names.values()))
        taken = set(names.values())
        root = mul_chain(([Const(net.scale)] if net.scale != 1 else []) +
                         [self.class_expr(f.cls, [names[l] for l in f.labels], taken) for f in net.factors])
        for l in N.bound(net):
            root = rsum(names[l], root)
        return root

    # ------------------------------------------------------------------------------------------ region values
    def _value(self, t, axes, sums=False):
        """graph tensor t read with `axes`: its inlined value (a Sum only if `sums`), else a read of its class"""
        hit = self._values.get(t)
        if hit is not None and (sums or isinstance(hit[0], N.Net)):
            value, names = hit
            mapping = dict(zip(names, axes))
            if isinstance(value, N.Net):
                return N.instantiate(value, mapping, self.labels)
            return N.Sum(mapping[value.axis], tuple((c, o, N.instantiate(v, {**mapping, c: c}, self.labels))
                                                   for c, o, v in value.parts))
        cls = self.tensor_class(t)
        return N.leaf(cls, [axes[p] for p in self._perm[t]])

    def _linear(self, op):
        """the op's expression is multilinear in its inputs (the module docstring)"""
        if len(op.roots) != 1 or op.stats:
            return False
        root, = op.roots.values()

        def reads(node):
            return any(isinstance(n, Tensor) for n in walk(node))

        def ok(node, summed):
            if isinstance(node, (Tensor, Const)):
                return True
            if isinstance(node, Unary):
                return node.fn == "neg" and ok(node.x, summed)
            if isinstance(node, Reduce):
                return node.op == "sum" and ok(node.x, True)
            if isinstance(node, Restrict):
                return ok(node.x, summed)
            if isinstance(node, Concat):
                return all(ok(x, summed) for _, x in node.parts)
            if isinstance(node, Binary) and node.op == "mul":
                return (summed or not (reads(node.a) and reads(node.b))) and ok(node.a, summed) and ok(node.b, summed)
            return False
        return ok(root, False)

    def _eval(self, root):
        """the Net or Sum of a multilinear expression over its inputs' values, or None"""
        memo = {}

        def ev(node):
            if node.id in memo:
                return memo[node.id]
            if isinstance(node, Tensor):
                v = self._value(node.name, node.axes)
            elif isinstance(node, Const):
                v = N.Net((), (), node.value)
            elif isinstance(node, Binary):
                a, b = ev(node.a), ev(node.b)
                v = N.product(a, b) if isinstance(a, N.Net) and isinstance(b, N.Net) else None
            elif isinstance(node, Unary):
                a = ev(node.x)
                v = N.Net(a.factors, a.out, -a.scale, a.covers) if isinstance(a, N.Net) else None
            elif isinstance(node, Reduce):
                a = ev(node.x)
                v = N.contract(a, node.axis, self.labels) if isinstance(a, N.Net) else None
            elif isinstance(node, Restrict):
                a = ev(node.x)
                v = N.restrict(a, node.axis, node.part, node.offset, self._restricted) if isinstance(a, N.Net) else None
            elif isinstance(node, Concat):
                parts, offset = [], 0
                for part, x in node.parts:
                    a = ev(x)
                    if not isinstance(a, N.Net):
                        return None
                    parts.append((part, offset, a))
                    offset += self.labels.size[part]
                v = N.Sum(node.axis, tuple(parts))
            else:
                v = None
            memo[node.id] = v
            return v
        return ev(root)

    def _restricted(self, cls, position, offset, part):
        """the class of `cls` read at offset + i of its storage axis `position` (part None: at the point offset)"""
        if cls not in self.classes:
            return None                    # a softmax is not read in parts
        c = self.classes[cls]
        size = None if part is None else self.labels.size[part]
        key = ("restrict", cls, position, offset, size)
        found = self._keys.get(key)
        if found is not None:
            return found
        axis = c.axes[position]
        name = None if part is None else self._name(self.labels.name(part), set(c.axes) - {axis})
        axes = c.axes[:position] + ((name,) if name else ()) + c.axes[position + 1:]
        reference = Restrict(self.class_expr(cls, c.axes, {name} - {None}), axis, name, offset) if c.static else None
        new = self._class(key, axes, c.dtype, c.static, reference)
        self._node(new, Restrict(Tensor(cls, c.axes), axis, name, offset))
        return new

    def _inlined(self, op, t, value):
        """t's value joins its readers' regions (the module docstring)"""
        g = self.g
        if (value is None or t in g.outputs or t in self._fixed
                or g.numerics_version == 1 and g.tensors[t].dtype in NARROW and not _exact(op.roots[t])):
            return False
        if isinstance(value, N.Net) and len(value.factors) == 1 and value.scale == 1 and not N.bound(value):
            return False                   # a plain copy or view: its readers read its class
        reads = self._reads.get(t, ())
        if not reads or any(c.phase != op.phase for c, _ in reads):
            return False
        if len(reads) == 1:
            c, read = reads[0]
            form = self._forms.get(c.name)
            if form is not None:
                parts, v = form[0], form[1]
                operands = [(x.name, x.axes) for q, k, _ in parts for x in (q, k)]
                return ((read.name, read.axes) in operands
                        or isinstance(value, N.Net) and (read.name, read.axes) == (v.name, v.axes))
            # (a copy reading the whole value -- a v2 float conversion -- keeps the region at the value itself)
            return isinstance(value, N.Net) and self._linear(c) and not isinstance(next(iter(c.roots.values())), Tensor)
        spans = []
        for c, read in reads:
            root = next(iter(c.roots.values()))
            if len(c.roots) != 1 or c.stats or not isinstance(root, Restrict) or root.x is not read:
                return False
            size = 1 if root.part is None else self.labels.size[root.part]
            spans.append((read.axes.index(root.axis), root.offset, root.offset + size))
        spans.sort()
        return (isinstance(value, N.Net) and len({p for p, _, _ in spans}) == 1
                and all(a[2] <= b[1] for a, b in zip(spans, spans[1:])))

    # ------------------------------------------------------------------------------------------ ops
    def op(self, op):
        """add one op: its outputs' classes, its declared cut, and its regions' alternatives"""
        self.phase = op.phase
        form = self._forms.get(op.name)
        if form is not None and self._attention(op, form):
            return
        t = op.outputs[0]
        value = self._eval(op.roots[t]) if self._linear(op) and t in op.roots else None
        names = _leaf_axes(self.g, t, op) if value is not None else ()
        if isinstance(value, N.Net) and (not value.factors or set(value.out) != set(names)):
            value = None
        if value is None:
            return self._opaque(op)
        dtype = self.g.tensors[t].dtype
        if isinstance(value, N.Sum):
            self._opaque(op, (t,))
            cls = self.roots[t]
        else:
            cls, read = self._net_class(value, dtype, {l: l for l in names})
            self._bind(t, cls, [names.index(l) for l in read])
            value = N.Net(value.factors, value.out, value.scale,
                          value.covers + ((frozenset(range(len(value.factors))), cls),))
        self._declared(op)
        if self._inlined(op, t, value):
            self._values[t] = (value, names)
        elif isinstance(value, N.Net):
            self._region(value, cls, dtype)

    def _opaque(self, op, outputs=None):
        """classes of the outputs of an op that is no network, by its expression over its inputs' classes: an op
        identical to an earlier one (a second cast of one value) computes its values"""
        signature = tuple(struct_key(r) for r in canon(list(self._class_roots(op).values())))
        for i, t in enumerate(op.roots):
            if outputs is not None and t not in outputs:
                continue
            names = _leaf_axes(self.g, t, op)
            static = t in self._static
            key = ("op", self.g.tensors[t].dtype, "static" if static else self.phase, signature, i)
            cls = self._class(key, names, self.g.tensors[t].dtype, static, op.roots[t])
            self._bind(t, cls, [names.index(a) for a in self.classes[cls].axes])
            if t in op.stats:
                self.statistics.add(cls)
        if outputs is None:
            self._declared(op)

    def _class_roots(self, op):
        """the op's roots over its inputs' classes, in its producer's view names"""
        reads = {n.id: self._class_read(n) for n in walk(op.roots.values())
                 if isinstance(n, Tensor) and n.name in self.g.tensors}
        return dict(zip(op.roots, replace_expr(list(op.roots.values()), reads)))

    def _declared(self, op):
        """the op's own expression over its inputs' classes: a node of its first output's class, with its other
        outputs coupled"""
        roots = {t: self._to_storage(op, t, root) for t, root in self._class_roots(op).items()}
        main = [t for t in op.outputs if t in roots and t not in op.stats] or [t for t in op.outputs if t in roots]
        first, *rest = main
        stats = [(self.roots[t], roots[t]) for t in dict.fromkeys((*rest, *op.stats)) if t in roots and t != first]
        template = replace_record(op, inputs=tuple(self.tensor_class(t) for t in op.inputs))
        self._node(self.roots[first], roots[first], stats, template=template)

    def _to_storage(self, op, t, root):
        """a root in its producer's view names -> in its class's storage names"""
        names = _leaf_axes(self.g, t, op)
        axes = self.classes[self.roots[t]].axes
        mapping = {names[p]: a for p, a in zip(self._perm[t], axes)}
        return self._rename(root, mapping) if any(a != b for a, b in mapping.items()) else root

    # ------------------------------------------------------------------------------------------ regions
    def _statics(self, net):
        return [f.cls in self.classes and self.classes[f.cls].static for f in net.factors]

    def _dtypes(self, net, dtype):
        """dtype of a factor subset's value: a factor's or declared value's own, else a new intermediate's -- under
        numeric semantics v1 the fp32 of the computation (no rounding added), else the region's dtype"""
        covers = {ids: cls for ids, cls in net.covers}
        inner = "fp32" if self.g.numerics_version == 1 and dtype in NARROW else dtype

        def of(ids):
            if len(ids) == 1:
                cls = net.factors[next(iter(ids))].cls
                return self.classes[cls].dtype if cls in self.classes else None
            return self.classes[covers[ids]].dtype if ids in covers else inner
        return of

    def _choose(self, where, space, trees, declared):
        kept, removed = T.choose(trees, declared)
        self.pruned += [(where, space.net, t, reason, by) for t, reason, by in removed]
        return [(t, declared is None or t.joins() != declared.joins()) for t in kept]

    def _region(self, net, cls, dtype):
        """the alternatives of a region rooted at class `cls` (its Net `net`)"""
        softmax = {}
        for i, f in enumerate(net.factors):
            if f.cls.startswith(SOFTMAX):
                att = self._softmax[f.cls]
                key = f.labels[att["names"].index(att["form"][2])]
                softmax[i] = frozenset(j for j, x in enumerate(net.factors) if j != i and key in x.labels)
        if len(net.factors) < 2 and not softmax:
            return
        space = T.Space(net, self.labels.size, self._statics(net), self._dtypes(net, dtype), softmax)
        declared = T.declared(space, net.covers)
        trees = T.fronts(space)[space.full] if len(net.factors) <= MAX_WINDOW_OPS else []
        for tree, joins in self._choose(cls, space, trees, declared):
            self._emit(space, tree, joins)
            self._candidate(space, tree, joins, cls)

    def _candidate(self, space, tree, joins, cls):
        """a packing candidate (mesh/pack.py): a region whose tree ends in a leaf X times a static W"""
        if len(tree.kids) != 2 or space.net.scale != 1:
            return
        x, w = sorted(tree.kids, key=lambda k: k.static)
        if x.kids or x.static or not w.static or space.net.factors[next(iter(x.ids))].cls.startswith(SOFTMAX):
            return
        contracted = space.free(x.ids) & space.free(w.ids) - set(space.net.out)
        if contracted:
            labels = self._net_class(space.net, self.classes[cls].dtype)[1]
            self.candidates.append(dict(phase=self.phase, root=cls, labels=labels, x=self._emit(space, x, joins),
                                        w=self._emit(space, w, joins), contracted=contracted))

    def _emit(self, space, tree, joins, last=()):
        """(class, its storage axes as labels) of a tree's subset, adding the tree's joins as nodes (only where a class
        has none yet unless `joins`: the declared tree's subsets are declared values); every attention join adds its
        attention nodes"""
        net = space.net
        if not tree.kids:
            f = net.factors[next(iter(tree.ids))]
            return f.cls, f.labels
        contracted = set().union(*(space.free(k.ids) for k in tree.kids)) - space.free(tree.ids)
        kids = [self._emit(space, k, joins, contracted) for k in tree.kids]
        part = N.sub(net, tree.ids)
        out = tuple(sorted(part.out, key=lambda l: l in last))
        softmax = next((i for k in tree.kids if not k.kids for i in k.ids if net.factors[i].cls.startswith(SOFTMAX)), None)
        if softmax is not None:
            return self._attention_nodes(space, tree, softmax, kids, out)
        cls, labels = self._net_class(N.Net(part.factors, out, part.scale), space.dtype(tree.ids))
        if joins or not self.classes[cls].nodes:
            self._join(cls, labels, kids, part.scale)
        return cls, labels

    def _join(self, cls, labels, kids, scale=1.0):
        """the node of class `cls` (its storage axes as labels) computing the product of `kids` ((class, labels)),
        summed over the labels it does not keep"""
        names = dict(zip(labels, self.classes[cls].axes))
        for _, kl in kids:
            for l in kl:
                if l not in names:
                    names[l] = self._name(self.labels.name(l), set(names.values()))
        root = mul_chain(([Const(scale)] if scale != 1 else []) + [Tensor(c, tuple(names[l] for l in kl)) for c, kl in kids])
        for l in dict.fromkeys(l for _, kl in kids for l in kl):
            if l not in labels:
                root = rsum(names[l], root)
        return self._node(cls, root)

    # ------------------------------------------------------------------------------------------ attention
    def _attention(self, op, form):
        """an attention op (the module docstring); False when its output's value is not a network"""
        parts, value, kaxis = form[:3]
        out = next(t for t in op.outputs if t in op.roots and t not in op.stats)
        names = _leaf_axes(self.g, out, op)
        p = SOFTMAX + op.name
        pnames = tuple(dict.fromkeys(a for q, k, d in parts for a in (*q.axes, *k.axes) if a != d))
        self._order[p] = len(self._order)
        v = self._value(value.name, value.axes)
        o = N.contract(N.product(N.leaf(p, pnames), v), kaxis, self.labels) if v is not None else None
        terms = self._terms(parts)
        if o is None or terms is None or set(o.out) != set(names):
            return False
        dtype = self.g.tensors[out].dtype
        cls, read = self._net_class(o, dtype, {l: l for l in names})
        self._bind(out, cls, [names.index(l) for l in read])
        o = N.Net(o.factors, o.out, o.scale, o.covers + ((frozenset(range(len(o.factors))), cls),))
        self._opaque(op, op.stats)
        lse = next((self.roots[t] for t in op.stats if t in op.roots), None)
        self._declared(op)
        self._softmax[p] = dict(form=form, names=pnames, lse=lse, dtype=dtype, lowerings=[
            self._lowerings(f"{op.name}.score{i}", net, count, kaxis, self.g.tensors[parts[0][0].name].dtype)
            for i, (net, count) in enumerate(terms)])
        if self._inlined(op, out, o):
            self._values[out] = (o, names)
        else:
            self._region(o, cls, dtype)
        return True

    def _terms(self, parts):
        """[(term Net, its query-side factor count)]: each score part q . k, split into one term per direct-sum
        component of its contracted axis when some component is a network of its own (C4)"""
        terms = []
        for q, k, d in parts:
            qv, kv = self._value(q.name, q.axes, sums=True), self._value(k.name, k.axes, sums=True)
            if qv is None or kv is None:
                return None
            sums = [v for v in (qv, kv) if isinstance(v, N.Sum) and v.axis == d]
            layouts = {tuple((c, o) for c, o, _ in s.parts) for s in sums}
            split = len(layouts) == 1 and any(len(x.factors) > 1 for s in sums for _, _, x in s.parts)
            pairs = []
            if split:
                for c, offset in next(iter(layouts)):
                    pairs.append((c, *(self._component(v, d, c, offset) for v in (qv, kv))))
            else:
                pairs.append((d, *(self._value(x.name, x.axes) for x in (q, k))))
            for label, a, b in pairs:
                term = N.contract(N.product(a, b), label, self.labels) if a is not None and b is not None else None
                if term is None:
                    return None
                terms.append((term, len(a.factors)))
        return terms

    def _component(self, value, axis, part, offset):
        if isinstance(value, N.Sum):
            return next(v for c, o, v in value.parts if (c, o) == (part, offset))
        return N.restrict(value, axis, part, offset, self._restricted)

    def _lowerings(self, where, net, count, key, dtype):
        """the kept trees of one score term: [(q class, its labels, k class, its labels, contracted label)]"""
        space = T.Space(net, self.labels.size, self._statics(net), self._dtypes(net, dtype), {})
        q, k = frozenset(range(count)), frozenset(range(count, len(net.factors)))
        sides = T.declared(space, net.covers, q), T.declared(space, net.covers, k)
        declared = space.join(sides) if None not in sides else None
        trees = []
        if len(net.factors) <= MAX_WINDOW_OPS:
            front = T.fronts(space)
            qs = frozenset(i for i, f in enumerate(net.factors) if not space.static[i] and key not in f.labels)
            ks = frozenset(i for i, f in enumerate(net.factors) if key in f.labels)
            trees = T.lowerings(space, front, qs, ks)
        out = []
        for tree, joins in self._choose(where, space, trees, declared):
            shared = space.free(tree.kids[0].ids) & space.free(tree.kids[1].ids) - set(net.out)
            if len(shared) != 1:
                continue                   # (a declared score over more than one axis keeps its declared node only)
            (a, al), (b, bl) = (self._emit(space, kid, joins) for kid in tree.kids)
            out.append((a, al, b, bl, next(iter(shared))))
        return out

    def _attention_nodes(self, space, tree, softmax, kids, out):
        """the attention nodes of a join of the softmax with a value subset X: one per combination of kept score
        lowerings, into the class of the join"""
        net = space.net
        att = self._softmax[net.factors[softmax].cls]
        parts, _, kaxis, norm, bias, scale, cap, mask = att["form"]
        names = dict(zip(net.factors[softmax].labels, att["names"]))
        (xcls, xlabels), = [k for k in kids if not k[0].startswith(SOFTMAX)]
        part = N.sub(net, tree.ids)
        cls, labels = self._net_class(N.Net(part.factors, out), att["dtype"],
                                      {l: names.get(l) or self._inner(l) for l in out})
        names.update(zip(labels, self.classes[cls].axes))
        value = Tensor(xcls, tuple(names[l] for l in xlabels))
        for combo in itertools.product(*att["lowerings"]):
            score = []
            for a, al, b, bl, d in combo:
                inner = self._inner(d)
                score.append((Tensor(a, tuple(inner if l == d else l for l in al)),
                              Tensor(b, tuple(inner if l == d else l for l in bl)), inner))
            root, lse = attention_root(score, value, kaxis, norm, bias, scale, cap, mask)
            self._node(cls, root, ((att["lse"], lse),) if att["lse"] is not None and lse is not None else ())
        return cls, labels

    # ------------------------------------------------------------------------------------------ finish
    def finish(self):
        """name each op's declared cut after the op (when unique), so plans keep the specification's names"""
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


def saturate(g):
    """the e-graph of every op with an expression (fixed ops -- the optimizer and indexed leaves -- excluded)"""
    eg = EGraph(g)
    for op in g.ops:
        if not op.roots:
            # an op without an expression: each output is a leaf, its own class -- registered before any op reads it
            eg.phase = op.phase
            for t in op.outputs:
                eg.tensor_class(t)
            continue
        if op.phase != "opt":
            eg.op(op)
    pack(eg, eg.candidates)
    eg.finish()
    return eg
