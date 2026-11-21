"""Multilinear equivalences and connected-subset contraction choices for graph extraction."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import math

from autokernel.kernel.expr import (Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, add_chain,
                                   axes_of, canon, children, mul_chain, mul_factors, rebuild, replace, struct_key, subst_axes, walk)
from autokernel.mesh.ir import DTYPE_BYTES


@dataclass(frozen=True)
class SP:
    factors: tuple
    bound: tuple
    sizes: dict
    root: object


def to_sp(root, sizes, namespace="r"):
    """Flatten sums and products after alpha-renaming bound axes; nonlinear subexpressions stay atomic."""
    sizes = dict(sizes)
    serial, memo = itertools.count(), {}

    def scoped(node, ren):
        key = (node.id, tuple(sorted(ren.items())))
        if key in memo:
            return memo[key]
        if isinstance(node, Tensor):
            value = Tensor(node.name, tuple(ren.get(a, a) for a in node.axes))
        elif isinstance(node, Reduce):
            axis = f"_{namespace}_{next(serial)}"
            while axis in sizes:
                axis = f"_{namespace}_{next(serial)}"
            sizes[axis] = sizes[node.axis]
            value = Reduce(node.op, axis, scoped(node.x, {**ren, node.axis: axis}))
        elif isinstance(node, Mask):
            value = Mask(scoped(node.x, ren), ren.get(node.row_axis, node.row_axis), ren.get(node.col_axis, node.col_axis),
                         node.row_map, node.col_map, node.window)
        elif isinstance(node, Concat):
            value = Concat(ren.get(node.axis, node.axis), tuple((ren.get(a, a), scoped(x, ren)) for a, x in node.parts))
        elif isinstance(node, Restrict):
            value = Restrict(scoped(node.x, ren), ren.get(node.axis, node.axis), ren.get(node.part, node.part), node.offset)
        else:
            value = rebuild(node, [scoped(x, ren) for x in children(node)])
        memo[key] = value
        return value

    root = scoped(root, {})
    factors, bound = [], []

    def product(node):
        if isinstance(node, Reduce) and node.op == "sum":
            bound.append(node.axis)
            product(node.x)
        elif isinstance(node, Binary) and node.op == "mul":
            product(node.a)
            product(node.b)
        else:
            factors.append(node)

    product(root)
    return SP(tuple(factors), tuple(bound), sizes, root)


def is_static(g, root):
    """State and parameters not updated by this step are the only static leaves."""
    updated = {op.inputs[0] for op in g.ops if op.phase == "opt"}
    return all(n.name in g.tensors and (g.tensors[n.name].role == "state" or
               (g.tensors[n.name].role == "param" and n.name not in updated))
               for n in walk(root) if isinstance(n, Tensor))


def _restrict(node, axis, part, offset):
    if axis not in axes_of(node):
        return node
    if isinstance(node, Concat) and node.axis == axis:
        return dict(node.parts)[part]
    if isinstance(node, (Binary, Unary, Reduce)):
        return rebuild(node, [_restrict(x, axis, part, offset) for x in children(node)])
    return Restrict(node, axis, part, offset)


def direct_sum(g, root):
    """R2: contract a direct sum as the sum of its component contractions."""
    memo = {}
    for node in walk(root):
        value = rebuild(node, [memo[x.id] for x in children(node)])
        if isinstance(value, Reduce) and value.op == "sum" and value.axis in g.axes and g.axes[value.axis].sum_of:
            offset, terms = 0, []
            for part in g.axes[value.axis].sum_of:
                terms.append(Reduce("sum", part, _restrict(value.x, value.axis, part, offset)))
                offset += g.axes[part].size
            value = add_chain(terms)
        elif isinstance(value, Restrict) and isinstance(value.x, Concat) and value.axis == value.x.axis:
            value = dict(value.x.parts)[value.part]
        elif isinstance(value, Concat):
            contractions, products = [], []
            for _, part in value.parts:
                bound = []
                while isinstance(part, Reduce) and part.op == "sum":
                    bound.append(part.axis)
                    part = part.x
                contractions.append(tuple(bound))
                products.append(mul_factors(part))
            if contractions[0] and len(set(contractions)) == 1:
                part_axes = {a for a, _ in value.parts}
                shared = next((factor for factor in products[0] if not axes_of(factor) & part_axes and
                               all(any(struct_key(x) == struct_key(factor) for x in product) for product in products[1:])), None)
                if shared is not None:
                    rest = []
                    for (part, _), product in zip(value.parts, products):
                        i = next(i for i, x in enumerate(product) if struct_key(x) == struct_key(shared))
                        rest.append((part, mul_chain(product[:i] + product[i + 1:])))
                    if len({axes_of(x) - {part} for part, x in rest}) == 1:
                        value = shared * Concat(value.axis, rest)
                        for axis in reversed(contractions[0]):
                            value = Reduce("sum", axis, value)
        memo[node.id] = value
    return memo[root.id]


def distribute_static(g, root):
    """R3: distribute only a sum whose leaves are static in this training/inference step."""
    def common(a, b):
        left, right = mul_factors(a), mul_factors(b)
        for i, factor in enumerate(left):
            for j, other in enumerate(right):
                if struct_key(factor) != struct_key(other):
                    continue
                la, rb = mul_chain(left[:i] + left[i + 1:]), mul_chain(right[:j] + right[j + 1:])
                if is_static(g, la) and is_static(g, rb):
                    return factor, la, rb
        return None

    memo = {}
    for node in walk(root):
        value = rebuild(node, [memo[x.id] for x in children(node)])
        if isinstance(value, Binary) and value.op == "mul":
            for side, other in ((value.a, value.b), (value.b, value.a)):
                if isinstance(side, Binary) and side.op in ("add", "sub") and is_static(g, side):
                    value = Binary(side.op, other * side.a, other * side.b)
                    break
        elif isinstance(value, Reduce) and value.op == "sum" and isinstance(value.x, Binary) and value.x.op in ("add", "sub"):
            if common(value.x.a, value.x.b) is not None:
                value = Binary(value.x.op, Reduce("sum", value.axis, value.x.a), Reduce("sum", value.axis, value.x.b))
        elif isinstance(value, Binary) and value.op in ("add", "sub"):
            a, b = value.a, value.b
            if isinstance(a, Reduce) and isinstance(b, Reduce) and a.op == b.op == "sum" and a.axis == b.axis:
                shared = common(a.x, b.x)
                if shared is not None:
                    factor, left, right = shared
                    value = Reduce("sum", a.axis, factor * Binary(value.op, left, right))
        memo[node.id] = value
    return memo[root.id]


@dataclass(frozen=True)
class ENode:
    name: str
    out: str
    inputs: tuple
    root: object


@dataclass
class EClass:
    name: str
    axes: tuple
    dtype: str
    reference: object
    static: bool
    nodes: list = field(default_factory=list)


@dataclass
class Extraction:
    """Coupled op cuts of the e-graph, bound to graph tensors and fixed operation segments."""
    outputs: dict                     # optional op -> output classes (a coupled contract can have several)
    inputs: dict                      # optional op -> required classes
    sources: dict                     # logical class tensor -> equivalent physical producer/resident tensors
    residents: dict                   # static class -> its optional resident tensor
    leaves: frozenset = frozenset()
    required: frozenset = frozenset()

    def check(self, chosen, resident):
        available = {c: 1 for c in self.leaves}
        for op in chosen:
            for c in self.outputs.get(op, ()):
                available[c] = available.get(c, 0) + 1
        for c, tensor in self.residents.items():
            available[c] = available.get(c, 0) + (tensor in resident)
        if any(n > 1 for n in available.values()):
            raise ValueError("extraction selects multiple definitions of one value")
        need = set(self.required)
        need.update(c for op in chosen for c in self.inputs.get(op, ()))
        if any(available.get(c, 0) != 1 for c in need):
            raise ValueError("extraction uses a value without a selected producer or resident")


def value_sources(g, tensor):
    extraction = getattr(g, "extraction", None)
    if extraction is not None and tensor in extraction.sources:
        return extraction.sources[tensor]
    original = getattr(g, "recompute_aliases", {}).get(tensor)
    return (tensor, original) if original is not None else (tensor,)


def optional_ops(g):
    extraction = getattr(g, "extraction", None)
    return set(getattr(g, "optional", {}).values()) | (set(extraction.outputs) if extraction is not None else set())


def optional_residents(g):
    extraction = getattr(g, "extraction", None)
    return set(extraction.residents.values()) if extraction is not None else set()


class EGraph:
    """Each class has one semantic value; nodes are local expressions of already available classes.

    Static classes expose the resident alternative (R4) to extraction. The graph keeps all binary cuts of connected
    factor subsets (R1); an original n-ary contraction remains available when subset or storage limits exclude cuts.
    """

    def __init__(self, g, space):
        self.g, self.space = g, space
        self.sizes = {a: ax.size for a, ax in g.axes.items() if not ax.parts}
        self.classes, self.nodes, self.roots = {}, {}, {}
        self._expressions, self._regions = {}, 0

    def _class(self, key, root, order, dtype):
        name = "E_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if name not in self.classes:
            axes = axes_of(root)
            self.classes[name] = EClass(name, tuple(a for a in order if a in axes), dtype, root, is_static(self.g, root))
        return self.classes[name]

    def _node(self, out, inputs, root):
        key = (out.name, tuple(inputs), struct_key(canon(root)))
        name = "N_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if name not in self.nodes:
            node = ENode(name, out.name, tuple(inputs), root)
            self.nodes[name] = node
            out.nodes.append(name)

    def _value(self, name):
        return Tensor(name, self.classes[name].axes)

    def add(self, root, dtype="bf16"):
        """Saturate one region root, preserving its original expression as an executable choice."""
        if isinstance(root, Tensor) and root.name in self.g.tensors:
            dtype = self.g.tensors[root.name].dtype
        original = root
        key = (dtype, struct_key(canon(root)))
        if key in self._expressions:
            return self._expressions[key]
        region = self._regions
        self._regions += 1
        order = list(axes_of(root))
        order = [a for a in self.sizes if a in order]
        out = self._class((region, "root"), root, order, dtype)
        self._expressions[key] = out.name
        if isinstance(root, Binary) and root.op in ("add", "sub"):
            ins = (self.add(root.a, dtype), self.add(root.b, dtype))
            self._node(out, ins, Binary(root.op, *(self._value(n) for n in ins)))
        else:
            sp = to_sp(root, self.sizes, f"r{region}")
            self.sizes.update(sp.sizes)
            n = len(sp.factors)
            if n == 1 and not sp.bound:
                kids = children(original)
                if kids:
                    ins = tuple(self.add(x, dtype) for x in kids)
                    self._node(out, ins, rebuild(original, [self._value(n) for n in ins]))
                else:
                    self._node(out, (), original)
            else:
                self._contractions(region, out, sp, dtype)
        for alternative in (direct_sum(self.g, original), distribute_static(self.g, original)):
            if (dtype, struct_key(canon(alternative))) == key:
                continue
            other = self.add(alternative, dtype)
            for name in self.classes[other].nodes:
                node = self.nodes[name]
                self._node(out, node.inputs, node.root)
        return out.name

    def _contractions(self, region, out, sp, dtype):
        n = len(sp.factors)
        full = (1 << n) - 1
        axes = [axes_of(f) for f in sp.factors]
        final = axes_of(sp.root)
        order = list(out.axes) + [a for a in self.sizes if a not in out.axes]
        leaves = [self.classes[self.add(f, dtype)] for f in sp.factors]
        refs = [self._value(c.name) for c in leaves]
        original = mul_chain(refs)
        for axis in sp.bound:
            original = Reduce("sum", axis, original)
        self._node(out, [c.name for c in leaves], original)
        if n > self.space.max_region_factors:
            return
        largest = max(math.prod(self.sizes[a] for a in ax) for ax in axes) * DTYPE_BYTES[dtype]
        table = {1 << i: leaves[i] for i in range(n)}
        table[full] = out

        def connected(mask):
            ids = [i for i in range(n) if mask & (1 << i)]
            have, todo = {ids[0]}, set(ids[1:])
            while todo:
                reached = {i for i in todo if any(axes[i] & axes[j] or not axes[i] or not axes[j] for j in have)}
                if not reached:
                    return False
                have.update(reached)
                todo -= reached
            return True

        for count in range(2, n + 1):
            for ids in itertools.combinations(range(n), count):
                mask = sum(1 << i for i in ids)
                if not connected(mask):
                    continue
                present = set().union(*(axes[i] for i in ids))
                external = set().union(*(axes[i] for i in range(n) if not mask & (1 << i)))
                contracted = [a for a in sp.bound if a not in external and a not in final and (a in present or mask == full)]
                free = present - set(contracted)
                if mask != full and math.prod(self.sizes[a] for a in free) * DTYPE_BYTES[dtype] > largest * self.space.max_intermediate_ratio:
                    continue
                reference = mul_chain([sp.factors[i] for i in ids])
                for axis in contracted:
                    reference = Reduce("sum", axis, reference)
                cls = out if mask == full else self._class((region, mask), reference, order, dtype)
                made = False
                left = (mask - 1) & mask
                while left:
                    right = mask ^ left
                    if left & (1 << ids[0]) and left in table and right in table:
                        a, b = table[left], table[right]
                        value = self._value(a.name) * self._value(b.name)
                        for axis in contracted:
                            if axis in a.axes or axis in b.axes or axis not in present:
                                value = Reduce("sum", axis, value)
                        self._node(cls, (a.name, b.name), value)
                        made = True
                    left = (left - 1) & mask
                if made:
                    table[mask] = cls


def saturate(g, space):
    """Build the region equivalence graph from the stored global op roots."""
    from autokernel.mesh.semantics import _leaf_axes
    graph = EGraph(g, space)
    values = {}
    for op in g.ops:
        substitutions = {node.id: subst_axes(values[node.name], dict(zip(_leaf_axes(g, node.name), node.axes)))
                         for node in walk(op.roots.values()) if isinstance(node, Tensor) and node.name in values}
        roots = dict(zip(op.roots, replace(list(op.roots.values()), substitutions)))
        values.update(roots)
        for name, root in roots.items():
            if name in g.tensors:
                graph.roots[name] = graph.add(root, g.tensors[name].dtype)
    return graph
