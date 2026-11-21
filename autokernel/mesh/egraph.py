"""Multilinear equivalences and connected-subset contraction choices for graph extraction."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import itertools
import math

from autokernel.kernel.expr import (Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, add_chain,
                                   axes_of, canon, children, mul_chain, mul_factors, rebuild, refs, replace, struct_key, walk)
from autokernel.mesh.ir import DTYPE_BYTES


@dataclass(frozen=True)
class SP:
    factors: tuple
    bound: tuple
    sizes: dict
    root: object
    origins: dict


def to_sp(root, sizes, namespace="r"):
    """Flatten one product region, renaming only bindings that would collide when moved to its front.

    Nonlinear atoms keep their own binders. In particular, a row max and its dependent sums must retain the
    common fold axis used by contract derivation; they are not unrelated lexical bindings of this region.
    """
    sizes = dict(sizes)
    serial, origins, bindings = itertools.count(), {}, {}

    def collect(node):
        if isinstance(node, Reduce) and node.op == "sum":
            bindings[node.axis] = bindings.get(node.axis, 0) + 1
            collect(node.x)
        elif isinstance(node, Binary) and node.op == "mul":
            collect(node.a)
            collect(node.b)

    collect(root)
    free = axes_of(root)

    def fresh(axis):
        name = f"_{namespace}_{next(serial)}"
        while name in sizes:
            name = f"_{namespace}_{next(serial)}"
        sizes[name], origins[name] = sizes[axis], origins.get(axis, axis)
        return name

    memo = {}

    def scoped(node, ren, product=True):
        key = (node.id, tuple(sorted(ren.items())))
        if not product and key in memo:
            return memo[key]
        if isinstance(node, Tensor):
            value = Tensor(node.name, tuple(ren.get(a, a) for a in node.axes))
        elif isinstance(node, Reduce):
            flatten = product and node.op == "sum"
            outer = {a: b for a, b in ren.items() if a != node.axis}
            collision = node.axis in outer.values() or (flatten and
                        (node.axis in free or bindings[node.axis] > 1))
            axis = fresh(node.axis) if collision else node.axis
            value = Reduce(node.op, axis, scoped(node.x, {**outer, node.axis: axis}, flatten))
        elif isinstance(node, Mask):
            value = Mask(scoped(node.x, ren, False), ren.get(node.row_axis, node.row_axis), ren.get(node.col_axis, node.col_axis),
                         node.row_map, node.col_map, node.window)
        elif isinstance(node, Concat):
            value = Concat(ren.get(node.axis, node.axis), tuple((ren.get(a, a), scoped(x, ren, False)) for a, x in node.parts))
        elif isinstance(node, Restrict):
            value = Restrict(scoped(node.x, ren, False), ren.get(node.axis, node.axis), ren.get(node.part, node.part), node.offset)
        else:
            flatten = product and isinstance(node, Binary) and node.op == "mul"
            value = rebuild(node, [scoped(x, ren, flatten) for x in children(node)])
        if not product:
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
    return SP(tuple(factors), tuple(bound), sizes, root, origins)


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
    stats: tuple = ()                 # (statistic e-class, local expression), emitted with the coupled value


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


def window_sources(g, names):
    """Resolve logical ports to the unique producer selected inside one fusion window."""
    from autokernel.mesh.ir import Illegal
    ex = g.extraction
    if ex is None:
        return {}
    classes = [c for name in names for c in ex.outputs.get(name, ())]
    if len(classes) != len(set(classes)):
        raise Illegal("fusion window selects two definitions of one e-class")
    produced = {t for name in names for t in g.op_by_name(name).outputs}
    return {c: next(t for t in ex.sources[c] if t in produced) for c in classes}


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
        self.axis_origins = {}
        self.phase, self.phases, self.templates = "fwd", {}, {}

    def _class(self, key, root, order, dtype):
        name = "E_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if name not in self.classes:
            axes = axes_of(root)
            self.classes[name] = EClass(name, tuple(a for a in order if a in axes), dtype, root, is_static(self.g, root))
        return self.classes[name]

    def _node(self, out, inputs, root, stats=()):
        used = {n.name for n in walk([root, *(value for _, value in stats)]) if isinstance(n, Tensor)}
        inputs = tuple(dict.fromkeys(name for name in inputs if name in used))
        key = (out.name, tuple(inputs), struct_key(canon(root)),
               tuple((name, struct_key(canon(value))) for name, value in stats))
        name = "N_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if name not in self.nodes:
            node = ENode(name, out.name, tuple(inputs), root, tuple(stats))
            self.nodes[name] = node
            self.phases[name] = self.phase
            out.nodes.append(name)
        return self.nodes[name]

    def _value(self, name):
        cls = self.classes[name]
        return cls.reference if isinstance(cls.reference, Const) else Tensor(name, cls.axes)

    def add(self, root, dtype="bf16"):
        """Saturate one region root, preserving its original expression as an executable choice."""
        if isinstance(root, Tensor) and root.name in self.g.tensors:
            dtype = self.g.tensors[root.name].dtype
        root = canon(root)
        original = root
        key = (self.phase, dtype, struct_key(root))
        if key in self._expressions:
            return self._expressions[key]
        region = self._regions
        self._regions += 1
        order = list(axes_of(root))
        order = [a for a in self.sizes if a in order]
        out = self._class((region, "root"), root, order, dtype)
        self._expressions[key] = out.name
        coupled = self._coupled_contracts(root)
        if coupled:
            self._coupled(out, root, coupled, dtype)
        elif isinstance(root, Binary) and root.op in ("add", "sub"):
            ins = (self.add(root.a, dtype), self.add(root.b, dtype))
            self._node(out, ins, Binary(root.op, *(self._value(n) for n in ins)))
        else:
            sp = to_sp(root, self.sizes, f"r{region}")
            self.sizes.update(sp.sizes)
            self.axis_origins.update({a: self.axis_origins.get(b, b) for a, b in sp.origins.items()})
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
            if (self.phase, dtype, struct_key(canon(alternative))) == key:
                continue
            other = self.add(alternative, dtype)
            for name in self.classes[other].nodes:
                node = self.nodes[name]
                self._node(out, node.inputs, node.root, node.stats)
        return out.name

    @staticmethod
    def _coupled_contracts(root):
        from autokernel.kernel.contract import NotDerivable, derive_contract
        groups = {}
        for node in walk(root):
            if isinstance(node, Reduce):
                groups.setdefault(node.axis, []).append(node)
        out = []
        for axis, group in groups.items():
            ids = {n.id for n in group}
            if not any(refs(n.x, ids - {n.id}) for n in group):
                continue
            try:
                contract = derive_contract(group, axis)
            except NotDerivable:
                continue
            out.append(contract)
        # A normalization inside a score operand belongs to that operand's region. It must not absorb the
        # outer attention cut merely because its reductions appear in the fully inlined expression too.
        return [contract for contract in out if not any(
            contract is not other and all(any(refs(a.node.x, {b.node.id}) for a in other.accs) for b in contract.accs)
            for other in out)]

    def _score_cuts(self, name, seen=frozenset()):
        """Keep each score term's final contraction in the coupled op; its factors are class ports."""
        if name in seen:
            return
        cls = self.classes[name]
        if not any(isinstance(n, Reduce) for n in walk(cls.reference)):
            yield self._value(name)
            return
        for node_name in cls.nodes:
            node = self.nodes[node_name]
            if any(isinstance(n, Reduce) for n in walk(node.root)):
                yield node.root
                continue
            ports = {n.name: n for n in walk(node.root) if isinstance(n, Tensor)}
            choices = [tuple(self._score_cuts(n, seen | {name})) for n in ports]
            for selected in itertools.product(*choices):
                substitutions = {ports[n].id: value for n, value in zip(ports, selected)}
                yield replace(node.root, substitutions)

    def _coupled(self, out, root, contracts, dtype):
        """Cut at operands of the coupled reductions, never at their max/normalizer intermediates."""
        live = {a.node.id for contract in contracts for a in contract.accs}
        scores = {a.node.x.id: a.node.x for contract in contracts for a in contract.accs
                  if a.kind == "max" and a.norm is None}
        stats = []
        for contract in contracts:
            for acc in contract.accs:
                if acc.norm is None or acc.pulled or struct_key(acc.operand) != struct_key(acc.coupled_factor):
                    continue
                value = acc.norm.node + Unary("log" if acc.g == "exp" else "log2", acc.node)
                if acc.g == "exp2":
                    value = value * Const(math.log(2.0))
                cls = self.add(value, "fp32")
                if cls != out.name:
                    stats.append((cls, value))
        # Canonicalization above shares scores across the max and all dependent sums. One replacement therefore
        # chooses the same contraction tree for every use; independently choosing each occurrence is not an extraction.
        ports = {}

        def frontier(node):
            if node.id in scores or isinstance(node, Const):
                return
            if node.id in live or refs(node, live):
                for child in children(node):
                    frontier(child)
            else:
                ports[node.id] = self._value(self.add(node, dtype))

        frontier(root)
        for _, value in stats:
            frontier(value)
        choices = [tuple(self._score_cuts(self.add(score, dtype))) for score in scores.values()]
        emitted = set()
        for selected in itertools.product(*choices):
            substitutions = {**ports, **dict(zip(scores, selected))}
            values = replace([root, *(value for _, value in stats)], substitutions)
            ins = tuple(dict.fromkeys(n.name for n in walk(values) if isinstance(n, Tensor)))
            key = tuple(struct_key(value) for value in values)
            if key not in emitted:
                self._node(out, ins, values[0], tuple((name, value) for (name, _), value in zip(stats, values[1:])))
                emitted.add(key)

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


def _rename_free(root, mapping, sizes, origins, namespace):
    """Apply a tensor read's axis view without capturing a producer's private reduction axes."""
    free = axes_of(root)
    mapping = {a: b for a, b in mapping.items() if a in free and a != b}
    if not mapping:
        return root
    if len({mapping.get(a, a) for a in free}) != len(free):
        raise ValueError("tensor read identifies distinct free axes")
    memo, renamed, serial = {}, {}, itertools.count()

    def visit(node, ren):
        key = (node.id, tuple(sorted(ren.items())))
        if key in memo:
            return memo[key]
        if isinstance(node, Tensor):
            value = Tensor(node.name, tuple(ren.get(a, a) for a in node.axes))
        elif isinstance(node, Reduce):
            local = {a: b for a, b in ren.items() if a != node.axis}
            axis = node.axis
            if axis in local.values():
                scope = (axis, tuple(sorted(local.items())))
                if scope not in renamed:
                    axis = f"_{namespace}_{next(serial)}"
                    while axis in sizes:
                        axis = f"_{namespace}_{next(serial)}"
                    sizes[axis], origins[axis] = sizes[node.axis], origins.get(node.axis, node.axis)
                    renamed[scope] = axis
                axis = renamed[scope]
            value = Reduce(node.op, axis, visit(node.x, {**local, node.axis: axis}))
        elif isinstance(node, Mask):
            value = Mask(visit(node.x, ren), ren.get(node.row_axis, node.row_axis), ren.get(node.col_axis, node.col_axis),
                         node.row_map, node.col_map, node.window)
        elif isinstance(node, Concat):
            value = Concat(ren.get(node.axis, node.axis), tuple((ren.get(a, a), visit(x, ren)) for a, x in node.parts))
        elif isinstance(node, Restrict):
            value = Restrict(visit(node.x, ren), ren.get(node.axis, node.axis), ren.get(node.part, node.part), node.offset)
        else:
            value = rebuild(node, [visit(x, ren) for x in children(node)])
        memo[key] = value
        return value

    return visit(root, mapping)


def saturate(g, space):
    """Build the region equivalence graph from the stored global op roots."""
    from autokernel.mesh.semantics import _leaf_axes
    graph = EGraph(g, space)
    values = {}
    for i, op in enumerate(g.ops):
        if not op.roots or op.phase == "opt":
            continue
        graph.phase = op.phase
        substitutions = {node.id: _rename_free(values[node.name], dict(zip(_leaf_axes(g, node.name), node.axes)),
                                              graph.sizes, graph.axis_origins, f"read{i}_{j}")
                         for j, node in enumerate(walk(op.roots.values())) if isinstance(node, Tensor) and node.name in values}
        roots = dict(zip(op.roots, replace(list(op.roots.values()), substitutions)))
        values.update(roots)
        for name, root in roots.items():
            if name in g.tensors:
                graph.roots[name] = graph.add(root, g.tensors[name].dtype)
        # The declared cuts remain alternatives. This also keeps a shared nonlinear producer (e.g. one norm
        # feeding several projections) available when saturation discovers contractions spanning its consumers.
        inputs, input_names = {}, {}
        for node in walk(op.roots.values()):
            if not isinstance(node, Tensor) or node.name not in g.tensors:
                continue
            storage = _leaf_axes(g, node.name)
            cls = graph.roots.get(node.name)
            if cls is None:
                cls = graph.add(Tensor(node.name, storage), g.tensors[node.name].dtype)
            ren = dict(zip(storage, node.axes))
            inputs[node.id] = Tensor(cls, tuple(ren.get(a, a) for a in graph.classes[cls].axes))
            input_names[node.name] = cls
        local = dict(zip(op.roots, replace(list(op.roots.values()), inputs)))
        for name in op.outputs:
            if name not in local or name in op.stats:
                continue
            stats = tuple((graph.roots[t], local[t]) for t in op.stats if t in graph.roots)
            local_values = [local[name], *(value for _, value in stats)]
            ports = tuple(dict.fromkeys(n.name for n in walk(local_values) if isinstance(n, Tensor)))
            node = graph._node(graph.classes[graph.roots[name]], ports, local[name], stats)
            from dataclasses import replace as replace_record
            graph.templates[node.name] = replace_record(op, inputs=tuple(input_names[t] for t in op.inputs))
    return graph
