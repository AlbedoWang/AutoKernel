"""Multilinear equivalences and connected-subset contraction choices for graph extraction."""
from __future__ import annotations

from dataclasses import dataclass, field, replace as replace_record
import hashlib
import itertools
import math

from autokernel.kernel.expr import (Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, add_chain, add_terms,
                                   axes_of, canon, children, mul_chain, mul_factors, rebuild, refs, replace, struct_key, walk)
from autokernel.mesh.ir import DTYPE_BYTES


@dataclass(frozen=True)
class SP:
    factors: tuple
    bound: tuple
    sizes: dict
    root: object
    origins: dict
    folds: tuple = ()                 # (factor index, coupled axes); these factors stay inside their closing contraction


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
        elif isinstance(node, (Concat, Restrict)):
            value = _rename_free(node, ren, sizes, origins, namespace)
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
    """Prove that a value depends only on state and parameters the step leaves unchanged."""
    updated = {op.inputs[0] for op in g.ops if op.phase == "opt"}
    proven, active = set(), set()

    def static(expr):
        for node in walk(expr):
            if not isinstance(node, Tensor) or node.name in proven:
                continue
            name = node.name
            if (name not in g.params or g.tensors[name].role not in ("state", "param")
                    or name in updated or name in active or g.producer(name) is not None):
                return False
            if name in g.definitions:
                active.add(name)
                if not static(g.definitions[name]):
                    return False
                active.remove(name)
            proven.add(name)
        return True

    return static(root)


def direct_sum(g, root, sizes, origins, namespace):
    """R2: rewrite contractions and complete partitions of direct-sum axes."""
    serial = itertools.count()

    def fresh(part):
        name = f"_{namespace}_{next(serial)}"
        while name in sizes:
            name = f"_{namespace}_{next(serial)}"
        sizes[name], origins[name] = sizes[part], origins.get(part, part)
        return name

    def restrict(node, axis, part, offset):
        if axis not in axes_of(node):
            return node
        if isinstance(node, Concat) and node.axis == axis:
            base = 0
            for component, value in node.parts:
                width = sizes[component]
                if base == offset and width == sizes[part]:
                    return _rename_free(value, {component: part}, sizes, origins, namespace)
                base += width
        if isinstance(node, (Binary, Unary)):
            return rebuild(node, [restrict(x, axis, part, offset) for x in children(node)])
        if isinstance(node, Reduce) and node.axis != part:
            operand = restrict(node.x, axis, part, offset)
            if node.axis in axes_of(operand):
                return Reduce(node.op, node.axis, operand)
        # Keep the restriction outside a reduction when moving it would lose or capture an axis.
        return Restrict(node, axis, part, offset)

    memo = {}
    for node in walk(root):
        value = rebuild(node, [memo[x.id] for x in children(node)])
        if isinstance(value, Reduce) and value.op == "sum":
            axis = g.axes.get(origins.get(value.axis, value.axis))
            if axis is not None and axis.sum_of:
                free = axes_of(value.x)
                offset, terms = 0, []
                for part in axis.sum_of:
                    bound = fresh(part) if part in free else part
                    terms.append(Reduce("sum", bound, restrict(value.x, value.axis, bound, offset)))
                    offset += sizes[part]
                value = add_chain(terms)
        elif (isinstance(value, Restrict) and isinstance(value.x, (Binary, Unary, Reduce, Concat))
              and value.offset + sizes[value.part] <= sizes[value.axis]):
            # A masked normalizer needs its mask visible to the kernel's empty-row handling.
            if isinstance(value.x, Concat) or not any(isinstance(n, Mask) for n in walk(value.x)):
                piece = restrict(value.x, value.axis, value.part, value.offset)
                if axes_of(piece) == axes_of(value):
                    value = piece
        elif isinstance(value, Concat):
            first = value.parts[0][1]
            if isinstance(first, Restrict):
                source_key = struct_key(first.x)
                offset = 0
                for part, piece in value.parts:
                    if (not isinstance(piece, Restrict) or piece.axis != value.axis or
                            piece.part != part or piece.offset != offset or
                            struct_key(piece.x) != source_key):
                        break
                    offset += sizes[part]
                else:
                    if offset == sizes[value.axis]:
                        memo[node.id] = first.x
                        continue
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
                    bound = contractions[0]
                    if value.axis in bound:
                        # Leave the concatenated output axis free when moving the sums over it.
                        axis = fresh(value.axis)
                        parts, operands = zip(*rest)
                        shared, *operands = _rename_free_many([shared, *operands], {value.axis: axis},
                                                            sizes, origins, namespace)
                        rest = tuple(zip(parts, operands))
                        bound = tuple(axis if a == value.axis else a for a in bound)
                    value = shared * Concat(value.axis, rest)
                    for axis in reversed(bound):
                        value = Reduce("sum", axis, value)
        memo[node.id] = value
    return memo[root.id]


def distribute_static(g, root, static=None):
    """R3: distribute only a sum whose leaves are static in this training/inference step."""
    static = static or (lambda value: is_static(g, value))
    def common(a, b):
        left, right = mul_factors(a), mul_factors(b)
        for i, factor in enumerate(left):
            for j, other in enumerate(right):
                if struct_key(factor) != struct_key(other):
                    continue
                la, rb = mul_chain(left[:i] + left[i + 1:]), mul_chain(right[:j] + right[j + 1:])
                if static(la) and static(rb):
                    return factor, la, rb
        return None

    memo = {}
    for node in walk(root):
        value = rebuild(node, [memo[x.id] for x in children(node)])
        if isinstance(value, Binary) and value.op == "mul":
            for side, other in ((value.a, value.b), (value.b, value.a)):
                if isinstance(side, Binary) and side.op in ("add", "sub") and static(side):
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


def _pull_invariants(root):
    """Canonical R-DEFER-out: leave a row normalization outside the contraction it scales."""
    memo = {}
    for node in walk(root):
        value = rebuild(node, [memo[x.id] for x in children(node)])
        if isinstance(value, Reduce) and value.op == "sum":
            factors = mul_factors(value.x)
            inside = [x for x in factors if value.axis in axes_of(x)]
            outside = [x for x in factors if value.axis not in axes_of(x)]
            if inside and outside:
                value = mul_chain([*outside, Reduce("sum", value.axis, mul_chain(inside))])
        memo[node.id] = value
    return canon(memo[root.id])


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

    def _reuse_parents(self, aliases):
        """A restricted source view may reuse a saved value only when its enclosing class also chooses reuse."""
        renamed = {c: a for a, c in aliases.items() if a in self.sources and c in self.sources}
        choices = {c: frozenset(self.sources[c]) for c in renamed}
        by_source = {}
        for cls, sources in choices.items():
            for source in sources:
                by_source.setdefault(source, set()).add(cls)
        parents = {}
        for cls, sources in choices.items():
            if not sources:
                continue
            candidates = by_source[min(sources)]
            parent = min((c for c in candidates if sources <= choices[c]), key=lambda c: (-len(choices[c]), c))
            if parent != cls:
                parents[renamed[cls]] = renamed[parent]
        return parents

    def check(self, chosen, resident, aliases=None):
        available = {c: 1 for c in self.leaves}
        for op in chosen:
            for c in self.outputs.get(op, ()):
                available[c] = available.get(c, 0) + 1
        for c, tensor in self.residents.items():
            available[c] = available.get(c, 0) + (tensor in resident)
        if any(n > 1 for n in available.values()):
            raise ValueError("extraction selects multiple definitions of one value")
        aliases = aliases or {}
        parents = self._reuse_parents(aliases)
        reuse = {alias for alias, original in aliases.items()
                 if alias in self.sources and original in self.sources
                 and not available.get(alias, 0) and available.get(original, 0) == 1}
        while missing := {alias for alias in reuse if alias in parents and parents[alias] not in reuse}:
            reuse.difference_update(missing)
        available.update(dict.fromkeys(reuse, 1))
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
    if extraction is None:
        return set()
    derived = set(extraction.residents.values())
    definitions = [g.definitions[t] for t in sorted(derived & g.definitions.keys())]
    initializer_inputs = set()
    while definitions:
        reads = {node.name for node in walk(definitions) if isinstance(node, Tensor)} - initializer_inputs
        initializer_inputs.update(reads)
        definitions = [g.definitions[t] for t in sorted(reads & g.definitions.keys())]
    updated = {op.inputs[0] for op in g.ops if op.phase == "opt"}
    # A definition can read its primary values at initialization without keeping them in the step's arena.
    primary = initializer_inputs & g.params.keys()
    return derived | primary.difference(updated, g.outputs)


def window_sources(g, names):
    """Resolve logical ports to the unique producer selected inside one fusion window."""
    from autokernel.mesh.ir import Illegal
    ex = g.extraction
    if ex is None:
        return {}
    bindings = {}
    for name in names:
        produced = set(g.op_by_name(name).outputs)
        for cls in ex.outputs.get(name, ()):
            if cls in bindings:
                raise Illegal(f"fusion window selects two definitions of {cls}")
            sources = produced.intersection(ex.sources[cls])
            if len(sources) != 1:
                raise Illegal(f"{name}: expected one output binding for {cls}")
            bindings[cls], = sources
    return bindings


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
        self._tensor_numbers = {name: i for i, name in enumerate(g.tensors)}
        self._axis_numbers = {name: i for i, name in enumerate(self.sizes)}
        self._open, self._atoms = {}, {}
        self._equalities, self._class_phases = [], {}
        self.statistics = set()

    def _signature(self, root):
        """Names-free expression identity with lexical bound axes and fixed graph boundary identities."""
        def rec(node, bound, depth=0):
            def axis(a):
                if a in bound:
                    return bound[a]
                if a not in self._axis_numbers:
                    self._axis_numbers[a] = len(self._axis_numbers)
                return ("free", self._axis_numbers[a])

            def scoped(a, child):
                return rec(child, {**bound, a: ("bound", depth)}, depth + 1)

            if isinstance(node, Tensor):
                name = ("class", node.name) if node.name in self.classes else ("input", self._tensor_numbers[node.name])
                return "T", name, tuple(axis(a) for a in node.axes)
            if isinstance(node, Const):
                return "C", node.value
            if isinstance(node, Reduce):
                return "R", node.op, self.sizes[node.axis], scoped(node.axis, node.x)
            if isinstance(node, Binary) and node.op in ("mul", "add"):
                factors = mul_factors(node) if node.op == "mul" else add_terms(node)
                return "B", node.op, tuple(sorted((rec(x, bound, depth) for x in factors), key=repr))
            if isinstance(node, Binary):
                return "B", node.op, rec(node.a, bound, depth), rec(node.b, bound, depth)
            if isinstance(node, Unary):
                return "U", node.fn, rec(node.x, bound, depth)
            if isinstance(node, Mask):
                return "M", axis(node.row_axis), axis(node.col_axis), node.row_map, node.col_map, node.window, rec(node.x, bound, depth)
            if isinstance(node, Concat):
                return "CAT", axis(node.axis), tuple((self.sizes[a], scoped(a, x)) for a, x in node.parts)
            if isinstance(node, Restrict):
                return ("AT", axis(node.part), self.sizes[node.part], self.sizes[node.axis], node.offset,
                        scoped(node.axis, node.x))
            raise TypeError(type(node))
        return rec(root, {})

    def _class(self, root, order, dtype):
        root = _pull_invariants(root)
        key = self.phase, dtype, self._signature(root)
        name = self._expressions.get(key)
        if name is not None:
            return self.classes[name]
        name = "E_" + hashlib.sha256(repr(key).encode()).hexdigest()[:16]
        if name not in self.classes:
            axes = axes_of(root)
            self.classes[name] = EClass(name, tuple(a for a in order if a in axes), dtype, root, is_static(self.g, root))
            self._class_phases[name] = self.phase
        self._expressions[key] = name
        return self.classes[name]

    def _node(self, out, inputs, root, stats=()):
        used = {n.name for n in walk([root, *(value for _, value in stats)]) if isinstance(n, Tensor)}
        inputs = tuple(dict.fromkeys(name for name in inputs if name in used))
        key = (out.name, tuple(inputs), self._signature(canon(root)),
               tuple((name, self._signature(canon(value))) for name, value in stats))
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

    def _bind_cut(self, root, values):
        """Apply one extraction choice per class in every read's logical axis order."""
        views, substitutions = {}, {}
        for read in walk(root):
            if not isinstance(read, Tensor) or read.name not in values:
                continue
            key = (read.name, read.axes)
            if key not in views:
                storage = self.classes[read.name].axes
                views[key] = _rename_free(values[read.name], dict(zip(storage, read.axes)),
                                          self.sizes, self.axis_origins, f"cut{self._regions}_{len(views)}")
            substitutions[read.id] = views[key]
        return replace(root, substitutions)

    def add(self, root, dtype="bf16"):
        """Saturate one region root, preserving its original expression as an executable choice."""
        if isinstance(root, Tensor) and root.name in self.classes and root.axes == self.classes[root.name].axes:
            return root.name
        replacements = {}
        for i, node in enumerate(walk(root)):
            if isinstance(node, Tensor) and node.name in self.classes:
                cls = self.classes[node.name]
                if self._class_phases[node.name] != self.phase and not cls.static:
                    continue                   # saved values cross phases only through explicit recompute choices
                replacements[node.id] = _rename_free(cls.reference, dict(zip(cls.axes, node.axes)), self.sizes,
                                                     self.axis_origins, f"class{self._regions}_{i}")
        root = replace(root, replacements)
        if isinstance(root, Tensor) and root.name in self.g.tensors:
            dtype = self.g.tensors[root.name].dtype
        root = _pull_invariants(root)
        original = root
        key = (self.phase, dtype, self._signature(root))
        if key in self._expressions:
            return self._expressions[key]
        region = self._regions
        self._regions += 1
        order = list(axes_of(root))
        order = [a for a in self.sizes if a in order]
        out = self._class(root, order, dtype)
        coupled = self._coupled_contracts(root)
        if coupled:
            self._coupled(out, root, coupled, dtype)
            if any(acc.norm is not None for contract in coupled for acc in contract.accs):
                sp = to_sp(root, self.sizes, f"r{region}")
                if sp.bound and len(sp.factors) > 1:
                    self.sizes.update(sp.sizes)
                    self.axis_origins.update({a: self.axis_origins.get(b, b) for a, b in sp.origins.items()})
                    sp = self._normalized_factors(sp)
                    if sp.folds:
                        self._contractions(region, out, sp, dtype)
        elif isinstance(root, Binary) and root.op in ("add", "sub"):
            ins = (self.add(root.a, dtype), self.add(root.b, dtype))
            self._node(out, ins, Binary(root.op, *(self._value(n) for n in ins)))
            self._additive_cuts(out, root.op, ins, dtype)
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
                    ins = (original.name,) if isinstance(original, Tensor) and original.name in self.classes else ()
                    self._node(out, ins, original)
            else:
                self._contractions(region, out, sp, dtype)
        for alternative in (direct_sum(self.g, original, self.sizes, self.axis_origins, f"sum{region}"),
                            distribute_static(self.g, original)):
            if (self.phase, dtype, self._signature(_pull_invariants(alternative))) == key:
                continue
            other = self.add(alternative, dtype)
            self._equalities.append((out.name, other))
            for name in self.classes[other].nodes:
                node = self.nodes[name]
                self._node(out, node.inputs, node.root, node.stats)
        return out.name

    def _additive_cuts(self, out, operator, inputs, dtype):
        """R3 also sees R1 choices of the summands, so XW + (XA)B can expose X(W + AB)."""
        def static(value):
            return all(self.classes[n.name].static if n.name in self.classes else is_static(self.g, n)
                       for n in walk(value) if isinstance(n, Tensor))

        def sums(name):
            grouped = {}
            if self._class_phases[name] != self.phase:
                return grouped
            for node_name in tuple(self.classes[name].nodes):
                node = self.nodes[node_name]
                if not node.stats and isinstance(node.root, Reduce) and node.root.op == "sum":
                    grouped.setdefault(node.root.axis, []).append(node.root)
            return grouped

        left, right = (sums(name) for name in inputs)
        for axis in sorted(left.keys() & right.keys()):
            for a, b in itertools.product(left[axis], right[axis]):
                joined = Binary(operator, a, b)
                alternative = distribute_static(self.g, joined, static)
                if self._signature(canon(joined)) == self._signature(canon(alternative)):
                    continue
                other = self.add(alternative, dtype)
                self._equalities.append((out.name, other))
                for name in tuple(self.classes[other].nodes):
                    node = self.nodes[name]
                    self._node(out, node.inputs, node.root, node.stats)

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
        if self._class_phases[name] != self.phase or not any(isinstance(n, Reduce) for n in walk(cls.reference)):
            yield self._value(name)
            return
        for node_name in cls.nodes:
            node = self.nodes[node_name]
            if any(isinstance(n, Reduce) for n in walk(node.root)):
                yield node.root
                continue
            ports = tuple(dict.fromkeys(n.name for n in walk(node.root) if isinstance(n, Tensor) and n.name in self.classes))
            choices = [tuple(self._score_cuts(n, seen | {name})) for n in ports]
            for selected in itertools.product(*choices):
                yield self._bind_cut(node.root, dict(zip(ports, selected)))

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
                self.statistics.add(cls)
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

    def _normalized_factors(self, sp):
        """Keep the shifted numerator and its row normalizer as one factor during R1 enumeration."""
        groups = []
        for contract in self._coupled_contracts(sp.root):
            if not any(acc.norm is not None for acc in contract.accs):
                continue
            live = {acc.node.id for acc in contract.accs}
            ids = {i for i, factor in enumerate(sp.factors) if refs(factor, live)}
            if not (any(contract.axis in axes_of(sp.factors[i]) for i in ids) and
                    any(contract.axis not in axes_of(sp.factors[i]) for i in ids)):
                continue
            axes = {contract.axis}
            merged = []
            for members, folds in groups:
                if members & ids:
                    ids |= members
                    axes |= folds
                else:
                    merged.append((members, folds))
            groups = [*merged, (ids, axes)]
        grouped = {i: (members, folds) for members, folds in groups for i in members}
        factors, folds = [], []
        for i, factor in enumerate(sp.factors):
            if i not in grouped:
                factors.append(factor)
                continue
            members, axes = grouped[i]
            if i != min(members):
                continue
            folds.append((len(factors), tuple(sorted(axes))))
            factors.append(canon(mul_chain([sp.factors[j] for j in sorted(members)])))
        return SP(tuple(factors), sp.bound, sp.sizes, sp.root, sp.origins, tuple(folds))

    def _operand_cuts(self, name, seen=frozenset()):
        if name in seen:
            return
        if self._class_phases[name] != self.phase or not self._open.get(name):
            yield self._value(name)
            return
        if name in self._atoms:
            yield self._atoms[name]
            return
        for node_name in self.classes[name].nodes:
            node = self.nodes[node_name]
            ports = tuple(dict.fromkeys(n.name for n in walk(node.root) if isinstance(n, Tensor) and n.name in self.classes))
            choices = [tuple(self._operand_cuts(port, seen | {name})) for port in ports]
            for selected in itertools.product(*choices):
                yield self._bind_cut(node.root, dict(zip(ports, selected)))

    def _contraction_node(self, out, inputs, root, dtype):
        if self._open.get(out.name) or not any(self._open.get(name) for name in inputs):
            self._node(out, inputs, root)
            return
        ports = tuple(dict.fromkeys(inputs))
        choices = [tuple(self._operand_cuts(name)) for name in ports]
        for selected in itertools.product(*choices):
            value = _pull_invariants(self._bind_cut(root, dict(zip(ports, selected))))
            contracts = self._coupled_contracts(value)
            if contracts:
                self._coupled(out, value, contracts, dtype)
            else:
                ins = tuple(dict.fromkeys(n.name for n in walk(value) if isinstance(n, Tensor) and n.name in self.classes))
                self._node(out, ins, value)

    def _contractions(self, region, out, sp, dtype):
        n = len(sp.factors)
        full = (1 << n) - 1
        axes = [axes_of(f) for f in sp.factors]
        final = axes_of(sp.root)
        order = list(out.axes) + [a for a in self.sizes if a not in out.axes]
        leaves = [self.classes[self.add(f, dtype)] for f in sp.factors]
        for i, folds in sp.folds:
            cls = leaves[i]
            self._open.setdefault(cls.name, set()).update(set(folds) & set(cls.axes))
            self._atoms[cls.name] = sp.factors[i]
        refs = [self._value(c.name) for c in leaves]
        original = mul_chain(refs)
        for axis in sp.bound:
            original = Reduce("sum", axis, original)
        self._contraction_node(out, [c.name for c in leaves], original, dtype)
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
                cls = out if mask == full else self._class(reference, order, dtype)
                open_axes = set().union(*(self._open.get(leaves[i].name, set()) for i in ids)) & free
                if open_axes:
                    self._open.setdefault(cls.name, set()).update(open_axes)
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
                        self._contraction_node(cls, (a.name, b.name), value, dtype)
                        made = True
                    left = (left - 1) & mask
                if made:
                    table[mask] = cls

    def rebuild(self):
        """Close congruence after saturation, then rebuild nodes against one storage order per value."""
        from autokernel.mesh.ir import Illegal
        parent = {name: name for name in self.classes}

        def find(name):
            root = name
            while parent[root] != root:
                root = parent[root]
            while name != root:
                next_name = parent[name]
                parent[name] = root
                name = next_name
            return root

        def union(a, b):
            a, b = find(a), find(b)
            if a == b:
                return False
            ca, cb = self.classes[a], self.classes[b]
            if ca.dtype != cb.dtype or self._class_phases[a] != self._class_phases[b]:
                return False                       # storage casts and execution phases retain separate availability
            if set(ca.axes) != set(cb.axes):
                raise Illegal("an e-graph equivalence changes its free axes")
            root, other = sorted((a, b))
            parent[other] = root
            return True

        def canonical(roots):
            replacements = {}
            for node in walk(roots):
                if not isinstance(node, Tensor) or node.name not in parent:
                    continue
                name = find(node.name)
                source, target = self.classes[node.name], self.classes[name]
                if len(node.axes) != len(source.axes):
                    raise Illegal(f"{node.name}: class read does not match its storage rank")
                view = dict(zip(source.axes, node.axes))
                replacements[node.id] = Tensor(name, tuple(view[a] for a in target.axes))
            return canon(replace(roots, replacements))

        for a, b in self._equalities:
            union(a, b)
        changed = True
        while changed:
            changed, expressions = False, {}
            for node in self.nodes.values():
                values = canonical([node.root, *(value for _, value in node.stats)])
                outputs = [node.out, *(name for name, _ in node.stats)]
                for name, value in zip(outputs, values):
                    name = find(name)
                    if isinstance(value, Tensor) and value.name in parent and value.axes == self.classes[value.name].axes:
                        changed |= union(name, value.name)
                    key = self._class_phases[name], self.classes[name].dtype, self._signature(value)
                    if key in expressions:
                        changed |= union(name, expressions[key])
                    else:
                        expressions[key] = name

        groups = {}
        for name in self.classes:
            groups.setdefault(find(name), []).append(name)
        classes = {}
        for name, members in groups.items():
            representative = self.classes[name]
            static = next((self.classes[m] for m in members if self.classes[m].static), None)
            classes[name] = EClass(name, representative.axes, representative.dtype,
                                   static.reference if static is not None else representative.reference,
                                   static is not None)
        old_nodes, old_templates, old_phases = self.nodes, self.templates, self.phases
        rebuilt = []
        for name, node in old_nodes.items():
            values = canonical([node.root, *(value for _, value in node.stats)])
            out = find(node.out)
            stats = {}
            for (cls, _), value in zip(node.stats, values[1:]):
                cls = find(cls)
                if cls != out:
                    stats[cls] = value
            inputs = tuple(dict.fromkeys(n.name for n in walk([values[0], *stats.values()])
                                         if isinstance(n, Tensor) and n.name in parent))
            if {out, *stats} & set(inputs):
                continue                       # a definition requiring its own output cannot ground an extraction
            template = old_templates.get(name)
            if template is not None:
                template = replace_record(template, inputs=tuple(find(t) if t in parent else t for t in template.inputs))
            rebuilt.append((out, inputs, values[0], tuple(stats.items()), old_phases[name], template))
        self.classes, self.nodes, self.templates, self.phases = classes, {}, {}, {}
        for out, inputs, root, stats, phase, template in rebuilt:
            self.phase = phase
            node = self._node(classes[out], inputs, root, stats)
            if template is not None:
                self.templates.setdefault(node.name, template)
        self.roots = {name: find(cls) for name, cls in self.roots.items()}
        self.statistics = {find(name) for name in self.statistics}
        self._class_phases = {name: self._class_phases[name] for name in classes}
        self._expressions = {key: find(name) for key, name in self._expressions.items()}
        opened = {}
        for name, axes in self._open.items():
            opened.setdefault(find(name), set()).update(axes)
        self._open = opened
        self._atoms = {find(name): root for name, root in self._atoms.items()}
        self._equalities = []


def _rename_free(root, mapping, sizes, origins, namespace):
    """Apply a tensor read's axis view without capturing a producer's private reduction axes."""
    return _rename_free_many([root], mapping, sizes, origins, namespace)[0]


def _rename_free_many(roots, mapping, sizes, origins, namespace, avoid=()):
    """Shared scope rewrite for coupled outputs; `avoid` reserves axes for their free/output dimensions."""
    free = set().union(*(axes_of(root) for root in roots))
    mapping = {a: b for a, b in mapping.items() if a in free and a != b}
    if not mapping and not avoid:
        return roots
    if len({mapping.get(a, a) for a in free}) != len(free):
        raise ValueError("tensor read identifies distinct free axes")
    memo, renamed, serial = {}, {}, itertools.count()

    def binder(axis, ren, reserved=()):
        local = {a: b for a, b in ren.items() if a != axis}
        name = axis
        if axis in local.values() or axis in avoid or axis in reserved:
            scope = (axis, tuple(sorted(local.items())))
            if scope not in renamed:
                name = f"_{namespace}_{next(serial)}"
                while name in sizes:
                    name = f"_{namespace}_{next(serial)}"
                sizes[name], origins[name] = sizes[axis], origins.get(axis, axis)
                renamed[scope] = name
            name = renamed[scope]
        return name, {**local, axis: name}

    def visit(node, ren):
        key = (node.id, tuple(sorted(ren.items())))
        if key in memo:
            return memo[key]
        if isinstance(node, Tensor):
            value = Tensor(node.name, tuple(ren.get(a, a) for a in node.axes))
        elif isinstance(node, Reduce):
            axis, local = binder(node.axis, ren)
            value = Reduce(node.op, axis, visit(node.x, local))
        elif isinstance(node, Mask):
            value = Mask(visit(node.x, ren), ren.get(node.row_axis, node.row_axis), ren.get(node.col_axis, node.col_axis),
                         node.row_map, node.col_map, node.window)
        elif isinstance(node, Concat):
            axis = ren.get(node.axis, node.axis)
            parts = []
            for a, x in node.parts:
                part, local = binder(a, ren, (axis,))
                parts.append((part, visit(x, local)))
            value = Concat(axis, parts)
        elif isinstance(node, Restrict):
            part = ren.get(node.part, node.part)
            axis, local = binder(node.axis, ren, (part,))
            # The view's output index is not a free coordinate of the sliced expression.
            local.pop(node.part, None)
            value = Restrict(visit(node.x, local), axis, part, node.offset)
        else:
            value = rebuild(node, [visit(x, ren) for x in children(node)])
        memo[key] = value
        return value

    return [visit(root, mapping) for root in roots]


def saturate(g, space):
    """Build the region equivalence graph from the stored global op roots."""
    from autokernel.mesh.semantics import _leaf_axes
    graph = EGraph(g, space)
    values = {}
    for i, op in enumerate(g.ops):
        if not op.roots or op.phase == "opt":
            continue
        graph.phase = op.phase
        substitutions = {}
        for j, node in enumerate(walk(op.roots.values())):
            if not isinstance(node, Tensor) or node.name not in values:
                continue
            value = values[node.name]
            producer = g.producer(node.name)
            if producer.phase != op.phase:
                cls = graph.classes[graph.roots[node.name]]
                value = Tensor(cls.name, cls.axes)
            substitutions[node.id] = _rename_free(value, dict(zip(_leaf_axes(g, node.name, producer), node.axes)),
                                                  graph.sizes, graph.axis_origins, f"read{i}_{j}")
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
            else:
                storage = _leaf_axes(g, node.name, g.producer(node.name))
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
            graph.templates[node.name] = replace_record(op, inputs=tuple(input_names[t] for t in op.inputs if t in input_names))
    graph.rebuild()
    return graph
