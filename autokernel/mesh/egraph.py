"""The e-graph's records (classes, nodes, the extraction the MILP chooses from), the queries of an extracted graph, and
the capture-free renaming of expressions that move between scopes; the e-graph itself is built by mesh/saturate.py."""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools

from autokernel.kernel.expr import Concat, Mask, Reduce, Restrict, Tensor, axes_of, children, rebuild, walk


def _axes_in(roots):
    """every axis name an expression uses (free or bound): the free axes of all its subexpressions"""
    cache = {}
    return {a for node in walk(list(roots)) for a in axes_of(node, cache)}


def _fresh_name(namespace, axis, sizes, origins, taken):
    """a new binder for `axis`, named by the rewrite (namespace), the axis it stands for and the first index whose name
    the rewritten expression does not use (taken) -- the same name for the same binder of isomorphic regions, which
    subgraph clustering compares by name.  The name determines the axis it stands for, so another region's binder of
    that name stands for the same axis (one size, one origin): binders are local to their expressions"""
    origin = origins.get(axis, axis)
    name = next(n for n in (f"_{namespace}_{origin}_{k}" for k in itertools.count()) if n not in taken)
    if sizes.get(name, sizes[axis]) != sizes[axis]:
        raise ValueError(f"binder {name} of {axis} ({sizes[axis]}) has another size ({sizes[name]})")
    taken.add(name)
    sizes[name], origins[name] = sizes[axis], origin
    return name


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


@dataclass(frozen=True)
class ENode:
    name: str
    out: str
    inputs: tuple
    root: object
    stats: tuple = ()                 # (statistic e-class, local expression), emitted with the coupled value
    views: tuple = ()                 # (class axis, root axis): the root writes its class under this view


@dataclass
class EClass:
    name: str
    axes: tuple
    dtype: str
    reference: object                 # its value over graph tensors (a static class's resident definition); None for
                                      # a non-static class a rewrite derives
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
    declared: frozenset = frozenset()      # the specification's own cuts (they keep the op names)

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


def produced_in_step(g, tensor):
    """the tensor (or one of its value sources) is written during the step: by an op of this graph or -- a part of a
    whole model solved alone (tools/solve_model.py) -- by an earlier part (g.step_inputs: its stream inputs), so a
    peer reading it must wait for the writer"""
    if tensor in getattr(g, "step_inputs", ()):
        return True
    return any(g.producer(v) is not None for v in (tensor, *value_sources(g, tensor)))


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
    memo, renamed, free_cache = {}, {}, {}
    taken = _axes_in(roots) | set(avoid) | set(mapping.values())

    def binder(axis, ren, reserved=()):
        local = {a: b for a, b in ren.items() if a != axis}
        name = axis
        if axis in local.values() or axis in avoid or axis in reserved:
            scope = (axis, tuple(sorted(local.items())))
            if scope not in renamed:
                renamed[scope] = _fresh_name(namespace, axis, sizes, origins, taken)
            name = renamed[scope]
        return name, {**local, axis: name}

    def visit(node, ren):
        # Only renames of the node's own free axes matter (identity entries and outer bindings of axes the node does
        # not read are no-ops), so a shared subexpression reached through different scopes stays one node.
        fa = axes_of(node, free_cache)
        ren = {a: b for a, b in ren.items() if a != b and a in fa}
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


def saturate(g):
    """Bounded regions of the stored op expressions (mesh/saturate.py)."""
    from autokernel.mesh.saturate import saturate as bounded
    return bounded(g)
