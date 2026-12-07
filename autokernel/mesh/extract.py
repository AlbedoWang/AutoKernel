"""Cut saturated expressions into optional operations and resident values before mesh enumeration."""
from __future__ import annotations

from dataclasses import replace
import heapq

from autokernel.kernel.expr import Reduce, Tensor as Read, axes_of, walk
from autokernel.mesh.classify import classify
from autokernel.mesh.egraph import Extraction, saturate
from autokernel.mesh.ir import Graph, Illegal, Layout, Op, ParamStorage, R, Tensor
from autokernel.mesh.semantics import _leaf_axes, _rename_op_tensors, linear_inputs


def _op(g, name, roots, stats, phase, template=None, written=None):
    """written: output -> {storage axis: root axis} of an e-graph node writing its class under a view"""
    reads = [n for n in walk(roots.values()) if isinstance(n, Read)]
    inputs = tuple(dict.fromkeys(n.name for n in reads))
    axes = tuple(dict.fromkeys(a for n in walk(roots.values()) for a in
                              ((n.axis,) if isinstance(n, Reduce) else n.axes if isinstance(n, Read) else ())))
    free = set().union(*(axes_of(root) for root in roots.values()))
    axes = tuple(dict.fromkeys((*axes, *(a for a in g.axes if a in free))))
    contract = tuple(dict.fromkeys(n.axis for n in walk(roots.values()) if isinstance(n, Reduce)))
    rename, views = {}, {}
    for read in reads:
        storage = _leaf_axes(g, read.name)
        view = {a: b for a, b in zip(storage, read.axes) if a != b}
        views.setdefault(read.name, set()).add(tuple(view.items()))
    for tensor, variants in views.items():
        if len(variants) == 1:
            rename[tensor] = dict(next(iter(variants)))
    if template is not None and set(template.inputs) == set(inputs):
        inputs = template.inputs
    kind, spec = (None, {}) if template is None else (template.kind, dict(template.spec))
    if template is None and len(roots) == 1 and not stats and not any(isinstance(n, Reduce) for n in walk(roots.values())):
        # a contraction-free e-graph node (a point read of a packed product) is a composite elementwise op, as the
        # importer's (workloads/aten.py): classify matches it as such when no library pattern does
        kind, spec = "elementwise", {"fn": "expr"}
    if spec.get("fn") == "expr":
        # a composite elementwise op (workloads/aten.py) is its expression: the node's, over the extracted classes
        from autokernel.kernel.expr import to_json
        spec["expr"] = to_json(list(roots.values()))
    rename.update(written or {})
    rename.update((output, view) for output, view in spec.get("rename", {}).items() if output in roots)
    spec["rename"] = rename
    op = Op(name, kind, inputs, tuple(roots), axes, contract, spec, (), phase, roots, stats)
    op.linear_in = linear_inputs(g, op)
    match = classify(g, op)
    if match is not None:
        op = replace(op, kind=match.kind, inputs=match.inputs, spec=match.spec)
    else:
        op.kind = None
    return op


def _dependencies(g):
    ops = {op.name: op for op in g.ops}
    if len(ops) != len(g.ops):
        raise Illegal("constructed extraction operation names collide")
    sources = g.extraction.sources
    deps, users = {}, {name: set() for name in ops}
    for op in g.ops:
        deps[op.name] = {producer.name for tensor in op.inputs for source in sources.get(tensor, (tensor,))
                         if (producer := g.producer(source)) is not None}
        for producer in deps[op.name]:
            if ("fwd", "bwd", "opt").index(ops[producer].phase) > ("fwd", "bwd", "opt").index(op.phase):
                raise Illegal(f"{op.name}: extraction reads a value from a later phase")
            users[producer].add(op.name)
    return deps, users


def _components(deps, users):
    """Strong components without recursing through an entire model's operation chain."""
    rank = {name: i for i, name in enumerate(deps)}
    seen, finished = set(), []
    for start in deps:
        if start in seen:
            continue
        seen.add(start)
        stack = [(start, iter(sorted(deps[start], key=rank.get)))]
        while stack:
            name, edges = stack[-1]
            child = next(edges, None)
            if child is None:
                finished.append(name)
                stack.pop()
            elif child not in seen:
                seen.add(child)
                stack.append((child, iter(sorted(deps[child], key=rank.get))))
    seen, groups = set(), []
    for start in reversed(finished):
        if start in seen:
            continue
        seen.add(start)
        group, stack = [], [start]
        while stack:
            name = stack.pop()
            group.append(name)
            for user in sorted(users[name], key=rank.get, reverse=True):
                if user not in seen:
                    seen.add(user)
                    stack.append(user)
        groups.append(tuple(sorted(group, key=rank.get)))
    return groups


def _unroll(g, groups):
    """Retain every acyclic extraction of a cyclic alternative group in fixed, layered segments.

    A selected path cannot contain more operations than there are distinct produced classes: each selected op
    defines at least one class, and class availability is at most one. That bounds the required layers without a
    heuristic depth limit. Layer aliases share physical sources and resident choices with their original class;
    they only exclude definitions at the same or a later layer in this component.
    """
    ex = g.extraction
    by_name = {op.name: op for op in g.ops}
    group_of, versions, physical, position, aliases = {}, {}, {}, {}, {}
    for group_index, group in enumerate(groups):
        if any(name not in ex.outputs for name in group):
            raise Illegal("a fixed operation participates in an extraction dependency cycle")
        produced = {c for name in group for c in ex.outputs[name]}
        internal = produced & {c for name in group for c in ex.inputs[name]}
        depth = min(len(group), len(produced))
        for cls in sorted(internal):
            for level in range(depth):
                alias = f"{cls}_before_{group[0]}_{level}"
                if alias in g.tensors:
                    raise Illegal(f"extraction layer name collides with graph tensor {alias}")
                aliases[group_index, cls, level] = alias
                g.tensors[alias] = replace(g.tensors[cls], name=alias)
        for name in group:
            group_of[name] = group_index
            versions[name] = []
            for level in range(depth):
                version = f"{name}_at_{level}"
                if version in by_name:
                    raise Illegal(f"extraction layer name collides with operation {version}")
                versions[name].append(version)
                for tensor in by_name[name].outputs:
                    value = f"{tensor}_at_{level}"
                    if value in g.tensors:
                        raise Illegal(f"extraction layer name collides with graph tensor {value}")
                    physical.setdefault(tensor, []).append(value)
                    position[value] = group_index, level
                    g.tensors[value] = replace(g.tensors[tensor], name=value)

    sources = {c: tuple(value for t in ts for value in physical.get(t, (t,))) for c, ts in ex.sources.items()}
    residents, leaves = dict(ex.residents), set(ex.leaves)
    for (group_index, cls, level), alias in aliases.items():
        sources[alias] = tuple(t for t in sources[cls] if t not in position or
                               position[t][0] != group_index or position[t][1] < level)
        if cls in residents:
            residents[alias] = residents[cls]
        if cls in leaves:
            leaves.add(alias)

    ops, outputs, inputs = [], {}, {}
    for op in g.ops:
        if op.name not in versions:
            ops.append(op)
            if op.name in ex.outputs:
                outputs[op.name] = list(ex.outputs[op.name])
                inputs[op.name] = ex.inputs[op.name]
            continue
        group_index = group_of[op.name]
        for level, name in enumerate(versions[op.name]):
            rename = {c: aliases[group_index, c, level] for c in ex.inputs[op.name]
                      if (group_index, c, level) in aliases}
            rename.update({t: physical[t][level] for t in op.outputs})
            template = _rename_op_tensors(op, rename)
            ops.append(_op(g, name, template.roots, template.stats, op.phase, template))
            outputs[name] = list(ex.outputs[op.name])
            inputs[name] = tuple(rename.get(c, c) for c in ex.inputs[op.name])

    producer = {t: op.name for op in ops for t in op.outputs}
    for alias in aliases.values():
        for name in dict.fromkeys(producer.get(t) for t in sources[alias]):
            if name in outputs:
                outputs[name].append(alias)
    for tensor in physical:
        del g.tensors[tensor]
    g.ops = ops
    g._prod = {t: op for op in ops for t in op.outputs}
    g.extraction = replace(ex, outputs={n: tuple(cs) for n, cs in outputs.items()}, inputs=inputs, sources=sources,
                           residents=residents, leaves=frozenset(leaves))


def _order(g):
    deps, users = _dependencies(g)
    cycles = [group for group in _components(deps, users) if len(group) > 1 or group[0] in deps[group[0]]]
    if cycles:
        _unroll(g, cycles)
        deps, users = _dependencies(g)
    by_name = {op.name: op for op in g.ops}
    rank = {op.name: i for i, op in enumerate(g.ops)}
    ready = [(rank[name], name) for name, dep in deps.items() if not dep]
    heapq.heapify(ready)
    ordered = []
    while ready:
        _, name = heapq.heappop(ready)
        ordered.append(by_name[name])
        for user in users[name]:
            deps[user].remove(name)
            if not deps[user]:
                heapq.heappush(ready, (rank[user], user))
    if len(ordered) != len(g.ops):
        raise Illegal("constructed extraction layers contain a cyclic producer dependency")
    g.ops = ordered


def expand(g):
    """The graph of g's e-graph (mesh/saturate.py): every class a tensor, every node an operation, the choice among
    them left to the MILP (g.extraction).  Under numeric semantics v1 no region crosses a declared rounding point
    (mesh/saturate.py), and the extracted graph keeps the version, so its operations lower, run and are checked under
    the same semantics."""
    if g.extraction is not None:
        return g
    eg = saturate(g)
    if not eg.roots:
        return g
    out = Graph(g.name, g.mesh)
    out.numerics_version = g.numerics_version
    out.axes, out.tensors, out.params = dict(g.axes), dict(g.tensors), dict(g.params)
    out.inputs, out.outputs = list(g.inputs), list(g.outputs)
    out.definitions = dict(g.definitions)
    if hasattr(g, "meta"):
        out.meta = g.meta
    if hasattr(g, "step_inputs"):
        out.step_inputs = g.step_inputs
    for axis, origin in eg.axis_origins.items():
        out.axes[axis] = replace(g.axes[origin], name=axis, size=eg.sizes[axis])
    out.axes.update(eg.new_axes)

    # A class a fixed op (the optimizer, an indexed leaf) reads keeps the graph tensor's storage (composite axes
    # included) when its axes are the tensor's leaf axes in order: the fixed op then reads the class itself -- the
    # specification's cut has no copy, so the extraction space contains it exactly.  Other classes keep their leaf
    # axes: a composite axis splits only on its leading part, which would remove tilings (MLA's batch split).
    fixed_reads = {eg.roots[t] for op in g.ops if not (op.roots and op.phase != "opt") for t in op.inputs
                   if t in eg.roots}
    storage = {}
    for t, cls in eg.roots.items():
        if cls in storage or cls not in fixed_reads or g.producer(t) is None or cls in g.tensors:
            continue
        c = eg.classes[cls]
        if c.axes == _leaf_axes(g, t) and c.dtype == g.tensors[t].dtype:
            storage[cls] = g.tensors[t].axes
    fixed = []
    for op in g.ops:
        if op.roots and op.phase != "opt":
            continue
        bound = {t: eg.roots[t] for t in op.inputs if t in eg.roots and g.producer(t) is not None
                 and storage.get(eg.roots[t]) == g.tensors[t].axes}
        fixed.append(_rename_op_tensors(op, bound) if bound else op)
    exports = set(g.outputs) | {t for op in fixed for t in op.inputs if t in g.tensors}
    required = {eg.roots[t] for t in exports if t in eg.roots} | {t for op in fixed for t in op.inputs if t in eg.classes}
    producers = {}
    for node in eg.nodes.values():
        for cls in (node.out, *(name for name, _ in node.stats)):
            producers.setdefault(cls, []).append(node.name)
    classes, nodes, pending = set(), set(), list(required)
    while pending:
        cls = pending.pop()
        if cls in classes:
            continue
        classes.add(cls)
        for name in producers.get(cls, ()):
            if name in nodes:
                continue
            nodes.add(name)
            node = eg.nodes[name]
            pending.extend(node.inputs)
            pending.extend((node.out, *(c for c, _ in node.stats)))

    sources = {c: [] for c in sorted(classes)}
    declared = set()
    leaves, residents, outputs, inputs = set(), {}, {}, {}
    direct = {}
    for name in sources:
        cls = eg.classes[name]
        ref = cls.reference
        if name in out.tensors:
            # a leaf graph tensor (input, parameter, state, an indexed leaf's output) is its own class and source
            if not (isinstance(ref, Read) and ref.name == name and ref.axes == cls.axes == _leaf_axes(g, name)):
                raise Illegal(f"extraction class name collides with graph tensor {name}")
            direct[name] = name
            sources[name].append(name)
            leaves.add(name)
            continue
        out.tensors[name] = Tensor(name, storage.get(name, cls.axes), cls.dtype)
        if cls.static:
            tensor = "resident_" + name
            out.tensors[tensor] = Tensor(tensor, storage.get(name, cls.axes), cls.dtype, "state")   # = the class's
            layout = Layout(tensor, "mesh", tuple((u, R) for u in g.mesh.names))
            out.params[tensor] = ParamStorage(tensor, layout)
            out.definitions[tensor] = ref
            residents[name] = tensor
            sources[name].append(tensor)

    out.ops = list(fixed)
    for name in eg.nodes:
        if name not in nodes:
            continue
        node = eg.nodes[name]
        if node.out in direct:
            continue
        result = ((node.out, node.root), *node.stats)
        physical = {c: name + "_" + c for c, _ in result}
        if len(physical) != len(result):
            raise Illegal(f"{name}: a coupled cut produces the same class twice")
        for cls, tensor in physical.items():
            c = eg.classes[cls]
            out.tensors[tensor] = Tensor(tensor, storage.get(cls, c.axes), c.dtype)
            sources[cls].append(tensor)
        roots = {physical[c]: value for c, value in result}
        # further outputs of one op (e.g. dK, dV beside dQ) are roots; only statistic classes are op statistics
        stats = {physical[c]: value for c, value in node.stats if c in eg.statistics}
        if node.out in eg.statistics:
            stats[physical[node.out]] = node.root
        template = eg.templates.get(name)
        op = _op(out, name, roots, stats, eg.phases[name], template,
                 {physical[node.out]: dict(node.views)} if node.views else None)
        out.ops.append(op)
        if template is not None and template.name == name:
            declared.add(name)                 # the specification's own cut (it keeps the op's name)
        outputs[name] = tuple(physical)
        inputs[name] = tuple(c for c in node.inputs if c in classes)

    for tensor in sorted(exports):
        if tensor not in eg.roots:
            continue
        cls = eg.roots[tensor]
        if direct.get(cls) == tensor:
            continue                       # a fixed operation already writes this output
        name = "export_" + tensor
        producer = g.producer(tensor)
        if producer is None:
            continue                       # a leaf (input / parameter / state) is its own source
        storage = dict(zip(_leaf_axes(g, tensor, producer), _leaf_axes(g, tensor)))
        root = Read(cls, tuple(storage.get(a, a) for a in eg.classes[cls].axes))
        out.ops.append(_op(out, name, {tensor: root}, {}, producer.phase))
    out.extraction = Extraction(outputs, inputs, {c: tuple(ts) for c, ts in sources.items()}, residents,
                                frozenset(leaves), frozenset(required), frozenset(declared) | {op.name for op in fixed})
    out._prod = {t: op for op in out.ops for t in op.outputs}
    if len(out._prod) != sum(len(op.outputs) for op in out.ops):
        raise Illegal("constructed extraction graph has duplicate physical producers")

    # A segment precedes every consumer under every alternative. Residents and fixed inputs have no producer
    # segment; inactive alternatives keep their slot but contribute no work to the selected schedule.
    _order(out)
    out._extraction_counts = (len(classes), len(nodes))
    return out


def _bind_output_aliases(g, layouts):
    """Use transfer sources for terminal exports with an identical storage contract."""
    ex = g.extraction
    if ex is None or not layouts:
        return g
    aliases = {}
    for tensor in g.outputs:
        producer = g.producer(tensor)
        if (tensor not in layouts or producer is None or producer.name in ex.outputs
                or producer.outputs != (tensor,) or g.consumers(tensor)):
            continue
        root = producer.roots.get(tensor)
        target = g.tensors[tensor]
        if not isinstance(root, Read) or root.axes != target.axes:
            continue
        sources = ex.sources.get(root.name, ())
        if not sources or any((g.tensors[s].axes, g.tensors[s].dtype) != (target.axes, target.dtype) for s in sources):
            continue
        phases = {op.phase for s in sources if (op := g.producer(s)) is not None}
        if (phases or {"fwd"}) == {producer.phase}:
            aliases[tensor] = sources
    if not aliases:
        return g

    ops = [op for op in g.ops if not any(t in aliases for t in op.outputs)]
    if not ops:
        return g
    from copy import copy
    out = copy(g)
    out.ops = ops
    out._prod = {t: op for t, op in g._prod.items() if t not in aliases}
    out.extraction = replace(ex, sources={**ex.sources, **aliases})
    out.__dict__.pop("_exported_memo", None)
    return out
