"""Cut saturated expressions into optional operations and resident values before mesh enumeration."""
from __future__ import annotations

from dataclasses import replace
import heapq

from autokernel.kernel.expr import Reduce, Tensor as Read, axes_of, walk
from autokernel.mesh.classify import classify
from autokernel.mesh.egraph import Extraction, saturate
from autokernel.mesh.ir import Graph, Illegal, Layout, Op, ParamStorage, R, Tensor
from autokernel.mesh.semantics import _leaf_axes, linear_inputs


def _op(g, name, roots, stats, phase, template=None):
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
    spec["rename"] = rename
    op = Op(name, kind, inputs, tuple(roots), axes, contract, spec, (), phase, roots, stats)
    op.linear_in = linear_inputs(g, op)
    match = classify(g, op)
    if match is not None:
        op = replace(op, kind=match.kind, inputs=match.inputs, spec=match.spec)
    else:
        op.kind = None
    return op


def expand(g, space):
    if g.extraction is not None:
        return g
    eg = saturate(g, space)
    if not eg.roots:
        return g
    out = Graph(g.name, g.mesh)
    out.axes, out.tensors, out.params = dict(g.axes), dict(g.tensors), dict(g.params)
    out.inputs, out.outputs = list(g.inputs), list(g.outputs)
    out.definitions = dict(g.definitions)
    if hasattr(g, "meta"):
        out.meta = g.meta
    for axis, origin in eg.axis_origins.items():
        out.axes[axis] = replace(g.axes[origin], name=axis, size=eg.sizes[axis])

    fixed = [op for op in g.ops if not op.roots or op.phase == "opt"]
    exports = set(g.outputs) | {t for op in fixed for t in op.inputs}
    required = {eg.roots[t] for t in exports if t in eg.roots}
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
    leaves, residents, outputs, inputs = set(), {}, {}, {}
    direct = {}
    for name in sources:
        cls = eg.classes[name]
        if name in out.tensors:
            raise Illegal(f"extraction class name collides with graph tensor {name}")
        out.tensors[name] = Tensor(name, cls.axes, cls.dtype)
        ref = cls.reference
        if isinstance(ref, Read) and ref.name in g.tensors and ref.axes == cls.axes == g.tensors[ref.name].axes:
            direct[name] = ref.name
            sources[name].append(ref.name)
            leaves.add(name)
        elif cls.static:
            tensor = "resident_" + name
            out.tensors[tensor] = Tensor(tensor, cls.axes, cls.dtype, "state")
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
            out.tensors[tensor] = Tensor(tensor, c.axes, c.dtype)
            sources[cls].append(tensor)
        roots = {physical[c]: value for c, value in result}
        stats = {physical[c]: value for c, value in node.stats}
        if node.out in eg.statistics:
            stats[physical[node.out]] = node.root
        template = eg.templates.get(name)
        op = _op(out, name, roots, stats, eg.phases[name], template)
        out.ops.append(op)
        outputs[name] = tuple(physical)
        inputs[name] = tuple(c for c in node.inputs if c in classes)

    for tensor in sorted(exports):
        if tensor not in eg.roots:
            continue
        cls = eg.roots[tensor]
        name = "export_" + tensor
        phase = g.producer(tensor).phase
        root = Read(cls, eg.classes[cls].axes)
        out.ops.append(_op(out, name, {tensor: root}, {}, phase))
    out.extraction = Extraction(outputs, inputs, {c: tuple(ts) for c, ts in sources.items()}, residents,
                                frozenset(leaves), frozenset(required))
    out._prod = {t: op for op in out.ops for t in op.outputs}
    if len(out._prod) != sum(len(op.outputs) for op in out.ops):
        raise Illegal("constructed extraction graph has duplicate physical producers")

    # A segment precedes every consumer under every alternative. Residents and fixed inputs have no producer
    # segment; inactive alternatives keep their slot but contribute no work to the selected schedule.
    by_name = {op.name: op for op in out.ops}
    if len(by_name) != len(out.ops):
        raise Illegal("constructed extraction operation names collide")
    deps, users = {}, {name: set() for name in by_name}
    for op in out.ops:
        deps[op.name] = set()
        for tensor in op.inputs:
            for source in sources.get(tensor, (tensor,)):
                producer = out.producer(source)
                if producer is not None:
                    deps[op.name].add(producer.name)
        for producer in deps[op.name]:
            if ("fwd", "bwd", "opt").index(by_name[producer].phase) > ("fwd", "bwd", "opt").index(op.phase):
                raise Illegal(f"{op.name}: extraction reads a value from a later phase")
            users[producer].add(op.name)
    rank = {op.name: i for i, op in enumerate(out.ops)}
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
    if len(ordered) != len(out.ops):
        raise Illegal("extraction alternatives contain a cyclic producer dependency")
    out.ops = ordered
    out._extraction_counts = (len(classes), len(nodes))
    return out
