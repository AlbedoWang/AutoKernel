"""Optional recompute nodes, constructed before candidate enumeration and segment numbering."""
from dataclasses import replace

from autokernel.mesh.egraph import value_sources
from autokernel.mesh.ir import Graph, Illegal
from autokernel.mesh.semantics import _rename_op_tensors


def expand(g, optional=None):
    if hasattr(g, "recompute_aliases"):
        if optional is not None and set(g.optional) != set(optional):
            raise Illegal("exported recompute nodes differ from the execution graph")
        return g
    # A clone runs before the earliest backward use of it or one of its descendants. Propagating deadlines
    # backwards keeps chained recomputes topological, including values only read by another optional clone.
    forward = [o for o in g.ops if o.phase == "fwd"]
    eligible = {o.name for o in forward} if optional is None else set(optional)
    if eligible - {o.name for o in forward}:
        raise Illegal("recompute nodes must clone forward operations")
    backward = [o for o in g.ops if o.phase != "fwd"]
    deadlines = {}

    def predecessors(op):
        return {p.name for t in op.inputs for source in value_sources(g, t)
                if (p := g.producer(source)) is not None and p.phase == "fwd"}

    for i, o in enumerate(backward):
        for name in predecessors(o):
            deadlines[name] = min(deadlines.get(name, i), i)
    for o in reversed(forward):
        if o.name not in deadlines or o.name not in eligible:
            continue
        for name in predecessors(o):
            deadlines[name] = min(deadlines.get(name, deadlines[o.name]), deadlines[o.name])
    clones = {o.name: o.name + "#rc" for o in forward if o.name in deadlines and o.name in eligible}
    aliases = {t + "#rc": t for o in forward if o.name in clones for t in o.outputs}
    ex = g.extraction
    if ex is not None:
        aliases.update({c + "#rc": c for name in clones for c in ex.outputs.get(name, ())})
    if set(clones.values()) & {o.name for o in g.ops} or aliases.keys() & g.tensors.keys():
        raise Illegal("recompute names collide with existing graph values")
    ren = {v: k for k, v in aliases.items()}
    out = Graph(g.name, g.mesh)
    out.numerics_version = g.numerics_version
    out.axes, out.params = dict(g.axes), dict(g.params)
    out.tensors = dict(g.tensors)
    out.tensors.update({t: replace(g.tensors[v], name=t) for t, v in aliases.items()})
    out.inputs, out.outputs = list(g.inputs), list(g.outputs)
    out.extraction, out.definitions = g.extraction, dict(g.definitions)
    if hasattr(g, "meta"):
        out.meta = g.meta
    if hasattr(g, "step_inputs"):
        out.step_inputs = g.step_inputs
    if hasattr(g, "_extraction_counts"):
        out._extraction_counts = g._extraction_counts
    out.saved = {n: tuple(ren.get(t, t) for t in ts) for n, ts in g.saved.items()}
    out.optional = clones
    out.recompute_aliases = aliases
    pending = {}
    for o in forward:
        if o.name in clones:
            clone = _rename_op_tensors(o, ren)
            clone = replace(clone, name=clones[o.name], phase="bwd")
            pending.setdefault(deadlines[o.name], []).append(clone)
    out.ops = list(forward)
    for i, o in enumerate(backward):
        out.ops.extend(pending.get(i, ()))
        out.ops.append(_rename_op_tensors(o, ren))
    out._prod = {t: o for o in out.ops for t in o.outputs}
    if ex is not None:
        outputs, inputs, sources = dict(ex.outputs), dict(ex.inputs), dict(ex.sources)
        for o in backward:
            if o.name in inputs:
                inputs[o.name] = tuple(ren.get(c, c) for c in inputs[o.name])
        for name, clone in clones.items():
            if name in outputs:
                outputs[clone] = tuple(ren[c] for c in ex.outputs[name])
                inputs[clone] = tuple(ren.get(c, c) for c in ex.inputs[name])
        for alias, original in aliases.items():
            if original in ex.sources:
                sources[alias] = (*ex.sources[original], *(ren[t] for t in ex.sources[original] if t in ren))
        out.extraction = replace(ex, outputs=outputs, inputs=inputs, sources=sources,
                                 declared=ex.declared | {clone for name, clone in clones.items() if name in ex.declared})
    return out


def for_assignment(g, asg):
    """Reconstruct the fixed graph from the exported segment map, independently of selected candidates."""
    if getattr(asg, "graph", None) is not None:
        from autokernel.mesh.serialize import graph_from_json
        g = graph_from_json(g, asg.graph)
    if asg.segments and any(s["op"].endswith("#rc") for s in asg.segments):
        from autokernel.mesh.schedule import order
        if tuple(s["op"] for s in asg.segments) == tuple(order(g)):
            return g                           # includes already-bound legacy recompute graphs
        return expand(g, {s["op"][:-3] for s in asg.segments if s["op"].endswith("#rc")})
    return g
