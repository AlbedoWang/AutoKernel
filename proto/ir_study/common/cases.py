"""The cases of the IR study (README section 2): cuts of the HF Llama-3-8B prefill decoder layer traced alone.

`g` is the graph search/problem.structure builds over the e-graph (mesh/extract.expand): every value is a class (the
tensor name ops read), every e-node an op writing its class through its own output tensor; several producers of one
class are alternatives.  A layer output bound to its class's producers (extract._bind_output_aliases: X1) names the
class.

The cut, by graph structure only.  The producer of the layer output reads the residual stream R and the branch that
starts from R: R is the operand of that producer from which another of its operands is reachable.  C2 = every op R
depends on (every alternative), C4 = every op the layer output depends on, C3 = C4 - C2.  A case's inputs are the
classes its ops read and do not produce, parameters excepted; its outputs are R (C2) or the layer output (C3, C4).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from proto.ir_study.common.plan import Box

MESHES = ((("u", 8),), (("a", 2), ("b", 4)), (("a", 4), ("b", 2)))
WORLD = 8
SEQ = "s"                       # workloads/registry.SEQ_AXIS: the sequence axis of the layer's inputs and output
CONFIGS = {"small": dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8, intermediate_size=512,
                         max_position_embeddings=256),
           "full": dict(max_position_embeddings=32768)}


@dataclass(frozen=True, eq=False)
class Case:
    name: str
    size: str
    traced: object              # the traced layer graph (mesh.ir.Graph)
    g: object                   # the extracted graph
    ops: tuple                  # the case's op names in topological order, alternatives included
    alternatives: dict          # class -> its producer ops
    choice: dict                # class -> op: the specification's own cut, the G' Plan.choice overrides
    class_of: dict              # op output tensor -> the class it writes
    inputs: tuple
    outputs: tuple
    params: tuple               # the parameters the ops read, and the resident parameters of the case's classes
    traced_names: dict          # boundary tensor -> the traced graph's tensor holding its value

    def io(self, mesh):
        """(inputs, outputs), tensor -> [(dev, Box)]: a boundary tensor holding the sequence axis block-sharded over all
        devices in rank order, any other replicated"""
        world = math.prod(n for _, n in mesh)

        def place(t):
            if SEQ not in leaves(self.g, t):
                return [(r, Box()) for r in range(world)]
            n = self.g.axes[SEQ].size
            return [(r, Box.of(**{SEQ: [(r * n // world, (r + 1) * n // world)]})) for r in range(world)]
        return {t: place(t) for t in self.inputs}, {t: place(t) for t in self.outputs}


def leaves(g, t):
    """the leaf axes of tensor t in storage order (composite axes split into their parts): the axes of its Boxes"""
    return tuple(p for a in g.tensors[t].axes for p in g.leaf_axes(a))


def case(name, size="small"):
    g0, g = _layer(size)
    class_of, producers = _classes(g)
    r = _residual(g, producers)
    above = _upstream(g, producers, r)[0]
    whole = _upstream(g, producers, g.outputs[0])[0]
    members = {"C2": above, "C3": whole - above, "C4": whole}[name]
    ops = tuple(op.name for op in g.ops if op.name in members)
    made = {class_of[t]: None for n in ops for t in g.op_by_name(n).outputs}
    read = {t: None for n in ops for t in g.op_by_name(n).inputs}
    ex = g.extraction
    alternatives = {c: tuple(n for n in producers[c] if n in members) for c in made}
    choice = {}
    for c, ns in alternatives.items():
        pick = ns if len(ns) == 1 else [n for n in ns if n in ex.declared]
        if len(pick) == 1:
            choice[c] = pick[0]
    params = [t for t in read if t in g.params] + [ex.residents[c] for c in (*made, *read) if c in ex.residents]
    outputs = (r,) if name == "C2" else tuple(g.outputs)
    inputs = tuple(t for t in read if t not in made and t not in g.params)
    traced_r = _residual(g0, _classes(g0)[1])
    return Case(name, size, g0, g, ops, alternatives, choice,
                {t: class_of[t] for n in ops for t in g.op_by_name(n).outputs}, inputs, outputs,
                tuple(dict.fromkeys(params)), {t: traced_r if t == r else t for t in (*inputs, *outputs)})


@lru_cache(maxsize=None)
def _layer(size):
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload
    g0, kw = workload(dict(kind="torch", model="llama_prefill", L=1, batch=1, mesh=[WORLD], ends={},
                           config=CONFIGS[size]))
    return g0, structure(g0, kw["input_layouts"], kw["output_layouts"]).g


def _classes(g):
    """(op output tensor -> class, class -> producer ops); a graph without an extraction: every tensor its own class"""
    class_of = {t: t for op in g.ops for t in op.outputs}
    if g.extraction is not None:
        for c, ts in g.extraction.sources.items():
            for t in ts:
                if t in class_of and (c in g.outputs or class_of[t] == t):
                    class_of[t] = c
    producers = {}
    for op in g.ops:
        for t in op.outputs:
            producers.setdefault(class_of[t], []).append(op.name)
    return class_of, producers


def _upstream(g, producers, t):
    """(the ops, the classes) class t depends on, t included"""
    ops, seen, todo = set(), set(), [t]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        for n in producers.get(c, ()):
            ops.add(n)
            todo.extend(g.op_by_name(n).inputs)
    return ops, seen


def _residual(g, producers):
    """the operand of the layer output's producer from which another of its operands is reachable"""
    top, = producers[g.outputs[0]]
    reads = tuple(dict.fromkeys(g.op_by_name(top).inputs))
    r, = (t for t in reads if any(u != t and t in _upstream(g, producers, u)[1] for u in reads))
    return r
