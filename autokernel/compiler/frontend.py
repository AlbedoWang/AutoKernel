"""The common compiler input for traced layers and non-repeated graph regions."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from autokernel.compiler.ir.tasks import Box, leaves
from autokernel.mesh.ir import Graph


@dataclass(frozen=True, eq=False)
class Region:
    """A graph cut with producer alternatives, tensor boundaries and update constraints."""

    name: str
    size: str
    traced: Graph              # the traced layer graph (mesh.ir.Graph)
    g: Graph                   # the extracted graph
    ops: tuple                  # the case's op names in topological order, alternatives included
    alternatives: dict          # class -> its producer ops
    choice: dict                # class -> op: the specification's own cut, the G' TaskGraph.choice overrides
    class_of: dict              # op output tensor -> the class it writes
    inputs: tuple
    outputs: tuple
    params: tuple               # the parameters the ops read, and the resident parameters of the case's classes
    traced_names: dict          # boundary tensor -> the traced graph's tensor holding its value
    model: str                  # the registry model traced
    sharded: str | None         # the axis the registry's I/O contract shards (None: every boundary tensor replicated)
    paired: dict = field(default_factory=dict)  # a weight gradient output -> its weight (part "train")

    def io(self, mesh, starts=None):
        """(inputs, outputs), tensor -> [(dev, Box)]: a boundary tensor holding the contract axis block-sharded over it
        on all devices in rank order, any other replicated; but a weight's gradient (paired) ends where the plan starts
        its weight -- starts[weight], a plan's TaskGraph.inputs placement of it -- and is left out without `starts`"""
        world = math.prod(n for _, n in mesh)

        def place(t):
            if self.sharded not in leaves(self.g, t):
                return [(r, Box()) for r in range(world)]
            n = self.g.axes[self.sharded].size
            return [(r, Box.of(**{self.sharded: [(r * n // world, (r + 1) * n // world)]})) for r in range(world)]
        outputs = {t: place(t) for t in self.outputs if t not in self.paired}
        if starts is not None:
            outputs.update({t: list(starts[w]) for t, w in self.paired.items()})
        return {t: place(t) for t in self.inputs}, outputs

    @classmethod
    def from_layer(cls, name, size, model, part, g0: Graph, g: Graph, sharded) -> Region:
        """Find a region by data flow, keeping all producers of each selected e-class."""
        class_of, producers = _classes(g)
        if part == "train":
            # a training step's layer: its outputs and every weight's gradient -- what the weight's optimizer op reads
            # (the trace pairs them); the optimizer ops themselves are not the case's
            paired = {class_of.get(o.inputs[1], o.inputs[1]): o.inputs[0] for o in g.ops if o.phase == "opt"}
            bad = [(t, w) for t, w in paired.items() if set(leaves(g, t)) != set(leaves(g, w))]
            if bad:
                raise ValueError(f"{name}: weight gradients without their weight's leaf axes {bad}")
            outputs = (*g.outputs, *paired)
            members = set().union(*(_upstream(g, producers, t)[0] for t in outputs))
        else:
            r = _residual(g, producers)
            above = _upstream(g, producers, r)[0]
            whole = set().union(*(_upstream(g, producers, o)[0] for o in g.outputs))
            members = {"above": above, "below": whole - above, "whole": whole}[part]
            outputs, paired = (r,) if part == "above" else tuple(g.outputs), {}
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
        inputs = tuple(t for t in read if t not in made and t not in g.params)
        constants = g0.meta.get("torch", {}).get("consts", {})
        inputs += tuple(t for t in dict.fromkeys(params) if t in constants)
        params = [t for t in params if t not in constants]
        traced = {t: t for t in (*inputs, *outputs)}
        if part in ("above", "below"):
            traced[r] = _residual(g0, _classes(g0)[1])
        return cls(name, size, g0, g, ops, alternatives, choice,
                    {t: class_of[t] for n in ops for t in g.op_by_name(n).outputs}, inputs, outputs,
                    tuple(dict.fromkeys(params)), traced, model, sharded, paired)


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
    """the operand of a layer output's producer from which another of its operands is reachable (one layer output
    has such a producer)"""
    found = []
    for out in g.outputs:
        top, = producers[out]
        reads = tuple(dict.fromkeys(g.op_by_name(top).inputs))
        found += [t for t in reads if any(u != t and t in _upstream(g, producers, u)[1] for u in reads)]
    r, = found
    return r
