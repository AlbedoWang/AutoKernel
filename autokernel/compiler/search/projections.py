"""Projection relationships and closed reduction trees in the input graph."""
from collections import Counter, defaultdict
from math import prod

from autokernel.compiler.ir.block import is_spatial
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.ir.tasks import leaves
from autokernel.kernel.expr import Binary, Tensor


def _projection_groups(case):
    """Group projections by input. An input adjoint need not have a weight adjoint."""
    g = case.g
    mm = {op.inputs: op for name in case.ops if (op := g.op_by_name(name)).kind == "einsum"
          and not op.spec.get("fn") and len(op.inputs) == 2 and len(op.outputs) == 1}
    projections = defaultdict(list)
    for (_, w), op in mm.items():
        if w in case.params:
            projections[w].append(op)
    siblings = defaultdict(list)
    for w, uses in projections.items():
        if len(uses) != 2 or {op.phase for op in uses} != {"fwd", "bwd"}:
            continue
        fwd, dx = uses if uses[0].phase == "fwd" else reversed(uses)
        x = fwd.inputs[0]
        dw = mm.get((dx.inputs[0], x))
        grad = case.class_of[dw.outputs[0]] if dw and dw.phase == "bwd" else None
        if case.paired.get(grad) != w:
            dw = grad = None
        siblings[x].append((fwd.name, dw.name if dw else None, dx.name, w, grad))
    return siblings.values()


def _siblings(case):
    for group in _projection_groups(case):
        if len(group) > 1:
            fwd, dw, dx, weights, grads = zip(*group, strict=True)
            yield fwd, tuple(n for n in dw if n), dx, weights, tuple(t for t in grads if t)


def _sum(case, inputs):
    """Find a closed tree of elementwise additions with no observable intermediate."""
    if len(set(inputs)) != len(inputs):
        return []
    g = case.g
    readers = Counter(t for name in case.ops for t in g.op_by_name(name).inputs)
    live, chain = set(inputs), []
    for name in case.ops:
        op = g.op_by_name(name)
        if op.kind != "elementwise" or len(op.outputs) != 1 or len(set(op.inputs)) != 2:
            continue
        if not all(x in live and readers[x] == 1 and x not in case.outputs for x in op.inputs):
            continue
        out, = op.outputs
        expr = op.roots.get(out)
        if not (isinstance(expr, Binary) and expr.op == "add" and isinstance(expr.a, Tensor)
                and isinstance(expr.b, Tensor) and {expr.a.name, expr.b.name} == set(op.inputs)
                and expr.a.axes == expr.b.axes == leaves(g, out)):
            continue
        live.difference_update(op.inputs)
        live.add(case.class_of[out])
        chain.append(name)
    return chain if len(live) == 1 else []


def _partitioned(g, program):
    """Whether every contraction divides its work over the whole mesh."""
    return all(prod(d.n for d in f.splits if is_spatial(d)) == g.mesh.world
               for f in program.mappings if g.op_by_name(f.op).kind in CONTRACTING)
