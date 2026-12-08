"""The non-causal ablation of the IR study's prefill cases (user, 2026-12-07): the same traced layers with only the
attention's causal mask removed -- a single-variable comparison of how causality changes the ranking of plans, an
ablation, not a workload.

case(name, size) is cases.case(name, size) with both of its graphs (the traced layer, which check evaluates as the
reference, and the extracted graph the plans name) replaced by uncausal(graph): a copy in which
  every Mask node of every op's expression (roots and statistics) is replaced by its operand (the mask keeps
  pos(row) >= pos(col): kernel/expr.py:110),
  every op spec's causal flag is cleared (classify derives it from the mask: mesh/classify.py:172, :267; builders,
  ir_c and the pricer read the flag),
  every axis loses its causal flag (a zigzag order needs it: ir_c/ir.py:101).
Nothing is keyed on op or axis names.  The graph is copied as tools/check_ops.sliced_graph copies one (memos dropped);
the cached causal case is not touched.
"""
from __future__ import annotations

import copy
from dataclasses import replace
from functools import lru_cache

from autokernel.kernel.expr import Mask, walk
from autokernel.kernel.expr import replace as replace_expr
from proto.ir_study.common import cases


def uncausal(g):
    """a copy of graph g without causal masks"""
    out = copy.copy(g)
    out.__dict__ = {k: v for k, v in g.__dict__.items() if not k.endswith("_memo")}
    out.axes = {a: replace(x, flags=x.flags - {"causal"}) for a, x in g.axes.items()}
    out.ops = [_uncausal_op(op) for op in g.ops]
    out._prod = {t: op for op in out.ops for t in op.outputs}
    return out


def _uncausal_op(op):
    exprs = [*op.roots.values(), *op.stats.values()]
    masks = {n.id: n.x for n in walk(exprs) if isinstance(n, Mask)}
    if not masks and not op.spec.get("causal"):
        return op
    new = replace_expr(exprs, masks)
    return replace(op, spec={**op.spec, "causal": False}, roots=dict(zip(op.roots, new[:len(op.roots)])),
                   stats=dict(zip(op.stats, new[len(op.roots):])))


@lru_cache(maxsize=None)
def case(name, size="small"):
    """the non-causal case `name` (one object per name and size in a process, as the catalog caches by graph)"""
    c = cases.case(name, size)
    return replace(c, traced=uncausal(c.traced), g=uncausal(c.g))
