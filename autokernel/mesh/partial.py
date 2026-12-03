"""Merges of mesh-level partials, derived from the op's expression.

A tensor produced partial over a contraction axis `a` (because the op maps `a` onto a mesh dim, or folds a block
of `a` per ring step) is merged by the contract of the Reduce nodes over `a` that its expression reaches --
the same derivation (kernel/contract.py) the gpu level uses for a split-K or a serial loop:
  einsum                 one independent sum                      -> "sum"   (NCCL all-reduce / reduce-scatter)
  attention over k       a max with two coupled sums (m, l, acc)   -> "lse"
  a lone max             -> "max"
Indexed/ragged leaves retain their declared merge until their indexing is represented in the expression IR.
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Illegal, Layout, Op, R

def op_kernel_graph(g: Graph, op: Op):
    """The op's stored global expression, independent of layouts and window lowering."""
    memo = g.__dict__.setdefault("_partial_kg_memo", {})
    if op.name not in memo:
        kg = None
        if op.roots:
            from autokernel.kernel.expr import Tensor, walk
            from autokernel.kernel.kir import BoundaryTensor, KernelGraph
            leaves = {n.name: n for n in walk(op.roots.values()) if isinstance(n, Tensor)}
            inputs = {name: BoundaryTensor(name, n.axes, g.tensors[name].dtype if name in g.tensors else "fp32")
                      for name, n in leaves.items()}
            axes = list(dict.fromkeys((*op.iter_axes, *op.contract_axes)))
            dtypes = {name: g.tensors[name].dtype if name in g.tensors else "fp32" for name in (*inputs, *op.roots)}
            kg = KernelGraph(op.name, {a: g.axes[a].size for a in axes}, axes, inputs,
                             {name: root for name, root in op.roots.items() if name not in op.stats}, op.stats, dtypes, (op.name,))
        memo[op.name] = kg
    return memo[op.name]


def root_of(kg, t):
    if t in kg.outputs:
        return kg.outputs[t]
    if t in kg.stats:
        return kg.stats[t]
    raise KeyError(t)


def partial_contract(g: Graph, op: Op, t: str, axis: str):
    """the Contract of tensor t's Reduce nodes over `axis` (None if the op does not lower).  Raises Illegal if
    the reduces cannot be folded in one pass (then the partial has no merge)."""
    memo = g.__dict__.setdefault("_partial_contract_memo", {})
    key = (op.name, t, axis)
    if key in memo:
        return memo[key]
    kg = op_kernel_graph(g, op)
    if kg is None:
        memo[key] = None
        return None
    from autokernel.kernel.contract import NotDerivable, attach_g, derive_contract
    from autokernel.kernel.expr import Reduce, walk
    reds = [n for n in walk(root_of(kg, t)) if isinstance(n, Reduce) and n.axis == axis]
    if not reds:
        raise Illegal(f"{t} has no reduction over {axis}")
    try:
        c = attach_g(derive_contract(reds, axis))
    except NotDerivable as e:
        raise Illegal(f"{t} partial over {axis}: {e}")
    memo[key] = c
    return c


def contract_label(c) -> str:
    sums = [a for a in c.accs if a.kind == "sum"]
    maxes = [a for a in c.accs if a.kind == "max"]
    if not maxes:
        return "sum"
    if not sums:
        return "max"
    if all(a.norm is not None for a in sums):
        return "lse"
    return "mixed"


def _serial_normalizer(g, op, plan):
    """Bind finalized value and natural-log statistic to one coupled serial contract."""
    import math

    from autokernel.codegen.fold import normalized_fields
    from autokernel.kernel.expr import Const, Reduce, Unary, canon, mul_factors, struct_key

    values = [o for o in op.outputs if o not in op.stats]
    if len(values) != 1 or values[0] not in op.roots:
        return None
    output = values[0]
    root = canon(op.roots[output])
    factors = mul_factors(root)
    inverses = [v.x for v in factors if isinstance(v, Unary) and v.fn == "inv" and isinstance(v.x, Reduce)]
    if len(factors) != 2 or len(inverses) != 1 or not any(isinstance(v, Reduce) for v in factors):
        return None
    axis = inverses[0].axis
    contract = plan.contract.get(output)
    try:
        if contract is None or contract.axis != axis:
            contract = partial_contract(g, op, output, axis)
        maximum, denominator, value = normalized_fields(contract)
    except ValueError:
        return None
    if value is None or struct_key(root) != struct_key(canon(value.node * Unary("inv", denominator.node))):
        return None
    expected = maximum.node + Unary("log2" if denominator.g == "exp2" else "log", denominator.node)
    if denominator.g == "exp2":
        expected = expected * Const(math.log(2.0))
    stats = [o for o in op.outputs if o in op.stats]
    if len(stats) != 1 or struct_key(canon(op.stats[stats[0]])) != struct_key(canon(expected)):
        raise Illegal(f"{op.name}: a normalized serial value requires its matching log-normalizer output")
    stat = stats[0]
    rule = plan.out_rule[output]
    if (plan.out_rule[stat] != rule
            or rule == "accumulate" and plan.axis != axis
            or rule == "partial" and any(plan.partial_axis[o] != axis for o in (output, stat))):
        raise Illegal(f"{op.name}: normalized value and statistic must share a serial rule and fold axis")
    return contract


def merge_label(g: Graph, op: Op, t: str, axis: str) -> str:
    c = partial_contract(g, op, t, axis)
    if c is None:
        return op.merge_of(axis)
    return contract_label(c)


def is_plain_sum(g: Graph, op: Op, t: str, axis: str) -> bool:
    return merge_label(g, op, t, axis) == "sum"


def _prefix_statistics(g, op):
    """The declared FP32 normalizer of a library prefix softmax with runtime query coordinates."""
    if (op.kind != "attention" or not op.spec.get("position_mask") or "key_position_start" not in op.spec
            or op.spec.get("norm", "softmax") != "softmax" or op.spec.get("score_parts") or op.spec.get("softcap")):
        return ()
    stats = tuple(op.spec.get("stats", ()))
    return stats if len(stats) == 1 and stats[0] in op.outputs and g.tensors[stats[0]].dtype == "fp32" else ()


def coupled_stat(g: Graph, t: str):
    """the log-sum-exp statistic an lse partial of tensor t merges with: None when t is itself the statistic (its
    producer lists it in spec.stats, or a logsumexp op: folded alone); for an attention output O, its producer's L --
    O's parts are normalized per part, merged as O = sum_j exp(L_j - L) O_j with L = logsumexp_j L_j"""
    prod = next((o for o in g.ops if t in o.outputs), None)
    if prod is None:
        raise NotImplementedError(f"{t}: an lse partial with no producer")
    stats = tuple(prod.stats) or _prefix_statistics(g, prod)
    if t in stats:
        return None
    if len(stats) != 1:
        raise NotImplementedError(f"{t}: an lse partial whose producer {prod.name} has stats {stats}")
    return stats[0]


def _statistic_layout(g, tensor, layout):
    if not any(st.kind == "P" and st.merge == "lse" for _, st in layout.per_unit):
        return None
    stat = coupled_stat(g, tensor)
    if stat is None:
        return None
    axes = {a for axis in g.tensors[stat].axes for a in (axis, *g.leaf_axes(axis))}
    return Layout(stat, layout.level, tuple((u, R if st.kind == "S" and st.axis not in axes else st)
                                             for u, st in layout.per_unit))


def stat_dims(g: Graph, t: str, L: str):
    """positions of the statistic L's axes among t's, in L's order (L's axes are a subset of t's, in any order: the
    merges align L to t by these positions, runtime/merge._align)"""
    ta, la = g.tensors[t].axes, g.tensors[L].axes
    if not set(la) <= set(ta):
        raise NotImplementedError(f"{L} {la} is not a sub-tensor of {t} {ta}")
    return [ta.index(a) for a in la]
