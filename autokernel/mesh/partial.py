"""Merges of mesh-level partials, derived from the op's expression.

A tensor produced partial over a contraction axis `a` (because the op maps `a` onto a mesh dim, or folds a block
of `a` per ring step) is merged by the contract of the Reduce nodes over `a` that its expression reaches --
the same derivation (kernel/contract.py) the gpu level uses for a split-K or a serial loop:
  einsum                 one independent sum                      -> "sum"   (NCCL all-reduce / reduce-scatter)
  attention over k       a max with two coupled sums (m, l, acc)   -> "lse"
  a lone max             -> "max"
Ops that do not lower to an expression (attention_bwd, grouped_einsum, gather / scatter) keep their declared
merge (Op.merge_of), which is a plain sum for all of them.
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Illegal, Op, Tiling

LOWERABLE = ("einsum", "rowwise", "elementwise", "attention")


def op_kernel_graph(g: Graph, op: Op):
    """the op lowered alone at global sizes (memoized on the graph); None if it does not lower"""
    memo = g.__dict__.setdefault("_partial_kg_memo", {})
    if op.name not in memo:
        kg = None
        if op.kind in LOWERABLE and not op.spec.get("fn") == "adam":
            from autokernel.kernel.lower_ops import lower
            try:
                kg = lower(g, [op.name], {op.name: Tiling("mesh", op.name, ())}, stats=True)
            except (Illegal, KeyError, NotImplementedError):
                kg = None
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


def merge_label(g: Graph, op: Op, t: str, axis: str) -> str:
    c = partial_contract(g, op, t, axis)
    if c is None:
        return op.merge_of(axis)
    return contract_label(c)


def is_plain_sum(g: Graph, op: Op, t: str, axis: str) -> bool:
    return merge_label(g, op, t, axis) == "sum"


def coupled_stat(g: Graph, t: str):
    """the log-sum-exp statistic an lse partial of tensor t merges with: None when t is itself the statistic (its
    producer lists it in spec.stats, or a logsumexp op: folded alone); for an attention output O, its producer's L --
    O's parts are normalized per part, merged as O = sum_j exp(L_j - L) O_j with L = logsumexp_j L_j"""
    prod = next((o for o in g.ops if t in o.outputs), None)
    if prod is None:
        raise NotImplementedError(f"{t}: an lse partial with no producer")
    stats = tuple(prod.spec.get("stats") or ())
    if t in stats or prod.spec.get("fn") == "logsumexp":
        return None
    if len(stats) != 1:
        raise NotImplementedError(f"{t}: an lse partial whose producer {prod.name} has stats {stats}")
    return stats[0]


def stat_dims(g: Graph, t: str, L: str):
    """positions of the statistic L's axes among t's (L's axes must be a subsequence of t's)"""
    ta, la = g.tensors[t].axes, g.tensors[L].axes
    if not set(la) <= set(ta):
        raise NotImplementedError(f"{L} {la} is not a sub-tensor of {t} {ta}")
    pos = [ta.index(a) for a in la]
    if pos != sorted(pos):
        raise NotImplementedError(f"{L} {la}: axes not in {t}'s order {ta}")
    return pos
