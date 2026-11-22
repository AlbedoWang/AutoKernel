"""Fusion windows: every connected convex subgraph of lowerable ops of one phase -- convex: no op
outside the window is both a successor of a member and a predecessor of a member (otherwise the window could not run as
one kernel); connected: through producer -> consumer edges over non-parameter tensors.  The contiguous enumeration
(search/boundary.windows: runs of consecutive ops in segment order) is the special case of chains.  max_ops bounds the
size (None: no bound)."""
from __future__ import annotations

from autokernel.mesh.schedule import order
from autokernel.mesh.egraph import value_sources
from autokernel.search.boundary import SOLO, Window, _connected, _exported, _n_dots, _window


def _dag(g, names):
    """producer -> consumer edges among `names` over non-parameter tensors"""
    prod = {}
    for n in names:
        for t in g.op_by_name(n).outputs:
            prod[t] = n
    succ = {n: set() for n in names}
    for n in names:
        for t in g.op_by_name(n).inputs:
            for source in value_sources(g, t):
                p = prod.get(source)
                if p is not None and p != n and t not in g.params:
                    succ[p].add(n)
    return succ


def _descendants(succ):
    memo = {}

    def rec(n):
        if n in memo:
            return memo[n]
        out = set()
        for m in succ[n]:
            out.add(m)
            out |= rec(m)
        memo[n] = out
        return out
    for n in succ:
        rec(n)
    return memo


def convex(members, desc, all_names):
    s = set(members)
    below = set().union(*(desc[m] for m in s)) - s            # successors of the window
    for x in below:
        if desc[x] & s:                                       # ... that are also predecessors of a member
            return False
    return True


def placeable(g, members, pos, seq):
    """the window runs at one segment: its last member's, unless an op outside it, placed between its first and last
    member, consumes a member's output (then no single segment serves both sides)"""
    ps = sorted(pos[m] for m in members)
    if ps[-1] - ps[0] + 1 == len(ps):
        return True                                           # contiguous: runs at its first member
    outs = {t for m in members for t in g.op_by_name(m).outputs}
    for i in range(ps[0] + 1, ps[-1]):
        n = seq[i]
        if n not in members and set(g.op_by_name(n).inputs) & outs:
            return False
    return True


def window_anchor(g, ops, seq=None):
    """the member at whose segment the window's kernel runs: the first for a contiguous window, else the last"""
    seq = seq or order(g)
    pos = {n: i for i, n in enumerate(seq)}
    ps = sorted(pos[m] for m in ops)
    first = min(ops, key=pos.get)
    return first if g.extraction is None and ps[-1] - ps[0] + 1 == len(ps) else max(ops, key=pos.get)


def convex_windows(g, seq=None, max_ops=None, max_dots=None):
    seq = seq or order(g)
    pos = {n: i for i, n in enumerate(seq)}
    out, seen = [], set()
    by_phase, all_phase = {}, {}
    for n in seq:
        op = g.op_by_name(n)
        all_phase.setdefault(op.phase, []).append(n)
        if op.phase != "opt" and (op.roots or op.kind in SOLO):
            by_phase.setdefault(op.phase, []).append(n)
    # One extraction (PLAN_redesign 4.5): a window's members produce distinct classes -- two cuts of one value are
    # alternatives, never fused together (nor is any superset of such a set).
    owner = ({p: c for c, ps in g.extraction.sources.items() for p in ps} if g.extraction is not None else {})
    declared = g.extraction.declared if g.extraction is not None else None

    def consistent(ops):
        made = [owner.get(t, t) for x in ops for t in x.outputs]
        return len(made) == len(set(made))

    # Convexity under every extraction: a class is tainted when each of its producers is a member or an outside op
    # forced to depend on the window (one reading a tainted class) and no producer-less source (resident, input,
    # parameter) can supply it. A member reading a tainted class from outside would need a cycle in any extraction.
    producers, free = {}, set()
    if owner:
        for op in g.ops:
            for t in op.outputs:
                producers.setdefault(owner.get(t, t), set()).add(op.name)
        free = {c for c, ps in g.extraction.sources.items() if any(g.producer(q) is None for q in ps)}

    def cyclic(s):
        inside = {owner.get(t, t) for n in s for t in g.op_by_name(n).outputs}
        forced = set()

        def tainted(c):
            return c not in free and c in producers and all(q in s or q in forced for q in producers[c])
        changed = True
        while changed:
            changed = False
            for x in g.ops:
                if x.name not in s and x.name not in forced and any(tainted(owner.get(i, i)) for i in x.inputs):
                    forced.add(x.name)
                    changed = True
        return any(tainted(c) for n in s for c in (owner.get(i, i) for i in g.op_by_name(n).inputs) if c not in inside)

    for phase, names in by_phase.items():
        succ = _dag(g, all_phase[phase])                       # convexity over every op of the phase
        pred = {n: set() for n in succ}
        for a, bs in succ.items():
            for b in bs:
                pred[b].add(a)
        desc = _descendants(succ)
        users = {}                                             # siblings: ops reading the same non-parameter tensor
        for n in names:
            for t in g.op_by_name(n).inputs:
                if t not in g.params:
                    users.setdefault(t, set()).add(n)
        lowerable = set(names)
        for o in names:
            frontier = [frozenset([o])]
            while frontier:
                s = frontier.pop()
                if s in seen:
                    continue
                seen.add(s)
                ops = [g.op_by_name(n) for n in sorted(s, key=pos.get)]
                if len(s) > 1 and any(x.kind in SOLO for x in ops):
                    continue
                if owner and not consistent(ops):
                    continue
                dots = sum(_n_dots(g, x) for x in ops)
                if max_dots is not None and dots > max_dots:
                    continue
                if not _connected(g, ops):
                    continue
                # The union of alternative producer edges is not the selected DAG. For extraction, transfer
                # availability at the last member's segment enforces placement for the actual chosen producers.
                if (not cyclic(s)) if owner else (convex(s, desc, succ) and placeable(g, s, pos, seq)):
                    names_t = tuple(x.name for x in ops)
                    exp = _exported(g, names_t)
                    if exp is not None:
                        out.append(_window(g, ops, exp, dots))
                if max_ops is not None and len(s) >= max_ops:
                    continue
                for m in s:
                    # siblings (ops reading one value: Q / K / V, up / gate): between the specification's own cuts.
                    # Rewrite nodes join windows along producer edges only (PLAN 4.5); with sibling links among
                    # them a training graph's gradient-sum alternatives combine into ~50k windows.
                    sib = set() if declared is not None and m not in declared else (set().union(
                        *(users.get(t, set()) for t in g.op_by_name(m).inputs if t not in g.params)) & (
                        declared if declared is not None else lowerable))
                    for nb in (succ[m] | pred[m] | sib) & lowerable:
                        if nb not in s:
                            frontier.append(s | {nb})
    out.sort(key=lambda w: (pos[w.ops[0]], len(w.ops), w.ops))
    return out
