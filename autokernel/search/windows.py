"""Fusion windows: every connected convex subgraph of lowerable ops of one phase -- convex: no op
outside the window is both a successor of a member and a predecessor of a member (otherwise the window could not run as
one kernel); connected: through producer -> consumer edges over non-parameter tensors.  The contiguous enumeration
(search/boundary.windows: runs of consecutive ops in segment order) is the special case of chains.  max_ops bounds the
expression count (None: no bound).  Simplifications of the choice (results/h100x8/e2e_rd/window_rules/REPORT.md,
results/h100x8/e2e_rd/graph_simplify/REPORT.md): sibling edges join contractions and compatible pointwise ops;
a window never cuts a fused chain
(_fused_chains); an export copy stays with the producer it is the only reader of, and the
export copy of a producer with other readers joins no window (_export_copies); a window with a weight contraction holds
only its prologue and epilogue (_within_contractions); and an e-graph alternative reading a larger value than another
alternative of its class joins no window (_dominated)."""
from __future__ import annotations

import math

from autokernel.kernel.lower_ops import is_point_store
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


CONTRACTIONS = ("einsum", "grouped_einsum")


def _fused_chains(g, names):
    """producer -> consumer edges a window never cuts (it holds both ops or neither): the producer elementwise or
    rowwise and not a graph output, the consumer elementwise, the only op reading the producer's outputs, not an
    export copy (mesh/extract.py; a stitched layer drops it), and the producer's outputs over the consumer's whole
    domain (not a value broadcast into it, e.g. an adaLN gate) -- the cut would only write and read back an
    intermediate of the same size. A reader's choice of equivalent producer remains free."""
    readers = {}
    ex = g.extraction
    alternatives = {p for sources in ex.sources.values() if len(sources) > 1 for p in sources} if ex is not None else set()
    for op in g.ops:
        for t in op.inputs:
            for source in value_sources(g, t):
                readers.setdefault(source, set()).add(op.name)
    outs = set(g.outputs) | alternatives

    def axes(ts):
        return _leaf_axes(g, {a for t in ts for a in g.tensors[t].axes})
    edges = []
    for p in names:
        op = g.op_by_name(p)
        if op.kind not in ("elementwise", "rowwise") or set(op.outputs) & outs:
            continue
        cons = set().union(*(readers.get(t, set()) for t in op.outputs)) - {p}
        if len(cons) != 1:
            continue
        (c,) = cons
        co = g.op_by_name(c)
        if (c in names and co.kind == "elementwise" and not c.startswith("export_")
                and axes(op.outputs) == axes(list(co.inputs) + list(co.outputs))):
            edges.append((p, c))
    return edges


def _export_copies(g, names):
    """export copies (mesh/extract.py: a produced value rewritten in the graph output's layout, placed last in its
    phase) of producers in `names`: (producer, copy) pairs a window never splits, where the copy is the producer's
    only reader (apart, it would read the value back only to write it again); and the copies of producers with other
    readers, which join no window -- such a window runs at the copy's segment, after those readers (the library copy
    runs them)"""
    prod = {t: n for n in names for t in g.op_by_name(n).outputs}
    readers = {}
    for op in g.ops:
        for t in op.inputs:
            for source in value_sources(g, t):
                readers.setdefault(source, set()).add(op.name)
    pairs, alone = [], set()
    for c in names:
        op = g.op_by_name(c)
        if c.startswith("export_") and len(op.inputs) == 1:
            sources = value_sources(g, op.inputs[0])
            p = prod.get(sources[0]) if len(sources) == 1 else None
            if p not in (None, c):
                if set().union(*(readers.get(t, set()) for t in g.op_by_name(p).outputs)) == {c}:
                    pairs.append((p, c))
                else:
                    alone.add(c)
    return pairs, alone


def _is_param(g, t):
    return t in g.params or g.tensors[t].role == "param"


def _leaf_axes(g, axes):
    """axis names with every composite axis replaced by its parts (a specification tensor may name (h, d) as one axis
    where an extraction class names h and d)"""
    out, todo = set(), list(axes)
    while todo:
        a = todo.pop()
        if g.axes[a].parts:
            todo += g.axes[a].parts
        else:
            out.add(a)
    return out


def _contraction_spans(g, names):
    """the weight contractions (a parameter operand) among `names` -> the leaf axes of their tensors (and the pieces
    of a direct sum among them); every op of `names` -> the leaf axes of its outputs"""
    def leaves(ts):
        return _leaf_axes(g, {a for t in ts for a in g.tensors[t].axes})
    spans = {}
    for n in names:
        op = g.op_by_name(n)
        if op.kind in CONTRACTIONS and any(_is_param(g, t) for t in op.inputs):
            span = leaves((*op.inputs, *op.outputs))
            spans[n] = span | {c for a in span for c in g.axes[a].sum_of}     # (a piece of a direct sum is within it)
    return spans, {n: leaves(g.op_by_name(n).outputs) for n in names}


def _within_contractions(s, spans, outs):
    """a window holding a weight contraction holds only ops whose outputs lie within that contraction's axes (its
    prologue and epilogue): a member over a further axis would make the kernel repeat the contraction, and so its
    weight reads, along that axis"""
    return all(outs[n] <= spans[c] for c in s if c in spans for n in s if n not in spans)


def _dominated(g, names):
    """e-graph alternatives no window holds: a single-output producer of a class whose largest non-parameter input is
    larger than another alternative's (e.g. a reduction re-derived from the value it reduces, beside the one reading
    the reduced value)"""
    if g.extraction is None:
        return set()
    from autokernel.kernel.expr import Restrict

    prod = {t: n for n in names for t in g.op_by_name(n).outputs}

    def largest(n):
        return max([g.numel(t) for t in g.op_by_name(n).inputs if not _is_param(g, t)] or [0])
    out = set()
    for ts in g.extraction.sources.values():
        alts = [prod[t] for t in ts if t in prod and len(g.op_by_name(prod[t]).outputs) == 1]
        if len(alts) > 1:
            low = min(largest(a) for a in alts)
            out |= {a for a in alts if largest(a) > low
                    and not any(isinstance(root, Restrict) for root in g.op_by_name(a).roots.values())}
    return out


def _descendants(succ):
    """op -> every op reachable from it (succ is acyclic), in reverse topological order: a whole model is deeper than
    the interpreter's recursion limit"""
    indeg = {n: 0 for n in succ}
    for bs in succ.values():
        for b in bs:
            indeg[b] += 1
    topo, ready = [], [n for n, d in indeg.items() if d == 0]
    while ready:
        n = ready.pop()
        topo.append(n)
        for b in succ[n]:
            indeg[b] -= 1
            if indeg[b] == 0:
                ready.append(b)
    assert len(topo) == len(succ), "producer -> consumer edges form a cycle"
    memo = {}
    for n in reversed(topo):
        out = set(succ[n])
        for m in succ[n]:
            out |= memo[m]
        memo[n] = out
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


def _pointwise_regions(g, names):
    # An eligible producer can join a downstream region only when all users already belong to it.
    alternatives = ({t for c, sources in g.extraction.sources.items() if len(sources) > 1
                     for t in (c, *sources)} if g.extraction is not None else set())
    exposed = set(g.outputs) | alternatives
    if g.extraction is not None:
        exposed.update(t for outputs in g.extraction.outputs.values() for t in outputs)
    readers = {}
    for op in g.ops:
        for t in op.inputs:
            for source in value_sources(g, t):
                readers.setdefault(source, set()).add(op.name)
    assignment, groups = {}, {}
    for n in reversed(names):
        op = g.op_by_name(n)
        if op.kind != "elementwise" or n.startswith("export_") or exposed.intersection(op.outputs):
            continue
        users = set().union(*(readers.get(t, set()) for t in op.outputs)) - {n}
        owners = {assignment.get(u) for u in users}
        region = next(iter(owners)) if len(owners) == 1 and None not in owners else n
        assignment[n] = region
        groups.setdefault(region, set()).add(n)
    return {n: frozenset(groups[region]) for n, region in assignment.items() if len(groups[region]) > 1}


def single_op_windows(g, seq=None, max_dots=None):
    """one window per lowerable op (an expression, a SOLO kind or a point store; not an optimizer op), the unit fusion
    by edges (search/fusion.py) joins: the ops convex_windows grows from, less the e-graph alternatives no window holds
    (_dominated) and the export copies of producers with other readers (_export_copies)"""
    seq = seq or order(g)
    every = [n for n in seq if g.op_by_name(n).phase != "opt"
             and (g.op_by_name(n).roots or g.op_by_name(n).kind in SOLO or is_point_store(g.op_by_name(n)))]
    _, alone = _export_copies(g, every)
    dropped = _dominated(g, every) | alone
    out = []
    for n in every:
        op = g.op_by_name(n)
        dots = _n_dots(g, op)
        if n in dropped or (max_dots is not None and dots > max_dots):
            continue
        exp = _exported(g, (n,))
        if exp is not None:
            out.append(_window(g, [op], exp, dots))
    return out


def window_regions(g, seq=None):
    """op -> its pointwise region, the unit convex_windows counts once against the cap (over the same ops: per phase,
    every lowerable op but the dropped e-graph alternatives and export copies)"""
    seq = seq or order(g)
    every = [n for n in seq if g.op_by_name(n).phase != "opt"
             and (g.op_by_name(n).roots or g.op_by_name(n).kind in SOLO or is_point_store(g.op_by_name(n)))]
    _, alone = _export_copies(g, every)
    dropped = _dominated(g, every) | alone
    out = {}
    for phase in dict.fromkeys(g.op_by_name(n).phase for n in every):
        out.update(_pointwise_regions(g, [n for n in every if n not in dropped and g.op_by_name(n).phase == phase]))
    return out


def window_checker(g, seq=None):
    """the conditions convex_windows puts on one set of ops, for windows formed otherwise (search/fusion.propose):
    one producer per class among the members, connected, no member beyond a weight contraction's axes, not cyclic
    under any extraction (without extraction: convex and placeable at one segment), and lowered to one kernel.
    Returns legal(names in segment order) -> bool"""
    seq = seq or order(g)
    pos = {n: i for i, n in enumerate(seq)}
    owner = ({p: c for c, ps in g.extraction.sources.items() for p in ps} if g.extraction is not None else {})
    ix = _extraction_index(g, owner) if owner else None
    spans, outs = _contraction_spans(g, seq)
    desc, succ = {}, {}
    for phase in dict.fromkeys(g.op_by_name(n).phase for n in seq):
        names = [n for n in seq if g.op_by_name(n).phase == phase]
        succ[phase] = _dag(g, names)
        desc[phase] = _descendants(succ[phase])

    def legal(names):
        ops = [g.op_by_name(n) for n in names]
        s = frozenset(names)
        made = [owner.get(t, t) for x in ops for t in x.outputs]
        if len(made) != len(set(made)) or not _connected(g, ops) or not _within_contractions(s, spans, outs):
            return False
        if owner:
            if _taint(s, ix)[3]:
                return False
        else:
            phase = ops[0].phase
            if not (convex(s, desc[phase], succ[phase]) and placeable(g, s, pos, seq)):
                return False
        return _exported(g, tuple(names)) is not None
    return legal


def convex_windows(g, seq=None, max_ops=None, max_dots=None, workers=None):
    """workers (default
    $AK_PRICE_WORKERS, 1): forked processes, each growing the windows from a contiguous run of the start ops.  The sets
    grown from one start do not depend on what other starts grew (a set seen before was grown then), so the union over
    the runs, deduplicated and sorted, is the list one process returns."""
    seq = seq or order(g)
    pos = {n: i for i, n in enumerate(seq)}
    n_dots = {}                                                # op -> its MMA contractions (one kernel graph per op)
    by_phase, all_phase = {}, {}
    for n in seq:
        op = g.op_by_name(n)
        all_phase.setdefault(op.phase, []).append(n)
        if op.phase != "opt" and (op.roots or op.kind in SOLO or is_point_store(op)):
            by_phase.setdefault(op.phase, []).append(n)
    every = [n for names in by_phase.values() for n in names]
    exports, alone = _export_copies(g, every)
    dropped = _dominated(g, every) | alone
    by_phase = {phase: [n for n in names if n not in dropped] for phase, names in by_phase.items()}
    chains = _fused_chains(g, [n for names in by_phase.values() for n in names]) + exports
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
    ix = _extraction_index(g, owner)

    contexts = {}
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
        spans, outs = _contraction_spans(g, names)
        # A cap of one is the existing no-fusion ablation.
        groups = _pointwise_regions(g, names) if max_ops is not None and max_ops > 1 else {}
        regions = set(groups.values())
        regions_of = dict(groups)                          # a window counts a pointwise region once (window_count)

        # an op no window of two or more holds (another phase, not lowerable, dropped, SOLO) ends no chain
        def region_free(x, lowerable=lowerable, regions_of=regions_of):
            if x not in lowerable or g.op_by_name(x).kind in SOLO:
                return math.inf
            return 0 if x in regions_of else 1

        def op_dots(x, lowerable=lowerable):
            if x not in lowerable or g.op_by_name(x).kind in SOLO:
                return math.inf
            if x not in n_dots:
                n_dots[x] = _n_dots(g, g.op_by_name(x))
            return n_dots[x]

        def window_count(members, regions_of=regions_of):
            # (only the regions a member belongs to)
            return len(members) - sum(len(r) - 1 for r in {regions_of[n] for n in members if n in regions_of}
                                      if r <= members)

        def doomed(a, b, regions_of=regions_of, region_free=region_free, op_dots=op_dots, memo={}):
            """no window within the caps holds both ops: the completion bound of {a, b} exceeds them (it bounds every
            superset, so a set holding a doomed pair is never grown)"""
            key = (a, b) if a < b else (b, a)
            if key not in memo:
                pair = frozenset(key)
                units = len({regions_of.get(n, n) for n in pair})
                dots = op_dots(a) + op_dots(b)
                memo[key] = max_ops is not None and (
                    units > max_ops or (max_dots is not None and dots > max_dots)
                    or _quick_bound(pair, ix, region_free, max_ops - units) > max_ops - units
                    or (max_dots is not None and _quick_bound(pair, ix, op_dots, max_dots - dots) > max_dots - dots))
            return memo[key]

        contexts[phase] = (succ, pred, desc, users, lowerable, spans, outs, groups, regions_of, region_free, op_dots,
                           window_count, doomed)

    def explore(starts):
        """(windows, their exported tensors) grown from the (phase, op) starts"""
        out, seen, exported = [], set(), {}
        for phase, o in starts:
            (succ, pred, desc, users, lowerable, spans, outs, groups, regions_of, region_free, op_dots,
             window_count, doomed) = contexts[phase]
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
                dots = sum(n_dots[x.name] if x.name in n_dots else n_dots.setdefault(x.name, _n_dots(g, x)) for x in ops)
                if max_dots is not None and dots > max_dots:
                    continue
                # Lossless and cheap (no closure): the same bound as below on what the window must add, from classes
                # the members certainly taint -- e.g. a value every layer reads joined with a later layer's reader
                if max_ops is not None and len(s) > 1:
                    units = len({regions_of.get(n, n) for n in s})
                    if (_quick_bound(s, ix, region_free, max_ops - units) > max_ops - units
                            or max_dots is not None and _quick_bound(s, ix, op_dots, max_dots - dots) > max_dots - dots):
                        continue
                if not _connected(g, ops):
                    continue
                if not _within_contractions(s, spans, outs):
                    continue                           # (so is every superset: it keeps both members)
                # The union of alternative producer edges is not the selected DAG. For extraction, transfer
                # availability at the last member's segment enforces placement for the actual chosen producers.
                inside, tainted, forced, offending = _taint(s, ix)
                whole = all((p in s) == (c in s) for p, c in chains)       # (before lowering it: most sets cut one)
                if whole and ((not offending) if owner else (convex(s, desc, succ) and placeable(g, s, pos, seq))):
                    names_t = tuple(x.name for x in ops)
                    exp = _exported(g, names_t)
                    if exp is not None:
                        out.append(_window(g, ops, exp, dots))
                        exported[names_t] = exp
                if not groups and max_ops is not None and len(s) >= max_ops:
                    continue
                # Lossless: no window within the caps contains s when the ops it must add to stop being cyclic
                # (without extraction: non-convex) exceed them -- e.g. two layers' readers of one value (a rotary
                # table, a mask) joined through it, which every op between the layers would have to join.
                if offending and max_ops is not None:
                    units = len({regions_of.get(n, n) for n in s})
                    if (_completion_bound(s, ix, inside, tainted, forced, offending, region_free,
                                          max_ops - units) > max_ops - units
                            or max_dots is not None and _completion_bound(
                                s, ix, inside, tainted, forced, offending, op_dots, max_dots - dots) > max_dots - dots):
                        continue
                for m in s:
                    # siblings (ops reading one value: Q / K / V, up / gate): between the specification's own cuts.
                    # Rewrite nodes join windows along producer edges only (PLAN 4.5); with sibling links among
                    # them a training graph's gradient-sum alternatives combine into ~50k windows.
                    sib = set() if declared is not None and m not in declared else (set().union(
                        *(users.get(t, set()) for t in g.op_by_name(m).inputs if t not in g.params)) & (
                        declared if declared is not None else lowerable))
                    # one rule for every kind: ops reading one value that neither depends on the other
                    sib = {x for x in sib if x != m and x not in desc[m] and m not in desc[x]}
                    for nb in (succ[m] | pred[m] | sib) & lowerable:
                        if nb not in s:
                            if any(doomed(x, nb) for x in s):
                                continue                   # (lossless: so is every set holding both)
                            added = s | {nb}
                            if max_ops is None or len(added) <= max_ops or window_count(added) <= max_ops:
                                frontier.append(added)
                            if nb in groups:
                                complete = s | groups[nb]
                                if (complete != added and window_count(complete) <= max_ops
                                        and not any(doomed(x, y) for y in groups[nb] - s for x in s)):
                                    frontier.append(complete)
        return out, exported

    starts = [(phase, o) for phase, names in by_phase.items() for o in names]
    import os
    workers = int(os.environ.get("AK_PRICE_WORKERS", "1")) if workers is None else workers
    if workers <= 1 or len(starts) < 2 * workers:
        out, _ = explore(starts)
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        global _ENUM
        runs = workers                                  # contiguous: a set grown from two runs is grown twice
        bounds = [len(starts) * i // runs for i in range(runs + 1)]
        _ENUM = (explore, [starts[bounds[i]:bounds[i + 1]] for i in range(runs)])
        import gc
        gc.freeze()                         # (the workers never write the parent's object headers: no page copies)
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
                results = list(ex.map(_enum_run, range(runs)))
        finally:
            _ENUM = None
            gc.unfreeze()
        memo = g.__dict__.setdefault("_exported_memo", {})
        unique = {}
        for windows, exported in results:
            memo.update(exported)
            for w in windows:
                unique.setdefault(w.ops, w)
        out = list(unique.values())
    # (by position, not by name: an e-graph node's name is a hash that changes with the depth of the graph, and the
    # order of the windows -- of the candidates and of the MILP's columns -- is not to change with it)
    out.sort(key=lambda w: (pos[w.ops[0]], len(w.ops), tuple(pos[n] for n in w.ops)))
    return out


_ENUM = None                                           # (explore, runs) for the forked enumeration workers


def _enum_run(i):
    explore, runs = _ENUM
    return explore(runs[i])


def _extraction_index(g, owner):
    """producers / readers / input classes of every class and op, the classes each op makes, the classes a
    producer-less source (resident, input, parameter) can supply, and every class's ancestors (bit sets over the
    classes: a class reaches another through a reader that makes it, under any choice of producers)"""
    producers, readers, made, reads = {}, {}, {}, {}
    for op in g.ops:
        made[op.name] = {owner.get(t, t) for t in op.outputs}
        reads[op.name] = {owner.get(i, i) for i in op.inputs}
        for c in made[op.name]:
            producers.setdefault(c, set()).add(op.name)
        for c in reads[op.name]:
            readers.setdefault(c, set()).add(op.name)
    free = ({c for c, ps in g.extraction.sources.items() if any(g.producer(q) is None for q in ps)}
            if g.extraction is not None else set())
    bit = {c: 1 << i for i, c in enumerate({*producers, *readers})}
    anc = dict.fromkeys(bit, 0)
    changed = True
    while changed:                                     # one pass and a check in a graph's order; more under a cycle
        changed = False
        for op in g.ops:
            up = 0
            for c in reads[op.name]:
                up |= anc[c] | bit[c]
            for c in made[op.name]:
                if anc[c] | up != anc[c]:
                    anc[c] |= up
                    changed = True
    madebits = {n: sum(bit[c] for c in cs) for n, cs in made.items()}
    # forced[c]: classes x whose tainting alone taints c (every producer of c reads a class x taints) -- a certificate
    # that needs no closure; the least fixpoint from forced[c] = {c}
    forced = {c: (0 if c in free else bit[c]) for c in bit}
    changed = True
    while changed:
        changed = False
        for c in bit:
            if c in free or c not in producers:
                continue
            every = -1
            for q in producers[c]:
                one = 0
                for i in reads[q]:
                    one |= forced[i]
                every &= one
            if forced[c] | every != forced[c]:
                forced[c] |= every
                changed = True
    return dict(producers=producers, readers=readers, made=made, reads=reads, free=free, bit=bit, anc=anc,
                madebits=madebits, forced=forced)


def _quick_bound(s, ix, cost, budget):
    """a lower bound on _completion_bound without the closure, or budget + 1: over the classes a member reads from
    outside that the members' classes certainly taint (forced), the cheapest path to one from a class the members make,
    through any readers (a chain of producers is such a path)"""
    import heapq
    bit, made, reads, readers, forced = ix["bit"], ix["made"], ix["reads"], ix["readers"], ix["forced"]
    inside = set().union(*(made[n] for n in s))
    mask = 0
    for c in inside:
        mask |= bit[c]
    targets = {c for n in s for c in reads[n] if c not in inside and forced[c] & mask}
    if not targets:
        return 0
    dist, heap = {}, [(0, c) for c in inside]
    heapq.heapify(heap)
    left = set(targets)
    while heap:
        d, c = heapq.heappop(heap)
        if c in dist:
            continue
        if d > budget:
            return budget + 1
        dist[c] = d
        left.discard(c)
        if not left:
            return max(dist[t] for t in targets)
        for x in readers.get(c, ()):
            if x in s:
                continue
            step = d + cost(x)
            for c2 in made[x]:
                if c2 not in dist:
                    heapq.heappush(heap, (step, c2))
    return budget + 1


def _taint(s, ix):
    """(inside, tainted, forced, offending) of window s -- the least fixpoint of "an outside op reading a tainted class
    is forced to depend on the window; a class is tainted when a member makes it (choosing the window uses that member,
    and a class has at most one source in an extraction -- milp avail <= 1 -- so another cut of the same value is no
    way around it) or every producer is a member or forced and no producer-less source can supply it", over the
    classes that reach a member's input (no other can make the window cyclic); offending: the classes a member reads,
    from outside, that are tainted -- the window would need a cycle in any extraction.  Grown from the members' classes
    along readers: a class turns tainted only when its last producer is forced."""
    producers, readers, made, bit = ix["producers"], ix["readers"], ix["made"], ix["bit"]
    free, anc, madebits = ix["free"], ix["anc"], ix["madebits"]
    wanted = set().union(*(ix["reads"][n] for n in s))
    relevant = 0
    for c in wanted:
        relevant |= anc[c] | bit[c]
    inside = set().union(*(made[n] for n in s))
    tainted, forced, work = set(inside), set(), list(inside)
    while work:
        for x in readers.get(work.pop(), ()):
            if x in s or x in forced or not madebits[x] & relevant:
                continue
            forced.add(x)
            for c in made[x]:
                if (c not in tainted and c not in free and bit[c] & relevant
                        and all(q in s or q in forced for q in producers[c])):
                    tainted.add(c)
                    work.append(c)
    return inside, tainted, forced, {c for c in wanted if c in tainted and c not in inside}


def _completion_bound(s, ix, inside, tainted, forced, offending, cost, budget):
    """a lower bound on the cost of the ops every window containing s that is not cyclic adds to it, or budget + 1
    when it exceeds budget.  Such a window makes each offending class (tainting only grows with the window, and its
    member still reads the class), so it holds one of the class's producers -- each forced, so reading a tainted class
    the window must make in turn, down to a class s makes.  The cheapest such chain, with an op's cost its own plus the
    largest over the tainted classes it reads (a max, not a sum: chains may share ops), by increasing cost (Knuth's
    generalization of Dijkstra's algorithm)."""
    import heapq
    if not offending:
        return 0
    readers, made, reads = ix["readers"], ix["made"], ix["reads"]
    pending = {x: len(reads[x] & tainted) for x in forced}
    dist, heap = {}, [(0, c) for c in inside]
    heapq.heapify(heap)
    left = set(offending)
    while heap:
        d, c = heapq.heappop(heap)
        if c in dist:
            continue
        if d > budget:
            return budget + 1
        dist[c] = d
        left.discard(c)
        if not left:
            return max(dist[o] for o in offending)
        for x in readers.get(c, ()):
            if x in pending:
                pending[x] -= 1
                if pending[x] == 0:
                    for c2 in made[x] & tainted:
                        if c2 not in dist:
                            heapq.heappush(heap, (d + cost(x), c2))
    return 0                                           # an offending class no chain reaches (a cycle): no bound
