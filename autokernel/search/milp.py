"""The MILP for search.mesh_problem.Problem, solved with Gurobi (search/solver.py).  Units:
microseconds and gigabytes."""
from __future__ import annotations

import itertools

from autokernel.search.solver import GRB, gp

EXACT_REDUCTIONS = True     # biclique serial-input rows, minimal input-storage paths (tests switch them off to compare)

from autokernel.mesh.ir import alloc_bytes
from autokernel.mesh.egraph import optional_ops, optional_residents, value_sources
from autokernel.mesh.ledger import (live_segments, op_scratch, optimizer_reserve, peer_outputs, resident_allocation_bytes,
                                    serial_scratch, workspace_groups)
from autokernel.mesh.schedule import BLOCKING_KINDS, MEM_MODEL, _checked_statistics, checked_tensors
from autokernel.price.frag import _cost, _priced
from autokernel.runtime.alloc import _ceil
from autokernel.search.mesh_problem import (
    _serial_peer_allocations, _stream_copy_time, _stream_groups, _view_uses, async_segments, input_storage_rejections,
    serial_input_conflicts, wait_groups,
)

US, GB, MIB = 1e6, 1e-9, 2.0 ** -20


# Lazy memory rows (solve(lazy_mem=True)): the per-segment memory ledger is accumulated outside the model -- the
# conjunctions / disjunctions of binaries it charges (live ranges, peer promotions, shared workspaces, the serial
# scratch maximum) stay unlinearized -- and evaluated on the solution.  Without the cap rows the model is a relaxation
# of the capped one; a solution whose evaluated ledger fits the cap is therefore optimal for the capped model too, and
# otherwise the capped model is built in full and solved.
class _Bool:
    __slots__ = ("kind", "items")

    def __init__(self, kind, items):
        self.kind, self.items = kind, items

    def __mul__(self, c):
        return _Term(c, self)

    __rmul__ = __mul__


class _Max(_Bool):
    """max over (bytes, binary) of the selected ones (0 when none is selected)"""


class _Term:
    __slots__ = ("coef", "item")

    def __init__(self, coef, item):
        self.coef, self.item = coef, item

    def __mul__(self, c):
        return _Term(self.coef * c, self.item)

    __rmul__ = __mul__


class _Acc:
    """a memory row accumulated outside the model: a constant plus signed terms (linear expressions, deferred booleans)"""

    def __init__(self, const=0.0):
        self.const, self.parts = const, []

    def __iadd__(self, other):
        self.parts.append((1.0, other))
        return self

    def __isub__(self, other):
        self.parts.append((-1.0, other))
        return self


class _Rows:
    """the lazy memory rows of S segments (lazy_mem): each term recorded once with the segments it counts in -- a range,
    evaluated as a difference array after the solve.  The same rows as one _Acc per segment, without a copy of every
    term in every segment it spans (a whole-step workspace in all S rows: |candidates| x S terms on a 300k-candidate
    problem)"""

    def __init__(self, S, const):
        self.S, self.const, self.spans = S, const, []          # (first, last, sign, term)

    def add(self, a, b, term, sign=1.0):
        if a <= b:
            self.spans.append((a, b, sign, term))

    def __getitem__(self, s):
        return _RowView(self, s)

    def __setitem__(self, s, view):
        assert isinstance(view, _RowView) and view.rows is self and view.s == s

    def __len__(self):
        return self.S

    def values(self, xval, memo):
        d = [0.0] * (self.S + 1)
        for a, b, sign, term in self.spans:
            v = sign * _evaluate_deferred(term, xval, memo)
            d[a] += v
            d[b + 1] -= v
        out, acc = [], self.const
        for s in range(self.S):
            acc += d[s]
            out.append(acc)
        return out


class _RowView:
    """mem[s] += term / mem[s] -= term on _Rows"""
    __slots__ = ("rows", "s")

    def __init__(self, rows, s):
        self.rows, self.s = rows, s

    def __iadd__(self, term):
        self.rows.add(self.s, self.s, term)
        return self

    def __isub__(self, term):
        self.rows.add(self.s, self.s, term, -1.0)
        return self


def _runs(segments):
    """maximal runs of consecutive segments: (first, last)"""
    run = None
    for s in sorted(set(segments)):
        if run is not None and s == run[1] + 1:
            run[1] = s
        else:
            if run is not None:
                yield tuple(run)
            run = [s, s]
    if run is not None:
        yield tuple(run)


def _minimal_paths(paths):
    """the inclusion-minimal guard sets of paths (each a tuple of guards), as a frozenset of frozensets"""
    sets = sorted({frozenset(g) for g in paths}, key=len)
    kept = set()
    for g in sets:
        items = list(g)
        # a kept proper subset implies g: check every proper subset (the guards of a path are a few transfers)
        if len(items) <= 12:
            dominated = any(frozenset(c) in kept for n in range(1, len(items)) for c in itertools.combinations(items, n))
        else:
            dominated = any(k < g for k in kept)
        if not dominated:
            kept.add(g)
    return frozenset(kept)


def cand_key(c):
    """a candidate's identity across two problems of one graph (a MIP start from a solve over fewer windows): what it
    covers and with which tilings, its segment, boundary layouts and modes, provider, realization and price"""
    tilings = sorted((o, t.describe()) for o, t in [(c.op, c.tiling), *c.cover_tilings.items()])
    frag = getattr(c, "frag", None)
    return (getattr(c, "provider", "lib"), tuple(getattr(c, "window", ()) or ()), tuple(tilings), c.seg,
            tuple(sorted((t, str(l)) for t, l in c.ins.items())), tuple(sorted((t, str(l)) for t, l in c.outs.items())),
            tuple(sorted((c.modes or {}).items())), str(getattr(frag, "kind", "")) if frag is not None else "",
            round(c.time * 1e9)) + ((c.prefetched,) if getattr(c, "prefetched", ()) else ())


def _dual_bound(m):
    """the solver's lower bound on the optimum in seconds (with the step overhead, as an objective), or None"""
    from autokernel.search.mesh_problem import STEP_OVERHEAD
    b = getattr(m, "ObjBound", None)
    return None if b is None or b != b or b <= -1e29 else b / US + STEP_OVERHEAD


def _evaluate_deferred(e, xval, memo):
    """the value of a ledger term on a solution; xval(var) gives a variable's (rounded binary) value.  memo (id ->
    value, one per solution): the ledger rows share their variables and booleans (a retention's readers recur in every
    segment it spans), each evaluated once"""
    if isinstance(e, (int, float)):
        return float(e)
    hit = memo.get(id(e))
    if hit is not None:
        return hit
    if isinstance(e, _Acc):
        v = e.const + sum(sign * _evaluate_deferred(t, xval, memo) for sign, t in e.parts)
    elif isinstance(e, _Term):
        v = e.coef * _evaluate_deferred(e.item, xval, memo)
    elif isinstance(e, _Max):
        v = max((b * _evaluate_deferred(u, xval, memo) for b, u in e.items), default=0.0)
    elif isinstance(e, _Bool):
        values = [_evaluate_deferred(u, xval, memo) > 0.5 for u in e.items]
        v = float(all(values) if e.kind == "and" else any(values))
    elif isinstance(e, gp.LinExpr):
        # (getVar may hand out a fresh wrapper object: not memoized by id)
        v = e.getConstant() + sum(e.getCoeff(i) * float(xval(e.getVar(i))) for i in range(e.size()))
    else:
        v = float(xval(e))                                 # a variable
    memo[id(e)] = v
    return v


def solve(p, time_limit=120.0, verbose=False, gap=1e-4, mem_model=MEM_MODEL, pool=0, hint=None, lazy_mem=True,
          _expand_repeats=False, threads=0):
    """lazy_mem: solve without the memory rows first (see _Acc); the result is the same optimum.  threads: Gurobi's
    thread count (0: its default)"""
    from dataclasses import replace
    from autokernel.search.repeated import CandidateOccurrence, TransferOccurrence

    for c in p.cands:
        if not isinstance(c, CandidateOccurrence):
            c.frag = _priced(c.frag, c.time, c.link)
    for i, xf in enumerate(p.xfers):
        if not isinstance(xf, TransferOccurrence):
            p.xfers[i] = replace(xf, frag=_priced(xf.frag, xf.time))
    g = p.g
    S_ = len(p.seq)
    m = gp.Model("autokernel")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = gap
    if threads:
        m.Params.Threads = threads
    if pool:
        m.Params.PoolSearchMode = 2
        m.Params.PoolSolutions = pool
    repeats = getattr(p, "repeated", None)
    # A fold (search/fold.py) prices one representative block for every block it stands for: `priced` is the number of
    # real segments a segment is priced for (0: a block stood for, whose rows are the representative's), `twins` the
    # decisions of those blocks that are the representative's
    fold = getattr(p, "fold", None)
    twins = None
    if fold is not None:
        from autokernel.search.fold import Twins
        twins = Twins(p)
    priced = [fold.weight(s) if fold is not None else 1 for s in range(S_)]
    alias = twins.same if twins is not None else dict(use={}, mat={}, prefetch={})
    xfer_home = twins.xfer_home if twins is not None else [None] * len(p.xfers)

    def binaries(stem, keys, classes):
        variables, shared = {}, {}
        for key in keys:
            identity = classes.get(key, key)
            leader = shared.get(identity)
            if leader is not None and not _expand_repeats:
                variables[key] = leader
                continue
            label = ",".join(map(str, key)) if isinstance(key, tuple) else key
            var = variables[key] = m.addVar(vtype=GRB.BINARY, name=f"{stem}[{label}]")
            if leader is None:
                shared[identity] = var
            else:
                m.addConstr(var == leader)
        return variables

    resident_classes = {}
    if repeats is not None:
        for w, lays in p.resident.items():
            contract = repeats.resident_class(w, lays)
            resident_classes.update({(w, j): (contract, j) for j in range(len(lays))})
    tied = dict(x={i: c.repeat_key for i, c in enumerate(p.cands) if hasattr(c, "repeat_key")},
                need=getattr(p, "repeated_needs", {}), y=getattr(p, "repeated_transfers", {}))
    if twins is not None:
        tied = dict(x=twins.classes("x", range(len(p.cands)), tied["x"]),
                    need=twins.classes("need", p.needs, tied["need"]),
                    y=twins.classes("y", range(len(p.xfers)), tied["y"]))
    x = list(binaries("x", range(len(p.cands)), tied["x"]).values())
    z = binaries("z", ((w, j) for w, lays in p.resident.items() for j in range(len(lays))), resident_classes)
    need = binaries("need", p.needs, tied["need"])
    y = list(binaries("y", range(len(p.xfers)), tied["y"]).values())
    rows = set()

    def row(lhs, sense, rhs, *, constant=0, name=None):
        # Retain multiplicity when several occurrences refer to the same variable.
        if repeats is not None and not _expand_repeats:
            key = (tuple(sorted(map(id, lhs))), sense, tuple(sorted(map(id, rhs))), constant)
            if key in rows:
                return
            rows.add(key)
        a, b = gp.quicksum(lhs), gp.quicksum(rhs) + constant
        expr = a == b if sense == "=" else a <= b
        if name is None:
            m.addConstr(expr)
        else:
            m.addConstr(expr, name=name)
    # keep: only where the forward transfer actually moves data (an identity "transfer" has nothing to keep;
    # the tensor itself is kept through ext)
    moving = {(xf.tensor, xf.phase, str(xf.dst)) for xf in p.xfers if xf.real.kind != "ident"}
    aliases = getattr(g, "recompute_aliases", {})
    # a step input's forward reshard is not kept for the backward; the backward reads the input in its boundary layout
    # like the forward does
    step_inputs = getattr(g, "step_inputs", frozenset())
    keep = {}
    for (t, ph, d) in p.needs:
        if "|" in d:
            continue
        source = aliases.get(t, t)
        if source in step_inputs:
            continue
        if ph == "bwd" and (source, "fwd", d) in p.needs and (source, "fwd", d) in moving:
            keep[(t, d)] = m.addVar(vtype=GRB.BINARY, name=f"keep[{t},{d}]")
    ts = [m.addVar(lb=0.0, name=f"t[{s}]") if priced[s] else None for s in range(S_)]
    comp = [gp.LinExpr() for _ in range(S_)]
    comm = [gp.LinExpr() for _ in range(S_)]
    input_bytes = sum(_ceil(alloc_bytes(g, lay)) for lay in p.fixed_inputs.values())
    mem = _Rows(S_, input_bytes * GB) if lazy_mem else [gp.LinExpr(input_bytes * GB) for _ in range(S_)]

    ramp = ({(run, m): (_Acc() if lazy_mem else gp.LinExpr()) for run in fold.runs for m in range(len(run.parts))}
            if fold is not None else {})
    priced_ranges = list(_runs([s for s in range(S_) if priced[s]]))

    def put(a, b, term, sign=1.0):
        """term in the memory rows of segments a..b"""
        if lazy_mem:
            mem.add(a, b, term, sign)
            return
        for s_ in range(a, b + 1):
            if sign > 0:
                mem[s_] += term
            else:
                mem[s_] -= term

    def span(a, b, term, sign=1.0, home=None):
        """put(), for an object whose home segment is `home`.  Under a fold an object of a representative block is
        also the same object of every block the representative stands for.  One that lives the whole step is counted
        for all of them.  One that lives to the end of the step is alive after the blocks stood for in all of them, and
        in the k-th of those blocks k more times than in the representative (the run's ramp).  One that lives from the
        start of the step is alive up to the representative's end in all of them, and k fewer times in the k-th.  Of
        an object of a block stood for, those lives are the representative's: only what it holds between is its own."""
        if a > b:
            return
        role = fold.role(home) if fold is not None else None
        if role is None or (a > 0 and b < S_ - 1):
            put(a, b, term, sign)
            return
        run, kind = role
        if kind == "halo":
            return
        if a == 0 and b == S_ - 1:
            put(a, b, term * run.stands_for, sign)
            return
        if len(run.parts) > 1:
            stood_lives(run, a, b, term, sign)
            return
        put(a, b, term, sign)
        if b == S_ - 1:
            put(run.after, b, term * (run.stands_for - 1), sign)
        else:
            put(0, run.segments(1)[-1], term * (run.stands_for - 1), sign)
        if (sign > 0) == (b == S_ - 1):
            ramp[run, 0] += term
        else:
            ramp[run, 0] -= term

    def stood_lives(run, a, b, term, sign):
        """span() of an object of the representative block of a run of several parts: its own life, and in every
        priced segment that of each block stood for (the object d blocks on lives from a, to b, d blocks on in their
        parts); the rows of a block stood for are the representative's plus, per block of distance, the change one
        block on makes to how many of the objects of all blocks live there, in each part"""
        def life(d):
            lo = run.move(a, d) if a > 0 else 0
            hi = run.move(b, d) if b < S_ - 1 else S_ - 1
            return (lo if lo is not None else a), (hi if hi is not None else b)
        put(a, b, term, sign)
        for d in range(1, run.count - 2):
            lo, hi = life(d)
            for x, y in priced_ranges:
                x, y = max(x, lo), min(y, hi)
                if x <= y:
                    put(x, y, term, sign)
        lives = [life(d) for d in range(-1, run.count - 1)]
        for m, (start, _, step) in enumerate(run.parts):
            s1 = start + step                          # (the first segment of the representative's part m)
            s2 = run.move(s1, 1)
            change = sum(lo <= s2 <= hi for lo, hi in lives) - sum(lo <= s1 <= hi for lo, hi in lives)
            if change:
                ramp[run, m] += change * sign * term

    def spans_of(segments, term, home=None):
        for a, b in _runs(segments):
            span(a, b, term, home=home)
    # --- clusters
    optional = optional_ops(g)
    # (under a fold every order below is the graph's: a name's place among the others changes with the graph's depth,
    # and the model of a deeper graph is to be the same model)
    use = {op: m.addVar(vtype=GRB.BINARY, name=f"use[{op}]")
           for op in (optional if fold is None else sorted(optional, key=p.pos.get))
           if op not in alias["use"] and (fold is None or fold.built(p.pos[op]))}
    use.update((op, use[lead]) for op, lead in alias["use"].items())
    for op, idx in p.by_op.items():
        if not priced[p.pos[op]]:
            continue
        row([x[i] for i in idx], "=", [use[op]] if op in use else [], constant=int(op not in use), name=f"cover[{op}]")
    for op in use:
        if priced[p.pos[op]] and not p.by_op.get(op):      # an alternative nothing can execute is not available
            m.addConstr(use[op] == 0, name=f"cover[{op}]")
    extraction = getattr(g, "extraction", None)
    declared = {w: i for i, w in enumerate(g.params)}
    mat = {w: m.addVar(vtype=GRB.BINARY, name=f"mat[{w}]")
           for w in sorted(optional_residents(g), key=None if fold is None else declared.get)
           if w not in alias["mat"] and (fold is None or w in p.resident)}
    mat.update((w, mat[lead]) for w, lead in alias["mat"].items())
    derived = set(extraction.residents.values()) if extraction is not None else set()
    primary_reads = {w: [] for w in mat if w not in derived}
    reuse = {}
    if extraction is not None:
        reuse = {a: m.addVar(vtype=GRB.BINARY, name=f"reuse[{a}]") for a, c in aliases.items()
                 if a in extraction.sources and c in extraction.sources}
        classes = set(extraction.leaves) | set(extraction.required) | set(extraction.residents)
        classes.update(c for cs in extraction.outputs.values() for c in cs)
        classes.update(c for cs in extraction.inputs.values() for c in cs)
        available = {}
        around = {}                        # class -> the ops that make or read it
        for table in (extraction.outputs, extraction.inputs):
            for op, cs in table.items():
                for c in cs:
                    around.setdefault(c, []).append(op)
        if fold is not None:               # (and the ops of the graph that write or read it: a required output)
            for c in classes:
                ops = [g.producer(v).name for v in value_sources(g, c) if g.producer(v) is not None]
                ops += [n for n, _ in repeats.users.get(c, ())]
                if ops:
                    around.setdefault(c, []).extend(ops)

        def first(c):
            return min((p.pos[op] for op in around.get(c, ())), default=S_), c
        for c in sorted(classes, key=None if fold is None else first):
            makers = [op for op, outputs in extraction.outputs.items() if c in outputs]
            if fold is not None and (any(op not in use for op in makers)
                                     or extraction.residents.get(c, None) not in (None, *mat)
                                     or (c in around and not any(fold.built(p.pos[op]) for op in around[c]))):
                continue                   # (a class of a block that is not built)
            available[c] = gp.quicksum(use[op] for op in makers)
            if c in extraction.leaves:
                available[c] += 1
            if c in extraction.residents:
                available[c] += mat[extraction.residents[c]]
            if c in reuse:
                available[c] += reuse[c]
            m.addConstr(available[c] <= 1, name=f"avail[{c}]")
            if c in extraction.required:
                m.addConstr(available[c] == 1, name=f"required[{c}]")
        for alias, selected in reuse.items():
            m.addConstr(selected <= available[aliases[alias]], name=f"reuse_source[{alias}]")
        for alias, parent in extraction._reuse_parents(aliases).items():
            m.addConstr(reuse[alias] <= reuse[parent], name=f"reuse_view[{alias}]")
        for op, inputs in extraction.inputs.items():
            for c in inputs:
                if op in use and c in available:
                    m.addConstr(use[op] <= available[c], name=f"input[{op},{c}]")
        # a derived resident exists only for a selected reader (otherwise it is memory and setup with no use)
        mandatory = {t for op in g.ops if op.name not in optional for t in op.inputs} | set(extraction.required)
        for c, w in extraction.residents.items():
            if c in mandatory or w not in mat:
                continue
            readers = [use[op] for op, inputs in extraction.inputs.items() if c in inputs and op in use]
            m.addConstr(mat[w] <= gp.quicksum(readers), name=f"resident_read[{c}]")
    for i, c in enumerate(p.cands):
        compute, link = _cost(c)
        comp[c.seg] += compute * US * x[i]
        if link:
            comm[c.seg] += link * US * x[i]
        if getattr(c, "mem", 0) and (c.frag is None or c.frag.steps is None):
            mem[c.seg] += c.mem * GB * x[i]                  # a serial op's staging buffers
        for s, b in op_scratch(c.frag, S_).items():          # a library leaf's declared work / merge scratch
            mem[s] += b * GB * x[i]
    fz = getattr(p, "fusion", None)
    fused_vars = None
    if fz is not None:
        from autokernel.search.fusion import add_rows
        fused_vars = add_rows(fz, p, m, x, comp, GRB, gp, US)
    scratch = [(i, serial_scratch(c.frag)) for i, c in enumerate(p.cands) if c.frag is not None and c.frag.steps is not None]
    for space in ("local", "symm", "flags"):
        if any(b[space] for _, b in scratch):
            # Take the max in bytes: a few flag words expressed in GB fall below solver feasibility tolerance.
            if lazy_mem:
                size = _Max("max", [(b[space], x[i]) for i, b in scratch if b[space]])
            else:
                size = m.addVar(lb=0.0, name=f"serial_scratch[{space}]")
                selected = []
                for i, b in scratch:
                    if b[space]:
                        value = m.addVar(lb=0.0, ub=b[space])
                        m.addConstr(value == b[space] * x[i])
                        selected.append(value)
                m.addGenConstrMax(size, selected)
            span(0, S_ - 1, size * GB)
    # the (candidate, transfer) pairs of the serial-input conflicts as bicliques: the transfers that conflict with the
    # same candidates, X, against those candidates, C, through one variable w: x[c] <= w, y[t] + w <= 1 (the same
    # feasible plans and LP relaxation as x[c] + y[t] <= 1 for every pair; |C| + |X| rows for |C| x |X|)
    pairs = {}
    for cs, xs in serial_input_conflicts(p):
        if EXACT_REDUCTIONS and len(cs) == 1 and len(xs) == 1:
            pairs.setdefault(xs[0], set()).add(cs[0])
            continue
        m.addConstr(gp.quicksum(x[i] for i in cs) + gp.quicksum(y[i] for i in xs) <= len(cs) + len(xs) - 1,
                    name=f"serial_inputs[{cs},{xs}]")
    bicliques = {}
    for xi, cs in pairs.items():
        bicliques.setdefault(frozenset(cs), []).append(xi)
    for j, (cs, xs) in enumerate(bicliques.items()):
        if len(cs) * len(xs) <= len(cs) + len(xs):
            for ci in sorted(cs):
                for xi in xs:
                    m.addConstr(x[ci] + y[xi] <= 1, name=f"serial_inputs[{ci},{xi}]")
            continue
        w = m.addVar(lb=0.0, ub=1.0, name=f"serial_inputs_w[{j}]")
        for ci in sorted(cs):
            m.addConstr(x[ci] <= w, name=f"serial_inputs_c[{j},{ci}]")
        for xi in xs:
            m.addConstr(y[xi] + w <= 1, name=f"serial_inputs_x[{j},{xi}]")
    # x[ci] + sum(guards) <= len(guards) for every rejected view path of each of ci's groups, through one variable per
    # group: rejected[j] >= 1 when some rejected path of group j is selected entirely, and x[ci] + rejected[j] <= 1 (the
    # same feasible plans, one row per path and per use instead of one per path and use).  Only the minimal paths: a
    # path whose guards include another path's is implied by it (in the LP relaxation too); groups with the same minimal
    # paths share one variable.
    groups, uses = input_storage_rejections(p, keep)
    rejected, by_paths = {}, {}
    for j, (group, paths) in enumerate(groups.items()):
        if not paths:
            continue
        minimal = _minimal_paths(paths) if EXACT_REDUCTIONS else (j, tuple(paths))
        r = by_paths.get(minimal)
        if r is None:
            r = by_paths[minimal] = m.addVar(lb=0.0, ub=1.0, name=f"input_storage_rejected[{j}]")
            for guards in (sorted(minimal, key=lambda gs: (len(gs), sorted(map(repr, gs)))) if EXACT_REDUCTIONS else paths):
                m.addConstr(gp.quicksum(y[k] if isinstance(k, int) else keep[k] for k in guards) - r <= len(guards) - 1,
                            name=f"input_storage_path[{j},{tuple(guards)}]")
        rejected[group] = r
    for ci, group in uses:
        if group in rejected:
            m.addConstr(x[ci] + rejected[group] <= 1, name=f"input_storage[{ci},{group[0]}]")
    persist = _Acc() if lazy_mem else gp.LinExpr()     # bytes held for the whole step (reported)
    for i, c in enumerate(p.cands):
        reserved = optimizer_reserve(c.frag, mem_model) * GB
        if reserved:
            span(0, S_ - 1, reserved * x[i], -1.0, home=c.seg)
            persist -= reserved * x[i]
    workspaces = [(f, x[i], c.seg) for i, c in enumerate(p.cands) for f in (c.frag, *c.edges)]
    workspaces.extend((xf.frag, y[i], xfer_home[i]) for i, xf in enumerate(p.xfers))

    def shared_home(homes):
        """the home of an allocation several objects share: under a fold the representative's when they are all of one
        run's representative block and the blocks it stands for; none (counted once) when another block shares it"""
        roles = [fold.role(h) for h in homes] if fold is not None else [None]
        if None in roles or len({r[0] for r in roles}) > 1:
            return None
        return next((h for h, r in zip(homes, roles) if r[1] == "rep"), homes[0])
    for j, (buf, users) in enumerate(workspace_groups(f for f, _, _ in workspaces)):
        selected = workspaces[users[0]][1]
        if len(users) > 1 and lazy_mem:
            selected = _Bool("or", [workspaces[i][1] for i in users])
        elif len(users) > 1:
            selected = m.addVar(vtype=GRB.BINARY, name=f"workspace[{j}]")
            m.addGenConstrOr(selected, [workspaces[i][1] for i in users])
        b = _ceil(buf.bytes) * GB
        span(0, S_ - 1, b * selected, home=shared_home([workspaces[i][2] for i in users]))
        persist += b * selected
    for i, c in enumerate(p.cands):
        for edge in c.edges:
            if edge.steps.source != "scatter":
                continue
            b = sum(_ceil(b.bytes) for b in edge.buffers if b.space != "local" and not b.name.startswith("context:")) * GB
            span(0, S_ - 1, b * x[i], home=c.seg)
            persist += b * x[i]
    # --- residents
    for w, lays in p.resident.items():
        row([z[w, j] for j in range(len(lays))], "=", [mat[w]] if w in mat else [], constant=int(w not in mat))
        for j, lay in enumerate(lays):
            b = resident_allocation_bytes(g, lay, mem_model) * GB
            span(0, S_ - 1, b * z[w, j], home=twins.home(w) if twins is not None else None)
            persist += b * z[w, j]
        # the optimizer op's candidate must match the resident layout
        on = f"opt_{w}"
        if on in p.by_op:
            # (several kernels per layout -- library and generated -- choose among themselves)
            per = {}
            for i in p.by_op[on]:
                c = p.cands[i]
                j = next(jj for jj, lay in enumerate(lays) if str(lay) == str(c.ins[w]))
                per.setdefault(j, []).append(i)
            for j, ii in per.items():
                m.addConstr(gp.quicksum(x[i] for i in ii) == z[w, j])
    # --- needs
    for k, d in p.needs.items():
        readers = [x[ci] for ci in d["consumers"]]
        for reader in readers:
            row([reader], "<=", [need[k]])
        if d.get("forced"):
            row([need[k]], "=", [], constant=1)
        else:
            row([need[k]], "<=", readers)
    # --- a tensor is streamed with one chunk count per phase (its consumers share the copies)
    groups = {}
    for (t, ph, d) in p.needs:
        if "|stream" in d or "|slib" in d:
            groups.setdefault((t, ph), []).append((t, ph, d))
    for ks in groups.values():
        if len(ks) > 1:
            m.addConstr(gp.quicksum(need[k] for k in ks) <= 1)
    # --- transfers: exactly one way to satisfy an active need
    by_need = {}
    for i, xf in enumerate(p.xfers):
        by_need.setdefault(xf.need_key(), []).append(i)
    for k in p.needs:
        terms = [y[i] for i in by_need.get(k, [])]
        if k[1] == "bwd" and (k[0], k[2]) in keep:
            terms.append(keep[(k[0], k[2])])
        row(terms, "=", [need[k]], name=f"satisfy[{k}]")
    # --- landing: the chosen transfer of a need lands by its earliest *chosen* consumer (search/mesh_problem.py builds
    # the transfers once per distinct consumer segment; without this a candidate consumer anchored early -- a fused
    # window -- would make every consumer's transfer land that early)
    for k, d in p.needs.items():
        ii = by_need.get(k, [])
        segs = sorted(set(d["segs"]))
        if len(segs) < 2 or not ii:
            continue
        kv = keep.get((k[0], k[2])) if k[1] == "bwd" else None
        for s in segs[:-1]:
            cover = [y[i] for i in ii if p.xfers[i].c_first <= s]
            if kv is not None:
                cover.append(kv)
            for ci, sc in zip(d["consumers"], d["segs"]):
                if sc == s:
                    row([x[ci]], "<=", cover, name=f"land[{k},{s},{ci}]")
    for (t, d), kv in keep.items():
        if t in reuse:
            m.addConstr(kv <= reuse[t])
        # keeping is only meaningful when the forward transfer actually moved data
        forward = [i for i in by_need.get((aliases.get(t, t), "fwd", d), []) if p.xfers[i].real.kind != "ident"]
        m.addConstr(kv <= gp.quicksum(y[i] for i in forward))
        nd = p.needs[(t, "bwd", d)]
        consumers = [(x[i], p.cands[i].seg) for i in nd["consumers"]]
        if nd.get("forced"):
            consumers.append((1, min(nd["segs"])))
        for selected, seg in consumers:
            m.addConstr(kv + selected <= 1 + gp.quicksum(y[i] for i in forward if p.xfers[i].c_first <= seg))
    # Selected free views and keeps extend a physical materialization, not its original producer's allocation.
    # Reuse each Boolean conjunction/disjunction across segments that have the same set of readers.
    booleans = {}

    def combine(kind, values):
        unique = {id(v): v for v in values}
        if not unique:
            return 0
        if len(unique) == 1:
            return next(iter(unique.values()))
        key = (kind, tuple(sorted(unique)))
        if key not in booleans:
            v = m.addVar(vtype=GRB.BINARY)
            (m.addGenConstrAnd if kind == "and" else m.addGenConstrOr)(v, list(unique.values()))
            booleans[key] = v
        return booleans[key]

    def deferred(kind, values):
        """combine for the memory ledger only: in lazy mode a boolean evaluated on the solution, not a model variable"""
        unique = {id(v): v for v in values}
        if not unique:
            return 0
        if len(unique) == 1:
            return next(iter(unique.values()))
        return _Bool(kind, list(unique.values()))

    mcombine = deferred if lazy_mem else combine

    def at_end(i):
        """how many times the time of transfer i is paid where it is charged: once, but under a fold a landing at the
        end of the step is paid there by the same transfer of every block its representative block stands for (and
        that of a block stood for is the representative's)"""
        role = fold.role(xfer_home[i]) if fold is not None else None
        if role is None or p.xfers[i].c_first != S_ - 1:
            return 1
        return role[0].stands_for if role[1] == "rep" else 0

    for group, aliased in _stream_groups(p):
        prior = [x[i] for i in aliased]
        for i in group:
            if prior:
                occupied = combine("or", prior)
                xf = p.xfers[i]
                comp[xf.c_first] += at_end(i) * _stream_copy_time(p, xf) * US * combine("and", [y[i], occupied])
                prior = [occupied]
            prior.append(y[i])

    uses = _view_uses(p, keep)
    reads = {}
    retained = {}
    late = {}                   # (need, use) -> the need's transfers that land after the use's first read
    for i, xf in enumerate(p.xfers):
        if xf.via_need and xf.real.kind == "ident":
            continue
        spans = [(y[i], xf.c_last)]
        for u, (guards, first, last) in enumerate(uses[xf.need_key()]):
            values = [y[i], *(y[k] if isinstance(k, int) else keep[k] for k in guards)]
            if xf.c_first > first:
                late.setdefault((xf.need_key(), u), []).append(i)
                continue
            spans.append((mcombine("and", values), max(xf.c_last, last)))
        retained[i] = spans
        source_spans = spans if xf.real.kind == "ident" else [(y[i], xf._source_read_end)]
        for j, source in enumerate(xf.sources):
            if xf.via_need and j == 0:
                continue
            if g.producer(source.tensor) is not None:
                reads.setdefault((source, xf.source_segment(j)), []).extend(source_spans)
    # a use's view path (every guard selected) excludes each transfer of its need that lands after the use's first read:
    # y[i] + sum(guards) <= len(guards) per such transfer, as one row per use -- the transfers of one need sum to at most
    # one (satisfy: their sum is the binary need), so the same feasible plans
    for (k, u), ii in late.items():
        guards = [y[g] if isinstance(g, int) else keep[g] for g in uses[k][u][0]]
        m.addConstr(gp.quicksum(y[i] for i in ii) + gp.quicksum(guards) <= len(guards), name=f"view_late[{k},{u}]")

    peer_reads = {}
    for owner, ci, guards in _serial_peer_allocations(p, range(len(p.cands)), by_need, keep):
        use_owner = mcombine("and", [x[ci], *(y[k] if isinstance(k, int) else keep[k] for k in guards)])
        peer_reads.setdefault(owner, []).append(use_owner)
    peer_allocations = {owner: mcombine("or", users) for owner, users in peer_reads.items()}

    by_runs = lazy_mem or fold is not None      # (a fold reads a term's whole range: span)

    def charge_retention(size, live, spans, landing, phase, promotion, home):
        nonlocal persist
        first = 0 if promotion is not None else landing
        last = S_ - 1 if promotion is not None else max(end for _, end in spans)
        run = None                          # (lazy rows: one term per run of segments with the same readers)
        for s in range(first, last + 2):
            if s <= last and s not in live:
                readers = [v for v, end in spans if landing <= s <= end]
                if promotion is not None:
                    readers.append(promotion)
                if not by_runs:
                    mem[s] += size * mcombine("or", readers)
                    continue
                key = tuple(map(id, readers))
                if run is not None and run[1] == s - 1 and run[2] == key:
                    run[1] = s
                    continue
            elif not by_runs:
                continue
            else:
                key = readers = None
            if run is not None:
                span(run[0], run[1], size * mcombine("or", run[3]), home=home)
            run = [s, s, key, readers] if key is not None else None
        held = [v for v, end in spans if phase == "fwd" and end >= p.nfwd]
        if promotion is not None:
            held.append(promotion)
        persist += size * mcombine("or", held)

    # --- transfer source availability (channelling) and costs
    for i, xf in enumerate(p.xfers):
        if xf.tensor in reuse and not xf.via_need and xf.src.tensor in extraction.sources[aliases[xf.tensor]]:
            m.addConstr(y[i] <= reuse[xf.tensor])
        for j, source in enumerate(xf.sources):
            t = source.tensor
            if xf.via_need and j == 0:
                row([y[i]], "<=", [need[(t, xf.phase, str(source))]])
            elif t in g.params:
                ri = next(jj for jj, lay in enumerate(p.resident[t]) if str(lay) == str(source))
                row([y[i]], "<=", [z[t, ri]])
                if t in primary_reads:
                    primary_reads[t].append(y[i])
            elif g.producer(t) is not None:
                prod = g.producer(t).name
                row([y[i]], "<=", [x[ci] for ci in p.by_op.get(prod, ()) if t in p.cands[ci].outs
                                   and p.cands[ci].outs[t] == source and p.cands[ci].seg == xf.source_segment(j)])
            elif p.fixed_inputs.get(t) != source:
                row([y[i]], "=", [])
        if xf.real.kind == "ident":
            for b in xf.frag.buffers if xf.frag is not None else ():
                if b.name.startswith("context:"):
                    continue
                size = _ceil(b.bytes) * GB
                spans_of(live_segments(b, xf.frag.place, S_), size * y[i], home=xfer_home[i])
                if b.live == ("run",):
                    persist += size * y[i]
            continue
        if xf.real.kind.startswith("fused"):
            # absorbed into a kernel / chunked library program: its time is in the candidate; its staging buffer is in
            # the peer-accessed space, held for the whole step (runtime/alloc.PEER_SPACES: never reused)
            b = (sum(_ceil(b.bytes) for b in xf.frag.buffers if not b.name.startswith("context:"))
                 if xf.frag is not None else _ceil(max(xf.bytes_dst, alloc_bytes(g, xf.src)))) * GB
            span(0, S_ - 1, b * y[i], home=xfer_home[i])
            persist += b * y[i]
            continue
        b = _ceil(xf.bytes_dst) * GB
        promotion = peer_allocations.get(i)
        duration, _ = _cost(xf)
        duration *= at_end(i)
        if xf.real.kind in BLOCKING_KINDS:
            comp[xf.place.seg] += duration * US * y[i]
            # it also occupies the link: an async transfer of the same window cannot run beside it (NCCL collectives
            # on one communicator run one after the other; any two share the NVLink bandwidth)
            comm[xf.place.seg] += duration * US * y[i]
        else:
            issue, _ = async_segments(p, xf)
            n = len(issue)
            gamma_at = getattr(p, "gamma_at", None)          # optional: per (victim class, interferer) contention
            for s in issue:
                comm[s] += duration * p.scale * US / n * y[i]
                comp[s] += ((gamma_at(s, xf) if gamma_at else p.gamma) - 1) * duration * US / n * y[i]
        if xf.frag is not None:
            for buf in xf.frag.buffers:
                if buf.name.startswith("context:"):
                    continue
                size = _ceil(buf.bytes) * GB
                live = live_segments(buf, xf.frag.place, S_)
                spans_of(live, size * y[i], home=xfer_home[i])
                if buf.live == ("xfer",) and buf.space == "local":
                    charge_retention(size, live, retained[i], xf.c_first, xf.phase,
                                     promotion if buf.name == "dst" else None, xfer_home[i])
                if buf.space in ("symm", "mc", "flags") or buf.live == ("run",):
                    persist += size * y[i]
        else:
            spans_of(xf.place.live, b * y[i], home=xfer_home[i])
            charge_retention(b, xf.place.live, retained[i], xf.c_first, xf.phase, promotion, xfer_home[i])
    for w, readers in primary_reads.items():
        if w not in alias["mat"]:          # (a block stood for: the representative's row)
            m.addConstr(mat[w] <= gp.quicksum(readers), name=f"resident_read[{w}]")
    # A produced allocation exists at its production and while a selected reader still needs that physical
    # layout. Optional clones, coupled statistics and identity views use these same rows.
    checked = checked_tensors(g)
    requested = getattr(p, "output_layouts", {})
    extended = {}
    for ci, c in enumerate(p.cands):
        if g.op_by_name(c.op).phase == "opt":
            continue
        pinned = checked | _checked_statistics(g, checked, requested, c.outs)
        for t, layout in c.outs.items():
            b = _ceil(c.out_bytes[t]) * GB
            spans = reads.get((layout, c.seg), ())
            promotion = peer_allocations.get((layout, c.seg))
            if t in peer_outputs(c.frag):
                promotion = x[ci]                      # a multicast store's destination: in the peer arena all step
            if promotion is not None:
                owner = mcombine("and", [x[ci], promotion])
                span(0, c.seg - 1, b * owner, home=c.seg)
                spans = [*spans, (promotion, S_ - 1)]
            mem[c.seg] += b * x[ci]
            end = S_ - 1 if t in pinned else max((s for _, s in spans), default=c.seg)
            if t in pinned:
                span(c.seg + 1, end, b * x[ci], home=c.seg)
            elif by_runs:
                # the readers still ahead change only after a reader's last segment: one term per run
                s = c.seg + 1
                while s <= end:
                    ahead = [(v, last) for v, last in spans if last >= s]
                    stop = min(end, min(last for _, last in ahead))
                    span(s, stop, b * mcombine("and", [x[ci], mcombine("or", [v for v, _ in ahead])]), home=c.seg)
                    s = stop + 1
            else:
                for s in range(c.seg + 1, end + 1):
                    live = mcombine("and", [x[ci], mcombine("or", [v for v, last in spans if last >= s])])
                    mem[s] += b * live
            fwd = g.producer(t).phase == "fwd"
            readers = [v for v, last in spans if last >= p.nfwd] if fwd else []
            if readers:
                extended.setdefault(t, []).append(mcombine("and", [x[ci], mcombine("or", readers)]))
            if fwd and t in pinned:
                persist += b * x[ci]
            else:
                if promotion is not None:
                    readers.append(promotion)
                if readers:
                    persist += b * mcombine("and", [x[ci], mcombine("or", readers)])
    ext = {t: mcombine("or", readers) for t, readers in extended.items()}
    prefetch_vars = {}
    if getattr(p, "prefetch", None):
        hbm = [gp.LinExpr() for _ in range(S_)]
        l2 = [gp.LinExpr() for _ in range(S_)]
        for i, c in enumerate(p.cands):
            hbm[c.seg] += p.hbm_service[i] * US * x[i]
        for key, (options, users) in p.prefetch.items():
            for j in range(len(options)):
                if (key, j) not in alias["prefetch"]:
                    prefetch_vars[key, j] = m.addVar(vtype=GRB.BINARY, name=f"prefetch[{len(prefetch_vars)}]")
        prefetch_vars.update((member, prefetch_vars[lead]) for member, lead in alias["prefetch"].items())
        for key, (options, users) in p.prefetch.items():
            layout, _ = key
            for j, f in enumerate(options):
                v = prefetch_vars[key, j]
                producer = f.key[-3]
                if layout.tensor in p.resident:
                    m.addConstr(v <= z[layout.tensor, p.resident[layout.tensor].index(layout)])
                elif producer >= 0:
                    t = layout.tensor
                    m.addConstr(v <= gp.quicksum(x[i] for i in p.by_op[g.producer(t).name]
                                                if p.cands[i].seg == producer and p.cands[i].outs.get(t) == layout))
                duration = dict(f.body.args)["price"][0] * p.l2_gamma
                # Lowering launches one hint kernel at the start of the window. Charge it there,
                # including when the window crosses unselected expression cuts with zero work.
                hbm[f.place._first_issue] += duration * US * v
                for s in f.place.live:
                    l2[s] += f.buffers[0].bytes * MIB * v
            demand = gp.quicksum(x[i] for i in users)
            # Every user in this group runs at the same anchor, so at most one can be selected.
            m.addConstr(gp.quicksum(prefetch_vars[key, j] for j in range(len(options))) == demand)
        for s in range(S_):
            if priced[s]:
                m.addConstr(ts[s] >= hbm[s], name=f"hbm[{s}]")
                m.addConstr(l2[s] <= p.l2_budget * MIB, name=f"l2[{s}]")
    # --- segment rows (of the priced segments): compute, and comm over intervals up to d_max + 1
    for s in range(S_):
        if priced[s]:
            m.addConstr(ts[s] >= comp[s], name=f"comp[{s}]")
    for a in range(S_):
        acc = gp.LinExpr()
        for b_ in range(a, min(S_, a + p.d_max + 1)):
            if not priced[b_]:
                break
            acc = acc + comm[b_]
            m.addConstr(gp.quicksum(ts[s] for s in range(a, b_ + 1)) >= acc, name=f"comm[{a},{b_}]")
    if p.mem_cap < float("inf") and not lazy_mem:
        for s in range(S_):
            if not priced[s]:
                continue
            m.addConstr(mem[s] <= p.mem_cap * GB, name=f"mem[{s}]")
            role = fold.role(s) if fold is not None else None
            if role is not None:           # the last block the representative stands for: the run's whole ramp
                part = role[0].at(s)[1]
                m.addConstr(mem[s] + (role[0].stands_for - 1) * ramp[role[0], part] <= p.mem_cap * GB,
                            name=f"mem_end[{s}]")
    # x[ci] + y[xi] <= 1 for every waiting candidate and NCCL transfer of one segment; a larger segment through one
    # variable w: x[ci] <= w, y[xi] + w <= 1 (the same feasible plans and LP relaxation, |cs| + |xs| rows for |cs| x |xs|)
    p.slot_rows = 0
    for s, (cs, xs) in enumerate(wait_groups(p)):
        if len(cs) * len(xs) <= len(cs) + len(xs):
            for ci in cs:
                for xi in xs:
                    m.addConstr(x[ci] + y[xi] <= 1, name=f"slot[{ci},{xi}]")
            p.slot_rows += len(cs) * len(xs)
            continue
        w = m.addVar(lb=0.0, ub=1.0, name=f"slot_wait[{s}]")
        for ci in cs:
            m.addConstr(x[ci] <= w, name=f"slot_cand[{ci}]")
        for xi in xs:
            m.addConstr(y[xi] + w <= 1, name=f"slot_xfer[{s},{xi}]")
        p.slot_rows += len(cs) + len(xs)
    if getattr(p, "extra_rows", None):
        p.extra_rows(p, m, x, y)
    m.setObjective(gp.quicksum(ts) if fold is None else gp.quicksum(w * t for w, t in zip(priced, ts) if w),
                   GRB.MINIMIZE)
    if hint:
        starts = {}
        for i, v in enumerate(hint.get("x", [])):
            same = starts.setdefault(id(x[i]), (x[i], set()))
            same[1].add(v)
        for var, values in starts.values():
            if len(values) == 1:
                var.Start = next(iter(values))
    m.optimize()
    if m.SolCount == 0:
        # why there is no plan: a proven infeasible model, or the time limit reached before any feasible solution
        p.milp_status = ("infeasible" if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD) else
                         "time_limit" if m.Status == GRB.TIME_LIMIT else f"status {m.Status}")
        p.milp_bound = _dual_bound(m)
        return None
    from autokernel.search.mesh_problem import STEP_OVERHEAD          # one CUDA-graph launch per step (constant: optimum unchanged)
    from autokernel.runtime.lower import assemble, lower
    from autokernel.search.export import from_solution
    from autokernel.search.replay import replay

    def x_of(v):
        # binaries at their integral values: the solver's integrality tolerance (0.999999) times a large coefficient
        # (bytes, microseconds) is not a property of the selected plan
        return round(v.Xn) if v.VType == GRB.BINARY else v.Xn

    def value(expr):
        return expr.getConstant() + sum(expr.getCoeff(i) * x_of(expr.getVar(i)) for i in range(expr.size()))

    best = None
    for number in range(min(pool or 1, m.SolCount)):
        m.Params.SolutionNumber = number
        sol = dict(obj=m.PoolObjVal / US + STEP_OVERHEAD, gap=m.MIPGap, secs=m.Runtime, status=m.Status,
                   bound=_dual_bound(m), optimal=m.Status == GRB.OPTIMAL,
                   nvars=m.NumVars, ncons=m.NumConstrs)
        sol["pick"] = {op: next(i for i in idx if x[i].Xn > 0.5) for op, idx in p.by_op.items()
                       if priced[p.pos[op]] and (op not in use or use[op].Xn > 0.5)}
        sol["res"] = {w: next(j for j in range(len(lays)) if z[w, j].Xn > 0.5) for w, lays in p.resident.items()
                      if w not in mat or mat[w].Xn > 0.5}
        sol["real"] = {k: next((i for i in by_need.get(k, []) if y[i].Xn > 0.5), None) for k in p.needs if need[k].Xn > 0.5}
        sol["keep"] = {k for k, v in keep.items() if v.Xn > 0.5}
        memo = {}
        sol["ext"] = {t for t, v in ext.items() if _evaluate_deferred(v, x_of, memo) > 0.5}
        sol["recompute"] = set()
        sol["t"] = [v.Xn / US if v is not None else 0.0 for v in ts]
        sol["mem"] = ([v / GB for v in mem.values(x_of, memo)] if lazy_mem else
                      [_evaluate_deferred(e, x_of, memo) / GB for e in mem])
        sol["persist"] = _evaluate_deferred(persist, x_of, memo) / GB
        if fold is not None:
            sol["t"] = fold.spread(sol["t"])
            sol["mem"] = fold.spread(sol["mem"], {run: _evaluate_deferred(r, x_of, memo) / GB for run, r in ramp.items()})
        if lazy_mem and p.mem_cap < float("inf") and number == 0 and any(
                v > p.mem_cap * (1 + 1e-9) for v in sol["mem"]):
            # the relaxation's optimum is over the cap: the capped model, in full
            return solve(p, time_limit, verbose, gap, mem_model, pool, hint, lazy_mem=False,
                         _expand_repeats=_expand_repeats)
        sol["comp"] = [value(e) / US for e in comp]
        sol["comm"] = [value(e) / US for e in comm]
        if prefetch_vars:
            sol["prefetch"] = [key for key, v in prefetch_vars.items() if v.Xn > 0.5]
            sol["hbm"] = [value(e) / US for e in hbm]
        sol["programs"] = [j for j, pc in enumerate(getattr(p, "programs", ())) if x[pc.candidate].Xn > 0.5]
        if fused_vars is not None:
            # a proposal round (search/fusion.py): the fused edges, each with its roofline saving; the solution is
            # not a plan (its fused kernels are not built yet), so it is neither assembled nor replayed
            sol["fused_edges"] = {}
            for (e, lay), v in fused_vars["f"].items():
                if v.Xn > 0.5:
                    sol["fused_edges"][e] = sol["fused_edges"].get(e, 0.0) + fz.options[e][lay][0] / fz.bandwidth
            if best is None:
                best, p.solved = sol, p
            continue
        whole = p                                      # the problem the solution's indices are of
        if fold is not None:
            from autokernel.search.fold import expand
            for field in ("comp", "comm", "hbm"):
                if field in sol:
                    sol[field] = fold.spread(sol[field])
            whole, sol = expand(p, sol)
        assignment = from_solution(whole, sol)
        picked = set(sol["pick"].values())
        if picked and all(whole.cands[i].frag is not None for i in picked):
            program = assemble(g, assignment)
        else:
            # Analytic-only and legacy provider entries carry no executable fragment.
            program = lower(g, assignment)
        replay(program, whole, sol, mem_model)
        if best is None:
            best, p.solved = sol, whole
    return best



def describe(p, sol):
    g = p.g
    lines = []
    for op in p.seq:
        if op not in sol["pick"]:
            continue
        c = p.cands[sol["pick"][op]]
        lines.append(f"{op:18s} {c.tiling.describe():18s} {c.time * 1e6:8.1f} us")
    lines.append("resident: " + ", ".join(f"{w}:{p.resident[w][j]}" for w, j in sol["res"].items()))
    for k, i in sol["real"].items():
        if i is None:
            continue
        xf = p.xfers[i]
        if xf.real.kind != "ident":
            lines.append(f"  xfer {xf.tensor:12s} {xf.phase:3s} {str(xf.src):>12s} -> {str(xf.dst):<12s} {xf.rs_desc:14s} "
                         f"{xf.real.kind}{xf.real.depth if xf.real.kind == 'async' else ''} {xf.time * 1e6:7.1f} us")
    for k in sol["keep"]:
        lines.append(f"  keep {k}")
    return "\n".join(lines)
