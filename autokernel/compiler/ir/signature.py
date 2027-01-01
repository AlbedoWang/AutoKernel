"""The structural signature of an instance plan (ir/tasks.py), computed from the plan's tasks alone (no IR), used to
tell pattern families apart.  Definition: NOTES_catalog.md section 1.

  ops      per computed op: per mesh dim the spatial binding (the iteration axes whose per-device union of blocks
           changes with that dim's coordinate; empty = replicated along it) and the time loops (an axis whose block on
           a device changes from step to step, with the mesh dims along which the visiting order is shifted while the
           visited set is the same = rotation)
  shared   the time loops shared across members (ops with a loop, transfers spanning several steps) whose step
           intervals overlap on a device, as sets of member labels "op:<op>" / "mv:<tensor>:<kind>"
  moves    (tensor, kind, mesh dims crossed) for every live tensor moved; kinds: all-gather, all-to-all, rotation (values
           consumed by a shifted loop), reduce-scatter, all-reduce, partial-rotation (partials of a shifted loop)
  kernels  per launch grouping more than one op, issuing a move, or spanning several steps: (ops, contains a
           contraction, contains a move, spans several steps)
  perms    permutations (values re-ordered along the axis they are already split on: block <-> zigzag); not compared

Knob values do not enter: block counts and chunk counts (only the presence of a loop and its shift), block vs zigzag
(both bind the same axis; the re-ordering moves are perms), the collective implementation (moves are classified by the
creators of the data and the final holders, through forwarding chains and merges: a ring all-gather is an all-gather, a
reduce-scatter followed by an all-gather of the same tensor is an all-reduce).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from autokernel.mesh.ir import Mesh
from autokernel.compiler.ir.geometry import (cov_boxes, coverage, covers, cut_ivs, intersect, ivs, make_box, merge_ivs,
                                            needed, project, union_cov)
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.tasks import Compute, Merge, Move

CONTRACTING = ("einsum", "attention", "grouped_einsum", "attention_bwd")


@dataclass(frozen=True)
class Signature:
    ops: tuple            # ((op, ((dim, frozenset(axes)), ...), frozenset((axis, frozenset(dims)), ...)), ...)
    shared: frozenset     # frozenset(frozenset(member label))
    moves: frozenset      # (tensor, kind, frozenset(dims))
    kernels: frozenset    # (frozenset(ops), contraction, move, multi-step)
    perms: frozenset = field(default=frozenset(), compare=False)

    @property
    def key(self):
        """the distribution part (what a pattern family fixes); kernel grouping is reported, not compared"""
        return self.ops, self.shared, self.moves

    def describe(self):
        def ds(x):
            return "".join(sorted(x)) or "-"
        out = []
        for op, bind, loops in self.ops:
            b = " ".join(f"{u}:{','.join(sorted(a)) or 'R'}" for u, a in bind)
            lp = " ".join(f"loop {a}" + (f" shift {ds(sh)}" if sh else "") for a, sh in sorted(loops, key=str))
            out.append(f"  {op}: {b}" + (f"  {lp}" if lp else ""))
        out += [f"  move {t} {k} over {ds(d)}" for t, k, d in sorted(self.moves, key=str)]
        out += [f"  perm {t} over {ds(d)}" for t, d in sorted(self.perms, key=str)]
        out += [f"  shared {sorted(s)}" for s in sorted(self.shared, key=sorted)]
        out += [f"  kernel {sorted(o)} contraction={c} move={m} steps={s}" for o, c, m, s in sorted(self.kernels, key=str)]
        return "\n".join(out)


def _neighbors(mesh, d, u):
    """the devices whose coordinates equal d's except along dim u"""
    k, c = mesh.names.index(u), list(mesh.coords(d))
    out = []
    for x in range(mesh.size(u)):
        if x != c[k]:
            out.append(mesh.rank(tuple(c[:k] + [x] + c[k + 1:])))
    return out


def _crossed(mesh, src, dst):
    return frozenset(u for u, x, y in zip(mesh.names, mesh.coords(src), mesh.coords(dst)) if x != y)


def _op_structure(g, mesh, op, tasks):
    """per mesh dim the binding, and the loops ((axis, shift dims), ...) with per-device step intervals"""
    o = g.op_by_name(op)
    by_dev = defaultdict(list)
    for c in tasks:
        by_dev[c.dev].append((c.step, c.region))
    union = {d: {a: merge_ivs(iv for _, r in L for iv in ivs(g, r, a)) for a in o.iter_axes} for d, L in by_dev.items()}
    order = {}
    for d, L in by_dev.items():
        steps = sorted({s for s, _ in L})
        order[d] = [{a: merge_ivs(iv for s, r in L if s == st for iv in ivs(g, r, a)) for a in o.iter_axes}
                    for st in steps]
    if o.spec.get("causal"):
        # a block counts as covering what the mask removes for it: a step, the keys after its last query and the
        # queries before its first key among those the device touches at all; the device, all of them
        q, k = o.spec["query_axis"], o.spec["key_axis"]
        start = o.spec.get("key_position_start", 0)
        for d, u in union.items():
            for blk in order[d]:
                q0, k0 = blk[q], blk[k]
                blk[k] = merge_ivs(k0 + cut_ivs(u[k], ((q0[-1][1] - start, g.axes[k].size),)))
                blk[q] = merge_ivs(q0 + cut_ivs(u[q], ((0, max(0, k0[0][0] + start)),)))
            q0, k0 = u[q], u[k]
            u[k] = merge_ivs(k0 + ((q0[-1][1] - start, g.axes[k].size),))
            u[q] = merge_ivs(q0 + ((0, max(0, k0[0][0] + start)),))
    bind = []
    for u in mesh.names:
        axes = set()
        for d in by_dev:
            for d2 in _neighbors(mesh, d, u):
                if d2 in by_dev:
                    axes |= {a for a in o.iter_axes if union[d][a] != union[d2][a]}
        bind.append((u, frozenset(axes)))
    loop_axes = {a for seq in order.values() for a in o.iter_axes if len({blk[a] for blk in seq}) > 1}
    loops = set()
    for a in loop_axes:
        shift = set()
        for u in mesh.names:
            for d in by_dev:
                for d2 in _neighbors(mesh, d, u):
                    if d2 in by_dev and union[d][a] == union[d2][a] and \
                            [blk[a] for blk in order[d]] != [blk[a] for blk in order[d2]]:
                        shift.add(u)
        loops.add((a, frozenset(shift)))
    spans = {d: (L[0][0], L[-1][0]) for d, L in ((d, sorted(L, key=lambda x: x[0])) for d, L in by_dev.items())}
    return tuple(bind), frozenset(loops), spans


def _canon(g, cov):
    """a coverage as None or a frozenset of canonical Boxes"""
    return None if cov is None else frozenset(make_box(g, dict(b.ranges)) for b in cov_boxes(cov))


class _Replay:
    """the plan's pieces replayed step by step with their provenance: created on the holder or received, and the set of
    devices whose computes contributed to them (through moves and merges)"""

    def __init__(self, case, plan):
        self.g, self.class_of = case.g, case.class_of
        self.choice = {**case.choice, **plan.choice}
        g = self.g
        self.pieces = defaultdict(list)       # (dev, t) -> [[box, cov, origin, contrib, folded]]
        self.created = defaultdict(list)      # (dev, t) -> [Box] values created on dev
        self.vmoves = defaultdict(list)       # t -> [(src, dst, box, step, forwarded)]
        self.pmoves = defaultdict(list)       # t -> [(src, dst, box, step)]
        self.merges = defaultdict(list)       # t -> [(dev, box, step, complete)]
        resident = {w: c for c, w in g.extraction.residents.items() if self.choice.get(c) == w}   # held as its class
        for t, places in plan.inputs.items():
            for dev, box in places:
                self._add(dev, resident.get(t, t), make_box(g, dict(box.ranges)), None, True, frozenset((dev,)))
        steps = defaultdict(list)
        for task in plan.tasks:
            steps[task.step].append(task)
        for s in sorted(steps):
            arriving = []
            for task in steps[s]:
                if isinstance(task, Compute):
                    self._compute(task)
                elif isinstance(task, Merge):
                    self._merge(task)
                elif isinstance(task, Move):
                    arriving.append(self._move(task))
            for dst, t, box, cov, contrib in arriving:
                self._add(dst, t, box, cov, False, contrib)

    def _add(self, dev, t, box, cov, origin, contrib):
        self.pieces[(dev, t)].append([box, cov, origin, contrib, []])
        if origin and cov is None:
            self.created[(dev, t)].append(box)

    def _compute(self, c):
        o = self.g.op_by_name(c.op)
        for out in o.outputs:
            self._add(c.dev, self.class_of[out], project(self.g, o, c.region, out),
                      _canon(self.g, coverage(self.g, o, out, c.region)), True, frozenset((c.dev,)))

    def _merge(self, m):
        g, box = self.g, make_box(self.g, dict(m.box.ranges))
        folded = [p for p in self.pieces[(m.dev, m.tensor)] if p[1] is not None and covers(g, [p[0]], box)
                  and not any(intersect(g, f, box) for f in p[4])]
        contrib = frozenset().union(*(p[3] for p in folded)) if folded else frozenset()
        op = g.op_by_name(self.choice[m.tensor])
        out = next(o for o in op.outputs if self.class_of[o] == m.tensor)
        covs = [b for p in folded for b in p[1]]
        complete = bool(folded) and covers(g, covs, needed(g, op, out, box))
        for p in folded:
            p[4].append(box)
        self.merges[m.tensor].append((m.dev, box, m.step, complete))
        if folded:
            self._add(m.dev, m.tensor, box, None if complete else _canon(g, union_cov(g, covs)), True, contrib)

    def _move(self, m):
        g, box, cov = self.g, make_box(self.g, dict(m.box.ranges)), _canon(self.g, m.coverage)
        src = [p for p in self.pieces[(m.src, m.tensor)] if p[1] == cov and intersect(g, p[0], box)]
        contrib = frozenset().union(*(p[3] for p in src)) if src else frozenset((m.src,))
        if cov is None:
            forwarded = not covers(g, [p[0] for p in src if p[2]], box)
            self.vmoves[m.tensor].append((m.src, m.dst, box, m.step, forwarded))
        else:
            self.pmoves[m.tensor].append((m.src, m.dst, box, m.step))
        return m.dst, m.tensor, box, cov, contrib


def _reads(g, op, t):
    """the op's names of t's axes"""
    ren = op.spec.get("rename", {}).get(t, {})
    return {ren.get(x, x) for x in leaves(g, t)}


def _transfers(case, plan, mesh, loops, computed):
    """(moves, perms, transfer events, the ops at each transfer's end) of the live tensors"""
    g = case.g
    rp = _Replay(case, plan)
    readers = defaultdict(list)
    for op in computed:
        for t in g.op_by_name(op).inputs:
            readers[t].append(op)
    live = set(readers) | set(plan.outputs)
    moves, perms, events, ends = set(), set(), {}, {}
    for t in sorted(live):
        vm = rp.vmoves.get(t, [])
        pairs = defaultdict(list)
        for src, dst, box, step, fwd in vm:
            if not fwd:
                pairs[(src, dst)].append(box)
        whole, split = set(), {}
        for (p, q), boxes in pairs.items():
            made = rp.created[(p, t)]
            if all(covers(g, boxes, c) for c in made):
                whole.add((p, q))
            else:
                axes = {a for b in boxes + made for a, _ in b.ranges}
                split[(p, q)] = {a for a in axes if merge_ivs(iv for b in boxes for iv in ivs(g, b, a))
                                 != merge_ivs(iv for b in made for iv in ivs(g, b, a))}
        gather = [m for m in vm if m[4] or (m[0], m[1]) in whole]
        if gather:
            shifted = any(sh and a in _reads(g, g.op_by_name(op), t) for op in readers.get(t, ())
                          for a, sh in loops.get(op, ()))
            kind = "rotation" if shifted else "all-gather"
            dims = frozenset().union(*(_crossed(mesh, s, d) for s, d, *_ in gather))
            moves.add((t, kind, dims))
            events[(t, kind)] = [(s, d, step) for s, d, _, step, _ in gather]
            ends[(t, kind)] = readers.get(t, [])
        scat = [m for m in vm if not m[4] and (m[0], m[1]) in split]
        if scat:
            dims = frozenset().union(*(_crossed(mesh, s, d) for s, d, *_ in scat))

            def differ(devs):
                """the axes along which the values t the devices created differ"""
                made = [rp.created[(d, t)] for d in devs if rp.created[(d, t)]]
                axes = {a for bs in made for b in bs for a, _ in b.ranges}
                return {a for a in axes if len({merge_ivs(iv for b in bs for iv in ivs(g, b, a)) for bs in made}) > 1}
            shard = set()                       # the source split, within the groups the moves cross
            for d in range(mesh.world):
                for d2 in range(d + 1, mesh.world):
                    if _crossed(mesh, d, d2) <= dims:
                        shard |= differ((d, d2))
            cut = set().union(*split.values())
            gathered = set().union(*(differ([p for p, q in split if q == dst] + [dst]) for dst in {q for _, q in split}))
            if cut <= shard and gathered <= cut:         # re-sliced along the axes it was already split on only
                perms.add((t, dims))
            else:
                moves.add((t, "all-to-all", dims))
                events[(t, "all-to-all")] = [(s, d, step) for s, d, _, step, _ in scat]
                ends[(t, "all-to-all")] = readers.get(t, [])
        pm = rp.pmoves.get(t, [])
        if pm:
            dims = frozenset().union(*(_crossed(mesh, s, d) for s, d, *_ in pm))
            producer = next(op for op in computed if t in {case.class_of[o] for o in g.op_by_name(op).outputs})
            receivers = {d for _, d, _, _ in pm}
            done = [(d, b) for d, b, _, complete in rp.merges[t] if complete and d in receivers]
            if any(sh for _, sh in loops.get(producer, ())):
                kind = "partial-rotation"
            elif not done:
                kind = "reduce"
            elif all(b == done[0][1] for _, b in done):
                kind = "all-reduce"
            elif all(intersect(g, b, b2) is None for i, (_, b) in enumerate(done) for _, b2 in done[i + 1:]):
                kind = "reduce-scatter"
            else:
                kind = "reduce"
            moves.add((t, kind, dims))
            events[(t, kind)] = [(s, d, step) for s, d, _, step in pm] + \
                                [(d, d, step) for d, _, step, _ in rp.merges[t] if d in receivers]
            ends[(t, kind)] = [producer]
    for t, kind, dims in list(moves):       # a reduce-scatter and an all-gather of one tensor over one group: all-reduce
        if kind == "reduce-scatter" and (t, "all-gather", dims) in moves:
            moves -= {(t, kind, dims), (t, "all-gather", dims)}
            moves.add((t, "all-reduce", dims))
            events[(t, "all-reduce")] = events.pop((t, kind)) + events.pop((t, "all-gather"))
            ends[(t, "all-reduce")] = ends.pop((t, kind)) + ends.pop((t, "all-gather"))
    return frozenset(moves), frozenset(perms), events, ends


def _overlap(x, y):
    return any(d in y and x[d][0] <= y[d][1] and y[d][0] <= x[d][1] for d in x)


def _shared(op_spans, events, ends):
    """connected components (two or more members) of loop members whose step intervals overlap on a device.  Members:
    the ops with a loop, and the transfers that span several steps or overlap a looped op at their end (`ends`:
    (tensor, kind) -> the ops reading the values / producing the partials)"""
    members = {f"op:{op}": spans for op, spans in op_spans.items()}
    for (t, kind), ev in events.items():
        spans = {}
        for src, dst, s in ev:
            for d in (src, dst):
                lo, hi = spans.get(d, (s, s))
                spans[d] = (min(lo, s), max(hi, s))
        if len({s for _, _, s in ev}) > 1 or any(op in op_spans and _overlap(spans, op_spans[op])
                                                  for op in ends[(t, kind)]):
            members[f"mv:{t}:{kind}"] = spans
    names = sorted(members)
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if _overlap(members[a], members[b]):
                parent[root(a)] = root(b)
    comps = defaultdict(set)
    for n in names:
        comps[root(n)].add(n)
    return frozenset(frozenset(c) for c in comps.values() if len(c) > 1)


def _kernels(g, plan):
    groups = defaultdict(lambda: dict(ops=set(), steps=set(), move=False))
    for t in plan.tasks:
        if isinstance(t, (Compute, Merge)):
            k = groups[(t.dev, t.kernel)]
            k["steps"].add(t.step)
            if isinstance(t, Compute):
                k["ops"].add(t.op)
    for t in plan.tasks:
        if isinstance(t, Move) and t.via.startswith("in_kernel:"):
            kid = t.via.split(":", 1)[1]
            k = groups[(t.src, kid)] if (t.src, kid) in groups else groups[(t.dst, kid)]
            k["move"] = True
            k["steps"].add(t.step)
    out = set()
    for k in groups.values():
        multi = len(k["steps"]) > 1
        if len(k["ops"]) > 1 or k["move"] or multi:
            contraction = any(g.op_by_name(o).kind in CONTRACTING and g.op_by_name(o).contract_axes for o in k["ops"])
            out.add((frozenset(k["ops"]), contraction, k["move"], multi))
    return frozenset(out)


def signature(case, plan) -> Signature:
    g = case.g
    mesh = Mesh(tuple(plan.mesh))
    by_op = defaultdict(list)
    for t in plan.tasks:
        if isinstance(t, Compute):
            by_op[t.op].append(t)
    merged = defaultdict(list)                  # (dev, tensor) -> merge steps
    for t in plan.tasks:
        if isinstance(t, Merge):
            merged[(t.dev, t.tensor)].append(t.step)
    ops, loops, spans = [], {}, {}
    for op in sorted(by_op):
        bind, lp, sp = _op_structure(g, mesh, op, by_op[op])
        ops.append((op, bind, lp))
        loops[op] = lp
        if lp:                                  # a looped op's span includes the merges of its outputs on the device
            made = {case.class_of[o] for o in g.op_by_name(op).outputs}
            spans[op] = {d: (lo, max([hi] + [s for t in made for s in merged[(d, t)]])) for d, (lo, hi) in sp.items()}
    moves, perms, events, ends = _transfers(case, plan, mesh, loops, list(by_op))
    return Signature(tuple(ops), _shared(spans, events, ends), moves, _kernels(g, plan), perms)
