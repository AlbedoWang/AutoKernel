"""S3 of the Block IR search plan, part 1: the priced space of the MILP (milp.py).  Every number is S1's (common/cost.py)
on the same work, through S1's own functions: no second pricing formula.

Option: one OpMapping of one op with kernel "own" (digits = skeleton x local digits x zigzag, space.cores; its routes and
merge rule, space.family_options).  Priced per device and slot: Blocks.compute of the task's clipped block (0 where the
mask removes the task).  Its class on every tensor it touches (`keys`) is the exact instantiated interface:
  output class  (op, merge rule when a piece is partial, per slot per device: the written box, its coverage, the
                replica)
  input         (route, per slot per device: the box it fetches -- the clipped block's for stream, the nominal one's for
                hoist / relay -- and for a relay the reader, level, extent, slots and successors it forwards along)
so that two options with equal keys move exactly the same data at the same slots; readers with equal need keys share
the transfer (a later reader finds the boxes present: Builder.fetch), except relays (lower.forward moves per reader).
Dominance (prune): among options with equal keys on every tensor, one is dropped when another is <= on every device and
slot.

Pair (class t, producer class i, need class j): the mini plan of one producer family of class i (or the case input, or
a weight's start placement) and one consumer family with need j (or the case output contract), emitted by lower.py's own
rules (_Lowering.emit) with every other input on every device, priced by S1 (cost.price).  Read off it: the seconds of
t's transfer and fold launches per (engine, device) -- S1's realization and engine (NCCL on a collective queue, CE on
the receiver's copy engine), folds on the compute stream; a chain producer's own partial passing and folds apart
(`own`: they do not depend on the reader) --, per device the dependences between the two families' first and last tasks
there with their gaps in S1's schedule of the mini plan (Pair), and whether t moves or folds at all.
"""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

from autokernel.mesh.ir import Illegal, Mesh
from autokernel.compiler.ir.geometry import Builder, coverage, covers, make_box, project
from autokernel.compiler.cost import Blocks, ScheduledGraph, _collectives, nbytes
from autokernel.compiler.ir.tasks import Box, Compute
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.topology import remote
from autokernel.compiler.ir.block import TIME, BlockProgram, blocks as digit_blocks, instantiate, relay_digit, successor, values
from autokernel.compiler.lower import _Lowering

CONTRACT = "contract"           # the pseudo consumer of a case output: its contract placement
INPUT = "input"                 # the pseudo producer of a case input: its contract placement


@dataclass
class Option:
    fam: object
    time: tuple                 # per device: per slot seconds of its task
    keys: dict                  # input -> need key; output class -> producer key
    reads: dict                 # input -> per device bytes its tasks read
    writes: dict                # output class -> per device bytes its tasks write
    tasks: tuple                # per device: tasks
    fusable: bool               # contraction-free: S1 may join its tasks into a kernel

    def dur(self, d):
        return sum(self.time[d])

    def task(self, d, which):
        """seconds of its first (0) or last (-1) task on device d (0 when it has none there)"""
        ts = [x for x in self.time[d] if x]
        return ts[which] if ts else 0.0


@dataclass
class Pair:
    """the dependences between the two families' tasks in the mini plan, with their gaps in S1's list schedule of it
    (cost.schedule: the dependences and the resources -- the receivers' copy engines, the sources' copy_src queues, the
    compute streams -- so a receiver's serial copies are in the gap; 2026-12-09, before: the longest chain of launch
    durations along the dependences, which left the queues out); keys (producer device e, reader device d):
      after_last   the reader's first task on d depends on the producer's last task on e: their gap (a case input or
                   weight, keys (d, d): the start of the reader's first task on d; the contract, keys (e, e): the time
                   from the producer's last task on e to the end of the fetches it feeds)
      after_first  the reader's first task on d depends on the producer's first task on e: their gap
      tail         the reader's last task on d depends on the producer's last task on e: their gap (a relay's
                   forwards, a ring's steps)
    and latest: the producer devices whose last task ends last in the mini plan (all of them when the producer is
    balanced; the heavy ones of an imbalanced one, e.g. causal attention without zigzag)"""
    busy: dict                  # (engine, device) -> seconds of t's transfer and fold launches
    moves: bool                 # t moves or is folded
    own: dict                   # a chain producer: (engine, device) -> seconds of its partial passing and folds, which
                                # do not depend on the readers (lower.chain): the producer class's, not the pair's
    after_last: dict
    after_first: dict
    tail: dict
    latest: frozenset
    nccl: object = None         # the pair with its eligible move groups on their NCCL option (None: it has none); the
                                # fields above use local CE and mandatory cross-node collectives


def optional_ops(case):
    """the ops G' may leave out: every op but the required ones.  An op p is required iff the case outputs cannot be
    derived without p under the MILP's G' semantics (milp.MILP._gprime): available from the start are the case inputs,
    the weights and the resident-parameter classes (g.extraction residents whose weight is a case parameter, as
    Space.residents); a class becomes available when one of its producer ops other than p has all of its input classes
    available; every case output must become available.  So p is required iff it lies in every derivation -- exact for
    the use / avail cover rows on the case DAG; one forward pass per op (D13, NOTES_search.md section 21)."""
    res = {c for c, w in case.g.extraction.residents.items() if w in case.params}
    start = set(case.inputs) | set(case.params) | res
    ins = {op: set(case.g.op_by_name(op).inputs) for op in case.ops}

    def derivable(without):
        avail, grew = set(start), True
        while grew:
            grew = False
            for c, ps in case.alternatives.items():
                if c not in avail and any(p != without and p in ins and ins[p] <= avail for p in ps):
                    avail.add(c)
                    grew = True
        return set(case.outputs) <= avail
    if not derivable(None):
        raise ValueError(f"{case.name}: the case outputs cannot be derived")
    return {op for op in case.ops if derivable(op)}


def option(case, mesh, fam, blocks):
    g, M = case.g, Mesh(tuple(tuple(d) for d in mesh))
    o = g.op_by_name(fam.op)
    slots = instantiate(g, M, fam)
    devs = range(M.world)
    regs = [[per[d][1] for _, per in slots] for d in devs]
    keys, reads, writes = {}, {}, {}
    for t in dict.fromkeys(o.inputs):
        keys[t] = _need_key(g, M, fam, o, slots, t)
        reads[t] = tuple(sum(nbytes(g, t, project(g, o, r, t)) for r in rs if r is not None) for rs in regs)
    for out in o.outputs:
        c = case.class_of[out]
        keys[c] = _prod_key(case, M, fam, o, slots, out)
        writes[c] = tuple(sum(nbytes(g, out, project(g, o, r, out)) for r in rs if r is not None) for rs in regs)
    time_ = tuple(tuple(0.0 if r is None else blocks.compute(fam.op, r) for r in rs) for rs in regs)
    return Option(fam, time_, keys, reads, writes, tuple(sum(r is not None for r in rs) for rs in regs),
                  o.kind not in CONTRACTING)


def _prod_key(case, M, fam, o, slots, out):
    g = case.g
    rep = [tuple(M.coord(d, u) for u in M.names if not any(x.role == u for x in fam.splits)) for d in range(M.world)]

    def piece(r, d):
        return None if r is None else (project(g, o, r, out), coverage(g, o, out, r), rep[d])
    pieces = tuple(tuple(piece(per[d][1], d) for d in range(M.world)) for _, per in slots)
    partial = any(p is not None and p[1] is not None for s in pieces for p in s)
    return fam.op, fam.reduction if partial else None, pieces


def _need_key(g, M, fam, o, slots, t):
    route = fam.route(t)
    which = 1 if route == "stream" else 0           # stream fetches the clipped block, hoist / relay the nominal one
    boxes = tuple(tuple(None if per[d][which] is None else project(g, o, per[d][which], t) for d in range(M.world))
                  for _, per in slots)
    relay = ()
    if route == "relay":                            # forwards are emitted per reader (lower.forward): no sharing
        i, digit = relay_digit(g, fam, t)
        relay = (fam.op, TIME.index(digit.role), digit.n, tuple(tau for tau, _ in slots),
                 tuple(successor(M, fam.splits, i, d) for d in range(M.world)))
    return route, boxes, relay


def prune(options):
    """drop an option when another with the same keys is <= on every device and slot"""
    groups = defaultdict(list)
    for r in options:
        groups[tuple(r.keys[t] for t in sorted(r.keys))].append(r)
    keep = []
    for rs in groups.values():
        for k, r in enumerate(rs):
            if not any(all(a <= b for qa, ra in zip(q.time, r.time) for a, b in zip(qa, ra))
                       and (q.time != r.time or h < k) for h, q in enumerate(rs) if h != k):
                keep.append(r)
    return keep


class _Pair(_Lowering):
    """lower.py's emission of the families `fams` (op `producer`'s writing class t and / or one consumer of it), every
    other input of theirs on every device, t's weight placed by `params`, the case output contract fetched when
    `contract` (`places`: t's contract when the case's own has none -- a weight gradient's, Case.paired);
    `boundary`: the tasks emitted up to the producer's family included"""

    def __init__(self, case, mesh, t, fams, params, choice, contract, producer, places=None):
        self.producer, self.boundary = producer, 0
        self.paired, self.backward = {}, False
        self.case, self.g = case, case.g
        self.mesh = Mesh(tuple(tuple(d) for d in mesh))
        self.prog = BlockProgram(tuple(fams), tuple(params))
        self.choice = {**case.choice, **choice}
        self.order = [f.op for f in fams]
        self.fams = {f.op: f for f in fams}
        self.tasks = {f.op: instantiate(self.g, self.mesh, f) for f in fams}
        self.readers = {t: [f.op for f in fams if t in self.g.op_by_name(f.op).inputs]}
        self.contract = {t: places if places is not None else case.io(self.mesh.dims)[1][t]} if contract else {}
        alt = {c: n for c, n in case.choice.items() if len(case.alternatives.get(c, ())) > 1}
        self.b = Builder(case, self.mesh.dims, "pair", {**alt, **choice})
        self.kid, self.carry, self.contrib, self.needs, self.sites, self.sent = {}, {}, {}, {}, set(), {}
        for f in fams:
            for x in dict.fromkeys(self.g.op_by_name(f.op).inputs):
                if x != t:
                    for d in self.b.devices:
                        self.b.place(x, d, Box())

    def emit(self, ops):
        super().emit(ops)
        if self.producer in ops:
            self.boundary = len(self.b.plan.tasks)


class Space:
    """the priced space of `case` on `mesh` over `families` (op -> [OpMapping], kernel own) and `placements` (weight ->
    [None or digits], space.param_options' form), on the machine (m, tab); blocks: a Blocks of them to reuse"""

    def __init__(self, case, mesh, families, placements, m, tab, blocks=None):
        for w in case.paired.values():
            if not placements.get(w) or None in placements[w]:
                raise ValueError(f"gradient contract needs explicit weight placements for {w}")
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.m, self.tab, self.blocks = m, tab, blocks or Blocks(case, m, tab)
        t0 = time.time()
        self.options = {}
        self.unpruned = {}
        for op in case.ops:
            rs = [option(case, mesh, f, self.blocks) for f in families.get(op, ())]
            self.unpruned[op] = len(rs)
            self.options[op] = prune(rs)
        self.option_seconds = time.time() - t0
        self.placements = {w: list(ks) for w, ks in placements.items()}
        self.optional = optional_ops(case)
        self.residents = {c: w for c, w in self.g.extraction.residents.items() if w in case.params}
        self.prod, self.need = self._classes()
        t0 = time.time()
        self.pairs = {}
        for t in self.prod:
            for i in self.prod[t]:
                for j in self.need[t]:
                    try:
                        self.pairs[t, i, j] = self._price(t, i, j)
                    except Illegal:
                        continue
        self.pair_seconds = time.time() - t0
        self.own = {(t, i): pr.own for (t, i, _), pr in self.pairs.items() if pr.own}     # chain producer classes

    def readers(self, t):
        return [op for op in self.case.ops if t in self.g.op_by_name(op).inputs]

    def _classes(self):
        """class t -> {producer key: [(kind, name, index)]}, t -> {need key: [(kind, name, index)]}; kinds "op" (an
        option of op `name`), "place" (start placement `index` of weight `name`), INPUT, CONTRACT"""
        cs, prod, need = self.case, defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        tensors = {t for op in cs.ops for t in self.g.op_by_name(op).inputs} | set(cs.outputs)
        for t in tensors:
            for p in cs.alternatives.get(t, ()):
                for r, opt in enumerate(self.options[p]):
                    prod[t][opt.keys[t]].append(("op", p, r))
            w = self.residents.get(t, t if t in cs.params else None)
            for k, digits in enumerate(self.placements.get(w, ())):
                prod[t][("place", w, digits)].append(("place", w, k))
            if t in cs.inputs:
                prod[t][(INPUT, t)].append((INPUT, t, 0))
            for c in self.readers(t):
                for r, opt in enumerate(self.options[c]):
                    need[t][opt.keys[t]].append(("op", c, r))
            if t in cs.paired:
                for k in range(len(self.placements[cs.paired[t]])):
                    need[t][(CONTRACT, t, k)].append((CONTRACT, t, k))
            elif t in cs.outputs:
                need[t][(CONTRACT, t)].append((CONTRACT, t, 0))
        return {t: dict(v) for t, v in prod.items() if t in need}, {t: dict(v) for t, v in need.items()}

    def _price(self, t, i, j):
        (pk, pn, pr), (ck, cn, cr) = self.prod[t][i][0], self.need[t][j][0]
        producer = self.options[pn][pr].fam if pk == "op" else None
        placement = (pn, self.placements[pn][pr]) if pk == "place" else None
        consumer = self.options[cn][cr].fam if ck == "op" else None
        contract = None
        if ck == CONTRACT and t in self.case.paired:
            digits, M = self.placements[self.case.paired[t]][cr], Mesh(self.mesh)
            contract = [(d, make_box(self.g, digit_blocks(self.g, digits, values(M, digits, d))))
                        for d in range(M.world)]
        return pair(self.case, self.mesh, t, self.blocks, producer, consumer, placement, contract)

    def fusable(self, t, i, j):
        """the pair moves nothing, both ends are contraction-free options writing / reading values, slot for slot and
        device for device the consumer's block of t lies inside the producer's (S1 can join them per (device, slot))"""
        (pk, pn, pr), (ck, cn, cr) = self.prod[t][i][0], self.need[t][j][0]
        if pk != "op" or ck != "op" or (t, i, j) not in self.pairs or self.pairs[t, i, j].moves:
            return False
        p, c = self.options[pn][pr], self.options[cn][cr]
        if not (p.fusable and c.fusable) or i[1] is not None:
            return False
        pieces, (_, boxes, _) = i[2], j
        return len(pieces) == len(boxes) and all(
            (a is None) == (b is None) and (a is None or covers(self.g, [a[0]], b))
            for ps, bs in zip(pieces, boxes) for a, b in zip(ps, bs))


def pair(case, mesh, t, blocks, producer=None, consumer=None, placement=None, contract=None):
    """the Pair of class t from `producer` (a OpMapping; None: the case input, or the weight start `placement` (weight,
    digits or None)) to `consumer` (a OpMapping, or a tuple of the Families of one fused group reading t -- a MacroOp's
    members, coarsen.py --, their tasks the reader's; None: the case output contract, or `contract` [(dev, Box)] when
    given: a weight gradient's, its weight's start placement the pair stands for)"""
    readers = consumer if isinstance(consumer, tuple) else (consumer,) if consumer is not None else ()
    fams, params, choice = [f for f in (producer, *readers) if f is not None], (), {}
    if producer is not None:
        choice[t] = producer.op
    elif placement is not None:
        w, digits = placement
        if w != t:
            choice[t] = w                                   # the class's resident weight
        if digits is not None:
            params = ((w, digits),)
    low = _Pair(case, mesh, t, fams, params, choice, consumer is None, producer and producer.op, contract)
    plan = low.run()
    chain = low.boundary if producer is not None and producer.reduction == "chain" else 0
    reader = frozenset(f.op for f in readers) if readers else None
    read = lambda rep: _read(rep, plan, t, producer and producer.op, reader, chain,  # noqa: E731
                             Mesh(mesh).world)
    return realizations(case, plan, blocks, read)


def realizations(case, plan, blocks, read):
    """Price the legal default and optional collective switches on the same mini-plan."""
    rep = ScheduledGraph(case, plan, blocks, {}).report()
    out = read(rep)
    flip = {k: r for unit in _collectives(rep.groups).values() for k, r in unit.items()}
    if flip:
        out.nccl = read(ScheduledGraph(case, plan, blocks, flip).report())
    return out


def _read(rep, plan, t, producer, consumer, chain, world):
    """chain: the tasks before this index are a chain producer's own (its partial passing and folds)"""
    nodes, tasks = rep.nodes, plan.tasks
    xfer = [k for k, nd in enumerate(nodes) if nd.kind != "compute" and all(tasks[i].tensor == t for i in nd.tasks)]
    busy, own = defaultdict(float), defaultdict(float)
    for k in xfer:
        node = nodes[k]
        offnode = node.kind == "nccl" and remote([d for _, d in node.res])
        usage = own if max(node.tasks) < chain else busy
        for engine, d in node.res:
            usage["efa" if offnode and engine == "nccl" else engine, d] += node.dur
    order = _topological(nodes)
    P, C = _runs(nodes, tasks, producer, world), _runs(nodes, tasks, consumer, world)
    devs = range(world)
    ends = {e: nodes[P[e][-1]].finish for e in devs if P[e]}
    latest = frozenset(e for e, f in ends.items() if f >= max(ends.values()) * (1 - 1e-9))
    if consumer is None:                                    # the contract: T >= F[p, e] + its fetches after p
        after = {}
        for e in devs:
            if P[e]:
                D = _since(nodes, order, P[e][-1])
                after[e, e] = max([D[k] for k in xfer if k in D], default=0.0)
        return Pair(dict(busy), bool(xfer), dict(own), after, {}, {}, latest)
    if producer is None:                                    # a case input or a weight: there at time 0
        D = _since(nodes, order, None)
        after = {(d, d): _lag(nodes, D, C[d][0]) for d in devs if C[d]}
        return Pair(dict(busy), bool(xfer), dict(own), {k: v for k, v in after.items() if v is not None}, {}, {},
                    latest)
    last = {e: _since(nodes, order, P[e][-1]) for e in devs if P[e]}
    first = {e: _since(nodes, order, P[e][0]) for e in devs if P[e]}

    def gaps(D, which):
        out = {(e, d): _lag(nodes, D[e], C[d][which]) for e in D for d in devs if C[d]}
        return {k: v for k, v in out.items() if v is not None}
    return Pair(dict(busy), bool(xfer), dict(own), gaps(last, 0), gaps(first, 0), gaps(last, -1), latest)


def _runs(nodes, tasks, op, world):
    """device -> the compute launches of op (an op name, or a frozenset of them) there, in stream order"""
    ops = op if isinstance(op, frozenset) else {op}
    out = [[] for _ in range(world)]
    for k, nd in enumerate(nodes):
        if nd.kind == "compute" and any(isinstance(tasks[i], Compute) and tasks[i].op in ops for i in nd.tasks):
            out[nd.res[0][1]].append(k)
    return [sorted(ks, key=lambda k: nodes[k].order) for ks in out]


def _topological(nodes):
    succ, left = defaultdict(list), [len(nd.deps) for nd in nodes]
    for k, nd in enumerate(nodes):
        for q in nd.deps:
            succ[q].append(k)
    out = [k for k, n in enumerate(left) if n == 0]
    for k in out:
        for s in succ[k]:
            left[s] -= 1
            if left[s] == 0:
                out.append(s)
    return out


def _since(nodes, order, src):
    """node -> its finish in S1's schedule of the plan (the report's nodes: dependences and resources) less the finish
    of node src (None: the plan's start, 0), over the nodes a dependence path from src reaches (src exclusive; every
    node when src is None)"""
    base = 0.0 if src is None else nodes[src].finish
    D = {} if src is None else {src: 0.0}
    for k in order:
        if k != src and (src is None or any(q in D for q in nodes[k].deps)):
            D[k] = nodes[k].finish - base
    return D


def _lag(nodes, D, k):
    """the scheduled time from the source of D to the start of node k, or None when k does not depend on it"""
    prev = [q for q in nodes[k].deps if q in D]
    return nodes[k].start - (nodes[prev[0]].finish - D[prev[0]]) if prev else None
