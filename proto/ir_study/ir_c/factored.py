"""Step 3 of the IR C search plan: the skeleton-level factored encoding (NOTES.md section 6.1, the "skeleton-level" row;
NOTES_search.md section 12).  An approximation of the exact encoding (price.py / milp.py): MILP <= S1 is not guaranteed.

Option (x): one skeleton of the generated space (space.skeletons: spatial and time digits) with one merge rule and one
route per input (kernel own), local digits and zigzag resolved at pricing:
  - an op whose compute does not see them (every op but a causal one: cost.Blocks keys a non-causal block by its
    per-axis extents, and local digits and zigzag change positions, not extents): the plain skeleton (dominance: equal
    compute on every device and slot);
  - a causal op: per spatial digit tuple, the variant (local digit extent and zigzag on each causal axis it splits,
    space.cores' knobs) whose untimed family has the least compute on the busiest device (then the least total, then
    the fewest knobs), applied to every skeleton with those spatial digits.
  Layout keys (below) see neither local digits nor zigzag beyond the resolved variant's footprint.
Producer key of an output class: the untimed representative's interface -- the option's resolved digits without time
digits (the per-device union of its blocks), its merge rule when a piece is partial (price._prod_key on it).
Need key of an input: per device the hull of the boxes the option fetches from the producer over all its slots -- the
clipped blocks (stream), the nominal ones (hoist), the first step of the relayed time digit (relay; the later steps
come from the reader's own devices).  Readers with one need key share the transfer, as in the exact encoding.
y pairs producer keys with need keys only (spatial interfaces): the pair's mini plan is the representative producer (or
the case input, or a weight's start) and a fetch of the need boxes (the reader's slots and time digits are not in it),
priced by S1.  The time structure is not crossed in y:
  - pipe credit (stream routes): pipe[e, l] per edge and loop entry l = (tensor axis, extent, shifted) that some
    producer option (its time digits on the class's axes) and some reader option (time digits on its stream input's
    axes) both hold, <= the x of each side holding it, at most one per edge; with it the edge's blocking lag L is
    replaced by L / n after the producer's first task and after its last (the first and last chunk's transfer), the
    rest of the transfer overlaps; the transfer's busy time is unchanged;
  - one-sided terms (relay routes, and folds of partials over time on one device): priced on the option alone by S1 on
    a mini plan of its family with every input on every device and, when its live outputs are partial over time only,
    fetched to the device's own value boxes: its per-device span (compute, waits for the relay's forwards, folds) and
    the busy seconds beyond its compute per (engine, device) (forwards, folds).
Fusion (f) needs both ends' options in one time class (the same time digits) besides a fusable layout pair.
Timeline (FMILP): CP3c's op-level rows (linear, tight M, no indicators) with the pairs' lags (Pair.latest rule) and the
pipe credit; objective T + CE x CE_max + EPS x traffic (milp.py).
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, replace

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import Illegal, Mesh
from proto.ir_study.common.builders import project
from proto.ir_study.common.cost import Blocks, nbytes, price
from proto.ir_study.common.signature import CONTRACTING
from proto.ir_study.ir_c import space as SP
from proto.ir_study.common.plan import Box
from proto.ir_study.ir_c.ir import (LOCAL, TIME, Digit, Family, check_family, instantiate, is_spatial, reads,
                                    relay_digit, timed)
from proto.ir_study.ir_c.lower import computed, hull
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import CONTRACT, INPUT, Pair, Space, _Pair, _longest, _prod_key, _runs, _topological

NEED = "need"


@dataclass
class FOption:
    fam: object                 # the resolved family (kernel own)
    time: tuple                 # per device: per slot compute seconds
    keys: dict                  # input -> need key; output class -> producer key
    reads: dict                 # input -> per device bytes its tasks read
    writes: dict                # output class -> per device bytes its tasks write
    tasks: tuple                # per device: tasks
    fusable: bool               # contraction-free
    loops: dict                 # tensor -> loop entries (tensor axis, extent, shifted): outputs, stream inputs
    tclass: tuple               # its time digits (fusion joins options of one time class)
    rep: dict                   # output class -> the untimed representative family its producer key is priced with
    span: tuple                 # per device: seconds from its start to its last task's end alone (one-sided)
    extra: dict                 # (engine, device) -> one-sided busy seconds beyond its compute (forwards, folds)

    def dur(self, d):
        """compute-stream busy on d: its compute and its one-sided compute-stream launches"""
        return sum(self.time[d]) + self.extra.get(("compute", d), 0.0)

    def task(self, d, which):
        ts = [x for x in self.time[d] if x]
        return ts[which] if ts else 0.0


# ----------------------------------------------------------------------------------------------- resolution
def apply(digits, choice):
    """digits with a local digit of extent e first on axis a and zigzag on a's first digit, per choice {a: (e, z)}"""
    loc = tuple(Digit(a, e, LOCAL) for a, (e, _) in choice.items() if e)
    out = loc + tuple(replace(d, shift=tuple(j + len(loc) for j in d.shift)) for d in digits)
    first = {}
    for i, d in enumerate(out):
        first.setdefault(d.axis, i)
    return tuple(replace(d, zigzag=True) if choice.get(d.axis, (None, False))[1] and first[d.axis] == i else d
                 for i, d in enumerate(out))


def strip(digits):
    """a digit tuple without local digits and zigzag (its skeleton)"""
    keep = [i for i, d in enumerate(digits) if d.role != LOCAL]
    return tuple(replace(digits[i], zigzag=False, shift=tuple(keep.index(j) for j in digits[i].shift)) for i in keep)


def untimed(digits):
    """the spatial digits with the local digits before them (a local digit left last on its axis dropped)"""
    keep = [d for d in digits if d.role not in TIME]
    out = []
    for i, d in enumerate(keep):
        if d.role == LOCAL and not any(x.axis == d.axis for x in keep[i + 1:]):
            continue
        out.append(replace(d, shift=()))
    return tuple(out)


def variants(case, mesh, op, blocks):
    """spatial digit tuple -> {causal axis: (local extent or None, zigzag)} of the best-compute variant (module
    docstring); {} for an op whose compute does not see them"""
    g = case.g
    o = g.op_by_name(op)
    X = SP.splittable(g, o)
    causal = [a for a in X if g.axes[a].has("causal")] if o.spec.get("causal") else []
    if not causal:
        return {}
    M, dims, top = Mesh(tuple(mesh)), dict(mesh), {a: SP.cap(g, a) for a in X}
    out = {}
    for combo in itertools.product(*(SP.dim_options(X, n) for _, n in mesh)):
        spatial = tuple(Digit(a, e, u) for (u, _), ch in zip(mesh, combo) for a, e in ch)
        used = defaultdict(lambda: 1)
        for d in spatial:
            used[d.axis] *= d.n
        if any(top[a] % used[a] for a in X):
            continue
        axes = [a for a in causal if used[a] > 1]
        best = None
        for ch in itertools.product(*([(e, z) for e in (None, *SP.LOCALS) for z in (False, True)] for _ in axes)):
            choice = dict(zip(axes, ch))
            fam = Family(op, apply(spatial, choice))
            try:
                check_family(g, dims, fam)
            except Illegal:
                continue
            per = instantiate(g, M, fam)[0][1]
            comp = [0.0 if per[d][1] is None else blocks.compute(op, per[d][1]) for d in range(M.world)]
            score = (max(comp), sum(comp), sum((e is not None) + z for e, z in ch))
            if best is None or score < best[0]:
                best = (score, choice)
        out[spatial] = best[1]
    return out


# ----------------------------------------------------------------------------------------------- options
def _out_axes(o, out):
    return set(o.iter_axes) - set(o.out_contract(out))


def _need_boxes(g, o, slots, t, route, digits, world):
    lvl = TIME.index(relay_digit(g, Family(o.name, digits, routes=((t, "relay"),)), t)[1].role) \
        if route == "relay" else None
    out = []
    for d in range(world):
        if route == "stream":
            boxes = [per[d][1] for _, per in slots]
        elif route == "hoist":
            boxes = [per[d][0] for _, per in slots]
        else:
            boxes = [per[d][0] for tau, per in slots if tau[lvl] == 0]
        out.append(hull(g, [project(g, o, x, t) for x in boxes if x is not None]))
    return tuple(out)


class _Solo(_Pair):
    """one family alone: every input on every device, its outputs unread or fetched to `own` (class -> per device
    box)"""

    def __init__(self, case, mesh, fam, own):
        outs = [case.class_of[x] for x in case.g.op_by_name(fam.op).outputs]
        super().__init__(case, mesh, outs[0], [fam], (), {c: fam.op for c in outs}, False, fam.op)
        self.readers = {c: [] for c in own}         # outputs not fetched stay unread (no merge)
        self.contract = {c: [(d, x) for d, x in enumerate(boxes) if x is not None] for c, boxes in own.items()}


def solo(case, mesh, fam, blocks, own):
    """(span per device, {(engine, device): busy beyond its compute}) of fam alone (module docstring)"""
    low = _Solo(case, mesh, fam, own)
    plan = low.run()
    rep = price(case, plan, blocks.m, blocks.tab, blocks)
    world = Mesh(tuple(mesh)).world
    comp = defaultdict(float)
    span = [0.0] * world
    for nd in rep.nodes:
        for eng, d in nd.res:
            span[d] = max(span[d], nd.finish)
        if nd.kind == "compute":
            comp[nd.res[0][1]] += nd.dur
    extra = {}
    for d in range(world):
        for eng in ("compute", "copy"):
            v = rep.busy[d][eng] - (comp[d] if eng == "compute" else 0.0)
            if v > 1e-12:
                extra[eng, d] = v
    return tuple(span), extra


class Builder:
    """the factored options of one op (module docstring), memoizing representatives and one-sided plans"""

    def __init__(self, case, mesh, op, blocks):
        self.case, self.g, self.mesh, self.op, self.blocks = case, case.g, tuple(tuple(d) for d in mesh), op, blocks
        self.o = self.g.op_by_name(op)
        self.M = Mesh(self.mesh)
        self.world = self.M.world
        self.var = variants(case, mesh, op, blocks)
        self.live = [case.class_of[x] for x in SP.live_outputs(case, self.o)]
        self.reps, self.solos = {}, {}
        self.seconds = defaultdict(float)

    def resolve(self, sk):
        """the resolved digits of skeleton sk"""
        choice = self.var.get(tuple(d for d in sk if is_spatial(d)))
        if choice:
            digits = apply(sk, choice)
            try:
                check_family(self.g, dict(self.mesh), Family(self.op, digits))
                return digits
            except Illegal:
                pass
        return sk

    def options(self, sk, rules=None):
        """the options of skeleton sk: every merge rule x route combination, or `rules` [(merge, routes)] only"""
        g, o, case, world = self.g, self.o, self.case, self.world
        t0 = time.time()
        digits = self.resolve(sk)
        slots = instantiate(g, self.M, Family(self.op, digits))
        regs = [[per[d][1] for _, per in slots] for d in range(world)]
        time_ = tuple(tuple(0.0 if r is None else self.blocks.compute(self.op, r) for r in rs) for rs in regs)
        ins = list(dict.fromkeys(o.inputs))
        reads_ = {t: tuple(sum(nbytes(g, t, project(g, o, r, t)) for r in rs if r is not None) for rs in regs)
                  for t in ins}
        writes, out_loops = {}, {}
        for out in o.outputs:
            c = case.class_of[out]
            writes[c] = tuple(sum(nbytes(g, out, project(g, o, r, out)) for r in rs if r is not None) for rs in regs)
            out_loops[c] = frozenset((d.axis, d.n, bool(d.shift)) for _, d in timed(digits)
                                     if d.axis in _out_axes(o, out))
        tasks = tuple(sum(r is not None for r in rs) for rs in regs)
        tclass = tuple((d.axis, d.n, d.role, tuple(digits[j].axis for j in d.shift)) for _, d in timed(digits))
        need, in_loops = {}, {}
        for t in ins:
            back = {v: k for k, v in o.spec.get("rename", {}).get(t, {}).items()}
            axes = reads(g, o, t)
            for r in SP.route_options(g, o, digits, t):
                need[t, r] = (NEED, (_need_boxes(g, o, slots, t, r, digits, world),), ())
                in_loops[t, r] = frozenset((back.get(d.axis, d.axis), d.n, bool(d.shift)) for _, d in timed(digits)
                                           if d.axis in axes) if r == "stream" else frozenset()
        self.seconds["options"] += time.time() - t0
        merges = SP.MERGES if SP.partial(case, o, digits) else ("consumer",)
        combos = rules or [(mg, tuple(zip(ins, rs))) for mg in merges
                           for rs in itertools.product(*(SP.route_options(g, o, digits, t) for t in ins))]
        out = []
        for merge, routes in combos:
            routes = dict(routes)
            fam = Family(self.op, digits, merge, "own", tuple((t, r) for t, r in routes.items() if r != "stream"))
            keys, loops, rep = {}, dict(out_loops), {}
            for t in ins:
                keys[t] = need[t, routes.get(t, "stream")]
                loops[t] = in_loops[t, routes.get(t, "stream")]
            for out_ in o.outputs:
                c = case.class_of[out_]
                rep[c] = self.rep(digits, merge)
                keys[c] = self.prod_key(rep[c], out_)
            span, extra = self.one_sided(fam, digits, time_)
            out.append(FOption(fam, time_, keys, reads_, writes, tasks, o.kind not in CONTRACTING, loops, tclass,
                               rep, span, extra))
        return out

    def rep(self, digits, merge):
        key = (untimed(digits), merge)
        if key not in self.reps:
            fam = Family(self.op, key[0], merge if SP.partial(self.case, self.o, key[0]) else "consumer")
            self.reps[key] = (fam, instantiate(self.g, self.M, fam))
        return self.reps[key]

    def prod_key(self, rep, out):
        fam, slots = rep
        if (fam, out) not in self.reps:
            self.reps[fam, out] = _prod_key(self.case, self.M, fam, self.o, slots, out)
        return self.reps[fam, out]

    def count(self, sk):
        """without pricing: (options, {class: producer keys}, {input: need keys}, one-sided plan keys) of skeleton sk
        (the keys `options` gives its options)"""
        g, o, case, world = self.g, self.o, self.case, self.world
        digits = self.resolve(sk)
        slots = instantiate(g, self.M, Family(self.op, digits))
        ins = list(dict.fromkeys(o.inputs))
        routes = {t: SP.route_options(g, o, digits, t) for t in ins}
        need = {t: {(NEED, (_need_boxes(g, o, slots, t, r, digits, world),), ()) for r in rs}
                for t, rs in routes.items()}
        merges = SP.MERGES if SP.partial(case, o, digits) else ("consumer",)
        prod = {case.class_of[x]: {self.prod_key(self.rep(digits, mg), x) for mg in merges} for x in o.outputs}
        n = len(merges)
        for rs in routes.values():
            n *= len(rs)
        solos = set()
        for mg in merges:
            for rs in itertools.product(*routes.values()):
                fam = Family(self.op, digits, mg, "own", tuple((t, r) for t, r in zip(ins, rs) if r != "stream"))
                k = self.solo_key(fam, digits)
                if k is not None:
                    solos.add(k)
        return n, prod, need, solos

    def solo_key(self, fam, digits):
        """the one-sided plan's memo key of a family, None when it needs none (one_sided)"""
        o = self.o
        relay = any(r == "relay" for _, r in fam.routes)
        contract = {x: set(o.out_contract(x)) for x in SP.live_outputs(self.case, o)}
        temporal = any(d.axis in contract[x] for _, d in timed(digits) for x in contract)
        spatial = any(d.axis in contract[x] for d in digits if is_spatial(d) for x in contract)
        folds = temporal and not spatial
        if not relay and not folds:
            return None
        return digits, fam.merge if folds else None, tuple(sorted(t for t, r in fam.routes if r == "relay"))

    def one_sided(self, fam, digits, time_):
        """(span, extra): the solo plan's when the family relays an input or folds partials over time on one device
        (live outputs partial over its time digits only); else its compute"""
        g, o = self.g, self.o
        key = self.solo_key(fam, digits)
        if key is None:
            return tuple(sum(ts) for ts in time_), {}
        folds = key[1] is not None
        contract = {x: set(o.out_contract(x)) for x in SP.live_outputs(self.case, o)}
        if key not in self.solos:
            t0 = time.time()
            own = {}
            if folds:
                slots = instantiate(g, self.M, fam)
                for x in contract:
                    own[self.case.class_of[x]] = tuple(
                        hull(g, [project(g, o, per[d][1], x) for _, per in slots if per[d][1] is not None])
                        for d in range(self.world))
            solo_fam = Family(self.op, digits, key[1] or "consumer", "own",
                              tuple((t, "relay") for t in key[2]))
            self.solos[key] = solo(self.case, self.mesh, solo_fam, self.blocks, own)
            self.seconds["solo"] += time.time() - t0
        return self.solos[key]


def prune(options):
    """drop an option another one dominates in the factored model: the same keys (and time class when fusable,
    reads / writes / tasks too: fusion savings), every loop entry of it held by the other, and <= on every device's
    span, compute-stream busy, one-sided busy, first and last task"""
    groups = defaultdict(list)
    for r in options:
        groups[(tuple(sorted((str(t), r.keys[t]) for t in r.keys)),
                (r.tclass, r.reads, r.writes, r.tasks) if r.fusable else ())].append(r)
    keep = []
    for rs in groups.values():
        vec = [_vector(r) for r in rs]
        for k, r in enumerate(rs):
            if not any(all(r.loops[t] <= q.loops[t] for t in r.loops) and all(a <= b for a, b in zip(vec[h], vec[k]))
                       and (vec[h] != vec[k] or any(r.loops[t] < q.loops[t] for t in r.loops) or h < k)
                       for h, q in enumerate(rs) if h != k):
                keep.append(r)
    return keep


def _vector(r):
    world = len(r.time)
    engines = ("compute", "copy")
    return tuple(r.span) + tuple(r.dur(d) for d in range(world)) + tuple(r.task(d, 0) for d in range(world)) + \
        tuple(r.task(d, -1) for d in range(world)) + tuple(r.extra.get((e, d), 0.0) for e in engines
                                                          for d in range(world))


# ----------------------------------------------------------------------------------------------- pairs
def need_pair(case, mesh, t, blocks, producer=None, placement=None, need=None):
    """the Pair of class t from `producer` (a representative Family; None: the case input, or the weight start
    `placement` (weight, digits)) to the need boxes `need` (per device; None: the case output contract)"""
    fams, params, choice = ([producer] if producer is not None else []), (), {}
    if producer is not None:
        choice[t] = producer.op
    elif placement is not None:
        w, digits = placement
        if w != t:
            choice[t] = w
        if digits is not None:
            params = ((w, digits),)
    low = _Pair(case, mesh, t, fams, params, choice, need is None, producer and producer.op)
    if need is not None:
        low.contract = {t: [(d, x) for d, x in enumerate(need) if x is not None]}
    plan = low.run()
    world = Mesh(tuple(mesh)).world
    if not plan.tasks:                              # the need is where the input / weight starts: nothing to do
        zero = {(d, d): 0.0 for d in range(world) if need is None or need[d] is not None}
        return Pair({}, False, {}, zero, dict(zero), dict(zero), frozenset())
    rep = price(case, plan, blocks.m, blocks.tab, blocks)
    chain = low.boundary if producer is not None and producer.merge == "chain" else 0
    return _read(rep, plan, t, producer and producer.op, chain, world, need)


def _read(rep, plan, t, producer, chain, world, need):
    """after_last (e, d): from the producer's last task on e (the plan's start: a case input or weight, e = d) to the
    end of the transfers and folds of t landing on d (0 on a reader device none lands on); the contract: keys (e, e),
    every transfer it feeds; latest: the producer devices ending last"""
    nodes, tasks = rep.nodes, plan.tasks
    xfer = [k for k, nd in enumerate(nodes) if nd.kind != "compute" and all(tasks[i].tensor == t for i in nd.tasks)]
    busy, own = defaultdict(float), defaultdict(float)
    for k in xfer:
        for res in nodes[k].res:
            (own if max(nodes[k].tasks) < chain else busy)[res] += nodes[k].dur
    lands = {k: {d for _, d in nodes[k].res} for k in xfer}
    order = _topological(nodes)
    P = _runs(nodes, tasks, producer, world)
    devs = range(world)
    ends = {e: nodes[P[e][-1]].finish for e in devs if P[e]}
    latest = frozenset(e for e, f in ends.items() if f >= max(ends.values()) * (1 - 1e-9)) if ends else frozenset()
    readers = [d for d in devs if need is None or need[d] is not None]
    after = {}
    if producer is None:
        D = _longest(nodes, order, None)
        for d in readers:
            after[d, d] = max([D[k] for k in xfer if k in D and d in lands[k]], default=0.0)
    else:
        for e in devs:
            if not P[e]:
                continue
            D = _longest(nodes, order, P[e][-1])
            if need is None:
                after[e, e] = max([D[k] for k in xfer if k in D], default=0.0)
                continue
            for d in readers:
                v = [D[k] for k in xfer if k in D and d in lands[k]]
                if v or d == e:
                    after[e, d] = max(v, default=0.0)
    return Pair(dict(busy), bool(xfer), dict(own), after, dict(after), dict(after), latest)


# ----------------------------------------------------------------------------------------------- the space
class FSpace(Space):
    """the factored priced space of `case` on `mesh` (module docstring).  families: op -> [skeleton-level Family
    (digits without local digits and zigzag, merge, routes)] to price only those (fixed-program checks); None: every
    skeleton with every rule.  sample: per op the fraction of skeletons kept (a random sample, cost estimates).
    placements: weight -> [digits] (default: space.param_options, the 1/N rule)"""

    def __init__(self, case, mesh, m, tab, families=None, placements=None, blocks=None, sample=None, rng=None,
                 pairs=True):
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.m, self.tab, self.blocks = m, tab, blocks or Blocks(case, m, tab)
        t0 = time.time()
        self.options, self.unpruned, self.builders = {}, {}, {}
        for op in case.ops:
            b = self.builders[op] = Builder(case, mesh, op, self.blocks)
            rs = []
            if families is not None:
                for f in families.get(op, ()):
                    rs += b.options(f.digits, [(f.merge, tuple((t, f.route(t)) for t in
                                                               dict.fromkeys(self.g.op_by_name(op).inputs)))])
            else:
                sks = list(SP.skeletons(self.g, self.g.op_by_name(op), mesh))
                if sample is not None:
                    sks = rng.sample(sks, max(1, round(len(sks) * sample)))
                for sk in sks:
                    rs += b.options(sk)
            self.unpruned[op] = len(rs)
            self.options[op] = prune(rs) if families is None else rs
        self.option_seconds = time.time() - t0
        self.placements = placements if placements is not None else {
            w: SP.param_options(self.g, w, mesh) for w in case.params}
        base = set(computed(case, case.choice))
        self.optional = {op for op in case.ops if op not in base or any(
            len(case.alternatives.get(case.class_of[t], ())) > 1 for t in self.g.op_by_name(op).outputs)}
        self.residents = {c: w for c, w in self.g.extraction.residents.items() if w in case.params}
        self.prod, self.need = self._classes()
        self.pairs = {}
        t0 = time.time()
        if pairs:
            self.price_pairs(list(self.all_pairs()))
        self.pair_seconds = time.time() - t0
        self.own = {(t, i): pr.own for (t, i, _), pr in self.pairs.items() if pr.own}

    def all_pairs(self):
        return ((t, i, j) for t in self.prod for i in self.prod[t] for j in self.need[t])

    def price_pairs(self, keys):
        for k in keys:
            self.pairs[k] = self._price(*k)

    def _price(self, t, i, j):
        (pk, pn, pr), (ck, cn, cr) = self.prod[t][i][0], self.need[t][j][0]
        producer = self.options[pn][pr].rep[t][0] if pk == "op" else None
        placement = (pn, self.placements[pn][pr]) if pk == "place" else None
        need = None if ck == CONTRACT else j[1][0]
        return need_pair(self.case, self.mesh, t, self.blocks, producer, placement, need)

    def fusable(self, t, i, j):
        """the pair moves nothing, both ends are contraction-free options writing / reading values, device for device
        the need box lies inside the representative's piece (time classes: FMILP)"""
        return super().fusable(t, i, j)


# ----------------------------------------------------------------------------------------------- the MILP
class FMILP(MILP):
    """milp.MILP over an FSpace: x per factored option, y per layout pair, the pipe credit, one-sided terms"""

    def dur(self, op, d):
        return gp.quicksum(self.x[op, r] * o.span[d] * US for r, o in enumerate(self.space.options[op])) \
            - self.sav[op, d]

    def maxdur(self, op):
        return max((max(o.span) * US for o in self.space.options[op]), default=0.0)

    def _extra_engines(self):
        S = self.space
        for d in range(self.world):
            self.engine["copy", d] += gp.quicksum(self.x[op, r] * o.extra.get(("copy", d), 0.0) * US
                                                 for op in S.case.ops for r, o in enumerate(S.options[op]))

    def _fusion(self, S, fused):
        super()._fusion(S, fused)
        m = self.m
        self.tg = {}
        for e in self.cand:
            _, p, c = e
            cls = defaultdict(lambda: ([], []))
            for k, (op, side) in enumerate(((p, 0), (c, 1))):
                for r, o in enumerate(S.options[op]):
                    if o.fusable:
                        cls[o.tclass][side].append(self.x[op, r])
            common = [k for k, (a, b) in cls.items() if a and b]
            gs = []
            for k in common:
                v = self.tg[e, k] = m.addVar(ub=1, name=f"tg[{len(self.tg)}]")
                m.addConstr(v <= gp.quicksum(cls[k][0]))
                m.addConstr(v <= gp.quicksum(cls[k][1]))
                gs.append(v)
            m.addConstr(self.f[e] <= gp.quicksum(gs), name=f"tclass[{e}]")

    def lags(self, t, i, j, readers):
        """(blocking lag, tail lag) of a pair in seconds (Pair.latest rule): min over reader devices d of max over the
        latest producer devices e of after_last (e, d) (0 where nothing lands); max over those e and every d"""
        pr = self.space.pairs[t, i, j]
        src = pr.latest or {e for e, _ in pr.after_last}
        last = min((max((pr.after_last.get((e, d), 0.0) for e in src), default=0.0) for d in readers), default=0.0)
        tail = max((v for (e, _), v in pr.after_last.items() if e in src), default=0.0)
        return last, tail

    def edge(self, t, p, c):
        return self.edges[t, p, c]

    def _precedence(self, S):
        cs, m = S.case, self.m
        self.overlaps, self.edges, self.pipe = {}, {}, {}
        for t in S.prod:
            for c in S.readers(t) + ([t] if t in cs.outputs else []):
                for p in {srcs[0][1] if srcs[0][0] == "op" else None for srcs in S.prod[t].values()}:
                    if p is None:
                        ps = [(i, j) for i, srcs in S.prod[t].items() if srcs[0][0] != "op"
                              for j in self.needs_of(t, c)]
                        m.addConstr(self.Sv[c] >= gp.quicksum(
                            self.w[t, c, i, j] * US * self.lags(t, i, j, _need_devices(j, self.world))[0]
                            for i, j in ps))
                    elif c == t:
                        m.addConstr(self.T >= self.Fv[p] + gp.quicksum(
                            self.y[t, i, j] * US * self.lags(t, i, j, range(self.world))[1]
                            for i, j in self.pairs(t, p, c)))
                    else:
                        self._edge_rows(S, t, p, c)

    def _edge_rows(self, S, t, p, c):
        m = self.m
        ps = self.pairs(t, p, c)
        lag = {k: self.lags(t, *k, _need_devices(k[1], self.world)) for k in ps}
        last = gp.quicksum(self.w[t, c, i, j] * US * lag[i, j][0] for i, j in ps)
        tail = gp.quicksum(self.w[t, c, i, j] * US * lag[i, j][1] for i, j in ps)
        big = max([0.0] + [US * v for v in lag.values() for v in v])
        M = self.maxdur(p) + self.maxdur(c) + big
        unused = (1 - self.use[p]) + (1 - self.use[c])
        holds = [defaultdict(list), defaultdict(list)]
        for side, op in enumerate((p, c)):
            for r, o in enumerate(S.options[op]):
                for entry in o.loops.get(t, ()):
                    holds[side][entry].append(self.x[op, r])
        pipes = {}
        for entry in set(holds[0]) & set(holds[1]):
            v = pipes[entry] = m.addVar(vtype=GRB.BINARY, name=f"pipe[{t},{p},{c},{len(self.pipe)}]")
            self.pipe[t, p, c, entry] = v
            m.addConstr(v <= gp.quicksum(holds[0][entry]))
            m.addConstr(v <= gp.quicksum(holds[1][entry]))
        credit = gp.quicksum(pipes.values())
        if pipes:
            m.addConstr(credit <= 1)
        m.addConstr(self.Sv[c] >= self.Fv[p] + last - M * (credit + unused), name=f"block[{t},{c}]")
        m.addConstr(self.Fv[c] >= self.Fv[p] + tail + self.task(c, -1) - M * (credit + unused))
        for (_, n, _), v in pipes.items():
            m.addConstr(self.Sv[c] >= self.Sv[p] + self.task(p, 0) + last * (1.0 / n) - M * (1 - v + unused))
            m.addConstr(self.Fv[c] >= self.Fv[p] + tail * (1.0 / n) + self.task(c, -1) - M * (1 - v + unused))
        self.edges[t, p, c] = (credit, last, last, tail, M)
        self.overlaps[t, p, c] = (credit, self.task(c, -1))


def _need_devices(j, world):
    """the devices a need key's reader fetches on"""
    if j[0] != NEED:
        return list(range(world))
    return [d for d, x in enumerate(j[1][0]) if x is not None] or list(range(world))
