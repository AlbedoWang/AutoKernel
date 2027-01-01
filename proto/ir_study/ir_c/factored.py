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
digits (the per-device union of its blocks), its merge rule when a piece is partial (price._prod_key on it).  A timed
partial output merged by chain (slots > 1, the output partial, merge chain) instead: its merge is the producer's own
(below), and its key is the per-device value pieces the chain leaves (MERGED).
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
  - one-sided terms (relay routes; chain merges of timed partial outputs; consumer merges of outputs partial over
    time only): priced on the option alone by S1 on a mini plan of its timed family with every input on every
    device, a chained output merged as the lowering passes it, a time-only partial output fetched to every device's
    own value boxes (its folds stay local): its per-device span (the end of its last compute task: compute and the
    waits for the relay's forwards and for folds between its tasks), the busy seconds beyond its compute per (engine,
    device) (forwards, every slot's passing and folds: the full merge cost, on S1's engines), and per such output its
    tail: one step's local fold (the smallest fold of the class, no transfer: a chain's earlier passes leave after
    their own last contribution and overlap the last device's compute; the merge's seconds / slots when the plan has
    no fold).  The tail is the merge's part in the blocking rows (S_c >= F_p + tail + the y pair's lag, the tail and
    contract rows).  The y pair of a MERGED key places the values where the chain leaves them and fetches the need
    boxes (the value transfer);
  - a consumer merge of an output partial over a mesh dim stays on y (its producer key the untimed interface): the
    pair's plan moves every piece to the readers' sites and folds it there, as the lowering does, and its busy is the
    full cost; with slots > 1 the blocking lag is one slot's tail, the pair's smallest merge step (a fold at a reader
    and the move it waits on, scheduled) / n, n the option's time extent on the output's axes (one slot's piece; the
    pair's lag / n when its plan has no fold): rows per n, selected by the producer's x (no variable).  Its time
    digits on the contract axes (a partial over time as well) are not priced (the pair's pieces are the untimed ones).
Fusion (f) needs both ends' options in one time class (the same time digits, each over the same block: the digits
before it on its axis) besides a fusable layout pair
(tg[e, k] = both ends in class k, linearized both ways; search mode forces f only on such pairs).
Timeline (FMILP): CP3c's op-level rows (linear, tight M, no indicators) with the pairs' lags (Pair.latest rule), the
producers' merge tails and the pipe credit; objective T (milp.py).
"""
from __future__ import annotations

import itertools
import math
import multiprocessing
import pickle
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import Illegal, Mesh
from proto.ir_study.common.builders import coverage, project
from proto.ir_study.common.cost import Blocks, nbytes, price
from proto.ir_study.common.signature import CONTRACTING
from proto.ir_study.ir_c import space as SP
from proto.ir_study.common.plan import Box
from proto.ir_study.ir_c.ir import (LOCAL, TIME, AxisSplit, OpMapping, check_family, instantiate, is_spatial, reads,
                                    relay_digit, timed)
from proto.ir_study.ir_c.lower import hull
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import (CONTRACT, INPUT, Pair, Space, _Pair, _prod_key, _runs, _since, _topological,
                                       optional_ops, realizations)

NEED = "need"
MERGED = "merged"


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
    tclass: tuple               # its time digits, each with the digits before it on its axis (the block it splits;
                                # fusion joins options of one time class)
    rep: dict                   # output class -> the untimed representative family its producer key is priced with
    span: tuple                 # per device: seconds from its start to its last compute task's end alone
    extra: dict                 # (engine, device) -> one-sided busy seconds beyond its compute (forwards, merges)
    tail: dict                  # chained / locally folded output class -> its merge tail seconds (module docstring)
    cm: dict                    # consumer-merged output class partial over a mesh dim (timed) -> its time extent on
                                # the output's axes (one slot's piece is 1 / that of the pair's)

    def dur(self, d):
        """compute-stream busy on d: its compute and its one-sided compute-stream launches"""
        return sum(self.time[d]) + self.extra.get(("compute", d), 0.0)

    def task(self, d, which):
        ts = [x for x in self.time[d] if x]
        return ts[which] if ts else 0.0


# ----------------------------------------------------------------------------------------------- resolution
def apply(digits, choice):
    """digits with a local digit of extent e first on axis a and zigzag on a's first digit, per choice {a: (e, z)}"""
    loc = tuple(AxisSplit(a, e, LOCAL) for a, (e, _) in choice.items() if e)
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
        spatial = tuple(AxisSplit(a, e, u) for (u, _), ch in zip(mesh, combo) for a, e in ch)
        used = defaultdict(lambda: 1)
        for d in spatial:
            used[d.axis] *= d.n
        if any(top[a] % used[a] for a in X):
            continue
        axes = [a for a in causal if used[a] > 1]
        best = None
        for ch in itertools.product(*([(e, z) for e in (None, *SP.LOCALS) for z in (False, True)] for _ in axes)):
            choice = dict(zip(axes, ch))
            fam = OpMapping(op, apply(spatial, choice))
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
    lvl = TIME.index(relay_digit(g, OpMapping(o.name, digits, routing=((t, "relay"),)), t)[1].role) \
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
    """one family alone: every input on every device; the output classes in `merged` merged by the family's rule
    (chain: as lowered; consumer: fetched to `own`, class -> per device box or None), the others unread"""

    def __init__(self, case, mesh, fam, merged, own):
        outs = [case.class_of[x] for x in case.g.op_by_name(fam.op).outputs]
        super().__init__(case, mesh, outs[0], [fam], (), {c: fam.op for c in outs}, False, fam.op)
        self.readers = {c: [] for c in merged}
        self.contract = {c: [(d, x) for d, x in enumerate(boxes) if x is not None] for c, boxes in own.items()}


def own_boxes(case, M, fam, out):
    """per device the hull of output `out`'s boxes its own tasks compute (or None)"""
    g = case.g
    o = g.op_by_name(fam.op)
    slots = instantiate(g, M, fam)
    return tuple(hull(g, [project(g, o, per[d][1], out) for _, per in slots if per[d][1] is not None])
                 for d in range(M.world))


def lowered(case, mesh, fam, merged, own):
    """(the solo plan, class -> per device the value pieces its merge leaves) of fam (_Solo)"""
    low = _Solo(case, mesh, fam, merged, own)
    plan = low.run()
    world = Mesh(tuple(mesh)).world
    held = {c: tuple(tuple(sorted((p.box for p in low.b.held[(d, c)] if p.cov is None), key=lambda b: b.ranges))
                     for d in range(world)) for c in merged}
    return plan, held


def solo(case, mesh, plan, blocks, merged, slots):
    """(span, extra, tails) of a solo plan: per device the end of its last compute task; {(engine, device): busy
    beyond its compute}; per merged class its merge tail: one step's local fold (the smallest fold of the class; its
    merge seconds / slots when the plan has none)"""
    rep = price(case, plan, blocks.m, blocks.tab, blocks)
    world = Mesh(tuple(mesh)).world
    comp = defaultdict(float)
    span = [0.0] * world
    for nd in rep.nodes:
        if nd.kind == "compute":
            d = nd.res[0][1]
            comp[d] += nd.dur
            span[d] = max(span[d], nd.finish)
    extra = {}
    for d in range(world):
        for eng in ("compute", "copy", "copy_src", "nccl"):
            v = rep.busy[d][eng] - (comp[d] if eng == "compute" else 0.0)
            if v > 1e-12:
                extra[eng, d] = v
    tails = {}
    for c in merged:
        mine = [k for k, nd in enumerate(rep.nodes) if nd.kind != "compute"
                and all(plan.tasks[i].tensor == c for i in nd.tasks)]
        folds = [rep.nodes[k].dur for k in mine if rep.nodes[k].kind == "merge"]
        if folds:
            tails[c] = min(folds)
        else:
            per = defaultdict(float)
            for k in mine:
                for _, d in rep.nodes[k].res:
                    per[d] += rep.nodes[k].dur
            tails[c] = max(per.values(), default=0.0) / slots
    return tuple(span), extra, tails


class Builder:
    """the factored options of one op (module docstring), memoizing representatives and one-sided plans"""

    def __init__(self, case, mesh, op, blocks):
        self.case, self.g, self.mesh, self.op, self.blocks = case, case.g, tuple(tuple(d) for d in mesh), op, blocks
        self.o = self.g.op_by_name(op)
        self.M = Mesh(self.mesh)
        self.world = self.M.world
        self.seconds = defaultdict(float)
        t0 = time.time()
        self.var = variants(case, mesh, op, blocks)
        self.seconds["variants"] = time.time() - t0
        self.live = [case.class_of[x] for x in SP.live_outputs(case, self.o)]
        self.reps, self.solos, self.plans = {}, {}, {}

    def resolve(self, sk):
        """the resolved digits of skeleton sk"""
        choice = self.var.get(tuple(d for d in sk if is_spatial(d)))
        if choice:
            digits = apply(sk, choice)
            try:
                check_family(self.g, dict(self.mesh), OpMapping(self.op, digits))
                return digits
            except Illegal:
                pass
        return sk

    def options(self, sk, rules=None):
        """the options of skeleton sk: every merge rule x route combination, or `rules` [(merge, routes)] only"""
        g, o, case, world = self.g, self.o, self.case, self.world
        t0 = time.time()
        digits = self.resolve(sk)
        slots = instantiate(g, self.M, OpMapping(self.op, digits))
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
        tclass = tuple((d.axis, d.n, d.role, tuple(digits[j].axis for j in d.shift),
                        tuple((digits[k].n, digits[k].role) for k in range(i) if digits[k].axis == d.axis))
                       for i, d in timed(digits))   # with the block it splits: the digits before it on its axis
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
            fam = OpMapping(self.op, digits, merge, "own", tuple((t, r) for t, r in routes.items() if r != "stream"))
            keys, loops, rep = {}, dict(out_loops), {}
            for t in ins:
                keys[t] = need[t, routes.get(t, "stream")]
                loops[t] = in_loops[t, routes.get(t, "stream")]
            span, extra, tails, held = self.one_sided(fam, digits, time_, len(slots))
            cm = {}
            for out_ in o.outputs:
                c = case.class_of[out_]
                if c in held:
                    rep[c], keys[c] = None, (self.op, MERGED, held[c])
                else:
                    rep[c] = self.rep(digits, merge)
                    keys[c] = self.prod_key(rep[c], out_)
                if self.kind(digits, len(slots), merge, out_) == "pair":
                    cm[c] = math.prod(d.n for _, d in timed(digits) if d.axis in _out_axes(o, out_))
            out.append(FOption(fam, time_, keys, reads_, writes, tasks, o.kind not in CONTRACTING, loops, tclass,
                               rep, span, extra, tails, cm))
        return out

    def rep(self, digits, merge):
        key = (untimed(digits), merge)
        if key not in self.reps:
            fam = OpMapping(self.op, key[0], merge if SP.partial(self.case, self.o, key[0]) else "consumer")
            self.reps[key] = (fam, instantiate(self.g, self.M, fam))
        return self.reps[key]

    def prod_key(self, rep, out):
        fam, slots = rep
        if (fam, out) not in self.reps:
            self.reps[fam, out] = _prod_key(self.case, self.M, fam, self.o, slots, out)
        return self.reps[fam, out]

    def count(self, sk, lower=True):
        """without pricing: (options, {class: producer keys}, {input: need keys}, one-sided plan keys) of skeleton sk
        (the keys `options` gives its options; a chained class's key needs the solo plan's lowering, not its price;
        lower=False: its solo plan key stands for it)"""
        g, o, case, world = self.g, self.o, self.case, self.world
        digits = self.resolve(sk)
        slots = instantiate(g, self.M, OpMapping(self.op, digits))
        ins = list(dict.fromkeys(o.inputs))
        routes = {t: SP.route_options(g, o, digits, t) for t in ins}
        need = {t: {(NEED, (_need_boxes(g, o, slots, t, r, digits, world),), ()) for r in rs}
                for t, rs in routes.items()}
        merges = SP.MERGES if SP.partial(case, o, digits) else ("consumer",)
        prod = defaultdict(set)
        n, solos = 0, set()
        for mg in merges:
            for rs in itertools.product(*routes.values()):
                n += 1
                fam = OpMapping(self.op, digits, mg, "own", tuple((t, r) for t, r in zip(ins, rs) if r != "stream"))
                k = self.solo_key(fam, digits, len(slots))
                held = {}
                if k is not None:
                    solos.add(k)
                    held = self.lower_solo(k)[1] if lower else {c: ("solo", k) for c in k[3]}
                for x in o.outputs:
                    c = case.class_of[x]
                    prod[c].add((self.op, MERGED, held[c]) if c in held else self.prod_key(self.rep(digits, mg), x))
        return n, dict(prod), need, solos

    def kind(self, digits, slots, merge, out):
        """how a live output's merge is priced (module docstring): "chain" (one-sided, its values' layout the producer
        key), "local" (a consumer merge partial over time only: one-sided local folds), "pair" (a consumer merge
        partial over a mesh dim: on y, one slot's tail), None (not a timed partial output)"""
        if slots < 2 or out not in SP.live_outputs(self.case, self.o):
            return None
        contract = set(self.o.out_contract(out))
        spatial = any(is_spatial(d) and d.axis in contract for d in digits)
        temporal = any(d.axis in contract for _, d in timed(digits))
        if not spatial and not temporal:
            return None
        if merge == "chain":
            return "chain"
        return "pair" if spatial else "local"

    def solo_key(self, fam, digits, slots):
        """the one-sided plan's memo key of a family -- (digits, merge, relayed inputs, chained classes, locally folded
        classes) -- None when it needs none"""
        kinds = {self.case.class_of[x]: self.kind(digits, slots, fam.reduction, x) for x in self.o.outputs}
        chained = tuple(c for c, k in kinds.items() if k == "chain")
        local = tuple(c for c, k in kinds.items() if k == "local")
        relay = tuple(sorted(t for t, r in fam.routing if r == "relay"))
        if not relay and not chained and not local:
            return None
        return digits, fam.reduction if chained or local else "consumer", relay, chained, local

    def lower_solo(self, key):
        """(plan, held) of a solo plan key, memoized: chained classes merged as lowered, locally folded classes
        fetched to every device's own value boxes"""
        if key not in self.plans:
            digits, merge, relay, chained, local = key
            fam = OpMapping(self.op, digits, merge, "own", tuple((t, "relay") for t in relay))
            own = {c: own_boxes(self.case, self.M, fam, x) for x in self.o.outputs
                   for c in [self.case.class_of[x]] if c in local}
            plan, held = lowered(self.case, self.mesh, fam, chained + local, own)
            self.plans[key] = plan, {c: v for c, v in held.items() if c in chained}
        return self.plans[key]

    def one_sided(self, fam, digits, time_, slots):
        """(span, extra, tails, held): the solo plan's when the family relays an input or has a chained or locally
        folded timed partial output; else its compute and nothing else"""
        key = self.solo_key(fam, digits, slots)
        if key is None:
            return tuple(sum(ts) for ts in time_), {}, {}, {}
        if key not in self.solos:
            t0 = time.time()
            plan, held = self.lower_solo(key)
            self.solos[key] = solo(self.case, self.mesh, plan, self.blocks, key[3] + key[4], slots) + (held,)
            self.seconds["solo"] += time.time() - t0
        return self.solos[key]


def prune(options):
    """drop an option another one dominates in the factored model: the same keys and slot-tail classes (cm), the same
    time class, reads, writes and tasks when fusable (fusion), every loop entry of it held by the other, and <= on
    every device's span, compute-stream busy, one-sided busy, first and last task, on its merge tails and on its slot
    count (an option with more slots never dominates one with fewer: _vector).  Per group
    the options in order of (vector sum, more loop entries first, listing order): an option is dropped when a kept one
    dominates it (dominance is transitive, and a dominator sorts first), so equal options keep the first listed."""
    groups = defaultdict(list)
    for k, r in enumerate(options):
        groups[(tuple(sorted((str(t), r.keys[t]) for t in r.keys)), tuple(sorted(r.cm.items())),
                (r.tclass, tuple(sorted(r.reads.items())), tuple(sorted(r.writes.items())), r.tasks)
                if r.fusable else ())].append(k)
    keep = set()
    for ks in groups.values():
        vec = {k: _vector(options[k]) for k in ks}
        kept = []
        for k in sorted(ks, key=lambda k: (sum(vec[k]), -sum(len(v) for v in options[k].loops.values()), k)):
            r = options[k]
            if not any(all(r.loops[t] <= options[h].loops[t] for t in r.loops)
                       and all(a <= b for a, b in zip(vec[h], vec[k])) for h in kept):
                kept.append(k)
        keep.update(kept)
    return [options[k] for k in sorted(keep)]


def prune_quadratic(options):
    """prune by comparing every pair of a group (the definition; d2_identity.py checks prune against it)"""
    groups = defaultdict(list)
    for r in options:
        groups[(tuple(sorted((str(t), r.keys[t]) for t in r.keys)), tuple(sorted(r.cm.items())),
                (r.tclass, tuple(sorted(r.reads.items())), tuple(sorted(r.writes.items())), r.tasks)
                if r.fusable else ())].append(r)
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
    """what dominance compares (<= everywhere): span, busy, first and last task per device, one-sided busy, merge
    tails, and the slot count (more time splits bring launches and waits the one-sided terms do not see)"""
    world = len(r.time)
    engines = ("compute", "copy", "copy_src", "nccl")
    return (math.prod(d.n for _, d in timed(r.fam.splits)),) + tuple(r.span) + \
        tuple(r.dur(d) for d in range(world)) + tuple(r.task(d, 0) for d in range(world)) + \
        tuple(r.task(d, -1) for d in range(world)) + \
        tuple(r.extra.get((e, d), 0.0) for e in engines for d in range(world)) + \
        tuple(r.tail[c] for c in sorted(r.tail))


# ----------------------------------------------------------------------------------------------- pairs
def need_pair(case, mesh, t, blocks, producer=None, placement=None, need=None, held=None):
    """the Pair of class t from `producer` (a representative OpMapping; None: the case input, or the weight start
    `placement` (weight, digits), or `held` (op, per device the value pieces a merge leaves there)) to the need boxes
    `need` (per device; None: the case output contract)"""
    fams, params, choice = ([producer] if producer is not None else []), (), {}
    if producer is not None:
        choice[t] = producer.op
    elif held is not None:
        choice[t] = held[0]
    elif placement is not None:
        w, digits = placement
        if w != t:
            choice[t] = w
        if digits is not None:
            params = ((w, digits),)
    low = _Pair(case, mesh, t, fams, params, choice, need is None, producer and producer.op)
    if held is not None:
        for d, boxes in enumerate(held[1]):
            for box in boxes:
                low.b.place(t, d, box)
    if need is not None:
        low.contract = {t: [(d, x) for d, x in enumerate(need) if x is not None]}
    plan = low.run()
    world = Mesh(tuple(mesh)).world
    if not plan.tasks:                              # the need is where the input / weight starts: nothing to do
        zero = {(d, d): 0.0 for d in range(world) if need is None or need[d] is not None}
        pr = Pair({}, False, {}, zero, dict(zero), dict(zero), frozenset())
        pr.step = None
        return pr
    chain = low.boundary if producer is not None and producer.reduction == "chain" else 0
    return realizations(case, plan, blocks, lambda rep: _read(rep, plan, t, producer and producer.op, chain, world,
                                                               need))


def _read(rep, plan, t, producer, chain, world, need):
    """after_last (e, d): from the producer's last task on e (the plan's start: a case input or weight, e = d) to the
    end of the transfers and folds of t landing on d (0 on a reader device none lands on), in S1's schedule of the mini
    plan (price._since: the receivers' copy-engine and the sources' copy_src queues in it); the contract: keys (e, e),
    every transfer it feeds; latest: the producer devices ending last; step: the smallest time from the start of the
    move a fold waits on (its latest-starting one) to the end of the fold, scheduled alike"""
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
        D = _since(nodes, order, None)
        for d in readers:
            after[d, d] = max([D[k] for k in xfer if k in D and d in lands[k]], default=0.0)
    else:
        for e in devs:
            if not P[e]:
                continue
            D = _since(nodes, order, P[e][-1])
            if need is None:
                after[e, e] = max([D[k] for k in xfer if k in D], default=0.0)
                continue
            for d in readers:
                v = [D[k] for k in xfer if k in D and d in lands[k]]
                if v or d == e:
                    after[e, d] = max(v, default=0.0)
    pr = Pair(dict(busy), bool(xfer), dict(own), after, dict(after), dict(after), latest)
    folds = [k for k in xfer if nodes[k].kind == "merge" and max(nodes[k].tasks) >= chain]
    moves = {k for k in xfer if nodes[k].kind in ("ce", "nccl")}
    pr.step = min((nodes[k].finish - max((nodes[q].start for q in nodes[k].deps if q in moves), default=nodes[k].start)
                   for k in folds), default=None)
    return pr


# ----------------------------------------------------------------------------------------------- the space
_W = {}                         # a pricing worker's state: case, mesh, blocks, builders (set before the pool forks)


def _options_task(args):
    """a worker's options of op over a chunk of skeletons (representatives' slots dropped: only the family is read
    later), its seconds and the attention pieces it priced by the roofline (Blocks.fallback; the parent adds them)"""
    op, sks = args
    t0 = time.time()
    seen = Counter(_W["blocks"].fallback)
    b = _W["builders"].get(op) or _W["builders"].setdefault(op, Builder(_W["case"], _W["mesh"], op, _W["blocks"]))
    out = [o for sk in sks for o in b.options(sk)]
    for o in out:
        o.rep = {c: None if v is None else (v[0], None) for c, v in o.rep.items()}
    return out, time.time() - t0, _W["blocks"].fallback - seen


def _pair_task(args):
    """(the Pair, its roofline attention pieces: Blocks.fallback, which the parent adds)"""
    t, producer, placement, need, held = args
    seen = Counter(_W["blocks"].fallback)
    pr = need_pair(_W["case"], _W["mesh"], t, _W["blocks"], producer, placement, need, held)
    return pr, _W["blocks"].fallback - seen


class FSpace(Space):
    """the factored priced space of `case` on `mesh` (module docstring).  families: op -> [skeleton-level OpMapping
    (digits without local digits and zigzag, merge, routes)] to price only those (fixed-program checks); None: every
    skeleton with every rule.  sample: per op the fraction of skeletons kept (a random sample, cost estimates).
    placements: weight -> [digits] (default: space.param_options, the 1/N rule).  procs > 1: options (chunks of an op's
    skeletons) and pairs priced by that many forked worker processes, in the order one process would (the same
    space); keep_raw: keep every op's options before dominance (`raw`)"""

    def __init__(self, case, mesh, m, tab, families=None, placements=None, blocks=None, sample=None, rng=None,
                 pairs=True, procs=1, keep_raw=False, chunk=16):
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.m, self.tab, self.blocks = m, tab, blocks or Blocks(case, m, tab)
        self.phase = {}
        t0 = time.time()
        self.options, self.unpruned, self.builders, self.op_seconds, self.skeletons = {}, {}, {}, {}, {}
        self.raw = {} if keep_raw else None
        pool = None
        if procs > 1:
            _W.clear()
            _W.update(case=case, mesh=self.mesh, blocks=self.blocks, builders={})
            pool = multiprocessing.get_context("fork").Pool(procs)
        sks = {}
        if families is None:
            for op in case.ops:
                sks[op] = list(SP.skeletons(self.g, self.g.op_by_name(op), mesh))
                if sample is not None:
                    sks[op] = rng.sample(sks[op], max(1, round(len(sks[op]) * sample)))
                self.skeletons[op] = len(sks[op])
        self.phase["enumerate"] = time.time() - t0
        t1 = time.time()
        raw = {}
        if pool is not None and families is None:
            tasks = [(op, sks[op][k:k + chunk]) for op in case.ops for k in range(0, len(sks[op]), chunk)]
            for op in case.ops:
                raw[op], self.op_seconds[op] = [], 0.0
            for (op, _), (out, secs, fallback) in zip(tasks, pool.imap(_options_task, tasks)):
                raw[op] += out
                self.op_seconds[op] += secs
                self.blocks.fallback.update(fallback)
        else:
            for op in case.ops:
                t2 = time.time()
                b = self.builders[op] = Builder(case, mesh, op, self.blocks)
                rs = []
                if families is not None:
                    for f in families.get(op, ()):
                        rs += b.options(f.splits, [(f.reduction, tuple((t, f.route(t)) for t in
                                                                   dict.fromkeys(self.g.op_by_name(op).inputs)))])
                else:
                    for sk in sks[op]:
                        rs += b.options(sk)
                raw[op] = rs
                self.op_seconds[op] = time.time() - t2
        self.phase["options"] = time.time() - t1
        t1 = time.time()
        for op in case.ops:
            self.unpruned[op] = len(raw[op])
            self.options[op] = prune(raw[op]) if families is None else raw[op]
        if keep_raw:
            self.raw = raw
        self.phase["dominance"] = time.time() - t1
        self.option_seconds = time.time() - t0
        self.placements = placements if placements is not None else {
            w: SP.param_options(self.g, w, mesh) for w in case.params}
        self.optional = optional_ops(case)
        self.residents = {c: w for c, w in self.g.extraction.residents.items() if w in case.params}
        self.prod, self.need = self._classes()
        self.pairs = {}
        t0 = time.time()
        if pairs:
            self.price_pairs(list(self.all_pairs()), pool)
        if pool is not None:
            pool.close()
            pool.join()
        self.pair_seconds = self.phase["pairs"] = time.time() - t0
        self.own = {(t, i): pr.own for (t, i, _), pr in self.pairs.items() if pr.own}

    def all_pairs(self):
        return ((t, i, j) for t in self.prod for i in self.prod[t] for j in self.need[t])

    def price_pairs(self, keys, pool=None):
        if pool is None:
            for k in keys:
                self.pairs[k] = self._price(*k)
            return
        for k, (pr, fallback) in zip(keys, pool.imap(_pair_task, [self._args(*k) for k in keys], chunksize=64)):
            self.pairs[k] = pr
            self.blocks.fallback.update(fallback)

    def _args(self, t, i, j):
        """need_pair's arguments for the pair (t, i, j) after its blocks"""
        (pk, pn, pr), (ck, cn, cr) = self.prod[t][i][0], self.need[t][j][0]
        merged = pk == "op" and i[1] == MERGED
        producer = self.options[pn][pr].rep[t][0] if pk == "op" and not merged else None
        placement = (pn, self.placements[pn][pr]) if pk == "place" else None
        need = None if ck == CONTRACT else j[1][0]
        return t, producer, placement, need, (pn, i[2]) if merged else None

    def _price(self, t, i, j):
        t, producer, placement, need, held = self._args(t, i, j)
        return need_pair(self.case, self.mesh, t, self.blocks, producer, placement, need, held)

    def save(self, path):
        """the priced space on disk (pickle), without the case, the machine, the memo and the builders"""
        state = {k: v for k, v in self.__dict__.items() if k not in ("case", "g", "m", "tab", "blocks", "builders",
                                                                    "raw")}
        for opts in self.options.values():
            for o in opts:
                o.rep = {c: None if v is None else (v[0], None) for c, v in o.rep.items()}
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path, case, m, tab):
        fs = cls.__new__(cls)
        with open(path, "rb") as f:
            fs.__dict__.update(pickle.load(f))
        fs.case, fs.g, fs.m, fs.tab, fs.blocks = case, case.g, m, tab, Blocks(case, m, tab)
        fs.builders, fs.raw = {}, None
        fs.optional = optional_ops(case)  # the rule of this code, not the pickle's (D12: no pricing depends on it)
        return fs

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

    def _whole_first(self, t, c, r):
        """reader option r of op c needs all of its t boxes at its first task: no time digit on t's axes (its loop
        entries for t; the need key is the hull over its slots)"""
        return not self.space.options[c][r].loops.get(t)

    def _one_sided_ce(self, S):
        """an option's one-sided CE seconds (relay forwards, chain passing): within its op's own interval (a relay's
        forwards end before its last task) or, when it chains an output, before that class's readers start (a chain's
        last pass can end after the producer's last task); a chained class no op reads (a case output) is left out"""
        out = defaultdict(list)
        for op in S.case.ops:
            for r, o in enumerate(S.options[op]):
                chained = [t for t in o.keys if o.keys[t][1:2] == (MERGED,)]
                ends = frozenset(c for t in chained for c in S.readers(t))
                if chained and not ends:
                    continue
                for (eng, d), sec in o.extra.items():
                    if eng == "copy" and sec > 0:
                        out[op, ends, d].append((sec * US, self.x[op, r]))
        return out

    def _one_sided_compute(self, S):
        """an option's one-sided compute seconds (chain passes and merges of its partial outputs, folds; FOption.extra)
        keyed by the readers it must precede: those of its chained classes, else of all its output classes"""
        out = defaultdict(list)
        for op in S.case.ops:
            outs = [S.case.class_of[x] for x in S.g.op_by_name(op).outputs]
            for r, o in enumerate(S.options[op]):
                chained = [t for t in o.keys if o.keys[t][1:2] == (MERGED,)]
                ends = frozenset(c for t in (chained or outs) for c in S.readers(t))
                for (eng, d), sec in o.extra.items():
                    if eng == "compute" and sec > 0:
                        out[op, ends, d].append((sec * US, self.x[op, r]))
        return out

    def compute_part(self, op, d):
        """op's task seconds on d (us), without its one-sided compute (FOption.extra)"""
        return gp.quicksum(self.x[op, r] * sum(o.time[d]) * US for r, o in enumerate(self.space.options[op]))

    def _extra_engines(self):
        S = self.space
        for d in range(self.world):
            for eng in ("copy", "copy_src", "nccl"):
                self.engine[eng, d] += gp.quicksum(self.x[op, r] * o.extra.get((eng, d), 0.0) * US
                                                   for op in S.case.ops for r, o in enumerate(S.options[op]))

    def _fusion(self, S, fused):
        super()._fusion(S, fused)
        m = self.m
        m.update()                          # the search-mode rows of milp.MILP are replaced below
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
                m.addConstr(v >= gp.quicksum(cls[k][0]) + gp.quicksum(cls[k][1]) - 1)
                gs.append(v)
            m.addConstr(self.f[e] <= gp.quicksum(gs), name=f"tclass[{e}]")
            if e in self.forced:            # search mode fuses a fusable pair only when its ends share a time class
                row, rhs = self.forced.pop(e)
                m.remove(row)
                m.addConstr(self.f[e] >= rhs + gp.quicksum(gs) - 1, name=f"fuse[{e}]")

    def lags(self, t, i, j, readers, pr=None):
        """(blocking lag, tail lag) of a pair in seconds (Pair.latest rule): min over reader devices d of max over the
        latest producer devices e of after_last (e, d) (0 where nothing lands); max over those e and every d; pr: one of
        its realizations (default: the CE one)"""
        pr = pr or self.space.pairs[t, i, j]
        src = pr.latest or {e for e, _ in pr.after_last}
        last = min((max((pr.after_last.get((e, d), 0.0) for e in src), default=0.0) for d in readers), default=0.0)
        tail = max((v for (e, _), v in pr.after_last.items() if e in src), default=0.0)
        return last, tail

    def edge(self, t, p, c):
        return self.edges[t, p, c]

    def consumer_merged(self, S, t, p):
        """({n: the x of p's options whose output t is consumer-merged over a mesh dim with slots > 1 and time extent n
        on the output's axes}, their sum)"""
        cm = defaultdict(list)
        for r, o in enumerate(S.options[p]):
            if o.cm.get(t):
                cm[o.cm[t]].append(self.x[p, r])
        out = {n: gp.quicksum(xs) for n, xs in cm.items()}
        return out, gp.quicksum(out.values())

    def step(self, t, i, j, fallback, pr=None):
        """the pair's smallest merge step (a fold at a reader and the move it waits on), seconds; `fallback` (its
        lag) when its plan has no fold; pr: one of its realizations (default: the CE one)"""
        v = (pr or self.space.pairs[t, i, j]).step
        return fallback if v is None else v

    def merge_tail(self, S, t, p):
        """the merge tail of class t on producer p's chosen option (0 unless it is a timed partial output), us"""
        return gp.quicksum(self.x[p, r] * o.tail[t] * US for r, o in enumerate(S.options[p]) if o.tail.get(t))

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
                            weight * US * self.lags(t, i, j, _need_devices(j, self.world), pr)[0]
                            for i, j in ps for weight, pr in self.variants(t, i, j, c)))
                    elif c == t:
                        terms = [(weight, pr, self.lags(t, i, j, range(self.world), pr))
                                 for i, j in self.pairs(t, p, c) for weight, pr in self.variants(t, i, j)]
                        cm, CM = self.consumer_merged(S, t, p)
                        M = self.maxdur(p) + max([0.0] + [US * v for _, _, lag in terms for v in lag])
                        m.addConstr(self.T >= self.Fv[p] + self.merge_tail(S, t, p) + gp.quicksum(
                            weight * US * lag[1] for weight, _, lag in terms) - M * CM)
                        for n, X in cm.items():
                            m.addConstr(self.T >= self.Fv[p] + gp.quicksum(
                                weight * US * self.step(t, None, None, lag[1], pr) / n for weight, pr, lag in terms)
                                - M * (1 - X))
                    else:
                        self._edge_rows(S, t, p, c)

    def _edge_rows(self, S, t, p, c):
        m = self.m
        terms = [(weight, pr, self.lags(t, i, j, _need_devices(j, self.world), pr))
                 for i, j in self.pairs(t, p, c) for weight, pr in self.variants(t, i, j, c)]
        merge = self.merge_tail(S, t, p)
        last = gp.quicksum(weight * US * lag[0] for weight, _, lag in terms)
        tail = gp.quicksum(weight * US * lag[1] for weight, _, lag in terms)
        big = max([0.0] + [US * v for _, _, lag in terms for v in lag]) + \
            max([0.0] + [o.tail.get(t, 0.0) * US for o in S.options[p]])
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
        cm, CM = self.consumer_merged(S, t, p)
        m.addConstr(self.Sv[c] >= self.Fv[p] + merge + last - M * (credit + unused + CM), name=f"block[{t},{c}]")
        m.addConstr(self.Fv[c] >= self.Fv[p] + merge + tail + self.task(c, -1) - M * (credit + unused + CM))
        for n, X in cm.items():                     # a consumer merge over a mesh dim, timed: one slot's tail
            m.addConstr(self.Sv[c] >= self.Fv[p] + gp.quicksum(
                weight * US * self.step(t, None, None, lag[0], pr) / n for weight, pr, lag in terms)
                - M * (credit + unused + 1 - X), name=f"slot[{t},{c},{n}]")
            m.addConstr(self.Fv[c] >= self.Fv[p] + gp.quicksum(
                weight * US * self.step(t, None, None, lag[1], pr) / n for weight, pr, lag in terms)
                + self.task(c, -1) - M * (credit + unused + 1 - X))
        for (_, n, _), v in pipes.items():
            m.addConstr(self.Sv[c] >= self.Sv[p] + self.task(p, 0) + last * (1.0 / n) - M * (1 - v + unused))
            m.addConstr(self.Fv[c] >= self.Fv[p] + merge + tail * (1.0 / n) + self.task(c, -1)
                        - M * (1 - v + unused))
        self.edges[t, p, c] = (credit, last, last, tail, M)
        self.overlaps[t, p, c] = (credit, self.task(c, -1))


def _need_devices(j, world):
    """the devices a need key's reader fetches on"""
    if j[0] != NEED:
        return list(range(world))
    return [d for d, x in enumerate(j[1][0]) if x is not None] or list(range(world))
