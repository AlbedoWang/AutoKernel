"""IR A: a scheduling language over the named-axis graph (loop nests + compute_at), lowered to common.plan.Plan.

A program (NOTES.md section 1):
  Sched(op)  split(axis, factors): sub-axes (axis, j), j = 0 .. len(factors) major first; the remainder (index
             len(factors)) is a kernel loop.  mesh: dim -> the sub-axes joined onto it, major first (product of their
             extents = the dim size; absent = replicated along it).  time: the sub-axes bound to the nest's time
             levels 1, 2.  shift: time sub-axis -> mesh sub-axis, the visited index is (t + coordinate) mod extent.
             Every other sub-axis is a kernel loop (inside one Compute).
  at         op -> anchor op (compute_at): op's time loops are its anchor's; one nest per anchor; nests run in
             sequence (a barrier between them), a nest's ops in topological order inside every iteration.
  read       (op, tensor) -> level: the loop level at which the input moves (communicate): 0 before the nest's loops,
             k inside time level k; default the op's depth (every iteration).  Inside a shifted loop the data comes
             from the device that used it in the previous iteration (rotation), else from the devices that created
             it (gather), or as partials folded on the reader (reduction).
  write      (op, tensor) -> (level, "home" | "next"): when a partial output moves -- after every iteration of
             `level` (0: once, after the op's last iteration), to its first reader's layout, folded at every reader
             box ("home": a reduce-scatter, or an all-reduce when the boxes are equal) or to the device computing the
             same output box in the next iteration ("next", level >= 1: partial rotation).  Default (no entry): left
             to the reader (folded once per distinct box, then copied).
  weights    param -> None (resident where its readers use it) | axis (block-sharded over all devices along it);
             a class G' takes as its resident parameter is placed the same way, under the parameter's name.
  kernel     anchor -> "op" | "iter" | "nest": the kernel boundary at each op, around each iteration, around the nest.
  choice     G': class -> op or the class's resident parameter (case.choice by default).
A reduction loop accumulates: a device folds the partial pieces it holds for an output box whenever two meet or one
is complete.  A causal op iterates the triangle: a region's keys are clipped to its last query, an empty one skipped.
A direct-sum axis (an INNER concatenation of components) splits component by component -- every component cut by
the same factors, block j = the union of every component's block j -- where it is an output axis of the op and the
op's expression does not address it by offset (NOTES.md section 10.2, extension `sumsplit`).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from autokernel.kernel.expr import walk
from autokernel.mesh.ir import Mesh
from proto.ir_study.common.builders import (Builder, cov_boxes, covers, cut_ivs, intersect, ivs, make_box, merge_ivs,
                                            project)
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.check import _offset_axes

BIG = 1 << 30


class Illegal(ValueError):
    """a program the IR rejects; the message starts with the rule"""


@dataclass(frozen=True)
class Sched:
    split: tuple = ()       # ((axis, (f0, f1, ...)), ...) sorted by axis
    mesh: tuple = ()        # ((dim, ((axis, j), ...)), ...)
    time: tuple = ()        # ((axis, j), ...): levels 1, 2
    shift: tuple = ()       # (((axis, j) time, (axis, j) mesh), ...) sorted

    @staticmethod
    def of(split=None, mesh=None, time=(), shift=None):
        return Sched(tuple(sorted((a, tuple(f)) for a, f in (split or {}).items())),
                     tuple((u, tuple(s)) for u, s in (mesh or {}).items() if s), tuple(time),
                     tuple(sorted((shift or {}).items())))


@dataclass
class Program:
    case: object
    mesh: tuple
    sched: dict                                     # op -> Sched, every op G' computes
    at: dict = field(default_factory=dict)          # op -> anchor op
    read: dict = field(default_factory=dict)        # (op, tensor) -> level
    write: dict = field(default_factory=dict)       # (op, tensor) -> (level, "home" | "next")
    weights: dict = field(default_factory=dict)     # param -> None | axis
    kernel: dict = field(default_factory=dict)      # anchor -> "op" | "iter" | "nest"
    choice: dict = field(default_factory=dict)      # class -> op
    name: str = ""


# ----------------------------------------------------------------------------------------------- index maps
def extents(g, sched, axis):
    """the extents of axis's sub-axes, major first, the remainder last"""
    fs = dict(sched.split).get(axis, ())
    return tuple(fs) + (g.axes[axis].size // math.prod(fs),)


def intervals(exts, fixed):
    """the indices of an axis split into `exts` whose digits j equal fixed[j], as sorted disjoint intervals"""
    free = [j for j in range(len(exts) - 1) if j not in fixed]
    out = []
    for digits in itertools.product(*(range(exts[j]) for j in free)):
        d = {**fixed, **dict(zip(free, digits))}
        lo = 0
        for j in range(len(exts) - 1):
            lo = lo * exts[j] + d[j]
        lo *= exts[-1]
        out.append((lo, lo + exts[-1]))
    return merge_ivs(out)


def components(g, axis):
    """the sizes a split of `axis` cuts alike: a direct sum's components (storage order), else the axis itself"""
    return [g.axes[c].size for c in g.axes[axis].sum_of or (axis,)]


def sum_split(g, o, axis):
    """the extension `sumsplit`: a direct-sum output axis of op o that o's expression does not address by offset"""
    return (bool(g.axes[axis].sum_of) and axis not in o.contract_axes
            and axis not in _offset_axes(walk(list(o.roots.values()))))


def axis_intervals(g, sched, axis, fixed):
    """the indices of `axis` whose sub-axis digits equal fixed[j]; a direct sum: every component split alike, at its
    storage offset"""
    fs, out, off = dict(sched.split).get(axis, ()), [], 0
    for n in components(g, axis):
        out += [(off + lo, off + hi) for lo, hi in intervals(tuple(fs) + (n // math.prod(fs),), fixed)]
        off += n
    return merge_ivs(out)


def region(g, mesh, op, sched, dev, it, clip=True):
    """op's region (a Box over its iteration axes) on device `dev` at time iteration `it` (one index per level); with
    `clip`, a causal op's keys cut at its last query, None when nothing is left (fully masked)"""
    val = {}
    for u, subs in sched.mesh:
        c = mesh.coord(dev, u)
        for a, j in reversed(subs):
            n = extents(g, sched, a)[j]
            val[(a, j)] = c % n
            c //= n
    sh = dict(sched.shift)
    for t, (a, j) in zip(it, sched.time):
        val[(a, j)] = (t + val.get(sh.get((a, j)), 0)) % extents(g, sched, a)[j]
    ranges = {a: axis_intervals(g, sched, a, {j: v for (b, j), v in val.items() if b == a}) for a, _ in sched.split}
    sp = g.op_by_name(op).spec
    if clip and sp.get("causal"):
        q, k = sp["query_axis"], sp["key_axis"]
        last = ranges.get(q, ((0, g.axes[q].size),))[-1][1]
        keys = cut_ivs(ranges.get(k, ((0, g.axes[k].size),)), ((0, last),))
        if not keys:
            return None
        ranges[k] = keys
    return make_box(g, ranges)


def validate(g, mesh, op, s):
    """the legality rules of one op's schedule (Illegal naming the rule)"""
    o = g.op_by_name(op)
    sizes = dict(mesh.dims)
    split = dict(s.split)
    for a, fs in split.items():
        if a not in o.iter_axes:
            raise Illegal(f"split: {a} is not an iteration axis of {op}")
        if g.axes[a].has("inner") and not sum_split(g, o, a):
            raise Illegal(f"split: {a} is an inner axis (addressed by offset / kept whole in a kernel)")
        if any(f < 2 for f in fs) or any(n % math.prod(fs) for n in components(g, a)):
            raise Illegal(f"split: factors {fs} of {a} ({components(g, a)})")
    subs = [x for _, xs in s.mesh for x in xs] + list(s.time)
    if len(set(subs)) != len(subs):
        raise Illegal(f"bind: a sub-axis of {op} bound twice")
    for a, j in subs:
        if j >= len(split.get(a, ())):
            raise Illegal(f"bind: ({a}, {j}) is not a split sub-axis (the remainder stays in the kernel)")
    for u, xs in s.mesh:
        if u not in sizes or math.prod(extents(g, s, a)[j] for a, j in xs) != sizes[u]:
            raise Illegal(f"distribute: sub-axes {xs} of {op} do not fill dim {u}")
    if len(s.time) > 2:
        raise Illegal(f"time: {op} has {len(s.time)} time levels (at most 2)")
    mesh_subs = {x for _, xs in s.mesh for x in xs}
    for x, y in s.shift:
        if x not in s.time or y not in mesh_subs:
            raise Illegal(f"shift: {x} by {y} needs a time sub-axis shifted by a mesh sub-axis")


# ----------------------------------------------------------------------------------------------- lowering
def computed(case, choice):
    """the ops G' computes for the case outputs, in case order (a class taken as its resident parameter is an input)"""
    need, seen, keep = list(case.outputs), set(), set()
    while need:
        t = need.pop()
        if t in seen or choice.get(t) not in case.ops:
            continue
        seen.add(t)
        keep.add(choice[t])
        need.extend(case.g.op_by_name(choice[t]).inputs)
    return [o for o in case.ops if o in keep]


def lower(p):
    """the Plan of program p; Illegal when a rule or a dependence (data not yet produced) is violated"""
    try:
        return _Lowering(p).run()
    except Illegal:
        raise
    except ValueError as e:
        raise Illegal(f"dependence: {e}") from e


class _Lowering:
    def __init__(self, p):
        self.p, self.case, self.g = p, p.case, p.case.g
        self.mesh = Mesh(tuple(tuple(d) for d in p.mesh))
        self.choice = {**p.case.choice, **p.choice}
        self.ops = computed(p.case, self.choice)
        for op in self.ops:
            if op not in p.sched:
                raise Illegal(f"program: no schedule for {op}")
            validate(self.g, self.mesh, op, p.sched[op])
        alt = {c: n for c, n in self.choice.items() if len(p.case.alternatives.get(c, ())) > 1 or n not in p.case.ops}
        self.b = Builder(p.case, self.mesh.dims, p.name, alt)
        self.made = {self.case.class_of[o]: op for op in self.ops for o in self.g.op_by_name(op).outputs}
        self.readers = {}
        for op in self.ops:
            for t in dict.fromkeys(self.g.op_by_name(op).inputs):
                self.readers.setdefault(t, []).append(op)
        self.live = set(self.readers) | set(p.case.outputs)
        self.nests = self._nests()
        self.nest_of = {op: i for i, (ops, _) in enumerate(self.nests) for op in ops}
        self._reg, self.pending, self.sent = {}, {}, []

    # ---- structure
    def depth(self, op):
        return len(self.p.sched[op].time)

    def _nests(self):
        """[(members, time extents)] in a topological order of the nest graph"""
        def root(op):
            seen = set()
            while op in self.p.at and op not in seen:
                seen.add(op)
                op = self.p.at[op]
            return op
        groups = {}
        for op in self.ops:
            groups.setdefault(root(op), []).append(op)
        out = []
        for anchor, ops in groups.items():
            exts = max((tuple(extents(self.g, self.p.sched[o], a)[j] for a, j in self.p.sched[o].time) for o in ops),
                       key=len)
            for o in ops:
                mine = tuple(extents(self.g, self.p.sched[o], a)[j] for a, j in self.p.sched[o].time)
                if mine != exts[:len(mine)] or (exts and not mine):
                    raise Illegal(f"compute_at: {o}'s time loops {mine} do not match its nest's {exts}")
            out.append((anchor, ops, exts))
        deps = {a: {self.made[t] for o in ops for t in self.g.op_by_name(o).inputs if t in self.made} for a, ops, _ in out}
        nest = {o: a for a, ops, _ in out for o in ops}
        order, done = [], set()
        while len(order) < len(out):
            ready = [x for x in out if x[0] not in done and all(nest[d] in done or nest[d] == x[0] for d in deps[x[0]])]
            if not ready:
                raise Illegal("compute_at: the nests form a cycle")
            order.append(ready[0])
            done.add(ready[0][0])
        self.anchor = [a for a, _, _ in order]
        return [(ops, exts) for _, ops, exts in order]

    def region(self, op, dev, it, clip=True):
        k = (op, dev, it, clip)
        if k not in self._reg:
            self._reg[k] = region(self.g, self.mesh, op, self.p.sched[op], dev, it, clip)
        return self._reg[k]

    def iters(self, op, prefix):
        exts = self.nests[self.nest_of[op]][1][:self.depth(op)]
        return [prefix + rest for rest in itertools.product(*(range(n) for n in exts[len(prefix):]))]

    def need(self, op, t, dev, prefix, whole=False):
        """the box of t op reads on dev over the iterations extending `prefix` (axis-wise union), or None; `whole`:
        the unclipped tiles (a shifted loop carries its tile through every device, masked or not)"""
        o = self.g.op_by_name(op)
        boxes = [project(self.g, o, r, t) for it in self.iters(op, prefix)
                 if (r := self.region(op, dev, it, clip=not whole)) is not None]
        if not boxes:
            return None
        return make_box(self.g, {a: merge_ivs(iv for b in boxes for iv in ivs(self.g, b, a)) for a in leaves(self.g, t)})

    def shifted(self, op, level):
        s = self.p.sched[op]
        return any(x in dict(s.shift) for x in s.time[:level])

    # ---- data movement
    def pull(self, t, need):
        """every dev holds the values t[need[dev]]: gathered from the devices that created them, else reduced from
        partial pieces once per distinct box -- at its first needing device (rank order) that holds no partial of it
        it sent away, else at the first device holding a live partial of it -- and copied to the others"""
        b, g = self.b, self.g
        need = {d: x for d, x in need.items() if x is not None and b.present(d, t, x) is None}
        if not need:
            return
        values = [p.box for d in b.devices for p in b.held[(d, t)] if p.cov is None and p.origin]
        have = {d: x for d, x in need.items() if covers(g, values + [p.box for p in b.held[(d, t)] if p.cov is None], x)}
        if have:
            b.gather(t, have)
        need = {d: x for d, x in need.items() if d not in have}
        if not need:
            return
        first = {}
        for d, x in need.items():
            if x not in first and not self.sent_away(d, t, x):
                first[x] = d
        for x in dict.fromkeys(x for x in need.values() if x not in first):
            live = [d for d in b.devices if not self.sent_away(d, t, x) and any(
                p.cov is not None and intersect(g, p.box, x) and not p.folded for p in b.held[(d, t)])]
            if not live:
                raise Illegal(f"merge: no device can fold {t}{x} (every holder sent a partial of it away)")
            first[x] = live[0]
        self.reduce(t, [(d, x) for x, d in first.items()])
        rest = {d: x for d, x in need.items() if first[x] != d}
        if rest:
            b.gather(t, rest)

    def reduce(self, t, need, pieces=None):
        """for every (dev, box) of `need`: the partial pieces (default: every unfolded one created anywhere) cut to box
        moved to dev and folded there, each contribution once (pieces of equal coverage are replicas: the local one,
        else the nearest); a moved part counts as consumed at its source unless the source folds it"""
        b, g = self.b, self.g
        if pieces is None:
            pieces = [(d, p) for d in b.devices for p in b.held[(d, t)] if p.cov is not None and p.origin]
        sends, folds = [], set()
        for dev, box in need:
            pick = {}
            for src, p in pieces:
                x = intersect(g, p.box, box)
                if x is None or any(intersect(g, f, x) for f in p.folded):
                    continue
                k = (x, frozenset(cov_boxes(p.cov)))
                if k not in pick or self.near(dev, src) < self.near(dev, pick[k][0]):
                    pick[k] = (src, p)
            ks = list(pick)
            if any(intersect(g, x, y) and any(intersect(g, u, v) for u in c for v in c2)
                   for i, (x, c) in enumerate(ks) for y, c2 in ks[i + 1:]):
                raise Illegal(f"merge: partials of {t} with overlapping coverages meet at device {dev}")
            for (x, _), (src, p) in pick.items():
                folds.add((dev, x))
                if src != dev:
                    sends.append((src, dev, x, p))
        if sends:
            step = max([b.floor] + [p.ready for *_, p in sends] + [b.last.get((t, d), -1) + 1 for _, d, _, _ in sends])
            for src, dev, x, p in sends:
                b.move(t, x, src, dev, step, cov=p.cov)
        for dev, x in sorted(folds, key=str):
            self.fold(dev, t, x)
        for src, _, x, p in sends:
            if (src, x) not in folds:
                p.folded.append(x)
                self.sent.append((src, t, x))

    def near(self, dev, d):
        """distance order from dev: fewest differing mesh coordinates, then rank"""
        return sum(x != y for x, y in zip(self.mesh.coords(dev), self.mesh.coords(d))), d

    def sent_away(self, dev, t, box):
        """dev still holds a partial of t intersecting box that it moved to another device to be folded there: plan.py
        folds every partial a device holds, so dev may not fold box"""
        return any(d == dev and u == t and intersect(self.g, x, box) for d, u, x in self.sent)

    def rotate(self, op, t, prefix, need):
        """need[dev] taken from the device that read it in the previous iteration (nearest first), else pulled"""
        b, g, exts = self.b, self.g, self.nests[self.nest_of[op]][1]
        prev, k = list(prefix), len(prefix) - 1
        while k >= 0 and prev[k] == 0:
            prev[k] = exts[k] - 1
            k -= 1
        if k < 0:
            return self.pull(t, need)
        prev[k] -= 1
        prev = tuple(prev)
        rest = {}
        for dev, box in need.items():
            if box is None or b.present(dev, t, box) is not None:
                continue
            srcs = [d for d in b.devices if d != dev and (x := self.need(op, t, d, prev, whole=True)) is not None
                    and covers(g, [x], box) and b.present(d, t, box) is not None]
            if not srcs:
                rest[dev] = box
                continue
            src = min(srcs, key=lambda d: self.near(dev, d))
            b.move(t, box, src, dev, max(b.floor, b.present(src, t, box), b.last.get((t, dev), -1) + 1),
                   via=self.via())
        if rest:
            self.pull(t, rest)

    def fold(self, dev, t, box, kernel=None, at=None):
        """merge the partial pieces of t over box on dev when two or more meet or one is complete"""
        b = self.b
        ps = b.partials(dev, t, box, BIG)
        if len(ps) < 2 and not (ps and b.complete(dev, t, box, BIG)):
            return
        if self.sent_away(dev, t, box):
            raise Illegal(f"merge: device {dev} would fold {t}{box} with a partial of it that it sent away")
        step = max([b.floor] + [p.ready - (1 if p.origin else 0) for p in ps])
        b.merge(dev, t, box, step, kernel=kernel if at == step else self.kid(), same_step=True)

    def home(self, t):
        """dev -> the box of t its first reader needs (the case's output contract for an output)"""
        if t in self.case.outputs:
            return {d: x for d, x in self.case.io(self.mesh.dims)[1][t]}
        op = min(self.readers[t], key=lambda o: (self.nest_of[o], self.ops.index(o)))
        return {d: self.need(op, t, d, ()) for d in self.b.devices}

    # ---- kernels
    def kid(self, it=None):
        """the kernel id of a task of the current nest at iteration `it` (None: a launch of its own)"""
        mode = self.p.kernel.get(self.anchor[self.nest], "op")
        if mode == "nest":
            return f"n{self.nest}"
        if mode == "iter" and it is not None:
            return f"n{self.nest}i{'.'.join(map(str, it))}"
        return None

    def via(self):
        return f"in_kernel:n{self.nest}" if self.p.kernel.get(self.anchor[self.nest], "op") == "nest" else "p2p"

    # ---- execution
    def run(self):
        b, g = self.b, self.g
        self.place_weights()
        for self.nest, (ops, exts) in enumerate(self.nests):
            b.barrier()
            for op in ops:
                for t in dict.fromkeys(g.op_by_name(op).inputs):
                    lvl = self.p.read.get((op, t), self.depth(op))
                    if not 0 <= lvl <= self.depth(op):
                        raise Illegal(f"communicate: read level {lvl} of {t} by {op}")
                    if t in self.made and self.nest_of[self.made[t]] == self.nest and lvl != self.depth(op):
                        raise Illegal(f"communicate: {op} reads {t}, made in its nest, at level {lvl} "
                                      f"(not its depth {self.depth(op)})")
                    if lvl == 0 and self.depth(op):
                        self.pull(t, {d: self.need(op, t, d, ()) for d in b.devices})
            for outer in itertools.product(*(range(n) for n in exts[:1])):
                for op in ops:
                    for it in self.iters(op, outer):
                        self.step(op, it)
        for t, places in self.case.io(self.mesh.dims)[1].items():
            self.pull(t, dict(places))
        return b.plan

    def place_weights(self):
        """every parameter read, and every class G' takes as its resident parameter w (placed as w, held as the
        class): where its readers use it, or block-sharded over all devices along weights[w]"""
        b, g = self.b, self.g
        res = {c: w for c, w in g.extraction.residents.items() if self.choice.get(c) == w}
        for t in dict.fromkeys(t for op in self.ops for t in g.op_by_name(op).inputs
                               if t in self.case.params or t in res):
            w = res.get(t, t)
            axis = self.p.weights.get(w)
            for d in b.devices:
                if axis is not None:
                    n = g.axes[axis].size
                    b.place(w, d, make_box(g, {axis: ((d * n // b.mesh.world, (d + 1) * n // b.mesh.world),)}))
                    continue
                boxes = [x for op in self.readers[t] if (x := self.need(op, t, d, ())) is not None]
                if boxes:
                    b.place(w, d, make_box(g, {a: merge_ivs(iv for x in boxes for iv in ivs(g, x, a))
                                               for a in leaves(g, t)}))

    def step(self, op, it):
        """op's iteration `it` on every device: its reads at this level, the computes, folds, partial moves"""
        b, g, o = self.b, self.g, self.g.op_by_name(op)
        for t in dict.fromkeys(o.inputs):
            lvl = self.p.read.get((op, t), self.depth(op))
            if lvl and all(x == 0 for x in it[lvl:]):
                rot = self.shifted(op, lvl)
                need = {d: self.need(op, t, d, it[:lvl], whole=rot) for d in b.devices}
                if rot:
                    self.rotate(op, t, it[:lvl], need)
                else:
                    self.pull(t, need)
            elif not self.depth(op) and lvl == 0:
                self.pull(t, {d: self.need(op, t, d, ()) for d in b.devices})
        for d in b.devices:
            r = self.region(op, d, it)
            if r is None:
                continue
            step = b.compute(d, op, r, kernel=self.kid(it), fetch=False)
            kern = b.plan.tasks[-1].kernel
            for out, cls in b.written(op):
                box = project(g, o, r, out)
                if b.partials(d, cls, box, BIG):
                    self.fold(d, cls, box, kern, step)
                    self.pending.setdefault((op, cls), set()).add((d, box))
        for out, cls in b.written(op):
            if (op, cls) not in self.p.write:
                continue
            lvl, mode = self.p.write[(op, cls)]
            if not 0 <= lvl <= self.depth(op) or mode not in ("home", "next") or mode == "next" and not lvl:
                raise Illegal(f"communicate: write ({lvl}, {mode}) of {cls} by {op}")
            if not all(x == n - 1 for x, n in zip(it[lvl:], self.nests[self.nest][1][lvl:])):
                continue
            boxes = sorted(self.pending.pop((op, cls), ()), key=str)
            if cls not in self.live:
                continue
            mine = list({id(p): (d, p) for d, box in boxes for p in b.partials(d, cls, box, BIG)}.values())
            if mode == "home":
                self.reduce(cls, list(self.home(cls).items()), mine)
            else:
                self.forward(op, cls, it, lvl, mine)

    def forward(self, op, cls, it, lvl, mine):
        """partial rotation: each partial piece of this iteration moved to the device that computes the same output
        box in the next iteration of level `lvl` (no wrap into the enclosing level)"""
        b, g, exts = self.b, self.g, self.nests[self.nest][1]
        if it[lvl - 1] + 1 >= exts[lvl - 1]:
            return
        nxt = it[:lvl - 1] + (it[lvl - 1] + 1,) + (0,) * (self.depth(op) - lvl)
        o = g.op_by_name(op)
        out = next(x for x, c in b.written(op) if c == cls)
        for dev, p in mine:
            dst = [d for d in b.devices if (r := self.region(op, d, nxt)) is not None
                   and covers(g, [project(g, o, r, out)], p.box)]
            if dst and dev not in dst:
                b.move(cls, p.box, dev, min(dst, key=lambda d: self.near(dev, d)), max(b.floor, p.ready), cov=p.cov,
                       via=self.via())
                p.folded.append(p.box)
                self.sent.append((dev, cls, p.box))
