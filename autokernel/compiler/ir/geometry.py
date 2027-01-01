"""Low-level mechanics for writing instance plans (ir/tasks.py), usable by the catalog and by any IR prototype.

Box algebra over a graph's leaf axes (a canonical Box lists only the axes it restricts), the regions of an even split
of a (composite) axis over a mesh group, and `Builder`: it emits Compute / Move / Merge tasks while tracking what every
device holds, so that a caller states where and when work runs and the Builder derives the data moves:
  gather(t, need)   direct moves of values from the devices that created them (all-gather, all-to-all and permutations
                    are all this one rule, seen from different source and destination layouts)
  reduce(t, need)   moves of partial pieces to the device that needs the values, then one Merge there (reduce-scatter
                    when the needs are disjoint blocks, all-reduce when every device needs the whole block)
  compute(...)      fetches every input it lacks (gather, or reduce when only partials exist), then computes as early as
                    its inputs allow (one block of an op per device and step: a chunked op becomes a time loop)
Explicit move / merge / compute(at=...) are for patterns whose moves are not direct (rings: forwarding, partial passing).
Pieces are named by class (case.class_of of an op's output), as plans name them (NOTES_check.md).  A class G' takes as
its resident parameter (plan.py: TaskGraph.choice) is an input: TaskGraph.inputs names the parameter, pieces and reads the class;
a caller places it by the parameter's name, else it starts where it is read.  Nothing here names an op, an axis or a
parallelism pattern.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field

from autokernel.mesh.ir import Mesh
from autokernel.compiler.topology import WORLD
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.tasks import Box, Compute, Merge, Move, TaskGraph


# ----------------------------------------------------------------------------------------------- boxes

def merge_ivs(ivs):
    out = []
    for lo, hi in sorted((int(lo), int(hi)) for lo, hi in ivs):
        if lo >= hi:
            continue
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return tuple(out)


def ivs(g, box, axis):
    """the intervals of `box` on `axis` (its full range when the box does not restrict it)"""
    r = box.get(axis)
    return r if r is not None else ((0, g.axes[axis].size),)


def make_box(g, ranges):
    """canonical Box: merged intervals; an axis covering its full range is left out"""
    keep = {}
    for a, iv in ranges.items():
        iv = merge_ivs(iv)
        if iv != ((0, g.axes[a].size),):
            keep[a] = iv
    return Box.of(**keep)


def cut_ivs(x, y):
    return merge_ivs((max(a, c), min(b, d)) for a, b in x for c, d in y if max(a, c) < min(b, d))


def intersect(g, x, y):
    """x n y, or None when empty"""
    out = {}
    for a in {a for a, _ in x.ranges} | {a for a, _ in y.ranges}:
        iv = cut_ivs(ivs(g, x, a), ivs(g, y, a))
        if not iv:
            return None
        out[a] = iv
    return make_box(g, out)


def covers(g, boxes, target):
    """the union of `boxes` contains `target` (checked on the atoms of all their interval bounds)"""
    axes = sorted({a for b in (target, *boxes) for a, _ in b.ranges})
    cells = []
    for a in axes:
        tg = ivs(g, target, a)
        cuts = sorted({x for b in (target, *boxes) for iv in ivs(g, b, a) for x in iv})
        cells.append([lo for lo, hi in zip(cuts, cuts[1:]) if any(l <= lo < h for l, h in tg)])
    for point in itertools.product(*cells):
        if not any(all(any(l <= x < h for l, h in ivs(g, b, a)) for a, x in zip(axes, point)) for b in boxes):
            return False
    return True


def project(g, op, region, t):
    """the box of tensor t (its own leaf axes) that op touches over `region` (a box over op.iter_axes)"""
    ren = op.spec.get("rename", {}).get(t, {})
    return make_box(g, {x: ivs(g, region, ren.get(x, x)) for x in leaves(g, t)})


def visible_keys(sp, rows):
    """Union of causal key intervals needed by the given query intervals."""
    offset = sp.get("key_position_start", 0)
    width = sp.get("window_size")
    if width is None:
        return ((0, rows[-1][1] - offset),)
    return merge_ivs((max(0, lo - offset - width + 1), hi - offset) for lo, hi in rows)


def needed(g, op, out, box):
    """Union of visible contributions, including the clipped left boundary of a causal window."""
    sp = op.spec
    if sp.get("causal") and sp.get("key_axis") in op.out_contract(out):
        return make_box(g, {sp["key_axis"]: visible_keys(sp, ivs(g, box, sp["query_axis"]))})
    if sp.get("causal") and sp.get("query_axis") in op.out_contract(out):
        q, k = sp["query_axis"], sp["key_axis"]
        return make_box(g, {q: ((ivs(g, box, k)[0][0], g.axes[q].size),)})
    return Box()


def masked(g, op, region):
    """the op's causal mask removes every contribution of `region`"""
    sp = op.spec
    return bool(sp.get("causal")) and not cut_ivs(ivs(g, region, sp["key_axis"]),
                                                   visible_keys(sp, ivs(g, region, sp["query_axis"])))


def _causal_square(g, op, region):
    """Mask of a live square inside the original causal triangle."""
    rows, cols = (ivs(g, region, op.spec[a]) for a in ("query_axis", "key_axis"))
    if len(rows) == len(cols) == 1 and rows[0][1] - rows[0][0] == cols[0][1] - cols[0][0]:
        if rows == cols:
            return True
        if cols[0][1] <= rows[0][0]:
            return False
    raise ValueError(("unsupported backward attention region", rows, cols))


def cov_boxes(cov):
    """a coverage (None, a Box or a tuple of disjoint Boxes) as a list of Boxes"""
    return [] if cov is None else [cov] if isinstance(cov, Box) else list(cov)


def _axes(cov):
    """the contract axes a coverage restricts"""
    return {a for c in cov_boxes(cov) for a, _ in c.ranges}


def coverage(g, op, out, region):
    """Compute's coverage of output `out`: the region's ranges of out's contract axes, None when it spans them all
    (a mask-complete partial becomes values only through a Merge)"""
    cov = make_box(g, {a: ivs(g, region, a) for a in op.out_contract(out)})
    return cov if cov.ranges else None


def union_cov(g, covs):
    """the union of disjoint coverages: a Box when it is one, else a tuple of Boxes"""
    boxes = [b for c in covs for b in cov_boxes(c)]
    return union_box(g, boxes) or tuple(sorted(boxes, key=lambda b: b.ranges))


def union_box(g, boxes):
    """a Box equal to the union of `boxes` when they differ on at most one axis, else None"""
    axes = {a for b in boxes for a, _ in b.ranges}
    differ = [a for a in axes if len({ivs(g, b, a) for b in boxes}) > 1]
    if len(differ) > 1:
        return None
    out = {a: ivs(g, boxes[0], a) for a in axes}
    for a in differ:
        out[a] = merge_ivs(iv for b in boxes for iv in ivs(g, b, a))
    return make_box(g, out)


# ----------------------------------------------------------------------------------------------- splits
def split(sizes, i, n):
    """block i of n of the composite axis `sizes` ((axis, size), ... major first) as axis -> intervals.  With fewer
    composite indices than n, consecutive blocks repeat an index (the block is replicated on n / N devices)."""
    N = math.prod(s for _, s in sizes)
    if N >= n:
        if N % n:
            raise ValueError(f"{sizes} not divisible into {n} blocks")
        lo, hi = i * N // n, (i + 1) * N // n
    else:
        if n % N:
            raise ValueError(f"{n} blocks do not repeat {sizes} evenly")
        lo = i * N // n
        hi = lo + 1
    digits = []
    for k in range(lo, hi):
        d = []
        for _, s in reversed(sizes):
            d.append(k % s)
            k //= s
        digits.append(tuple(reversed(d)))
    out = {}
    for j, (a, _) in enumerate(sizes):
        vals = sorted({d[j] for d in digits})
        out[a] = ((vals[0], vals[-1] + 1),)
    if math.prod(hi_ - lo_ for iv in out.values() for lo_, hi_ in iv) != hi - lo:
        raise ValueError(f"block {i} of {n} of {sizes} is not a box")
    return out


def block(i, n, size, zigzag=False):
    """intervals of block i of n of an axis of `size`: contiguous, or zigzag (pieces i and 2n-1-i of 2n)"""
    if not zigzag:
        return ((i * size // n, (i + 1) * size // n),)
    c = size // (2 * n)
    return merge_ivs([(i * c, (i + 1) * c), ((2 * n - 1 - i) * c, (2 * n - i) * c)])


def chunk_of(iv, k, c):
    """sub-chunk k of c of every interval of iv"""
    return merge_ivs((lo + k * (hi - lo) // c, lo + (k + 1) * (hi - lo) // c) for lo, hi in iv)


# ----------------------------------------------------------------------------------------------- builder
@dataclass
class _Piece:
    box: Box
    ready: int                  # first step that may read it
    cov: object                 # None: values; a Box or a tuple of disjoint Boxes: a partial
    origin: bool                # created here (compute, merge, input), not received
    folded: list = field(default_factory=list)      # boxes of the merges that folded it


class Builder:
    """Emits a TaskGraph on `mesh` for `case` (common/cases.Case).  Devices are ranks of autokernel.mesh.ir.Mesh."""

    def __init__(self, case, mesh, name, choice):
        self.case, self.g = case, case.g
        self.mesh = Mesh(tuple(mesh))
        self.plan = TaskGraph(case.name, tuple(mesh), name=name, choice=dict(choice))
        self.held = defaultdict(list)          # (dev, tensor) -> [_Piece]
        self.last = {}                         # (op or tensor, dev) -> last step (chunks of one op / stream serialize)
        self.launches = defaultdict(int)
        self.floor = 0
        pick = {**case.choice, **self.plan.choice}
        self.resident = {w: c for c, w in self.g.extraction.residents.items() if pick.get(c) == w}   # param -> class
        inputs, outputs = case.io(mesh)
        for t, places in inputs.items():
            for dev, box in places:
                self.place(t, dev, box)
        self.plan.outputs = {t: list(v) for t, v in outputs.items()}

    @property
    def devices(self):
        return range(self.mesh.world)

    def place(self, t, dev, box):
        """t[box] resident on dev before the plan starts (TaskGraph.inputs; a resident parameter G' takes is held as its
        class, over the class's leaf axes)"""
        box = make_box(self.g, dict(box.ranges))
        self.plan.inputs.setdefault(t, []).append((dev, box))
        self.held[(dev, self.resident.get(t, t))].append(_Piece(box, 0, None, True))

    def written(self, op):
        """(output tensor, class) of every output of op"""
        return [(o, self.case.class_of[o]) for o in self.g.op_by_name(op).outputs]

    def producer(self, t):
        """(op, output tensor) writing class t under G'"""
        op = self.g.op_by_name({**self.case.choice, **self.plan.choice}[t])
        return op, next(o for o in op.outputs if self.case.class_of[o] == t)

    def partials(self, dev, t, box, by, same_step=False):
        """the unfolded partial pieces of t on dev holding all of box, ready by step `by` (same_step: also those dev's
        own tasks of step `by` write, which its later tasks of that step see)"""
        g = self.g
        return [p for p in self.held[(dev, t)] if p.cov is not None and covers(g, [p.box], box)
                and (p.ready <= by or same_step and p.origin and p.ready == by + 1)
                and not any(intersect(g, f, box) for f in p.folded)]

    def kernel(self, dev):
        self.launches[dev] += 1
        return f"k{self.launches[dev]}"

    def barrier(self):
        """nothing emitted later starts before every task emitted so far has finished"""
        self.floor = max((t.step for t in self.plan.tasks), default=-1) + 1

    # ---- what a device holds
    def present(self, dev, t, need, by=None):
        """the earliest step from which dev holds the values t[need] (only pieces ready by `by`), or None"""
        pieces = [p for p in self.held[(dev, t)] if p.cov is None and (by is None or p.ready <= by)
                  and intersect(self.g, p.box, need) is not None]
        for r in sorted({p.ready for p in pieces}):
            if covers(self.g, [p.box for p in pieces if p.ready <= r], need):
                return r
        return None

    def ensure(self, dev, t, need):
        """dev holds the values t[need] (fetched when it lacks them).  -> the step from which it holds them"""
        r = self.present(dev, t, need)
        return r if r is not None else self.fetch(t, {dev: need})[dev]

    def fetch(self, t, need):
        """every dev holds the values t[need[dev]]: those that lack them get them in one collective step -- a gather
        when values cover the needs, else a reduction of the partials.  -> dev -> ready"""
        out = {d: self.present(d, t, b) for d, b in need.items()}
        lack = {d: b for d, b in need.items() if out[d] is None}
        w = next((w for w, c in self.resident.items() if c == t), None)
        if lack and w is not None and not any(self.held[(d, t)] for d in self.devices):
            for d, b in lack.items():           # a resident parameter nobody placed starts where it is read
                self.place(w, d, b)
            return {d: self.present(d, t, b) for d, b in need.items()}
        if lack:
            values = [p.box for d in self.devices for p in self.held[(d, t)] if p.cov is None and p.origin]
            if all(covers(self.g, values + [p.box for p in self.held[(d, t)] if p.cov is None], b)
                   for d, b in lack.items()):
                out.update(self.gather(t, lack))
            else:
                out.update(self.reduce(t, lack))
        return out

    def _sources(self, dst):
        """other devices, nearest first: same host, fewest differing mesh coordinates, then rank"""
        c = self.mesh.coords(dst)
        return sorted((d for d in self.devices if d != dst),
                      key=lambda d: (dst // WORLD != d // WORLD, sum(x != y for x, y in zip(c, self.mesh.coords(d))), d))

    # ---- derived moves
    def gather(self, t, need, via="p2p"):
        """for every dev: the values t[need[dev]] it lacks, moved directly from the devices that created them, all at one
        step (the earliest at which every source holds them, after these streams' previous moves).  -> dev -> ready"""
        g, plan = self.g, {}
        for dev, box in need.items():
            planned, moves = [p.box for p in self.held[(dev, t)] if p.cov is None], []
            for src in self._sources(dev):
                for p in self.held[(src, t)]:
                    cut = intersect(g, p.box, box) if p.cov is None and p.origin else None
                    if cut is not None and not covers(g, planned, cut):
                        moves.append((src, cut, p.ready))
                        planned.append(cut)
            if not covers(g, planned, box):
                raise ValueError(f"{t}{box}: no device holds the values dev {dev} needs")
            plan[dev] = moves
        busy = [self.last.get((t, d), -1) + 1 for d, m in plan.items() if m]
        step = max([self.floor] + busy + [r for m in plan.values() for _, _, r in m])
        for dev, moves in plan.items():
            for src, cut, _ in moves:
                self.plan.tasks.append(Move(t, cut, src, dev, step, via))
                self.held[(dev, t)].append(_Piece(cut, step + 1, None, False))
            if moves:
                self.last[(t, dev)] = step
        return {dev: self.present(dev, t, box) for dev, box in need.items()}

    def reduce(self, t, need):
        """for every dev: the partial pieces of t over need[dev] created on other devices moved to it (one step for all
        devs), then one Merge of everything it holds there (in the step that wrote them when it holds them all).
        -> dev -> ready"""
        g, out, remote = self.g, {}, {}
        for dev, box in need.items():
            parts = [(d, p) for d in self.devices for p in self.held[(d, t)]
                     if p.cov is not None and p.origin and intersect(g, p.box, box) is not None
                     and not any(intersect(g, f, box) for f in p.folded)]
            if not parts or not all(covers(g, [p.box], box) for _, p in parts):
                raise ValueError(f"{t}{box}: no partial pieces holding all of it to reduce for dev {dev}")
            if all(d == dev for d, _ in parts):
                out[dev] = self.merge(dev, t, box, max([self.floor] + [p.ready - 1 for _, p in parts]), same_step=True)
            else:
                remote[dev] = parts
        if remote:
            step = max([self.floor] + [self.last.get((t, d), -1) + 1 for d in remote]
                       + [p.ready for parts in remote.values() for _, p in parts])
            for dev, parts in remote.items():
                for d, p in parts:
                    if d != dev:
                        self.plan.tasks.append(Move(t, need[dev], d, dev, step, "p2p", p.cov))
                        self.held[(dev, t)].append(_Piece(need[dev], step + 1, p.cov, False))
                self.last[(t, dev)] = step
            for dev in remote:
                out[dev] = self.merge(dev, t, need[dev], step + 1)
        return out

    # ---- tasks
    def move(self, t, box, src, dst, step, cov=None, via="p2p"):
        p = [p for p in self.held[(src, t)] if p.cov == cov and p.ready <= step and intersect(self.g, p.box, box)]
        if cov is not None and not any(covers(self.g, [q.box], box) for q in p):
            raise ValueError(f"move {t}{box} {src}->{dst}: no partial piece with coverage {cov} holds it")
        if not covers(self.g, [q.box for q in p], box):
            raise ValueError(f"move {t}{box} {src}->{dst} at {step}: the source does not hold it")
        self.plan.tasks.append(Move(t, box, src, dst, step, via, cov))
        self.held[(dst, t)].append(_Piece(box, step + 1, cov, False))
        self.last[(t, dst)] = max(step, self.last.get((t, dst), -1))

    def complete(self, dev, t, box, step, same_step=False):
        """the partial pieces of t over box on dev (ready by step) hold every contribution the mask keeps"""
        op, out = self.producer(t)
        covs = [b for p in self.partials(dev, t, box, step, same_step) for b in cov_boxes(p.cov)]
        return bool(covs) and covers(self.g, covs, needed(self.g, op, out, box))

    def merge(self, dev, t, box, step, kernel=None, same_step=False):
        """fold every unfolded partial piece of t on dev holding all of box (ready by step; same_step: or written by
        dev's earlier tasks of `step`) into one piece (a single piece only to make a mask-complete partial values).
        -> the step the result is ready"""
        g = self.g
        pieces = self.partials(dev, t, box, step, same_step)
        complete = self.complete(dev, t, box, step, same_step)
        if len(pieces) < 2 and not complete:
            raise ValueError(f"merge {t}{box} on {dev} at {step}: {len(pieces)} partial piece(s)")
        cov = None if complete else union_cov(g, [p.cov for p in pieces])
        for p in pieces:
            p.folded.append(box)
        self.plan.tasks.append(Merge(dev, t, box, step, kernel or self.kernel(dev)))
        self.held[(dev, t)].append(_Piece(box, step + 1, cov, True))
        return step + 1

    def compute(self, dev, op, region, at=None, kernel=None, fetch=True):
        """op over `region` (axis -> intervals, or a Box) on dev; inputs it lacks are fetched first when `fetch`; the
        step is `at` or the earliest one its inputs and the op's previous block on dev allow.  -> step"""
        g = self.g
        o = g.op_by_name(op)
        region = region if isinstance(region, Box) else make_box(g, region)
        ready = self.floor
        for t in dict.fromkeys(o.inputs):
            need = project(g, o, region, t)
            r = self.ensure(dev, t, need) if fetch else self.present(dev, t, need, by=at)
            if r is None:
                raise ValueError(f"{op} on {dev} at {at}: {t}{need} not present")
            ready = max(ready, r)
        step = max(ready, self.last.get((op, dev), -1) + 1) if at is None else at
        if step < ready:
            raise ValueError(f"{op} on {dev} at {step}: inputs ready only at {ready}")
        self.plan.tasks.append(Compute(dev, op, region, step, kernel or self.kernel(dev)))
        self.last[(op, dev)] = step
        for out, cls in self.written(op):
            self.held[(dev, cls)].append(_Piece(project(g, o, region, out), step + 1, coverage(g, o, out, region),
                                                True))
        return step
