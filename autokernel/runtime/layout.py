"""Replay task dependencies and allocate tensor tiles without launching GPU work."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field

import torch

from autokernel.compiler.ir.geometry import (cov_boxes, coverage, covers, intersect, ivs, make_box,
                                             merge_ivs, needed, project, union_cov)
from autokernel.compiler.ir.tasks import Compute, Merge, Move, leaves
from autokernel.compiler.topology import WORLD

ALIGN = 256


# ----------------------------------------------------------------------------------------------- the replay
@dataclass(eq=False)
class Piece:
    dev: int
    tensor: str
    box: object
    cov: frozenset | None             # None: values
    maker: int | None                 # task index (None: a plan input)
    received: bool = False
    folded: list = field(default_factory=list)
    buf: list | None = None           # partials: [Tile] of its state fields; a merge result: its accumulator's


def _canon(g, cov):
    return None if cov is None else frozenset(make_box(g, dict(b.ranges)) for b in cov_boxes(cov))


class Replay:
    """the plan's step semantics (common/plan.py; the rules of cost._Run.replay): the pieces every task reads and writes.
    reads[i] = [(piece, box)], writes[i] = [piece] (a compute's in op.outputs order)"""

    def __init__(self, case, plan):
        self.case, self.g, self.plan = case, case.g, plan
        g = self.g
        self.choice = {**case.choice, **plan.choice}
        self.resident = {w: c for c, w in g.extraction.residents.items() if self.choice.get(c) == w}
        self.held = defaultdict(list)
        self.reads, self.writes = defaultdict(list), defaultdict(list)
        for t, places in plan.inputs.items():
            tt = self.resident.get(t, t)
            for dev, box in places:
                self.held[(dev, tt)].append(Piece(dev, tt, make_box(g, dict(box.ranges)), None, None))
        by = defaultdict(list)
        for i, t in enumerate(plan.tasks):
            by[t.step].append(i)
        for s in sorted(by):
            arriving = [self.move(i) for i in by[s] if isinstance(plan.tasks[i], Move)]
            for i in by[s]:
                if isinstance(plan.tasks[i], Compute):
                    self.compute(i)
                elif isinstance(plan.tasks[i], Merge):
                    self.merge(i)
            for p in arriving:
                self.held[(p.dev, p.tensor)].append(p)

    def producer(self, t):
        op = self.g.op_by_name(self.choice[t])
        return op, next(o for o in op.outputs if self.case.class_of[o] == t)

    def values(self, dev, t, box):
        got = [p for p in self.held[(dev, t)] if p.cov is None and intersect(self.g, p.box, box) is not None]
        if not covers(self.g, [p.box for p in got], box):
            raise ValueError(f"{t}{box} not held as values on {dev}")
        return got

    def compute(self, i):
        g, c = self.g, self.plan.tasks[i]
        op = g.op_by_name(c.op)
        for t in dict.fromkeys(op.inputs):
            need = project(g, op, c.region, t)
            self.reads[i] += [(p, need) for p in self.values(c.dev, t, need)]
        for out in op.outputs:
            p = Piece(c.dev, self.case.class_of[out], project(g, op, c.region, out),
                      _canon(g, coverage(g, op, out, c.region)), i)
            self.held[(c.dev, p.tensor)].append(p)
            self.writes[i].append(p)

    def move(self, i):
        g, mv = self.g, self.plan.tasks[i]
        box, cov = make_box(g, dict(mv.box.ranges)), _canon(g, mv.coverage)
        if cov is None:
            got = self.values(mv.src, mv.tensor, box)
        else:
            got = [p for p in self.held[(mv.src, mv.tensor)] if p.cov == cov and covers(g, [p.box], box)][:1]
            if not got:
                raise ValueError(f"task {i}: partial {mv.tensor}{box} not on {mv.src}")
        self.reads[i] += [(p, box) for p in got]
        p = Piece(mv.dst, mv.tensor, box, cov, i, received=True)
        self.writes[i].append(p)
        return p

    def merge(self, i):
        g, mg = self.g, self.plan.tasks[i]
        box = make_box(g, dict(mg.box.ranges))
        parts = [p for p in self.held[(mg.dev, mg.tensor)] if p.cov is not None and covers(g, [p.box], box)
                 and not any(intersect(g, f, box) for f in p.folded)]
        if not parts:
            raise ValueError(f"task {i}: no partials of {mg.tensor}{box} on {mg.dev}")
        for p in parts:
            p.folded.append(box)
        self.reads[i] += [(p, box) for p in parts]
        op, out = self.producer(mg.tensor)
        covs = [b for p in parts for b in p.cov]
        cov = None if covers(g, covs, needed(g, op, out, box)) else _canon(g, union_cov(g, covs))
        p = Piece(mg.dev, mg.tensor, box, cov, i)
        self.held[(mg.dev, mg.tensor)].append(p)
        self.writes[i].append(p)

    def base(self, i):
        """the accumulator of merge i: its first own piece (cost._Run.merge), else the first piece"""
        parts = [p for p, _ in self.reads[i]]
        return next((p for p in parts if not p.received), parts[0])


# ----------------------------------------------------------------------------------------------- buffers
def axis_map(src, dst, iv):
    """[(src position, dst position, length)] of the global intervals iv on one axis, held by two buffers whose physical
    orders of that axis are the atom lists src and dst; consecutive pieces continuing on both sides merge"""
    cuts = sorted({v for at in (src, dst) for lo, hi in at for v in (lo, hi)} | {v for lo, hi in iv for v in (lo, hi)})

    def pos(atoms, x):
        off = 0
        for lo, hi in atoms:
            if lo <= x < hi:
                return off + x - lo
            off += hi - lo
        raise KeyError(x)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if any(lo <= a and b <= hi for lo, hi in iv):
            ps, pd = pos(src, a), pos(dst, a)
            if out and out[-1][0] + out[-1][2] == ps and out[-1][1] + out[-1][2] == pd:
                out[-1] = (out[-1][0], out[-1][1], out[-1][2] + b - a)
            else:
                out.append((ps, pd, b - a))
    return out


@dataclass
class Tile:
    """a dense buffer of one tensor on one device: per leaf axis (storage order) its atoms in physical order"""
    tensor: str
    axes: tuple
    atoms: tuple
    dtype: torch.dtype
    offset: int = 0

    @property
    def shape(self):
        return tuple(sum(hi - lo for lo, hi in a) for a in self.atoms)

    @property
    def nbytes(self):
        return math.prod(self.shape) * torch.tensor([], dtype=self.dtype).element_size()

    def holds(self, g, box):
        return all(covers(g, [make_box(g, {x: merge_ivs(a)})], make_box(g, {x: ivs(g, box, x)}))
                   for x, a in zip(self.axes, self.atoms))


def _order_atoms(n, accesses):
    """an order of n atoms (sorted intervals) keeping the most accesses (atom index sets) contiguous and increasing;
    exhaustive for up to 7 atoms, else sorted"""
    if n > 7:
        return list(range(n))
    best, score = list(range(n)), -1
    for perm in itertools.permutations(range(n)):
        at = {a: k for k, a in enumerate(perm)}
        ok = sum(1 for acc in accesses if [at[a] for a in sorted(acc)] == list(range(at[min(acc)], at[min(acc)] + len(acc))))
        if ok > score:
            best, score = list(perm), ok
    return best


class Layout:
    """every device's value tiles and partial buffers (the same on every rank), with their arena offsets"""

    def __init__(self, case, plan, rp, dtypes, internal=frozenset()):
        """internal: ids of the group-internal pieces of fused nodes (Executor.fused_groups), given no tile"""
        self.g, g = case.g, case.g
        acc = defaultdict(list)            # (dev, tensor) -> [(box, timed)]
        for t, places in plan.inputs.items():
            for dev, box in places:
                acc[(dev, rp.resident.get(t, t))].append((make_box(g, dict(box.ranges)), False))
        for i in range(len(plan.tasks)):
            for p, box in rp.reads[i]:
                if p.cov is None and id(p) not in internal:
                    acc[(p.dev, p.tensor)].append((box, True))
            for p in rp.writes[i]:
                if p.cov is None and id(p) not in internal:
                    acc[(p.dev, p.tensor)].append((p.box, True))
        for t, places in plan.outputs.items():
            for dev, box in places:
                acc[(dev, t)].append((make_box(g, dict(box.ranges)), False))
        self.tiles = defaultdict(list)
        dense = case.params if case.paired and g.mesh.world > WORLD else ()
        for (dev, t), lst in acc.items():
            # tiles from the timed accesses grouped by overlap; an untimed box (input placement, output check) joins the
            # grouping only when the timed tiles do not cover it, else it is split across them
            timed = [b for b, tm in lst if tm]
            def envelope(group):
                return make_box(g, {x: merge_ivs(iv for b in group for iv in ivs(g, b, x)) for x in leaves(g, t)})
            covered = [envelope(grp) for grp in self._groups(timed)]
            extra = [b for b, tm in lst if not tm and not covers(g, covered, b)]
            # Keep one base for the permanent shard. Stack allocates the actual
            # owned box and builds phase receivers from the projected reads.
            groups = [timed + extra] if t in dense else self._groups(timed + extra)
            # A multidimensional hull may include corners outside every original access. Keep storage unambiguous.
            while len(groups) > 1:
                bounds = [envelope(group) for group in groups]
                merged = self._groups(bounds)
                if len(merged) == len(groups):
                    break
                owners = {id(box): group for box, group in zip(bounds, groups)}
                groups = [[b for box in component for b in owners[id(box)]] for component in merged]
            for grp in groups:
                atoms = []
                for x in leaves(g, t):
                    hull = merge_ivs(iv for box in grp for iv in ivs(g, box, x))
                    pts = sorted({v for box in grp for iv in ivs(g, box, x) for v in iv})
                    cut = [(a, b) for a, b in zip(pts, pts[1:]) if any(lo <= a and b <= hi for lo, hi in hull)]
                    acc_sets = [frozenset(k for k, (a, b) in enumerate(cut) if any(lo <= a and b <= hi
                                                                              for lo, hi in ivs(g, box, x)))
                                for box in grp if box in timed]
                    seq = []
                    for k in _order_atoms(len(cut), acc_sets):
                        a, b = cut[k]
                        if seq and seq[-1][1] == a:
                            seq[-1] = (seq[-1][0], b)
                        else:
                            seq.append((a, b))
                    atoms.append(tuple(seq))
                self.tiles[(dev, t)].append(Tile(t, leaves(g, t), tuple(atoms), dtypes[t]))
        self.size = defaultdict(int)
        for key in sorted(self.tiles):
            for tl in self.tiles[key]:
                tl.offset = self.alloc(key[0], tl.nbytes)

    def _groups(self, boxes):
        """the boxes grouped by overlap (connected components)"""
        parent = list(range(len(boxes)))

        def find(x):
            while parent[x] != x:
                x = parent[x]
            return x
        for a in range(len(boxes)):
            for b in range(a):
                if intersect(self.g, boxes[a], boxes[b]) is not None:
                    parent[find(a)] = find(b)
        groups = defaultdict(list)
        for a in range(len(boxes)):
            groups[find(a)].append(boxes[a])
        return list(groups.values())

    def alloc(self, dev, n):
        off = self.size[dev]
        self.size[dev] += -(-n // ALIGN) * ALIGN
        return off

    def tile(self, dev, t, box):
        hit = [tl for tl in self.tiles[(dev, t)] if tl.holds(self.g, box)]
        if len(hit) != 1:
            raise KeyError(f"{t}{box}: {len(hit)} tiles of device {dev} hold it")
        return hit[0]

    def meeting(self, dev, t, box):
        """[(tile, the part of box it holds)] over the tiles of (dev, t) that box meets (untimed placements / checks)"""
        g, out = self.g, []
        for tl in self.tiles[(dev, t)]:
            part = intersect(g, box, make_box(g, {x: merge_ivs(a) for x, a in zip(tl.axes, tl.atoms)}))
            if part is not None:
                out.append((tl, part))
        if not covers(g, [p for _, p in out], box):
            raise KeyError(f"{t}{box}: the tiles of device {dev} do not hold it")
        return out

    def state(self, piece, fields):
        """dense buffers of a partial piece's state fields [(tensor, dtype)] over its box, adjacent in the arena"""
        out = []
        for t, dt in fields:
            tl = Tile(t, leaves(self.g, t), tuple(ivs(self.g, piece.box, x) for x in leaves(self.g, t)), dt)
            tl.offset = self.alloc(piece.dev, tl.nbytes)
            out.append(tl)
        return out
