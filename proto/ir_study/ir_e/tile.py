"""IR E, the term language: tile programs over named axes, mesh atoms and time levels, and the lowering of an extracted
term (one node per needed e-class) to common.plan.Plan.  Design, semantics and bounds: NOTES.md sections 1-3.

Placement of a block: every axis of an op (or tensor) is split by a chain of parts, major first; a part is bound to
mesh atoms ('m': the block digit is the atoms' coordinate), to a time level ('t': the digit is the step, or the shift
atoms' coordinate minus the step modulo the size -- a rotation), or local ('l': every digit).  The mesh atoms are the
binary digits of the device rank, most significant first; a mesh dim of size 2^k owns k consecutive atoms, so a part
over a sub-run of a dim's atoms splits that dim (Mercury's H01 x KV0).

Nodes and the classes they denote (a class = what every device holds, per step of its time levels):
  leaf     a boundary input or parameter at its initial placement (a class G' takes as a resident parameter too)
  op       an op over the blocks of a Tiling: one Compute per device and step, fully masked blocks skipped
  out      the stream of one output of an op node (values, or partials where a contract axis is split or clipped)
  collect  stream -> value: 'local' folds on the device what it can; 'reduce' moves, after every step, the partial
           sub-boxes the holders of a target placement need and folds them there; 'chain' passes the partial along the
           shift atoms of a time level to the next device visiting the same block, which folds it with its own
  fetch    every device gets the values it needs, per step: direct moves of values, or of partials and a fold
           (builders.Builder.fetch derives them)
  hold     nothing moves: the device already holds what it needs
  rotate   the block a device needs at a step arrives from its predecessor along the shift atoms, which used it one
           step earlier on the level
Reading a value class (collect, leaf, fetch to a value) waits until it is complete (materialized); reading the
producer's stream (out) directly is a shared time loop.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from proto.ir_study.common.builders import (Builder, block, coverage, covers, intersect, ivs, make_box, masked,
                                            merge_ivs, project)
from proto.ir_study.common.cases import leaves

BIG = 10 ** 9


# ----------------------------------------------------------------------------------------------- mesh atoms
def atoms(mesh):
    """the dim of every binary atom of the mesh, most significant first (mesh sizes are powers of two)"""
    out = []
    for u, n in mesh:
        k = n.bit_length() - 1
        if n != 1 << k:
            raise ValueError(f"mesh dim {u} of size {n} is not a power of two")
        out += [u] * k
    return tuple(out)


def coord(nbits, d, sel):
    """device d's coordinate on the atoms `sel` (most significant first)"""
    x = 0
    for k in sel:
        x = 2 * x + (d >> (nbits - 1 - k) & 1)
    return x


def step_along(nbits, d, sel, delta):
    """the device whose coordinate on `sel` is d's plus delta (modulo), every other atom equal"""
    c = (coord(nbits, d, sel) + delta) % (1 << len(sel))
    for i, k in enumerate(sel):
        bit = 1 << (nbits - 1 - k)
        d = d | bit if c >> (len(sel) - 1 - i) & 1 else d & ~bit
    return d


# ----------------------------------------------------------------------------------------------- tilings
@dataclass(frozen=True)
class Part:
    kind: str                   # "m" | "t" | "l"
    size: int
    atoms: tuple = ()           # m: the atoms bound; t: the shift atoms (empty: an unshifted chunk loop)
    level: int = 0              # t: time level, 0 outermost


def m(*ats):
    return Part("m", 1 << len(ats), tuple(ats))


def t(size, level=0, shift=()):
    return Part("t", size, tuple(shift), level)


def loc(size):
    return Part("l", size)


@dataclass(frozen=True)
class Tiling:
    chains: tuple = ()          # ((axis, (Part, ...), zigzag), ...) sorted by axis; an axis absent is whole

    @staticmethod
    def of(zigzag=(), **chains):
        return Tiling(tuple(sorted((a, tuple(ps), a in zigzag) for a, ps in chains.items() if ps)))

    def chain(self, axis):
        return next((ps for a, ps, _ in self.chains if a == axis), ())

    def levels(self):
        lv = {p.level: p.size for _, ps, _ in self.chains for p in ps if p.kind == "t"}
        if sorted(lv) != list(range(len(lv))):
            raise ValueError(f"time levels {sorted(lv)} are not 0..{len(lv) - 1}")
        return tuple(lv[k] for k in range(len(lv)))

    def ranges(self, g, d, tau, nbits):
        """axis -> intervals of the block device d covers at step tau"""
        out = {}
        for axis, parts, zz in self.chains:
            digits = []
            for p in parts:
                if p.kind == "m":
                    digits.append((coord(nbits, d, p.atoms),))
                elif p.kind == "t":
                    x = tau[p.level]
                    digits.append(((coord(nbits, d, p.atoms) - x) % p.size,) if p.atoms else (x,))
                else:
                    digits.append(range(p.size))
            sizes = [p.size for p in parts]
            n = math.prod(sizes)
            idx = [sum(x * math.prod(sizes[i + 1:]) for i, x in enumerate(c)) for c in itertools.product(*digits)]
            out[axis] = merge_ivs(iv for i in idx for iv in _block(g, axis, i, n, zz))
        return out

    def box(self, g, d, nbits, tau=()):
        return make_box(g, self.ranges(g, d, tau, nbits))


def _block(g, axis, i, n, zz):
    """block i of n of an axis; a direct sum (Axis.sum_of) is cut component by component: block i of every component
    (NOTES.md section 11.2: the extension for packed projections)"""
    ax = g.axes[axis]
    if not ax.sum_of:
        return block(i, n, ax.size, zz)
    out, off = [], 0
    for c in ax.sum_of:
        out += [(off + lo, off + hi) for lo, hi in block(i, n, g.axes[c].size, zz)]
        off += g.axes[c].size
    return out


def steps_of(levels):
    return list(itertools.product(*(range(c) for c in levels)))


def region(g, op, tiling, d, tau, nbits):
    """the op's block on d at tau: the tiling's ranges; a causal op whose key axis is whole computes only the keys its
    queries' mask keeps (builders.needed)"""
    r = tiling.ranges(g, d, tau, nbits)
    sp = op.spec
    key, q = sp.get("key_axis"), sp.get("query_axis")
    if sp.get("causal") and key in op.contract_axes and key not in r:
        r[key] = ((0, ivs(g, make_box(g, r), q)[-1][1]),)
    return make_box(g, r)


# ----------------------------------------------------------------------------------------------- nodes
@dataclass(frozen=True)
class Choice:
    """an op node of the e-graph and the collect node of its outputs"""
    tiling: Tiling
    collect: tuple = ("local",)    # ("local",) | ("reduce", target Tiling over the output) | ("chain", level, atoms)
    kernel: bool = False           # one launch per device for all its steps and folds (state carried in the kernel)


@dataclass(eq=False)
class Node:
    kind: str                       # leaf | op | out | collect | fetch | hold | rotate
    tensor: str | None
    levels: tuple
    table: dict                     # (tau, dev) -> Box, or None (op: a fully masked block; reads: nothing needed)
    kids: tuple = ()
    arg: object = None              # op: (op name, Choice); out: the op's output; collect: mode;
                                    # rotate: (level, atoms); leaf: the parameter placed (None: a boundary input)
    partial: bool = False           # out / collect: holds partial pieces


@dataclass
class Term:
    """an extracted term: one root node per case output, the G' choice, the mesh"""
    case: object
    mesh: tuple
    roots: list
    choice: dict
    name: str = ""
    weights: dict = field(default_factory=dict)     # param -> its initial placement (Tiling) where one was given

    def nodes(self):
        """every node once, children first"""
        seen, order = set(), []

        def visit(n):
            if id(n) not in seen:
                seen.add(id(n))
                for k in n.kids:
                    visit(k)
                order.append(n)
        for r in self.roots:
            visit(r)
        return order


def computed(case, choice):
    """the ops G' computes for the case outputs, in case order"""
    need, keep = list(case.outputs), set()
    while need:
        n = choice.get(need.pop())
        if n in case.ops and n not in keep:
            keep.add(n)
            need.extend(case.g.op_by_name(n).inputs)
    return [o for o in case.ops if o in keep]


def _union(g, boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    axes = {a for b in boxes for a, _ in b.ranges}
    return make_box(g, {a: merge_ivs(iv for b in boxes for iv in ivs(g, b, a)) for a in axes})


def program(case, mesh, choose, weights=None, choice=None, supply=None, name=""):
    """the extracted term of a program.  choose: op -> Choice for every computed op; weights: param (or a class G' takes
    as a resident parameter) -> Tiling over its leaf axes (default: the union of the blocks its readers use); supply:
    (op, input) -> 'value' | 'rotate' | 'resident' overriding the default supply of an input: the producer's stream
    when the reader has its time levels (shared loop), else the value -- held when it covers the need, fetched
    otherwise"""
    g, nbits, W = case.g, len(atoms(mesh)), math.prod(n for _, n in mesh)
    choice = {**case.choice, **(choice or {})}
    supply = supply or {}
    ops = computed(case, choice)
    regions, skip = {}, {}
    for o in ops:
        op, T = g.op_by_name(o), choose[o].tiling
        regions[o] = {(tau, d): region(g, op, T, d, tau, nbits) for tau in steps_of(T.levels()) for d in range(W)}
        skip[o] = {k for k, rg in regions[o].items() if masked(g, op, rg)}
    values, streams = {}, {}
    inputs, contract = case.io(mesh)
    for x, places in inputs.items():
        values[x] = Node("leaf", x, (), {((), d): b for d, b in places})
    static = {w: w for w in case.params} | {c: w for c, w in choice.items() if w in case.params}
    for w, param in static.items():         # parameters, and the classes G' takes as resident parameters
        need = {}
        for o in ops:
            op = g.op_by_name(o)
            if w in op.inputs:
                for (tau, d), rg in regions[o].items():
                    if (tau, d) not in skip[o]:
                        need.setdefault(d, []).append(project(g, op, rg, w))
        if need:
            pl = (weights or {}).get(w)
            values[w] = Node("leaf", w, (), {((), d): pl.box(g, d, nbits) if pl else _union(g, bs)
                                             for d, bs in need.items()}, arg=param)

    def provide(x, need, levels, mode, shift=None):
        p = streams.get(x)
        if mode == "rotate":            # the first step's blocks are fetched (a value) when not already held there
            v, first = values[x], {((), d): b for (tau, d), b in need.items() if not any(tau)}
            if v.partial or not all(((), d) in v.table and covers(g, [v.table[((), d)]], b)
                                    for (_, d), b in first.items()):
                v = Node("fetch", x, (), first, (v,))
            return Node("rotate", x, levels, need, (v,), shift)
        if mode is None and p is not None and p.levels == levels:
            if p.table == need and not p.partial:
                return p
            return Node("fetch", x, levels, need, (p,))
        v = values[x]
        if mode == "resident" and levels:
            per = {((), d): _union(g, [b for (tau, dd), b in need.items() if dd == d]) for d in range(W)}
            v = Node("fetch", x, (), {k: b for k, b in per.items() if b is not None}, (v,))
            return Node("hold", x, levels, need, (v,))
        if not v.partial and all(b is None or ((), d) in v.table and covers(g, [v.table[((), d)]], b)
                                 for (_, d), b in need.items()):
            return Node("hold", x, levels, need, (v,))
        return Node("fetch", x, levels, need, (v,))

    for o in ops:
        op, ch = g.op_by_name(o), choose[o]
        levels = ch.tiling.levels()
        kids = []
        for x in dict.fromkeys(op.inputs):
            mode = supply.get((o, x))
            need = {k: (None if k in skip[o] and mode != "rotate" else project(g, op, rg, x))
                    for k, rg in regions[o].items()}
            kids.append(provide(x, need, levels, mode, _shift_of(g, ch.tiling, op, x) if mode == "rotate" else None))
        node = Node("op", None, levels, {k: (None if k in skip[o] else rg) for k, rg in regions[o].items()},
                    tuple(kids), (o, ch))
        for y in op.outputs:
            c = case.class_of[y]
            st = Node("out", c, levels, {k: (None if k in skip[o] else project(g, op, rg, y))
                                         for k, rg in regions[o].items()}, (node,), y,
                      any(_split(g, op, y, rg) for k, rg in regions[o].items() if k not in skip[o]))
            streams[c] = st
            values[c] = _collect(g, op, y, st, ch, W, nbits)
    roots = [provide(x, {((), d): b for d, b in contract[x]}, (), "value") for x in case.outputs]
    return Term(case, tuple(mesh), roots, {c: n for c, n in choice.items()
                                           if len(case.alternatives.get(c, ())) > 1 or n not in case.ops},
                name, dict(weights or {}))


def _shift_of(g, T, op, x):
    """(level, shift atoms) of the rotation input x rides: the shifted time part on an axis x is read over"""
    ren = op.spec.get("rename", {}).get(x, {})
    reads = {ren.get(a, a) for a in leaves(g, x)}
    for a, ps, _ in T.chains:
        for p in ps:
            if a in reads and p.kind == "t" and p.atoms:
                return p.level, p.atoms
    raise ValueError(f"{x}: no shifted time part over an axis it is read over")


def _split(g, op, y, rg):
    """op output y over region rg is partial (a contract axis of y not whole)"""
    return any(ivs(g, rg, a) != ((0, g.axes[a].size),) for a in op.out_contract(y))


def _collect(g, op, y, st, ch, W, nbits):
    """the value class of op output y after its collect: where its pieces end (static view)"""
    mode = ch.collect
    if mode[0] == "reduce":
        held = {d: mode[1].box(g, d, nbits) for d in range(W)}
    elif mode[0] == "chain":
        _, level, ats = mode
        n = 1 << len(ats)
        by = {}
        for (tau, d), b in st.table.items():
            if b is not None:
                by.setdefault(step_along(nbits, d, ats, n - 1 - tau[level]), []).append(b)
        held = {d: _union(g, bs) for d, bs in by.items()}
    else:
        held = {d: _union(g, [b for (tau, dd), b in st.table.items() if dd == d]) for d in range(W)}
    partial = mode[0] == "local" and any(p.kind == "m" for a, ps, _ in ch.tiling.chains if a in op.out_contract(y)
                                         for p in ps)
    return Node("collect", st.tensor, (), {((), d): b for d, b in held.items() if b is not None}, (st,), mode, partial)


# ----------------------------------------------------------------------------------------------- lowering
class Lowering:
    """emits the extracted term's tasks through builders.Builder: every Compute at the earliest step its inputs allow,
    fetch nodes' moves derived by Builder.fetch, rotations and collects emitted step by step inside their op's loop"""

    def __init__(self, term):
        self.term, self.case, self.g = term, term.case, term.case.g
        self.b = Builder(term.case, term.mesh, term.name, term.choice)
        self.W = self.b.mesh.world
        self.nbits = len(atoms(term.mesh))
        self.done = {}              # id(node) -> {dev: step from which the node's class is complete there}
        self.steps = {}             # id(op node) -> {(tau, dev): compute step}
        self.kern = {}              # id(op node) -> {dev: kernel id}
        self.collects = {}          # id(op node) -> its collect nodes in the term
        for x in term.nodes():
            if x.kind == "collect":
                self.collects.setdefault(id(x.kids[0].kids[0]), []).append(x)

    def run(self):
        for n in self.term.nodes():
            getattr(self, "_" + n.kind)(n)
        return self.b.plan

    def _leaf(self, n):
        if n.arg is not None:               # a parameter (held as its class when G' takes it as a resident)
            for (_, d), box in n.table.items():
                self.b.place(n.arg, d, box)
        self.done[id(n)] = {d: 0 for d in range(self.W)}

    def _complete(self, src, dev=None):
        """reading a value class waits for it to be complete (on dev, or everywhere); a stream does not wait"""
        f = self.done.get(id(src), {})
        if src.kind == "out" or not f:
            return 0
        return f.get(dev, 0) if dev is not None else max(f.values())

    def _fetch(self, n):
        src, = n.kids
        old, ready = self.b.floor, {}
        self.b.floor = max(old, self._complete(src))
        for tau in steps_of(n.levels):
            need = {d: n.table[(tau, d)] for d in range(self.W) if n.table.get((tau, d)) is not None}
            # an untimed fetch is one collective for all devices (Builder.fetch); inside a time loop the devices are
            # served in rank order, a later one copying values an earlier one folded (the catalog's Domino)
            for part in ([need] if not n.levels else [{d: b} for d, b in need.items()]):
                for d, r in self.b.fetch(n.tensor, part).items():
                    ready[d] = max(ready.get(d, 0), r)
        self.b.floor = old
        self.done[id(n)] = ready

    def _hold(self, n):
        src, = n.kids
        self.done[id(n)] = {d: self._complete(src, d) for d in range(self.W)}

    def _rotate(self, n):
        self.done[id(n)] = {}       # emitted by the op node that reads it, paced by its loop

    def _out(self, n):
        self.done[id(n)] = {}

    def _op(self, n):
        g, b = self.g, self.b
        name, ch = n.arg
        op = g.op_by_name(name)
        steps = steps_of(n.levels)
        if ch.kernel:
            self.kern[id(n)] = {d: b.kernel(d) for d in range(self.W)}
        kern = self.kern.get(id(n), {})
        floor = {d: max([0] + [self.done[id(k)][d] for k in n.kids if k.kind == "hold"]) for d in range(self.W)}
        rot = [k for k in n.kids if k.kind == "rotate"]
        x = 0
        if rot:                     # the loop starts when every device holds its first step's inputs
            x = max([floor[d] for d in range(self.W)] + [self._present(d, k.tensor, k.table[(steps[0], d)])
                                                         for k in n.kids for d in range(self.W)
                                                         if k.table.get((steps[0], d)) is not None])
        mine = self.steps.setdefault(id(n), {})
        for i, tau in enumerate(steps):
            for k in rot:
                self._forward(k, tau, x, steps, kern)
            for d in range(self.W):
                rg = n.table[(tau, d)]
                if rg is None:
                    continue
                ready = max([floor[d], x + i if rot else 0]
                            + [self._present(d, t, project(g, op, rg, t)) for t in dict.fromkeys(op.inputs)])
                at = max(ready, b.last.get((name, d), -1) + 1)
                mine[(tau, d)] = b.compute(d, name, rg, at=at, kernel=kern.get(d), fetch=False)
            for cn in self.collects.get(id(n), ()):   # folds and partial moves of this step, before the next one
                getattr(self, "_c_" + cn.arg[0])(cn, cn.kids[0], n, tau)

    def _present(self, d, t, box):
        r = self.b.present(d, t, box)
        if r is None:
            raise ValueError(f"device {d} does not hold {t}{box}")
        return r

    def _forward(self, k, tau, x, steps, kern):
        level, ats = k.arg
        if tau[level] == 0:
            return
        prev = tuple(v - (j == level) for j, v in enumerate(tau))
        for d in range(self.W):
            box = k.table[(tau, d)]
            src = step_along(self.nbits, d, ats, -1)
            if not covers(self.g, [k.table[(prev, src)]], box):
                raise ValueError(f"rotate {k.tensor}: {d} needs {box} at {tau}, which {src} did not hold at {prev}")
            at = max(x + steps.index(prev), self._present(src, k.tensor, box))
            self.b.move(k.tensor, box, src, d, at, via=f"in_kernel:{kern[src]}" if kern else "p2p")

    def _collect(self, n):
        self.done.setdefault(id(n), {})     # emitted step by step by its op's loop (_op)

    def _record(self, n, d, step):
        f = self.done.setdefault(id(n), {})
        f[d] = max(f.get(d, 0), step)

    def _fold(self, d, t, box, step, kern):
        """fold the unfolded partials of t over box on d (ready by step) when two or more, or complete"""
        if len(self.b.partials(d, t, box, step)) > 1 or self.b.complete(d, t, box, step):
            return self.b.merge(d, t, box, step, kernel=kern.get(d))
        return None

    def _c_local(self, n, st, opn, tau):
        kern = self.kern.get(id(opn), {})
        for d in range(self.W):
            s = self.steps[id(opn)].get((tau, d))
            if s is None:
                continue
            self._record(n, d, s + 1)
            if st.partial:
                r = self._fold(d, st.tensor, st.table[(tau, d)], s + 1, kern)
                if r is not None:
                    self._record(n, d, r)

    def _c_reduce(self, n, st, opn, tau):
        """after the step: the partial sub-box each holder of the target placement needs moves there and is folded"""
        g, b, t = self.g, self.b, st.tensor
        name, ch = opn.arg
        op = g.op_by_name(name)
        target = {d: ch.collect[1].box(g, d, self.nbits) for d in range(self.W)}
        kern = self.kern.get(id(opn), {})
        steps = self.steps[id(opn)]
        arrive = {}
        for d in range(self.W):
            if (tau, d) not in steps:
                continue
            s, box = steps[(tau, d)], st.table[(tau, d)]
            cov = coverage(g, op, st.arg, opn.table[(tau, d)])
            for p in range(self.W):
                tb = intersect(g, target[p], box)
                if tb is not None:
                    if p != d:
                        b.move(t, tb, d, p, s + 1, cov=cov)
                    arrive[(p, tb)] = max(arrive.get((p, tb), 0), s + 1 + (p != d))
        for (p, tb), r in sorted(arrive.items(), key=lambda kv: (kv[0][0], kv[0][1].ranges)):
            got = self._fold(p, t, tb, r, kern)
            self._record(n, p, got if got is not None else r)

    def _c_chain(self, n, st, opn, tau):
        """along the level's shift atoms: fold what arrived with the own piece; pass it on unless complete"""
        g, b, t = self.g, self.b, st.tensor
        name, ch = opn.arg
        op = g.op_by_name(name)
        _, level, ats = ch.collect
        kern = self.kern.get(id(opn), {})
        for d in range(self.W):
            box = project(g, op, region(g, op, ch.tiling, d, tau, self.nbits), st.arg)
            held = b.partials(d, t, box, BIG)
            if not held:
                continue
            at = max(p.ready for p in held)
            got = self._fold(d, t, box, at, kern)
            if got is not None and not b.partials(d, t, box, BIG):
                self._record(n, d, got)             # complete: the values stay here
                continue
            if tau[level] == (1 << len(ats)) - 1:
                raise ValueError(f"chain {t}{box}: still partial at its last visitor {d}")
            piece = b.partials(d, t, box, BIG)[-1]
            b.move(t, box, d, step_along(self.nbits, d, ats, 1), got if got is not None else at, cov=piece.cov)


def lower(term):
    """the extracted term as an instance plan (common/plan.Plan)"""
    return Lowering(term).run()
