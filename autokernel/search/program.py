"""Persistent programs: windows on one GPU connected by tile-granular edges run as one
persistent kernel -- every window's units are split into tasks, a task waits on events (counters) that its producers'
tasks signal, and the CTAs execute static task lists (or pop a ready queue).

Regions: a body's unit u is one grid tile of its tile program (codegen/general.py decomposition: tile_id = u mod
#tiles, the last grid axis fastest; the split part u // #tiles).  A task's output region of tensor t is the union of its
units' tiles over t's grid-mapped axes (whole otherwise); its input region of t is its units' ranges on the grid axes t
carries and every element of the other axes.  An event is a set of producer tasks; tasks with the same dependency set
share it.  list_schedule is the greedy list schedule by longest path to the sink (its makespan is the program's price).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field


@dataclass
class PTask:
    body: int
    u0: int
    u1: int
    wait: list = field(default_factory=list)            # [(event, needed count)]
    wait_remote: list = field(default_factory=list)     # [(flag word id, value)]: cross-GPU arrivals
    signal: set = field(default_factory=set)            # events incremented when done


class _Geom:
    """what a program needs of a member: grid, split, axis sizes and tensor axes (from a tile program or from a
    general-engine kernel record's `geom`)"""

    @property
    def grid(self):
        sp = self.split[0] if self.split else None
        return [(a, t) for a, t in self.tiles if a != sp]

    @property
    def n_tiles(self):
        return math.prod(self.sizes[a] // t for a, t in self.grid) if self.grid else 1

    @property
    def units(self):
        return self.n_tiles * (self.split[1] if self.split else 1)

    def tile_ranges(self, u):
        """{axis: (lo, hi)} of unit u's grid tile (decomposition of codegen/general.py: last grid axis fastest)"""
        t = u % self.n_tiles
        out = {}
        for a, tl in reversed(self.grid):
            n = self.sizes[a] // tl
            out[a] = ((t % n) * tl, (t % n + 1) * tl)
            t //= n
        return out


@dataclass
class Body(_Geom):
    """one member window: its tile program and the tensor names it reads / writes"""
    name: str
    P: object                                           # TProg
    inputs: tuple
    outputs: tuple

    @property
    def tiles(self):
        return list(self.P.grid)

    @property
    def split(self):
        return self.P.split

    @property
    def sizes(self):
        return self.P.kg.axes

    def axes_of(self, t):
        return _tensor_axes(self, t)


@dataclass
class SpecBody(_Geom):
    """a member from a general-engine kernel record (codegen/general.py general_spec: src + geom)"""
    name: str
    spec: dict
    inputs: tuple
    outputs: tuple

    @property
    def tiles(self):
        return [tuple(x) for x in self.spec["tiles"]]

    @property
    def split(self):
        return tuple(self.spec["geom"]["split"]) if self.spec["geom"].get("split") else None

    @property
    def sizes(self):
        return self.spec["geom"]["sizes"]

    def axes_of(self, t):
        g = self.spec["geom"]
        return tuple(g["in_axes"].get(t) or g["out_axes"][t])


@dataclass
class Program:
    bodies: list                    # [Body]
    tasks: list                     # [PTask]
    n_events: int
    need: list                      # event -> count of signals that complete it
    sched: str                      # static | queue
    lists: list                     # static: per CTA the task ids in execution order
    makespan: float = 0.0


def _region(body, units, tensor, axes, sizes, write):
    """per axis an interval set covered by `units` of `body` on `tensor` (axes: its axes): grid axes -> the units'
    tiles; others -> the whole axis"""
    out = {}
    for a in axes:
        out[a] = set()
    for u in units:
        tr = body.tile_ranges(u)
        for a in axes:
            if a in tr:
                out[a].add(tr[a])
            else:
                out[a].add((0, sizes[a]))
    return out


def _boxes(body, units, axes, sizes):
    """the boxes (one per unit) a unit range covers on a tensor with `axes`"""
    out = []
    for u in units:
        tr = body.tile_ranges(u)
        out.append(tuple(tr.get(a, (0, sizes[a])) for a in axes))
    return out


def _intersect(bx1, bx2):
    return all(max(a0, b0) < min(a1, b1) for (a0, a1), (b0, b1) in zip(bx1, bx2))


def build_program(bodies, edges, nprog, tasks_per_cta=1, time_of=None, sched="static"):
    """bodies: [Body] in execution order; edges: [(producer index, consumer index, tensor)] (tensor written by the
    producer, read by the consumer, both tile programs on this GPU).  Returns (Program, makespan)."""
    tasks, of = [], {}
    for bi, b in enumerate(bodies):
        per = max(1, math.ceil(b.units / (nprog * tasks_per_cta)))
        of[bi] = []
        for u0 in range(0, b.units, per):
            tasks.append(PTask(bi, u0, min(u0 + per, b.units)))
            of[bi].append(len(tasks) - 1)
    ev, need = {}, []
    for A, B, t in edges:
        ba, bb = bodies[A], bodies[B]
        axes = ba.axes_of(t)
        sizes = {a: ba.sizes[a] for a in axes}
        b_axes = bb.axes_of(t)
        if set(b_axes) != set(axes) or any(ba.sizes[a] != bb.sizes[a] for a in axes):
            raise ValueError(f"{t}: axes differ between producer and consumer ({axes} vs {b_axes})")
        for ib in of[B]:
            tb = tasks[ib]
            in_boxes = _boxes(bb, range(tb.u0, tb.u1), axes, {a: bb.sizes[a] for a in axes})
            if ba.split:                                 # a split body writes its outputs from the last part only:
                deps = frozenset(of[A])                  # wait for every part of the producer
            else:
                deps = frozenset(ia for ia in of[A]
                                 if any(_intersect(x, y) for x in _boxes(ba, range(tasks[ia].u0, tasks[ia].u1), axes, sizes)
                                        for y in in_boxes))
            if not deps:
                continue
            if deps not in ev:
                ev[deps] = len(ev)
                need.append(len(deps))
            e = ev[deps]
            if all(w[0] != e for w in tb.wait):
                tb.wait.append((e, len(deps)))
            for ia in deps:
                tasks[ia].signal.add(e)
    time_of = time_of or (lambda t: float(t.u1 - t.u0))
    lists, makespan = list_schedule(tasks, need, nprog, time_of)
    return Program(list(bodies), tasks, len(ev), need, sched, lists, makespan), makespan


def _tensor_axes(body, t, as_input=False):
    kg = body.P.kg
    if as_input or t in kg.inputs:
        if t in kg.inputs:
            return tuple(kg.inputs[t].axes)
    from autokernel.kernel.expr import axes_of
    root = kg.outputs.get(t, kg.stats.get(t))
    return tuple(a for a in kg.order if a in axes_of(root))


def producers_of(tasks, need):
    """task -> producer tasks (through the events it waits on)"""
    sig = {}
    for i, t in enumerate(tasks):
        for e in t.signal:
            sig.setdefault(e, []).append(i)
    return [sorted({p for e, _ in t.wait for p in sig.get(e, [])}) for t in tasks]


def list_schedule(tasks, need, P, time_of):
    """greedy list schedule on P CTAs, priority = longest path to a sink; returns (per-CTA lists, makespan)"""
    prods = producers_of(tasks, need)
    cons = [[] for _ in tasks]
    for i, ps in enumerate(prods):
        for p in ps:
            cons[p].append(i)
    prio = [0.0] * len(tasks)
    for i in reversed(range(len(tasks))):              # tasks are created in body order: consumers come later
        prio[i] = time_of(tasks[i]) + max((prio[j] for j in cons[i]), default=0.0)
    free = [0.0] * P
    done, lists = {}, [[] for _ in range(P)]
    left = {i: len(prods[i]) for i in range(len(tasks))}
    ready = [i for i in range(len(tasks)) if left[i] == 0]
    while ready:
        i = max(ready, key=lambda j: (prio[j], -j))
        ready.remove(i)
        c = min(range(P), key=lambda k: free[k])
        start = max(free[c], max((done[d] for d in prods[i]), default=0.0))
        done[i] = start + time_of(tasks[i])
        free[c] = done[i]
        lists[c].append(i)
        for j in cons[i]:
            left[j] -= 1
            if left[j] == 0:
                ready.append(j)
    if len(done) != len(tasks):
        raise ValueError("cyclic task graph")
    return lists, max(done.values()) if done else 0.0


def chain_edges(bodies):
    """edges between consecutive bodies of a chain: every output of an earlier body read by a later one"""
    out = []
    for (i, a), (j, b) in itertools.combinations(enumerate(bodies), 2):
        for t in a.outputs:
            if t in b.inputs:
                out.append((i, j, t))
    return out


@dataclass
class ProgCand:
    """a program column of the MILP: chosen window candidates (indices) that run as one persistent kernel"""
    members: tuple
    gain: float                     # seconds saved against separate launches (model)
    makespan: float
    anchors: tuple                  # the members' anchor ops (export / lowering)


def member_spec(c):
    """the general-engine record of a chosen window candidate in its own tensor names, or None"""
    e = getattr(c, "kernel", None)
    if e is None or getattr(e, "codegen", None) is None or e.codegen[0] != "general":
        return None
    from autokernel.search.export import _renamed
    e = _renamed(e)
    return e.codegen[1]


def add_program_columns(p, sol, machine, nprog=132, max_members=8, seen=None):
    """column generation: chains of the current solution's general-engine windows that run back to back
    (adjacent segments, local boundaries, every member edge layout-identical) become program columns when their list-
    scheduled makespan beats the members' separate times.  Returns the number of new columns."""
    seen = seen if seen is not None else getattr(p, "_prog_seen", set())
    p._prog_seen = seen
    progs = getattr(p, "programs", None)
    if progs is None:
        progs = p.programs = []
    chosen = sorted({i for i in sol["pick"].values()}, key=lambda i: p.cands[i].seg)
    launch = machine.launch("graph") if hasattr(machine, "launch") else 3e-6
    pos = {n: k for k, n in enumerate(p.seq)}
    log = p.__dict__.setdefault("_prog_log", [])
    runs, cur = [], []
    for i in chosen:
        c = p.cands[i]
        why = ("not generated" if getattr(c, "provider", "lib") != "gen" else "not general engine" if member_spec(c) is None
               else "boundary modes" if any(v for v in (c.modes or {}).values()) else None)
        if why:
            log.append(f"{'+'.join(getattr(c, 'window', (c.op,)))}: {why}")
            if len(cur) > 1:
                runs.append(cur)
            cur = []
            continue
        if cur:
            prev = p.cands[cur[-1]]
            last_seg = max(pos[o] for o in prev.window)
            # every tensor an earlier member writes and this one reads: the same layout (no transfer inside a program)
            shared = [t for r in cur for t in p.cands[r].outs if t in c.ins]
            same = all(str(c.ins[t]) == str(next(p.cands[r].outs[t] for r in cur if t in p.cands[r].outs)) for t in shared)
            gap = [o for o in p.seq[last_seg + 1:min(pos[o] for o in c.window)]]
            if gap or not shared or not same or len(cur) >= max_members:
                log.append(f"{'+'.join(prev.window)} | {'+'.join(c.window)}: " + ("ops between " + str(gap) if gap else
                           "no edge" if not shared else "layout differs" if not same else "max members"))
                if len(cur) > 1:
                    runs.append(cur)
                cur = []
        cur.append(i)
    if len(cur) > 1:
        runs.append(cur)
    new = 0
    for run in runs:
        key = tuple(run)
        if key in seen:
            continue
        seen.add(key)
        bodies = []
        for i in run:
            c = p.cands[i]
            sp = member_spec(c)
            bodies.append(SpecBody(c.window[0], sp, tuple(sp["inputs"]), tuple(sp["outputs"])))
        edges = [(a, b, t) for a, b, t in chain_edges(bodies)
                 if str(p.cands[run[a]].outs.get(t)) == str(p.cands[run[b]].ins.get(t))]
        times = [p.cands[i].time for i in run]

        def time_of(t, bodies=bodies, times=times):
            # a member launched alone runs ceil(units / nprog) units back to back per CTA in its time: one unit's time
            b = bodies[t.body]
            return times[t.body] * (t.u1 - t.u0) / max(1, math.ceil(b.units / nprog))
        try:
            prog, makespan = build_program(bodies, edges, nprog, time_of=time_of)
        except ValueError as ex:
            log.append(f"{[p.cands[i].window for i in run]}: {ex}")
            continue
        gain = sum(times) - makespan + (len(run) - 1) * launch
        log.append(f"{[p.cands[i].window for i in run]}: separate {sum(times) * 1e6:.1f} us, makespan {makespan * 1e6:.1f} us, "
                   f"gain {gain * 1e6:.1f} us")
        if gain > 0:
            progs.append(ProgCand(key, gain, makespan, tuple(p.cands[i].window[0] for i in run)))
            new += 1
    return new
