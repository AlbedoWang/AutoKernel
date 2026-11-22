"""Persistent programs: windows on one GPU connected by tile-granular edges run as one
persistent kernel -- every window's units are split into tasks, a task waits on events (counters) that its producers'
tasks signal, and the CTAs execute static task lists (or pop a ready queue).

Regions: a body's unit u is one grid tile of its tile program (codegen/general.py decomposition: tile_id = u mod
#tiles, using the body's natural or grouped raster; the split part u // #tiles).  A task's output region of tensor t is the union of its
units' tiles over t's grid-mapped axes (whole otherwise); its input region of t is its units' ranges on the grid axes t
carries and every element of the other axes.  An event is a set of producer tasks; tasks with the same dependency set
share it.  list_schedule is the greedy list schedule by longest path to the sink (its makespan is the program's price).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, field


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
        """{axis: (lo, hi)} of unit u's grid tile, matching codegen/general.py's raster."""
        t = u % self.n_tiles
        out = {}
        grid = self.grid
        if self.gm > 1 and len(grid) >= 2:
            (am, tm), (an, tn) = grid[:2]
            nm, nn = self.sizes[am] // tm, self.sizes[an] // tn
            t, raster = divmod(t, nm * nn)
            first_m = (raster // (self.gm * nn)) * self.gm
            group_m = min(self.gm, nm - first_m)
            within = raster % (self.gm * nn)
            m, n = first_m + within % group_m, within // group_m
            out[am], out[an] = (m * tm, (m + 1) * tm), (n * tn, (n + 1) * tn)
            grid = grid[2:]
        for a, tl in reversed(grid):
            n = self.sizes[a] // tl
            out[a] = ((t % n) * tl, (t % n + 1) * tl)
            t //= n
        return out


@dataclass
class Body(_Geom):
    """one member window: its tile program and the tensor names it reads / writes"""
    name: str
    P: object                                           # KProg
    inputs: tuple
    outputs: tuple

    @property
    def tiles(self):
        return list(self.P.grid)

    @property
    def split(self):
        return self.P.split

    @property
    def merge_site(self):
        return self.P.merge_site

    @property
    def cluster_m(self):
        return self.P.cluster_m

    @property
    def sizes(self):
        return self.P.kg.axes

    @property
    def threads(self):
        from autokernel.codegen.selection import select
        return select(self.P).threads

    @property
    def gm(self):
        return self.P.gm

    def axes_of(self, t):
        if t in self.P.kg.inputs:
            return tuple(self.P.kg.inputs[t].axes)
        for st in self.P.all_stmts():
            if st.op == "STORE" and st.attr["tensor"] == t:
                return tuple(st.attr.get("storage", st.attr["axes"]))
        raise ValueError(f"{t}: program producer has no store")


@dataclass
class SpecBody(_Geom):
    """a member from a general-engine kernel record (codegen/general.py general_spec: src + geom)"""
    name: str
    spec: dict
    inputs: tuple
    outputs: tuple
    _reads: dict | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def tiles(self):
        return [tuple(x) for x in self.spec["tiles"]]

    @property
    def split(self):
        return tuple(self.spec["geom"]["split"]) if self.spec["geom"].get("split") else None

    @property
    def merge_site(self):
        return self.spec.get("merge_site", "last_arriver")

    @property
    def cluster_m(self):
        return self.spec.get("cluster_m", 1)

    @property
    def sizes(self):
        return self.spec["geom"]["sizes"]

    @property
    def threads(self):
        return self.spec.get("threads", 128)

    @property
    def gm(self):
        return self.spec.get("gm", 1)

    def axes_of(self, t):
        g = self.spec["geom"]
        if t in g["in_axes"]:
            return tuple(g["in_axes"][t])
        storage = self.spec.get("storage", {})
        return tuple(storage[t] if t in storage else g["out_axes"][t])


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


def _load_views(program):
    reads = {}
    for st in program.all_stmts():
        if st.op == "LOAD":
            name = st.attr["tensor"]
            axes = tuple(st.attr.get("axes", program.kg.inputs[name].axes))
            reads.setdefault(name, set()).add(axes)
    return {name: tuple(sorted(views)) for name, views in reads.items()}


def _check_members(bodies):
    from autokernel.codegen.program import _check_unit_body

    for body in bodies:
        _check_unit_body(body.spec if isinstance(body, SpecBody) else body.P)


def build_program(bodies, edges, nprog, tasks_per_cta=1, time_of=None, sched="static"):
    """bodies: [Body] in execution order; edges: [(producer index, consumer index, tensor)] (tensor written by the
    producer, read by the consumer, both tile programs on this GPU).  Returns (Program, makespan)."""
    _check_members(bodies)
    if len({b.threads for b in bodies}) != 1:
        raise ValueError("persistent program bodies must use the same CTA thread count")
    tasks, of = [], {}
    for bi, b in enumerate(bodies):
        per = max(1, math.ceil(b.units / (nprog * tasks_per_cta)))
        of[bi] = []
        for u0 in range(0, b.units, per):
            tasks.append(PTask(bi, u0, min(u0 + per, b.units)))
            of[bi].append(len(tasks) - 1)
    ev, need = {}, []
    reads = [b._reads if isinstance(b, SpecBody) else _load_views(b.P) for b in bodies]
    for A, B, t in edges:
        ba, bb = bodies[A], bodies[B]
        axes = ba.axes_of(t)
        views = (bb.axes_of(t),) if reads[B] is None else reads[B].get(t, ())
        if not views:
            continue
        shape = tuple(ba.sizes[a] for a in axes)
        if any(tuple(bb.sizes[a] for a in view) != shape for view in views):
            raise ValueError(f"{t}: producer storage {axes} and consumer views {views} have different shapes")
        for ib in of[B]:
            tb = tasks[ib]
            if ba.split or reads[B] is None:
                # Split bodies use the last arriver. Legacy specs record only one input view.
                deps = frozenset(of[A])
            else:
                in_boxes = [box for view in views for box in _boxes(bb, range(tb.u0, tb.u1), view, bb.sizes)]
                deps = frozenset(ia for ia in of[A]
                                 if any(_intersect(x, y) for x in _boxes(ba, range(tasks[ia].u0, tasks[ia].u1), axes, ba.sizes)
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
    candidate: int                  # ordinary coverage candidate: placement, time and memory share its Frag
    makespan: float
    anchors: tuple


def member_spec(c):
    """the general-engine record of a chosen window candidate in its own tensor names, or None"""
    if c.frag is not None and c.frag.body.impl == "gen":
        sp = dict(c.frag.body.args)["spec"]
        return sp if sp.get("kind") == "general" else None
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
    from autokernel.codegen.program import _check_unit_body
    from autokernel.kernel.lower_plan import lower_plan
    from autokernel.mesh.ir import Illegal
    from autokernel.search.export import rename_tensors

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
        generated = getattr(c, "provider", "lib") == "gen"
        sp = member_spec(c) if generated else None
        why = ("not generated" if not generated else "not general engine" if sp is None
               else "boundary modes" if any(v for v in (c.modes or {}).values())
               else "optimizer state" if p.g.op_by_name(c.op).phase == "opt"
               else "unconstructed member" if c.frag is None else None)
        if why is None:
            try:
                _check_unit_body(sp)
            except Illegal as error:
                why = str(error)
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
            if gap or not shared or not same or p.phase_of_seg[c.seg] != p.phase_of_seg[prev.seg] or len(cur) >= max_members:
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
            body = SpecBody(c.window[0], sp, tuple(sp["inputs"]), tuple(sp["outputs"]))
            entry = getattr(c, "kernel", None)
            if getattr(entry, "plan", None) is not None:
                program = lower_plan(entry.plan)
                rename = getattr(entry, "rename", None)
                if rename:
                    program = rename_tensors(program, rename)
                body._reads = _load_views(program)
            bodies.append(body)
        edges = [(a, b, t) for a, b, t in chain_edges(bodies)
                 if str(p.cands[run[a]].outs.get(t)) == str(p.cands[run[b]].ins.get(t))]
        times = [max(0.0, p.cands[i].time - launch) for i in run]

        def time_of(t, bodies=bodies, times=times):
            # a member launched alone runs ceil(units / nprog) units back to back per CTA in its time: one unit's time
            b = bodies[t.body]
            return times[t.body] * (t.u1 - t.u0) / max(1, math.ceil(b.units / nprog))
        try:
            prog, makespan = build_program(bodies, edges, nprog, time_of=time_of, sched="queue")
        except ValueError as ex:
            log.append(f"{[p.cands[i].window for i in run]}: {ex}")
            continue
        price = makespan + launch
        separate = sum(p.cands[i].time for i in run)
        log.append(f"{[p.cands[i].window for i in run]}: separate {separate * 1e6:.1f} us, program {price * 1e6:.1f} us")
        if price >= separate:
            continue
        from autokernel.mesh.frag import LibCall, op_frag
        from autokernel.search.mesh_problem import Cand, _refresh_transfers
        members = tuple(p.cands[i].frag for i in run)
        tilings = {n: t for f in members for n, t in dict(f.body.args)["tilings"]}
        ops = tuple(n for f in members for n in f.key)
        try:
            frag = op_frag(p.g, ops, tilings, {}, LibCall("program", (("members", members), ("program", program_to_json(prog)))))
        except Illegal as error:
            log.append(f"{ops}: {error}")
            continue
        first = p.cands[run[0]]
        candidate = Cand(first.op, first.tiling, first.seg, price,
                         {v.tensor: v.layout for v in frag.ins}, {v.tensor: v.layout for v in frag.outs},
                         {b.name: b.bytes for b in frag.buffers if b.name in {v.tensor for v in frag.outs}},
                         cover_tilings={n: t for n, t in tilings.items() if n != first.op}, frag=frag)
        candidate.provider, candidate.window = "program", ops
        idx = len(p.cands)
        p.cands.append(candidate)
        for n in ops:
            p.by_op[n].append(idx)
        progs.append(ProgCand(key, idx, makespan, tuple(dict(f.body.args)["anchor"] for f in members)))
        new += 1
    if new:
        _refresh_transfers(p)
    return new


def program_to_json(prog):
    """The selected task graph and schedule; member bodies are stored by the owning fragment."""
    return dict(tasks=[dict(asdict(t), wait=[list(w) for w in t.wait], wait_remote=[list(w) for w in t.wait_remote],
                            signal=sorted(t.signal)) for t in prog.tasks],
                n_events=prog.n_events, need=list(prog.need), sched=prog.sched,
                lists=[list(row) for row in prog.lists], makespan=prog.makespan)


def program_from_json(data, bodies):
    bodies = list(bodies)
    _check_members(bodies)
    return Program(bodies, [PTask(t["body"], t["u0"], t["u1"], list(t["wait"]), list(t["wait_remote"]),
                                      set(t["signal"])) for t in data["tasks"]],
                   data["n_events"], list(data["need"]), data["sched"], [list(row) for row in data["lists"]], data["makespan"])


def program_tables(prog):
    tasks, wev, wneed, sev, rw, rv = [], [], [], [], [], []
    for t in prog.tasks:
        tasks.append([t.body, t.u0, t.u1, len(t.wait), len(wev), len(t.signal), len(sev), len(t.wait_remote), len(rw), 0, 0, 0])
        for e, n in t.wait:
            wev.append(e)
            wneed.append(n)
        sev += sorted(t.signal)
        for word, val in t.wait_remote:              # word: a device address (a peer-written flag / progress word)
            rw.append(int(word))
            rv.append(int(val))
    lst, off = [], [0]
    for l_ in prog.lists:
        lst += l_
        off.append(len(lst))
    return dict(tasks=[v for row in tasks for v in row], wev=wev, wneed=wneed, sev=sev,
                ev=[0] * max(1, prog.n_events), lst=lst, off=off, order=_topo(prog), qhead=[0], rw=rw, rv=rv)


def _topo(prog):
    """a topological order of the tasks (Kahn, ties by the static schedule's position)"""
    prods = producers_of(prog.tasks, prog.need)
    rank = {}
    for l_ in prog.lists:
        for k, i in enumerate(l_):
            rank[i] = k
    left = {i: len(ps) for i, ps in enumerate(prods)}
    cons = [[] for _ in prog.tasks]
    for i, ps in enumerate(prods):
        for p_ in ps:
            cons[p_].append(i)
    ready = sorted([i for i in left if left[i] == 0], key=lambda i: (rank.get(i, 0), i))
    out = []
    while ready:
        i = ready.pop(0)
        out.append(i)
        for j in cons[i]:
            left[j] -= 1
            if left[j] == 0:
                ready.append(j)
        ready.sort(key=lambda i: (rank.get(i, 0), i))
    return out
