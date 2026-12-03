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
from collections import defaultdict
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


def build_program(bodies, edges, nprog, tasks_per_cta=1, time_of=None, sched="static", dependency_cache=None):
    """bodies: [Body] in execution order; edges: [(producer index, consumer index, tensor[, consumer's name])] (tensor
    written by the producer, read by the consumer -- under its own name, an e-graph class of the producer's output,
    when one is given -- both tile programs on this GPU).  Returns (Program, makespan)."""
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
    for A, B, t, *read_as in edges:
        tc = read_as[0] if read_as else t
        ba, bb = bodies[A], bodies[B]
        axes = ba.axes_of(t)
        views = (bb.axes_of(tc),) if reads[B] is None else reads[B].get(tc, ())
        if not views:
            continue
        shape = tuple(ba.sizes[a] for a in axes)
        if any(tuple(bb.sizes[a] for a in view) != shape for view in views):
            raise ValueError(f"{t}: producer storage {axes} and consumer views {views} have different shapes")
        def unit_range(i):
            return range(tasks[i].u0, tasks[i].u1)

        before = tuple(unit_range(i) for i in of[A])
        after = tuple(unit_range(i) for i in of[B])
        key = (id(ba), id(bb), t, tc, before, after)
        rows = dependency_cache.get(key) if dependency_cache is not None else None
        if rows is None:
            if ba.split or reads[B] is None or t in getattr(ba, "spec", {}).get("point_stores", {}):
                # Split bodies use the last arriver. Legacy specs record only one input view.
                rows = [tuple(range(len(before)))] * len(after)
            else:
                writes = [_boxes(ba, units, axes, ba.sizes) for units in before]
                rows = []
                for units in after:
                    boxes = [box for view in views for box in _boxes(bb, units, view, bb.sizes)]
                    rows.append(tuple(i for i, write in enumerate(writes)
                                      if any(_intersect(x, y) for x in write for y in boxes)))
            if dependency_cache is not None:
                dependency_cache[key] = rows
        for ib, row in zip(of[B], rows, strict=True):
            tb = tasks[ib]
            deps = frozenset(of[A][i] for i in row)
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


def _elide_local_waits(prog):
    """The static task loop already synchronizes a CTA before it starts its next task."""
    owners = {i: c for c, row in enumerate(prog.lists) for i in row}
    writers = [set() for _ in prog.need]
    for i, task in enumerate(prog.tasks):
        for e in task.signal:
            writers[e].add(owners[i])
    live = set()
    for i, task in enumerate(prog.tasks):
        task.wait = [(e, n) for e, n in task.wait if writers[e] != {owners[i]}]
        live.update(e for e, _ in task.wait)
    ids = {e: i for i, e in enumerate(sorted(live))}
    for task in prog.tasks:
        task.wait = [(ids[e], n) for e, n in task.wait]
        task.signal = {ids[e] for e in task.signal if e in ids}
    prog.need = [prog.need[e] for e in ids]
    prog.n_events = len(ids)


def affine_schedule(prog):
    """A static, event-free schedule whose unit ranges are affine in the CTA index."""
    if prog.sched != "static" or prog.n_events or not prog.lists:
        return ()
    rows = [tuple(prog.tasks[i] for i in row) for row in prog.lists]
    if any(len(row) != len(rows[0]) or any(t.wait or t.signal or t.wait_remote for t in row) for row in rows):
        return ()
    steps = []
    for tasks in zip(*rows):
        first = tasks[0]
        stride = tasks[1].u0 - first.u0 if len(tasks) > 1 else 0
        count = first.u1 - first.u0
        if any(t.body != first.body or t.u0 != first.u0 + c * stride or t.u1 != t.u0 + count
               for c, t in enumerate(tasks)):
            return ()
        steps.append((first.body, first.u0, stride, count))
    return tuple(steps)


def chain_edges(bodies, value=lambda t: t):
    """edges between consecutive bodies of a chain: every output of an earlier body read by a later one (value: a
    tensor's value -- its e-graph class: a producer writes one of the class's sources, a consumer reads the class)"""
    out = []
    for (i, a), (j, b) in itertools.combinations(enumerate(bodies), 2):
        for t in a.outputs:
            for u in b.inputs:
                if value(t) == value(u):
                    out.append((i, j, t) if t == u else (i, j, t, u))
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


def add_local_program_columns(p, machine, max_members=8):
    """Construct local static regions from the full candidate pool before the first solve."""
    from collections import defaultdict
    from time import perf_counter

    from autokernel.codegen.program import _check_unit_body
    from autokernel.mesh.ir import Illegal, Unsupported
    from autokernel.search.mesh_problem import _refresh_transfers

    if not {"event_hop", "task_dispatch"} <= machine.syncs.keys():
        raise Unsupported("local program search requires measured event_hop and task_dispatch")
    dispatch = machine.syncs["task_dispatch"].latency
    hop = machine.syncs["event_hop"].latency
    launch = machine.launch("graph")
    from autokernel.search.repeated import CandidateOccurrence

    # A program's members run back to back: every segment between its first and last member holds a member or an op
    # that never runs with them -- one whose every class a member makes (a class has one selected source: milp
    # avail <= 1; e-graph alternatives sit between the specification's ops).
    g = p.g
    owner = {q: c for c, qs in g.extraction.sources.items() for q in qs} if g.extraction is not None else {}
    multi = {c for c, qs in g.extraction.sources.items() if len(qs) > 1} if g.extraction is not None else set()
    at = {s: n for n, s in p.pos.items()}
    made_memo = {}

    def made(n):
        if n not in made_memo:
            made_memo[n] = frozenset(owner.get(t, t) for t in g.op_by_name(n).outputs)
        return made_memo[n]

    def skippable(s, classes):
        cs = made(at[s])
        return bool(cs) and cs <= classes

    starts, last, classes_of, bodies = defaultdict(list), {}, {}, {}
    for i, c in enumerate(p.cands):
        # programs are built on a cluster's representative candidates and replicated to its other occurrences
        # (_replicate), whose fragments name the representative's tensors
        if (isinstance(c, CandidateOccurrence) or c.frag is None or c.frag.body.impl != "gen" or c.modes or c.edges
                or c.prefetched or p.phase_of_seg[c.seg] != "fwd"):
            continue
        positions = sorted(p.pos[n] for n in c.window)
        classes = frozenset().union(*(made(n) for n in c.window))
        if any(at[x] not in c.window and not skippable(x, classes) for x in range(positions[0], positions[-1] + 1)):
            continue
        sp = member_spec(c)
        if sp is None:
            continue
        try:
            _check_unit_body(sp)
        except Illegal:
            continue
        starts[positions[0], sp["threads"]].append(i)
        last[i], classes_of[i] = positions[-1], classes
        body = bodies[i] = SpecBody(c.op, sp, tuple(sp["inputs"]), tuple(sp["outputs"]))
        entry = c.kernel
        if entry is not None and entry.plan is not None:
            from autokernel.kernel.lower_plan import lower_plan
            views = _load_views(lower_plan(entry.plan))
            ren = getattr(entry, "rename", None) or {}
            # An address-changing restriction requires a conservative dependency on the whole producer.
            if {ren.get(n, n) for n in views} == set(sp["inputs"]) and all(
                    tuple(v) == (tuple(sp["geom"]["in_axes"][ren.get(n, n)]),) for n, v in views.items()):
                from autokernel.kernel.expr import Restrict
                if not any(isinstance(node, Restrict) for node in entry.plan.kg.nodes()):
                    body._reads = {ren.get(n, n): v for n, v in views.items()}

    successors_memo = {}

    def successors(i):
        """members that can run right after member i: their first segment follows i's last one, with only ops that
        run with neither of them in between"""
        if i not in successors_memo:
            out, threads = [], bodies[i].threads
            for x in range(last[i] + 1, len(p.seq)):
                out += [j for j in starts.get((x, threads), ())
                        if all(skippable(y, classes_of[i] | classes_of[j]) for y in range(last[i] + 1, x))]
                if not made(at[x]) & multi:
                    break                              # (no later member's classes include this op's)
            successors_memo[i] = out
        return successors_memo[i]

    def by_value(ports):
        """a candidate's ports keyed by value (a producer's output names one source of its class)"""
        return {owner.get(t, t): lay for t, lay in ports.items()}

    def extend(run, ins, outs):
        if len(run) > 1:
            yield run
        if len(run) == max_members:
            return
        for i in successors(run[-1]):
            c_ins, c_outs = by_value(p.cands[i].ins), by_value(p.cands[i].outs)
            shared = outs.keys() & c_ins.keys()
            if (not shared or outs.keys() & c_outs.keys() or ins.keys() & c_outs.keys()
                    or any(outs[t].per_unit != c_ins[t].per_unit for t in shared)
                    or any(ins[t] != c_ins[t] for t in ins.keys() & c_ins.keys())):
                continue
            yield from extend((*run, i), {**ins, **{t: lay for t, lay in c_ins.items() if t not in outs}},
                              {**outs, **c_outs})

    runs = [run for i in bodies for run in extend((i,), by_value(p.cands[i].ins), by_value(p.cands[i].outs))]
    cache = {}

    def make(run):
        bs = [bodies[i] for i in run]
        grid = min(machine.gpu.sms, max(b.units for b in bs))
        times = [max(0, p.cands[i].time - launch) for i in run]
        prog, _ = build_program(bs, chain_edges(bs, lambda t: owner.get(t, t)), grid, dependency_cache=cache,
                                time_of=lambda t: times[t.body] * (t.u1 - t.u0) / bs[t.body].units)
        _elide_local_waits(prog)
        # Conservative first-stage estimate: bodies do not overlap yet. Only remove proven launch boundaries.
        direct = bool(affine_schedule(prog))
        overhead = 0.0 if direct else max(
            sum(dispatch + hop * bool(prog.tasks[i].wait) for i in row) for row in prog.lists)
        return prog, sum(times) + launch * (1 + bool(prog.n_events)) + overhead, direct

    p.programs = []
    occurrences = _occurrences(p)
    samples = []
    direct_count = 0
    for run in runs:
        st = perf_counter()
        try:
            prog, price, direct = make(run)
            _register_program(p, run, prog, price, occurrences)
            direct_count += direct
        except (ValueError, Illegal):
            pass
        samples.append(perf_counter() - st)
        if len(samples) == 32:
            estimate = max(samples) * len(runs)
            print(f"program census: {len(runs)} regions, {len(samples)} samples, max-sample projection {estimate:.1f}s",
                  flush=True)
    if p.programs:
        _refresh_transfers(p)
    print(f"local program regions: {len(runs)} proposed, {len(p.programs)} constructed "
          f"({direct_count} affine), no beam truncation", flush=True)
    return len(p.programs)


def _register_program(p, run, prog, price, occurrences):
    from autokernel.mesh.frag import LibCall, op_frag
    from autokernel.search.mesh_problem import Cand

    members = tuple(p.cands[i].frag for i in run)
    tilings = {n: t for f in members for n, t in dict(f.body.args)["tilings"]}
    ops = tuple(n for f in members for n in f.key)
    frag = op_frag(p.g, ops, tilings, {}, LibCall("program", (("members", members), ("program", program_to_json(prog)))))
    first = p.cands[run[0]]
    out_bytes = {port.tensor: 0 for port in frag.outs}
    out_bytes.update((b.name, b.bytes) for b in frag.buffers if b.name in out_bytes)
    candidate = Cand(first.op, first.tiling, first.seg, price, {v.tensor: v.layout for v in frag.ins},
                     {v.tensor: v.layout for v in frag.outs}, out_bytes,
                     cover_tilings={n: t for n, t in tilings.items() if n != first.op}, frag=frag)
    candidate.provider, candidate.window = "program", ops
    idx = len(p.cands)
    p.cands.append(candidate)
    if hasattr(p, "hbm_service"):
        p.hbm_service.append(min(price, sum(p.hbm_service[i] for i in run)))
    for n in ops:
        p.by_op[n].append(idx)
    anchors = tuple(dict(f.body.args)["anchor"] for f in members)
    p.programs.append(ProgCand(tuple(run), idx, prog.makespan, anchors))
    _replicate(p, run, idx, prog.makespan, anchors, occurrences)


def _occurrences(p):
    """id(representative candidate) -> [(index, occurrence)] of its cluster's other occurrences"""
    from autokernel.search.repeated import CandidateOccurrence

    out = defaultdict(list)
    for k, c in enumerate(p.cands):
        if isinstance(c, CandidateOccurrence):
            out[id(c.template)].append((k, c))
    return out


def _replicate(p, run, idx, makespan, anchors, occurrences):
    """The program column `idx` over representative candidates `run`, repeated in every other occurrence of their
    cluster (search/repeated.py): one occurrence per set of member occurrences that lie the same number of segments
    from their representatives (the members run back to back, as the representatives do) and whose tensor bindings
    agree, sharing the representative's decision variable."""
    from autokernel.search.repeated import CandidateOccurrence

    if not all(hasattr(p.cands[i], "repeat_key") for i in run):
        return
    p.cands[idx].repeat_key = idx
    for k0, first in occurrences[id(p.cands[run[0]])]:
        names, chosen = dict(first.names), [(k0, first)]
        moved = first.seg - p.cands[run[0]].seg
        for i in run[1:]:
            match = next(((k, o) for k, o in occurrences[id(p.cands[i])]
                          if o.seg - p.cands[i].seg == moved
                          and all(names.get(a, b) == b for a, b in o.names.items())), None)
            if match is None:
                break
            names.update(match[1].names)
            chosen.append(match)
        else:
            occurrence = CandidateOccurrence(p.cands[idx], names, first.seg)
            j = len(p.cands)
            p.cands.append(occurrence)
            if hasattr(p, "hbm_service"):
                p.hbm_service.append(min(occurrence.time, sum(p.hbm_service[k] for k, _ in chosen)))
            for n in occurrence.window:
                p.by_op[n].append(j)
            p.programs.append(ProgCand(tuple(k for k, _ in chosen), j, makespan, tuple(names.get(a, a) for a in anchors)))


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
