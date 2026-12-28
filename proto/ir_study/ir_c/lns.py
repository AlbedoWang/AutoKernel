"""Stage 2 of the two-stage search (the user's section 5): a pool that prices IR C programs by S1, the hotspots of a
priced plan from S1's blame walk (op level; MacroOps through cg.op_to_macro), the mutation operators (Moves) and the
beam search (search_stage2, its docstring); development seeds (random_macro_program) until Stage 1 provides them.

S1Pool(case_name, mesh, processes=16, size="full").evaluate(programs, params) -> [Result], one per program, in order:
  workers   `processes` worker processes, each with its own case (common/cases.case(name, size, mesh)), h100x8 machine and
            tables (price/machine.load) and common/cost.Blocks (its memo kept across calls); forked, so a trace or table
            the parent already loaded (cases._layer's, machine.load's caches) is inherited, not rebuilt
  per plan  the program with its params replaced by the given weight starts (ir.Program.params), lowered (lower.lower)
            and priced (common/cost.price); a lowering or pricing that raises Illegal or ValueError is "illegal" (S1
            inf, the error kept); full-size paired training requires measured attention rows.
            Then its signature hash (sha1 of
            repr(common/signature.signature(...).key), first 10 hex, the naming of step3/d4_solve.py:144) and the
            blame data below
  memo      by `canonical` (the program as lower.py reads it: families by op, params by weight, choice by class, fences
            and each family's routes as sets); a program met before is not priced again (Result.cached)
  dedupe    S1Pool.best: signature hash -> (lowest-S1 Result, its memo key); S1Pool.distinct() sorted by S1
S1Pool.evaluate_macro(cg, macro_programs, params) -> [Result]: Stage 2's call on macro programs (coarsen.py): each one
  unpacked here (coarsen.unpack), then in a worker fused by milp.fuse over the unpacked program's own options and params
  (the call step3/b_baseline.py makes on an expert), its params replaced by the given weight starts, then as evaluate
  (a fuse raising Illegal or ValueError: illegal; Result.seconds adds fuse); memoized by ("fused", the canonical
  unpacked program, the starts by weight).  S1Pool(fused=False): every kernel own instead of milp.fuse (own_kernels:
  the unfused S1 of the plans the H100 anchor executes), memo key "unfused"

blame(cs, prog, plan, rep): the idle time on the critical device d* split exactly as common/cost.py _Run.report does
(cost.py:768-786): per launch on d*'s compute stream in Node.order, the gap (previous launch's finish, launch start]
along the chain of Node.after (each link finishes when the next starts; cost.schedule:841 sets after = the predecessor
finishing last); a link that is a transfer (kind ce / nccl) counts as wait_comm, any other as wait_devices; then
(last launch's finish, makespan] from the node of d* finishing last.  Each segment is attributed to
  a transfer   its moved class t (the node's tasks move one class): a weight (a model weight, or a class G' takes as a
               resident weight) -> the weight's name; else the edge (t, p, c): p the op G' computes t with (None for a
               case input), c the reader: the op of the nearest compute launch ahead in the chain reading t when it is
               among the transfer's readers, else those readers ("+"-joined; the compute launches its dependence
               successors reach through transfers and merges of t)
  a launch     (wait_devices) the attribution of the nearest transfer ahead in the chain, the waiting launch included
               (an NCCL launch on d* waits for the other members' streams): the transfer that launch held back; none
               ahead -> "unattributed"
-> dict(edges={(t, p, c): [wait_comm s, wait_devices s]}, weights={name: [..]}, unattributed=[..], total=[..],
closure=[..]): total is summed in cost.py's order (equal to Report.breakdown), closure = attributed sum - breakdown.
hotspots(result, k=3): the top k edges, ops and weights by seconds; an op's seconds are those of the edges it produces
or reads (an edge counts for each of its ops: op seconds do not sum to the total)."""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c.coarsen import member_digits, member_family, unpack
from proto.ir_study.ir_c.ir import LOCAL, MERGES, TIME, Digit, Family, Program, check_family, is_spatial, timed
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import LOCALS, MAX_TIME, cap, partial, route_options, time_options
from proto.ir_study.ir_c.spatial import macro_digits
from proto.ir_study.ir_c.weights import weight_coord_descent

PROCESSES = 16
TRANSFER = ("ce", "nccl")
_ENV = {}


@dataclass(frozen=True)
class Result:
    signature: str | None       # signature hash; None when illegal
    s1_ms: float                # S1 makespan (ms); inf when illegal
    breakdown: dict | None      # Report.breakdown (seconds)
    blame: dict | None          # blame()
    illegal: str | None         # the error of an illegal program
    seconds: dict               # worker wall seconds: lower, price, signature, blame (evaluate_macro: fuse)
    cached: bool = False        # answered from the memo
    program: object = None      # the op program priced (evaluate_macro: unpacked, fused, its weight starts)


def canonical(prog):
    """the program as a tuple independent of the listing order of what lower.py reads as maps or sets"""
    fams = sorted((replace(f, routes=tuple(sorted(f.routes))) for f in prog.families), key=lambda f: f.op)
    return (tuple(fams), tuple(sorted(prog.params, key=lambda p: p[0])), tuple(sorted(prog.choice)),
            tuple(sorted(prog.fences)))


def _log_search(stage, programs):
    count = alternatives = temporal = 0
    for p in programs:
        count += 1
        alternatives += bool(p.choice)
        temporal += any(timed(f.digits) for f in p.families)
    print(f"{stage} programs={count} with_choice={alternatives} with_time={temporal}", flush=True)


def signature_hash(cs, plan):
    return hashlib.sha1(repr(signature(cs, plan).key).encode()).hexdigest()[:10]


def _init(case_name, mesh, size):
    cs = case(case_name, size, mesh)
    m, tab = load("h100x8")
    _ENV.update(cs=cs, mesh=mesh, m=m, tab=tab, blocks=Blocks(cs, m, tab))


def _no_fallback():
    """Keep the same measured-row requirement as spatial.SpatialSpace."""
    if _ENV["cs"].paired and _ENV["cs"].size != "small" and _ENV["blocks"].fallback:
        raise AssertionError(f"attention pieces priced by the roofline: {dict(_ENV['blocks'].fallback)}")


def _evaluate(prog):
    e = _ENV
    cs, blocks = e["cs"], e["blocks"]
    t0 = time.perf_counter()
    try:
        plan = lower(cs, e["mesh"], prog)
        t1 = time.perf_counter()
        rep = price(cs, plan, e["m"], e["tab"], blocks)
    except (Illegal, ValueError) as ex:
        return Result(None, math.inf, None, None, f"{type(ex).__name__}: {ex}"[:300],
                      dict(failed=time.perf_counter() - t0))
    t2 = time.perf_counter()
    _no_fallback()
    sig = signature_hash(cs, plan)
    t3 = time.perf_counter()
    bl = blame(cs, prog, plan, rep)
    t4 = time.perf_counter()
    return Result(sig, rep.makespan * 1e3, rep.breakdown, bl, None,
                  dict(lower=t1 - t0, price=t2 - t1, signature=t3 - t2, blame=t4 - t3), program=prog)


def own_kernels(prog):
    """prog with every "group:<name>" kernel back to "own": one launch per task, the unfused plans the H100 anchor
    executes (h100_anchor/plans.py)"""
    return replace(prog, families=tuple(replace(f, kernel="own") if f.kernel.startswith("group:") else f
                                        for f in prog.families))


def _kernels(prog, fused):
    """the pipeline's kernels of an unpacked program: milp.fuse (fused), or every kernel own (unfused)"""
    e = _ENV
    return fuse(e["cs"], e["mesh"], prog, e["m"], e["tab"], e["blocks"])[0] if fused else own_kernels(prog)


def _evaluate_fused(job):
    prog, params, fused_ = job
    t0 = time.perf_counter()
    try:
        fused = _kernels(prog, fused_)
    except (Illegal, ValueError) as ex:
        return Result(None, math.inf, None, None, f"{type(ex).__name__}: {ex}"[:300],
                      dict(failed=time.perf_counter() - t0))
    t1 = time.perf_counter()
    r = _evaluate(replace(fused, params=params))
    return replace(r, seconds=dict(fuse=t1 - t0, **r.seconds))


def _coordinate(job):
    """M4 on one unpacked program: its pipeline kernels (_kernels), then weights.weight_coord_descent -> (starts, S1
    ms, evaluations), or None when the fuse raises Illegal / ValueError"""
    prog, fused_ = job
    e = _ENV
    try:
        fused = _kernels(prog, fused_)
    except (Illegal, ValueError):
        return None
    wc = weight_coord_descent(e["cs"], e["mesh"], fused, e["m"], e["tab"], e["blocks"])
    _no_fallback()
    return wc.params, wc.s1 * 1e3, wc.evaluations


class S1Pool:
    def __init__(self, case_name, mesh, processes=PROCESSES, size="full", fused=True):
        self.pool = Pool(processes, initializer=_init, initargs=(case_name, tuple(tuple(d) for d in mesh), size))
        self.fused = fused          # evaluate_macro / coordinate: milp.fuse, or every kernel own (unfused S1)
        self.memo = {}              # memo key -> Result
        self.best = {}              # signature hash -> (Result, memo key): the lowest S1
        self.coord = {}             # canonical unpacked program -> _coordinate's answer

    def evaluate(self, programs, params):
        progs = [replace(p, params=tuple(w)) for p, w in zip(programs, params, strict=True)]
        return self._map(_evaluate, [(canonical(p), p) for p in progs])

    def evaluate_macro(self, cg, macro_programs, params):
        jobs = []
        for mp, w in zip(macro_programs, params, strict=True):
            prog = unpack(cg, mp)
            jobs.append((("fused" if self.fused else "unfused", canonical(prog), tuple(sorted(w, key=lambda p: p[0]))),
                         (prog, tuple(w), self.fused)))
        return self._map(_evaluate_fused, jobs)

    def coordinate(self, cg, macro_programs):
        """M4 (weights.weight_coord_descent, aligned init) of each macro program's unpacked, fused program in the
        workers -> ([(starts, S1 ms, evaluations) or None], S1 evaluations of the descents run now), memoized by the
        canonical unpacked program"""
        progs = [unpack(cg, mp) for mp in macro_programs]
        keys = [canonical(p) for p in progs]
        todo = {k: p for k, p in zip(keys, progs) if k not in self.coord}
        for k, r in zip(todo, self.pool.map(_coordinate, [(p, self.fused) for p in todo.values()], chunksize=1)):
            self.coord[k] = r
        return [self.coord[k] for k in keys], sum(self.coord[k][2] for k in todo if self.coord[k] is not None)

    def _map(self, fn, jobs):
        """[(memo key, job)] -> [Result]: the jobs not in the memo run once each on the workers"""
        todo = {}
        for k, job in jobs:
            if k not in self.memo and k not in todo:
                todo[k] = job
        for k, r in zip(todo, self.pool.map(fn, list(todo.values()), chunksize=1)):
            self.memo[k] = r
            if r.signature is not None and (r.signature not in self.best or r.s1_ms < self.best[r.signature][0].s1_ms):
                self.best[r.signature] = (r, k)
        out, fresh = [], set(todo)
        for k, _ in jobs:
            out.append(self.memo[k] if k in fresh else replace(self.memo[k], cached=True))
            fresh.discard(k)
        return out

    def distinct(self):
        """[(Result, memo key)] the lowest-S1 program of every signature, by S1"""
        return sorted(self.best.values(), key=lambda rk: rk[0].s1_ms)

    def close(self):
        self.pool.close()
        self.pool.join()


def blame(cs, prog, plan, rep):
    """the waits on d* split as cost.py:768-786 and attributed (module docstring)"""
    nodes, crit = rep.nodes, rep.critical
    choice = {**cs.choice, **dict(prog.choice)}
    used = set(computed(cs, choice))
    resident = {c: n for c, n in choice.items() if n in cs.params and c != n}
    succ = defaultdict(list)
    for k, nd in enumerate(nodes):
        for p in nd.deps:
            succ[p].append(k)

    def tensor(b):
        return plan.tasks[nodes[b].tasks[0]].tensor

    def reading(k, t):
        """the ops of compute launch k that read class t, in task order"""
        ops = [plan.tasks[i].op for i in nodes[k].tasks if isinstance(plan.tasks[i], Compute)]
        return [op for op in dict.fromkeys(ops) if t in cs.g.op_by_name(op).inputs]

    def readers(b, t):
        """the ops reading t in the compute launches the transfer b reaches through transfers and merges of t"""
        out, seen, todo = set(), {b}, [b]
        while todo:
            for s in succ[todo.pop()]:
                if s in seen:
                    continue
                seen.add(s)
                if nodes[s].kind == "compute":
                    out.update(reading(s, t))
                elif tensor(s) == t:
                    todo.append(s)
        return out

    def transfer_key(b, ahead):
        t = tensor(b)
        if t in cs.params or t in resident:
            return "weights", resident.get(t, t)
        rs = readers(b, t)
        mine = [op for op in (reading(ahead, t) if ahead is not None else []) if op in rs]
        c = mine[0] if mine else "+".join(sorted(rs)) or None
        return "edges", (t, choice.get(t) if choice.get(t) in used else None, c)

    acc = dict(edges=defaultdict(lambda: [0.0, 0.0]), weights=defaultdict(lambda: [0.0, 0.0]),
               unattributed=[0.0, 0.0])
    total = [0.0, 0.0]

    def walk(t, b, floor, head):
        kind = nodes[head].kind if head is not None else None
        ahead = head if kind == "compute" else None                     # nearest compute launch ahead in the chain
        held = transfer_key(head, None) if kind in TRANSFER else None    # nearest transfer's attribution ahead
        while t > floor and b is not None:
            nd = nodes[b]
            sec = t - max(nd.start, floor)
            j = 0 if nd.kind in TRANSFER else 1
            total[j] += sec
            if nd.kind in TRANSFER:
                held = transfer_key(b, ahead)
            elif nd.kind == "compute":
                ahead = b
            if held is None:
                acc["unattributed"][j] += sec
            else:
                acc[held[0]][held[1]][j] += sec
            t, b = nd.start, nd.after
    mine = sorted((k for k, nd in enumerate(nodes) if ("compute", crit) in nd.res), key=lambda k: nodes[k].order)
    prev = 0.0
    for k in mine:
        walk(nodes[k].start, nodes[k].after, prev, k)
        prev = nodes[k].finish
    last = max((k for k, nd in enumerate(nodes) if any(d == crit for _, d in nd.res)), key=lambda k: nodes[k].finish)
    walk(rep.makespan, last, prev, None)
    attributed = [sum(v[j] for part in ("edges", "weights") for v in acc[part].values()) + acc["unattributed"][j]
                  for j in (0, 1)]
    want = [rep.breakdown["wait_comm"], rep.breakdown["wait_devices"]]
    # busy time on d*'s compute stream: an NCCL or merge launch per the edge of the class it moves or folds (its
    # attribution as a transfer's), a compute launch per op (its duration split evenly over the kernel's ops)
    busy_edges, busy_ops = defaultdict(float), defaultdict(float)
    for k in mine:
        nd = nodes[k]
        if nd.kind in ("nccl", "merge"):
            part, key = transfer_key(k, None)
            busy_edges[key if part == "edges" else (key, None, None)] += nd.dur
        elif nd.kind == "compute":
            ops = list(dict.fromkeys(plan.tasks[i].op for i in nd.tasks if isinstance(plan.tasks[i], Compute)))
            for op in ops:
                busy_ops[op] += nd.dur / len(ops)
    return dict(edges=dict(acc["edges"]), weights=dict(acc["weights"]), unattributed=acc["unattributed"],
                total=total, closure=[a - w for a, w in zip(attributed, want)], busy_edges=dict(busy_edges),
                busy_ops=dict(busy_ops))


def hotspots(result, k=3):
    """the top k edges, ops and weights of a priced Result by attributed seconds (wait_comm + wait_devices); and the
    top k edges by NCCL / merge busy seconds and ops by compute busy seconds on the critical device (blame's busy)"""
    bl = result.blame
    edges = sorted(((e, sum(v), v) for e, v in bl["edges"].items()), key=lambda x: (-x[1], str(x[0])))
    ops = defaultdict(float)
    for (t, p, c), s, _ in edges:
        for op in {p, *(c.split("+") if c else ())} - {None}:
            ops[op] += s
    weights = sorted(((w, sum(v), v) for w, v in bl["weights"].items()), key=lambda x: (-x[1], x[0]))
    busy_e = sorted(bl.get("busy_edges", {}).items(), key=lambda x: (-x[1], str(x[0])))
    busy_o = sorted(bl.get("busy_ops", {}).items(), key=lambda x: (-x[1], x[0]))
    return dict(edges=edges[:k], ops=sorted(ops.items(), key=lambda x: (-x[1], x[0]))[:k], weights=weights[:k],
                busy_edges=busy_e[:k], busy_ops=busy_o[:k])


# ----------------------------------------------------------------------------------------------- Stage 2 search
NEIGHBOURS = 50                 # unseen neighbours wanted per beam member per round (the user's 40-60)
ATTEMPTS = 20                   # mutation draws per wanted neighbour before the member stops drawing
HOT = 0.8                       # share of mutations on the hotspot MacroOps
HOT_K = 3
STALL_ROUNDS, STALL_REL = 8, 5e-4
M4_EVERY, FINAL_TOP = 2, 5
OPERATORS = ("M1_TimeRoute", "M2_Propagate", "M3_Reanchor", "M3_Zigzag", "M3_Swap",
             "M5_Fence", "M6_BlockReshard")       # M5 / M6: additions to the user's M1-M4 (fullayer/m3b)
REGION_SIZES = (2, 4, 8)        # M6: the region's size limit, one drawn per move


@dataclass
class Candidate:
    macro_prog: Program         # the macro program (its params: the seed's, what milp.fuse sees)
    unpacked: Program           # the op program priced: unpacked, fused, params = its weight starts
    sig_hash: str
    s1_ms: float
    report: Result              # the pool's Result: breakdown, blame


def _spatial(fam):
    return tuple(d for d in fam.digits if is_spatial(d))


class Moves:
    """the Stage 2 mutation operators on the macro programs of coarse graph cg on mesh: general IR C moves on digits,
    routes, merges and the fence -- the user's M1-M3 (M1_TimeRoute, M2_Propagate, M3_Reanchor / M3_Zigzag /
    M3_Swap) and two additions (fullayer/m3b): M5_Fence (the program's fence before any MacroOp) and
    M6_BlockReshard (one MacroOp's other SpatialSpace option carried over a connected region); every family they
    write passes ir.check_family on every member (else the move is illegal); a fence's legality is lowering's"""

    def __init__(self, cg, mesh):
        self.cg, self.case, self.g = cg, cg.case, cg.case.g
        self.mesh, self.dims = mesh, dict(mesh)
        self.up, self.down = defaultdict(set), defaultdict(set)
        made = defaultdict(set)                     # class -> every MacroOp making it (G' alternatives included)
        for mc in cg.macros:
            for t in mc.outputs:
                made[t].add(mc.name)
        for mc in cg.macros:
            for t in mc.inputs:
                for p in made.get(t, ()):
                    self.up[mc.name].add(p)
                    self.down[p].add(mc.name)
        self._options = {}

    def macro(self, name):
        return self.cg.macro_by_name[name]

    def options(self, name):
        """the macro's spatial options (spatial.macro_digits: SpatialSpace's)"""
        if name not in self._options:
            self._options[name] = list(macro_digits(self.cg, self.macro(name), self.mesh))
        return self._options[name]

    def legal(self, fam):
        mc = self.macro(fam.op)
        if any(d.axis in mc.forbidden_spatial_axes for d in fam.digits):
            return False
        try:
            for f in member_family(self.cg, mc, fam).values():
                check_family(self.g, self.dims, f)
        except (Illegal, ValueError):
            return False
        return True

    def _members(self, mc, digits):
        return [(op, member_digits(self.g, digits, op)) for op in mc.ops]

    def route_options(self, mc, digits):
        """external input class -> the routes every member reading it may take (space.route_options)"""
        out = {}
        for op, ds in self._members(mc, digits):
            o = self.g.op_by_name(op)
            for t in mc.inputs:
                if t in o.inputs:
                    ok = route_options(self.g, o, ds, t)
                    out[t] = [r for r in out.get(t, ok) if r in ok]
        return out

    def is_partial(self, mc, digits):
        return any(partial(self.case, self.g.op_by_name(op), ds) for op, ds in self._members(mc, digits))

    def family(self, mc, digits, rng=None, like=None):
        """the macro family over `digits`: routes and merge drawn (rng) or carried from family `like` where still
        legal; "stream" and "consumer" otherwise (stream routes left unlisted)"""
        try:
            opts, part = self.route_options(mc, digits), self.is_partial(mc, digits)
        except ValueError:
            return None
        old = dict(like.routes) if like is not None else {}
        routes = {}
        for t in sorted(opts):
            r = rng.choice(opts[t]) if rng is not None else old.get(t) if old.get(t) in opts[t] else "stream"
            if r != "stream":
                routes[t] = r
        merge = (rng.choice(MERGES) if rng is not None else like.merge if like is not None else "consumer") \
            if part else "consumer"
        return Family(mc.name, digits, merge, "own", tuple(sorted(routes.items())))

    def time_digits(self, mc, spatial, rng):
        """0..MAX_TIME time digits drawn level by level from space.time_options over the macro's axes (unshifted n in
        SPLITS; shifted by a non-empty subset of the spatial digits), divisibility by space.cap applied"""
        top = {a: cap(self.g, a) for a in mc.axes}
        used = defaultdict(lambda: 1)
        for d in spatial:
            used[d.axis] *= d.n
        out = []
        for lvl in range(rng.randrange(MAX_TIME + 1)):
            opts = [o for o in time_options(list(mc.axes), spatial) if top[o[0]] % (used[o[0]] * o[1]) == 0]
            if not opts:
                break
            a, n, q = rng.choice(opts)
            used[a] *= n
            out.append(Digit(a, n, TIME[lvl], shift=q))
        return tuple(out)

    @staticmethod
    def remap(times, src_digits, spatial):
        """time digits of a family over src_digits onto another spatial tuple: each shift digit matched by (axis,
        extent, mesh dim); None when one has no match"""
        out = []
        for d in times:
            idx = []
            for j in d.shift:
                s = src_digits[j]
                hit = [i for i, x in enumerate(spatial) if (x.axis, x.n, x.role) == (s.axis, s.n, s.role)]
                if not hit:
                    return None
                idx.append(hit[0])
            out.append(Digit(d.axis, d.n, d.role, tuple(idx)))
        return tuple(out)

    # ---- the operators: {macro name: new family (None: not constructible)}, or None when the operator does not apply
    #      to the target or changes nothing; mutate rejects a move with an illegal family
    def time_route(self, fams, name, rng):
        """M1_TimeRoute: a contracting MacroOp's time digits redrawn (none, or up to MAX_TIME levels), its routes per
        input and its merge (partial outputs) redrawn among the legal ones"""
        mc, f = self.macro(name), fams[name]
        spatial = _spatial(f)
        times = self.time_digits(mc, spatial, rng)
        # A local prefix interleaves chunks of each block. Leave spatial shift indices intact.
        local = ()
        for axis in dict.fromkeys(d.axis for d in times):
            if any(d.axis == axis for d in spatial):
                continue
            split = math.prod(d.n for d in times if d.axis == axis)
            opts = [n for n in LOCALS if cap(self.g, axis) % (split * n) == 0]
            if opts and rng.getrandbits(1):
                local += (Digit(axis, rng.choice(opts), LOCAL),)
        new = self.family(mc, spatial + local + times, rng=rng)
        return {name: new} if new != f else None

    def propagate(self, fams, name, rng):
        """M2_Propagate: a contracting MacroOp's time digits, route and merge carried onto its adjacent upstream /
        downstream / both MacroOps where they are compatible (axes present, shift digits matched)"""
        f = fams[name]
        if not timed(f.digits):
            return None
        times = tuple(d for d in f.digits if not is_spatial(d))
        side = rng.choice(("up", "down", "both"))
        near = (self.up[name] if side != "down" else set()) | (self.down[name] if side != "up" else set())
        out = {}
        for n in sorted(x for x in near if x in fams):
            mc, fn = self.macro(n), fams[n]
            spatial = _spatial(fn)
            if any(d.axis not in mc.axes or d.role == LOCAL and any(s.axis == d.axis for s in spatial) for d in times):
                continue
            ts = self.remap(times, f.digits, spatial)
            if ts is None:
                continue
            like = Family(n, (), f.merge, "own", tuple({**dict(fn.routes), **dict(f.routes)}.items()))
            new = self.family(mc, spatial + ts, like=like)
            if new is not None and new != fn and self.legal(new):       # compatible: legal on that MacroOp
                out[n] = new
        return out or None

    def reanchor(self, fams, name, rng):
        """M3 boundary: a non-contracting MacroOp's spatial digits set to exactly those of its producer or consumer
        (its time digits kept when they remap onto them, else dropped; routes / merge kept where legal)"""
        mc, f = self.macro(name), fams[name]
        near = sorted(x for x in self.up[name] | self.down[name] if x in fams)
        if not near:
            return None
        sp = _spatial(fams[rng.choice(near)])
        if any(d.axis not in mc.axes for d in sp) or sp == _spatial(f):
            return None
        ts = self.remap(tuple(d for _, d in timed(f.digits)), f.digits, sp) or ()
        return {name: self.family(mc, sp + ts, like=f)}

    def first_split(self, fam):
        """(axis, extent, mesh dim, zigzag) of the first digit of the first causal axis the family splits, when that
        digit is spatial; else None"""
        for d in fam.digits:
            if self.g.axes[d.axis].has("causal"):
                return (d.axis, d.n, d.role, d.zigzag) if is_spatial(d) else None
        return None

    def zigzag(self, fams, name, rng):
        """M3 zigzag: the zigzag flag of the causal axis's first digit flipped over the maximal chain of adjacent
        MacroOps (producer / consumer) with the same first spatial split (axis, extent, mesh dim); all or nothing"""
        key = self.first_split(fams[name])
        if key is None:
            return None
        chain, todo = {name}, [name]
        while todo:
            x = todo.pop()
            for n in sorted(self.up[x] | self.down[x]):
                k = self.first_split(fams[n]) if n in fams else None
                if n not in chain and k is not None and k[:3] == key[:3]:
                    chain.add(n)
                    todo.append(n)
        out = {}
        for n in sorted(chain):
            f = fams[n]
            i = next(i for i, d in enumerate(f.digits) if d.axis == key[0])
            out[n] = replace(f, digits=f.digits[:i] + (replace(f.digits[i], zigzag=not key[3]),) + f.digits[i + 1:])
        return out

    def swap(self, fams, name, rng):
        """M3 swap: a contracting MacroOp set to another of its SpatialSpace options (spatial digits, merge consumer)"""
        f = fams[name]
        opts = [o for o in self.options(name) if o != f.digits]
        if not opts:
            return None
        return {name: Family(name, rng.choice(opts), "consumer")}

    @staticmethod
    def fence(prog, name):
        """M5_Fence: the program's fence before MacroOp `name` (before its first op in case order: coarsen.unpack;
        lower.py's barrier) set, or removed when it is there; one fence at most (the IR C space's bound, NOTES.md
        section 1.4), so setting it moves the program's fence"""
        return () if name in prog.fences else (name,)

    def anchored(self, mc, f, spatial):
        """MacroOp mc's family f with its spatial digits set to `spatial` (its time digits kept when they remap onto
        them, routes / merge where still legal); a contracting MacroOp: the SpatialSpace option itself, merge
        consumer, as M3_Swap"""
        if mc.is_contracting:
            return Family(mc.name, spatial, "consumer")
        return self.family(mc, spatial + (self.remap(tuple(d for _, d in timed(f.digits)), f.digits, spatial) or ()),
                           like=f)

    def region(self, fams, name, spatial, edges, limit):
        """M6's region: MacroOp `name` at the spatial digits `spatial` (one of its SpatialSpace options), those digits
        carried breadth first along `edges` (Moves.down: downstream, Moves.up: upstream; neighbours in name order) to
        at most `limit` MacroOps: a contracting MacroOp takes the option equal to the carried digits restricted to its
        axes, a non-contracting one exactly the carried digits when all their axes are its own; one that does not fit
        is a boundary (not taken, not crossed) -> {MacroOp: family}"""
        out = {name: self.anchored(self.macro(name), fams[name], spatial)}
        queue, seen = [(name, spatial)], {name}
        while queue and len(out) < limit:
            src, digits = queue.pop(0)
            for n in sorted(edges[src]):
                if n in seen or n not in fams or len(out) >= limit:
                    continue
                seen.add(n)
                mc = self.macro(n)
                sub = tuple(d for d in digits if d.axis in mc.axes)
                if mc.is_contracting and sub not in self.options(n) or not mc.is_contracting and sub != digits:
                    continue
                out[n] = self.anchored(mc, fams[n], sub)
                queue.append((n, sub))
        return out

    def reshard(self, fams, name, rng):
        """M6_BlockReshard: MacroOp `name` to another of its SpatialSpace options, carried over its downstream or
        upstream region (drawn) of at most a drawn REGION_SIZES MacroOps (Moves.region); "none" when nothing changes"""
        opts = [o for o in self.options(name) if o != _spatial(fams[name])]
        if not opts:
            return None
        out = self.region(fams, name, rng.choice(opts), self.down if rng.random() < 0.5 else self.up,
                          rng.choice(REGION_SIZES))
        out = {n: f for n, f in out.items() if f != fams[n]}
        return out or None

    def eligible(self, op, fams, name):
        mc = self.macro(name)
        if op in ("M1_TimeRoute", "M3_Swap"):
            return mc.is_contracting
        if op == "M2_Propagate":
            return mc.is_contracting and bool(timed(fams[name].digits))
        if op == "M3_Reanchor":
            return not mc.is_contracting and any(x in fams for x in self.up[name] | self.down[name])
        if op == "M5_Fence":
            return True
        if op == "M6_BlockReshard":
            return any(o != _spatial(fams[name]) for o in self.options(name))
        return self.first_split(fams[name]) is not None

    def hot(self, result):
        """three hotspot lists, each a set of MacroOps (through cg.op_to_macro) with their one-hop neighbours: the
        top HOT_K blame edges and ops (idle time on the critical device), the top HOT_K edges by NCCL / merge busy
        time and the top HOT_K ops by compute busy time on its compute stream (lns.hotspots)"""
        if result.blame is None:
            return []
        hs = hotspots(result, HOT_K)

        def macros(ops):
            core = {self.cg.op_to_macro[op] for op in ops if op in self.cg.op_to_macro}
            return core | {n for x in core for n in self.up[x] | self.down[x]}

        def edge_ops(edges):
            return {op for (t, p, c), *_ in edges for op in (p, *(c.split("+") if c else ())) if op}
        lists = [macros(edge_ops(hs["edges"]) | {op for op, _ in hs["ops"]}),
                 macros(edge_ops(hs["busy_edges"])), macros({op for op, _ in hs["busy_ops"]})]
        return [x for x in lists if x]

    def mutate(self, prog, hot, rng):
        """one mutation of macro program prog -> (new program or None, operator, status ok / illegal / none): the
        operator drawn uniformly among those with an eligible MacroOp; with probability HOT its target drawn from one
        of the hotspot lists `hot` (Moves.hot; the list drawn uniformly among those holding an eligible MacroOp, then
        the MacroOp uniformly), else uniformly among all eligible; "none": the operator does not apply to it or
        changes nothing"""
        fams = {f.op: f for f in prog.families}
        names = {op: [n for n in sorted(fams) if self.eligible(op, fams, n)] for op in OPERATORS}
        ops = [op for op in OPERATORS if names[op]]
        if not ops:
            return None, None, "none"
        op = rng.choice(ops)
        names = names[op]
        lists = [p for p in ([n for n in names if n in h] for h in hot) if p]
        name = rng.choice(rng.choice(lists)) if lists and rng.random() < HOT else rng.choice(names)
        if op == "M5_Fence":
            return replace(prog, fences=self.fence(prog, name)), op, "ok"
        fn = dict(M1_TimeRoute=self.time_route, M2_Propagate=self.propagate, M3_Reanchor=self.reanchor,
                  M3_Zigzag=self.zigzag, M3_Swap=self.swap, M6_BlockReshard=self.reshard)[op]
        new = fn(fams, name, rng)
        if new is None:
            return None, op, "none"
        if not all(f is not None and self.legal(f) for f in new.values()):
            return None, op, "illegal"
        return replace(prog, families=tuple(new.get(f.op, f) for f in prog.families)), op, "ok"


def _time_seeds(moves, program):
    """Try a legal time split per contraction before the budgeted, stochastic moves."""
    for i, f in enumerate(program.families):
        mc = moves.macro(f.op)
        if not mc.is_contracting:
            continue
        spatial = _spatial(f)
        for axis, n, shift in time_options(mc.axes, spatial):
            digits = spatial + (Digit(axis, n, TIME[0], shift),)
            candidate = moves.family(mc, digits, like=f)
            if candidate is not None and moves.legal(candidate):
                yield replace(program, families=program.families[:i] + (candidate,) + program.families[i+1:])
                break


def _select(cands, k):
    """the lowest-S1 candidate of every signature, by (S1, signature), the first k"""
    best = {}
    for c in cands:
        if c.sig_hash not in best or c.s1_ms < best[c.sig_hash].s1_ms:
            best[c.sig_hash] = c
    return sorted(best.values(), key=lambda c: (c.s1_ms, c.sig_hash))[:k]


def m4(pool, cg, cands_or_progs):
    """M4 on macro programs (seeds) or candidates: weight_coord_descent's starts priced through evaluate_macro (its S1
    asserted equal to the descent's); a candidate keeps its own starts when the descent's are not faster ->
    ([Candidate], evaluations)"""
    progs = [c.macro_prog if isinstance(c, Candidate) else c for c in cands_or_progs]
    cd, evals = pool.coordinate(cg, progs)
    ok = [(c, mp, r) for c, mp, r in zip(cands_or_progs, progs, cd) if r is not None and math.isfinite(r[1])]
    res = pool.evaluate_macro(cg, [mp for _, mp, _ in ok], [r[0] for _, _, r in ok])
    out = []
    for (c, mp, r), x in zip(ok, res):
        if x.illegal is not None or x.s1_ms != r[1]:
            raise AssertionError(f"M4 starts priced {x.s1_ms} ms ({x.illegal}), the descent found {r[1]} ms")
        new = Candidate(mp, x.program, x.signature, x.s1_ms, x)
        out.append(c if isinstance(c, Candidate) and c.s1_ms <= new.s1_ms else new)
    return out, evals


def t4(cs, mesh, prog):
    """T4 (step3/d4_solve.py's routine, D13): prog translated to the case's small instance (search.translate), every
    family checked there (ir.check_family; Illegal: not applicable), lowered (Illegal: not applicable, recorded as
    such) and executed by common/check"""
    from proto.ir_study.common.check import check
    from proto.ir_study.ir_c.search import translate
    small = case(cs.name, "small", mesh)
    try:
        ps = translate(prog, cs, small)
        for f in ps.families:
            check_family(small.g, dict(mesh), f)
        plan = lower(small, mesh, ps)
    except Illegal as e:
        return dict(applicable=False, reason=f"{type(e).__name__}: {e}"[:300])
    rep = check(small, plan)
    return dict(applicable=True, ok=rep.ok, max_error=max(rep.error.values()) if rep.error else None,
                violations=sorted(rep.violations))


def search_stage2(cg, mesh, m, tab, seeds, beam_width=12, budget_seconds=240.0, procs=PROCESSES, seed=0, fused=True):
    """Stage 2 (the user's section 5): a beam search over macro programs from `seeds`, every program priced by
    S1Pool.evaluate_macro (unpack -> milp.fuse -> weight starts -> S1) -> ([Candidate] best first, trace).
      init    seeds whose families fail ir.check_family dropped; M4 on each (weight_coord_descent from the aligned
              init); the top beam_width (one per signature)
      round   per beam member NEIGHBOURS unseen (canonical macro program) neighbours by Moves.mutate (hotspots of the
              member's own blame), each inheriting the member's weight starts; one batch through the pool; beam =
              the top beam_width of beam + neighbours, one per signature; every M4_EVERY rounds M4 on the beam
      stop    before a round predicted to end past budget_seconds -- its planned neighbours (beam x NEIGHBOURS) x
              the last round's seconds per neighbour (its wall less its M4), plus, when the round runs M4, the last
              round M4's wall (before one: the init M4's, scaled by the batches of `procs` it takes: beam vs seeds) --
              or after STALL_ROUNDS rounds improving the best by < STALL_REL
      finish  M4 on the top FINAL_TOP (memoized descents are not rerun), T4 on #1
    The trace records per round the operators of the generated neighbours and of those that entered the beam, and the
    #1's lineage (the operators from its seed)
    m and tab are the caller's (the workers load the same h100x8 machine and tables); Blocks.fallback is asserted
    empty in every worker on a full-size paired case.  fused=False: the objective is the unfused S1 (S1Pool(fused=False):
    every kernel own, no milp.fuse) -- the plans the H100 anchor executes"""
    t_start = time.perf_counter()
    cs, mesh = cg.case, tuple(tuple(d) for d in mesh)
    rng, mv = random.Random(seed), Moves(cg, mesh)
    pool = S1Pool(cs.name, mesh, procs, size=cs.size, fused=fused)
    trace = dict(case=cs.name, size=cs.size, mesh=mesh, beam_width=beam_width, budget_seconds=budget_seconds,
                 procs=procs, seed=seed, objective="fused S1" if fused else "unfused S1", rounds=[])
    try:
        legal = [s for s in seeds if all(mv.legal(f) for f in s.families)]
        seen = {canonical(s) for s in legal}
        origin = {}                                 # canonical macro program -> (operator, its parent's)
        t0 = time.perf_counter()
        init, evals = m4(pool, cg, legal)
        priced = [c.macro_prog for c in init]
        beam = _select(init, beam_width)
        m4_wall = (time.perf_counter() - t0) * math.ceil(beam_width / procs) / max(1, math.ceil(len(legal) / procs))
        per_plan = None                             # seconds per planned neighbour, the last round's
        trace["init"] = dict(seeds=len(seeds), illegal_family=len(seeds) - len(legal), priced=len(init),
                             m4_evaluations=evals, best_s1_ms=beam[0].s1_ms if beam else None,
                             wall_s=time.perf_counter() - t0)
        best, stall, r = (beam[0].s1_ms if beam else math.inf), 0, 0
        while beam and stall < STALL_ROUNDS:
            predicted = 0.0 if per_plan is None else \
                len(beam) * NEIGHBOURS * per_plan + (m4_wall if (r + 1) % M4_EVERY == 0 else 0.0)
            if time.perf_counter() - t_start + predicted > budget_seconds:
                break
            r += 1
            t0 = time.perf_counter()
            mps, starts, status, ops = [], [], defaultdict(int), defaultdict(int)
            for c in beam:
                hot, got = mv.hot(c.report), 0
                for _ in range(NEIGHBOURS * ATTEMPTS):
                    if got == NEIGHBOURS:
                        break
                    nb, op, st = mv.mutate(c.macro_prog, hot, rng)
                    if nb is not None and canonical(nb) in seen:
                        st = "seen"
                    status[st] += 1
                    if st != "ok":
                        continue
                    seen.add(canonical(nb))
                    origin[canonical(nb)] = (op, canonical(c.macro_prog))
                    mps.append(nb)
                    starts.append(c.unpacked.params)
                    ops[op] += 1
                    got += 1
            res = pool.evaluate_macro(cg, mps, starts)
            new = [Candidate(mp, x.program, x.signature, x.s1_ms, x) for mp, x in zip(mps, res) if x.illegal is None]
            priced.extend(c.macro_prog for c in new)
            beam = _select(beam + new, beam_width)
            fresh = {canonical(mp) for mp in mps}
            accepted = defaultdict(int)
            for c in beam:
                if canonical(c.macro_prog) in fresh:
                    accepted[origin[canonical(c.macro_prog)][0]] += 1
            m4_evals, t1 = 0, time.perf_counter()
            if r % M4_EVERY == 0:
                done, m4_evals = m4(pool, cg, beam)
                beam = _select(done, beam_width)
                m4_wall = time.perf_counter() - t1
            per_plan = (t1 - t0) / max(1, len(mps))
            gain = (best - beam[0].s1_ms) / best
            stall = stall + 1 if gain < STALL_REL else 0
            best = min(best, beam[0].s1_ms)
            trace["rounds"].append(dict(round=r, best_s1_ms=best, evaluations=len(mps), m4_evaluations=m4_evals,
                                        illegal_family=status["illegal"], illegal_priced=len(mps) - len(new),
                                        seen=status["seen"], no_target=status["none"], by_operator=dict(ops),
                                        accepted_by_operator=dict(accepted),
                                        predicted_s=predicted, wall_s=time.perf_counter() - t0,
                                        elapsed_s=time.perf_counter() - t_start))
        t0 = time.perf_counter()
        _log_search("generated", (Program(*key) for key in seen))
        _log_search("scored", priced)
        top, evals = m4(pool, cg, beam[:FINAL_TOP])
        beam = _select(top + beam[FINAL_TOP:], beam_width)
        trace["final"] = dict(m4_evaluations=evals, wall_s=time.perf_counter() - t0,
                              stop="stall" if stall >= STALL_ROUNDS else "budget" if beam else "empty")
        trace["t4"] = t4(cs, mesh, beam[0].unpacked) if beam else None
        lineage, k = [], canonical(beam[0].macro_prog) if beam else None
        while k in origin:
            lineage.append(origin[k][0])
            k = origin[k][1]
        trace["lineage"] = lineage[::-1]                # the #1's moves from its seed, first move first
        trace["elapsed_s"] = time.perf_counter() - t_start
    finally:
        pool.close()
    return beam, trace


# ----------------------------------------------------------------------------------------------- development seeds
def random_macro_program(cg, mesh, rng, moves=None):
    """a development seed until Stage 1 (M2) provides them: every MacroOp the case's default G' computes (its members
    computed under case.choice) at a uniformly drawn spatial option (spatial.macro_digits, SpatialSpace's options),
    merge consumer; no time digit, route, fence or weight start"""
    mv = moves or Moves(cg, tuple(tuple(d) for d in mesh))
    ops = set(computed(cg.case, cg.case.choice))
    return Program(tuple(Family(mc.name, rng.choice(mv.options(mc.name)), "consumer")
                         for mc in cg.macros if set(mc.ops) <= ops))


def own_signature(cs, mesh, prog, m, tab, blocks):
    """the signature hash of an op program as an expert is compared: milp.fuse, its own params, lowered"""
    fused, _ = fuse(cs, mesh, prog, m, tab, blocks)
    return signature_hash(cs, lower(cs, mesh, fused))


def _expert_signature(k):
    from proto.ir_study.ir_c import experts as E
    e = _ENV
    _, _, make = E.programs(e["cs"], e["mesh"])[k]
    try:
        prog = make()
        return {own_signature(e["cs"], e["mesh"], p, e["m"], e["tab"], e["blocks"])
                for p in (prog, replace(prog, params=()))}
    except (Illegal, ValueError, IndexError):
        return set()


def expert_signatures(cs, mesh, procs=PROCESSES):
    """the signature hashes of every expert (experts.programs) that lowers: own_signature at its own params and with
    params () (weights where read, a seed's convention), in `procs` worker processes"""
    from proto.ir_study.ir_c import experts as E
    mesh = tuple(tuple(d) for d in mesh)
    with Pool(procs, initializer=_init, initargs=(cs.name, mesh, cs.size)) as pool:
        return set().union(*pool.map(_expert_signature, range(len(E.programs(cs, mesh))), chunksize=1))
