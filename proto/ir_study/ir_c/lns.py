"""Stage 2 parts that do not depend on the coarsening (M3 preparation): a pool that prices IR C programs by S1, and the
hotspots of a priced plan from S1's blame walk.  Op level: a later MacroOp view maps ops through cg.op_to_macro.

S1Pool(case_name, mesh, processes=16).evaluate(programs, params) -> [Result], one per program, in order:
  workers   `processes` worker processes, each with its own case (common/cases.case(name, "full")), h100x8 machine and
            tables (price/machine.load) and common/cost.Blocks (its memo kept across calls); forked, so a trace or table
            the parent already loaded (cases._layer's, machine.load's caches) is inherited, not rebuilt
  per plan  the program with its params replaced by the given weight starts (ir.Program.params), lowered (lower.lower)
            and priced (common/cost.price); a lowering or pricing that raises Illegal or ValueError is "illegal" (S1
            inf, the error kept); every priced plan asserts Blocks.fallback is empty (no attention piece from the
            roofline); then its signature hash (sha1 of repr(common/signature.signature(...).key), first 10 hex, the
            naming of step3/d4_solve.py:144) and the blame data below
  memo      by `canonical` (the program as lower.py reads it: families by op, params by weight, choice by class, fences
            and each family's routes as sets); a program met before is not priced again (Result.cached)
  dedupe    S1Pool.best: signature hash -> (lowest-S1 Result, its memo key); S1Pool.distinct() sorted by S1
S1Pool.evaluate_macro(cg, macro_programs, params) -> [Result]: Stage 2's call on macro programs (coarsen.py): each one
  unpacked here (coarsen.unpack), then in a worker fused by milp.fuse over the unpacked program's own options and params
  (the call step3/b_baseline.py makes on an expert), its params replaced by the given weight starts, then as evaluate
  (a fuse raising Illegal or ValueError: illegal; Result.seconds adds fuse); memoized by ("fused", the canonical
  unpacked program, the starts by weight)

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
from proto.ir_study.ir_c.coarsen import unpack
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import fuse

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


def canonical(prog):
    """the program as a tuple independent of the listing order of what lower.py reads as maps or sets"""
    fams = sorted((replace(f, routes=tuple(sorted(f.routes))) for f in prog.families), key=lambda f: f.op)
    return (tuple(fams), tuple(sorted(prog.params, key=lambda p: p[0])), tuple(sorted(prog.choice)),
            tuple(sorted(prog.fences)))


def signature_hash(cs, plan):
    return hashlib.sha1(repr(signature(cs, plan).key).encode()).hexdigest()[:10]


def _init(case_name, mesh):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    _ENV.update(cs=cs, mesh=mesh, m=m, tab=tab, blocks=Blocks(cs, m, tab))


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
    if blocks.fallback:
        raise AssertionError(f"attention pieces priced by the roofline: {dict(blocks.fallback)}")
    sig = signature_hash(cs, plan)
    t3 = time.perf_counter()
    bl = blame(cs, prog, plan, rep)
    t4 = time.perf_counter()
    return Result(sig, rep.makespan * 1e3, rep.breakdown, bl, None,
                  dict(lower=t1 - t0, price=t2 - t1, signature=t3 - t2, blame=t4 - t3))


def _evaluate_fused(job):
    prog, params = job
    e = _ENV
    t0 = time.perf_counter()
    try:
        fused, _ = fuse(e["cs"], e["mesh"], prog, e["m"], e["tab"], e["blocks"])
    except (Illegal, ValueError) as ex:
        return Result(None, math.inf, None, None, f"{type(ex).__name__}: {ex}"[:300],
                      dict(failed=time.perf_counter() - t0))
    t1 = time.perf_counter()
    r = _evaluate(replace(fused, params=params))
    return replace(r, seconds=dict(fuse=t1 - t0, **r.seconds))


class S1Pool:
    def __init__(self, case_name, mesh, processes=PROCESSES):
        self.pool = Pool(processes, initializer=_init, initargs=(case_name, tuple(tuple(d) for d in mesh)))
        self.memo = {}              # memo key -> Result
        self.best = {}              # signature hash -> (Result, memo key): the lowest S1

    def evaluate(self, programs, params):
        progs = [replace(p, params=tuple(w)) for p, w in zip(programs, params, strict=True)]
        return self._map(_evaluate, [(canonical(p), p) for p in progs])

    def evaluate_macro(self, cg, macro_programs, params):
        jobs = []
        for mp, w in zip(macro_programs, params, strict=True):
            prog = unpack(cg, mp)
            jobs.append((("fused", canonical(prog), tuple(sorted(w, key=lambda p: p[0]))), (prog, tuple(w))))
        return self._map(_evaluate_fused, jobs)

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
    return dict(edges=dict(acc["edges"]), weights=dict(acc["weights"]), unattributed=acc["unattributed"],
                total=total, closure=[a - w for a, w in zip(attributed, want)])


def hotspots(result, k=3):
    """the top k edges, ops and weights of a priced Result by attributed seconds (wait_comm + wait_devices)"""
    bl = result.blame
    edges = sorted(((e, sum(v), v) for e, v in bl["edges"].items()), key=lambda x: (-x[1], str(x[0])))
    ops = defaultdict(float)
    for (t, p, c), s, _ in edges:
        for op in {p, *(c.split("+") if c else ())} - {None}:
            ops[op] += s
    weights = sorted(((w, sum(v), v) for w, v in bl["weights"].items()), key=lambda x: (-x[1], x[0]))
    return dict(edges=edges[:k], ops=sorted(ops.items(), key=lambda x: (-x[1], x[0]))[:k], weights=weights[:k])
