"""S1 of the IR C search plan: the full-size plan pricer.  price(case, plan, m, tab) -> Report prices a common.plan.Plan
lowered on the full-size case, on the machine (m, tab) = autokernel.price.machine.load(name).  Every price is IR-0's
price of the same library work (library tables and models only; nothing of ours is timed or fitted).  Model values,
for ranking plans.

Compute (a task: one block of one op; Blocks.compute)
  IR-0's price of the op on its block, replicated, on a copy of the graph whose axes have the block's extents
  (tools/check_ops.sliced_graph; a graph axis operands read as several op axes of different extents -- attention keys
  stored on the query axis -- is left whole and those op axes are cut over mesh dims instead: Blocks._tiling):
  price/leaf.op_time (leaf.py:258-303: an exact measured row of that local shape, else max(op_model, the
  launch floor)).  So a GEMM is op_model's table at the block's (M, N, K) (leaf.py:402-435), a bandwidth-bound op
  stream_time of the block's bytes + launches (leaf.py:417, :434, :516-525), a non-causal or decode attention
  op_model's attention paths at the block's shape (leaf.py:436-520).
  Causal attention: op_model's x0.5 (leaf.py:441) is wrong for off-diagonal blocks, so the block's visible region is
  cut into diagonal / full pieces (runtime/dispatch.py:125 _attention_interval_pieces); its keys (positional, clipped
  to the last query) are not cut.  When the attention runs regional library calls (serial.py:56-62): a block writing a
  partial (a ring step, a key part) is IR-0's regional step, _causal_piece_time (serial.py:65-104: region clear, per
  piece compute, per piece regional LSE merge); a block complete under the mask writes values in library calls: the
  per-piece compute lines only (_piece_compute) + the leaf's output copies (leaf.py:318-326).  Score-part forms: the
  whole leaf's price per visible pair at those heads x the block's visible pairs + a launch per piece
  (serial.py:124-127).
Merge
  folds every piece but one (an own piece is the accumulator); a piece an NCCL reduction delivered is already folded.
  Sum partials: the receiving fold of serial.py:348-351 (piece + its fp32 accumulator read and written).  Derived
  (online-softmax) partials are fp32 states (serial.py:152-159 state_bytes): a received piece 2 x its state bytes
  (:348-351); an own step result IR-0's accumulate fold (:301-309: 3 x 4 B per accumulated element after a regional
  causal call, else 5 x state + output bytes and 3 launches).  Partial Moves carry those state bytes (sum partials:
  the output dtype, transfer.lib_time's convention).
Moves
  the Moves of one (tensor, step, values or partials) form groups: the connected components of their src -> dst graph;
  n = the devices of a group (= the product of the mesh dims it crosses for every collective; on a flat mesh every
  move crosses the one dim, so a partner swap is a group of 2).  Realizations, by box algebra over the group (no names):
    rotation        every member sends to one member and receives from one: steps.piece_time (steps.py:43), NCCL or CE
    all-to-all      every ordered pair of the n members exchanges the same bytes B: NCCL all-to-all of B n + its
                    re-pack (transfer.py:146-157)
    reduce-scatter  sum partials, every member receives one box from every other member, the boxes disjoint (equal:
    / all-reduce    all-reduce): the NCCL collective, message = what a member holds before (+ re-pack as all-gather);
                    it folds the pieces it delivers (their Merges cost nothing for them)
    all-gather      two or more sources, the pieces of each one box, disjoint across sources, equal in size: the NCCL
                    all-gather of them covers the group (receivers may need a subset: a causal gather), message n x the
                    box, re-pack unless the boxes are consecutive rank blocks of the tensor's leading axis
                    (transfer.py:149-157)
    copy engine     always: copy_time (transfer.py:161-180), the busiest receiver's sum of peer_ce.time(b, bidir=True)
                    (a rotation: piece_time(ce), with its launch)
  NCCL collectives use transfer.mover_time (subgroup tables for n < 8).  The realization is the faster per group,
  partials counted with the folds they leave to the receivers (an approximation: not chosen jointly with the timeline).
Kernels
  tasks of one device with one kernel id are one launch.  Several: contraction-free computes of distinct ops only (no
  carried state: carry is off), priced as the sum of their prices minus IR-0's fusion savings along flow edges
  (search/fusion.py:12-17, :162-220): per member read of a piece another member wrote, its bytes / hbm.peak; per member
  output whose every reader is in the kernel (not a case output), its bytes / hbm.peak; one launch per joined task.
Timeline
  per device a compute stream (computes, merges, NCCL collectives: price/steps.py:81 occupies_sm) and a copy engine (CE
  copies, into the receiver), each in order of (step, plan list position); a task starts when its resources are free
  and the tasks that made its inputs present have finished (dependences = the creators of the pieces a task reads,
  replayed with the step semantics of common/plan.py); an NCCL collective starts when every member is ready.  The
  critical device's idle compute stream is split along the chain of predecessors that ended each gap (each finishing
  when the next starts): time a move (CE copy or NCCL collective) ran -> wait_comm, time another device's launch ran
  -> wait_devices.
Bookkeeping (common/plan.py V3): a piece lives from its creation to its last read, inputs and output values throughout
(a piece a Merge folds in part stays whole until its last read); weight bytes = Plan.inputs of the parameters.
"""
from __future__ import annotations

import copy
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import partial

from autokernel.mesh.ir import BLOCK, Mesh, Tiling, bytes_local, layout_of, local_size, merge_label_of
from autokernel.mesh.partial import partial_contract
from autokernel.price.leaf import _attention_output_copies, attn_waves, noncausal_attention_eff, op_time
from autokernel.price.leaf_tables import stream_time
from autokernel.price.serial import _causal_piece_time, visible_pairs
from autokernel.price.steps import piece_time
from autokernel.price.transfer import NCCL_OF, mover_time
from autokernel.runtime.dispatch import _attention_interval_pieces, attention_roles, dispatch, library_op
from autokernel.tools.check_ops import sliced_graph
from proto.ir_study.common.builders import (cov_boxes, coverage, covers, intersect, ivs, make_box, needed, project,
                                            union_box, union_cov)
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.common.signature import CONTRACTING

REDUCING = ("nccl:reduce-scatter", "nccl:all-reduce")


def nbytes(g, t, box):
    """bytes of tensor t over box"""
    return g.tensors[t].esize * math.prod(sum(hi - lo for lo, hi in ivs(g, box, a)) for a in leaves(g, t))


def _canon(g, cov):
    return None if cov is None else frozenset(make_box(g, dict(b.ranges)) for b in cov_boxes(cov))


# ----------------------------------------------------------------------------------------------- compute and merge
class Blocks:
    """IR-0 prices of the blocks of one case's ops and of its folds, memoized by shape"""

    def __init__(self, case, m, tab):
        self.g, self.m, self.tab = case.g, m, tab
        self.launch = m.launch("graph")
        self._graphs, self._memo = {}, {}                  # (sliced axes, mesh dims) -> graph copy; block -> seconds

    def compute(self, op_name, region):
        """seconds of op over region (a Compute's block)"""
        g = self.g
        op = g.op_by_name(op_name)
        ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
        causal = op.kind == "attention" and op.spec.get("causal")
        key = (op_name, tuple(sorted(ext.items())),
               tuple(ivs(g, region, op.spec[a]) for a in ("query_axis", "key_axis")) if causal else ())
        if key not in self._memo:
            self._memo[key] = self._causal(op, ext, region, *key[2]) if causal else self._leaf(op, ext)
        return self._memo[key]

    def _tiling(self, op, ext, skip=()):
        """(graph, Tiling) whose local shape of op is the block's, `skip`'s axes left whole: a copy of the graph with
        every restricted axis sliced to the block's extent (tools/check_ops.sliced_graph), but a graph axis operands
        read under several op axes of different extents (a rename: attention keys stored on the query axis): those op
        axes are cut over mesh dims of their own instead, IR-0's layouts carrying the rename"""
        g, req = self.g, defaultdict(set)                   # graph axis -> the op axes whose extent it must have
        for a in op.iter_axes:
            req[a].add(a)
        for t in dict.fromkeys(op.inputs + op.outputs):
            ren = op.spec.get("rename", {}).get(t, {})
            for x in leaves(g, t):
                req[x].add(ren.get(x, x))
        req = {x: ys - set(skip) for x, ys in req.items() if x not in skip and ys - set(skip)}
        cut = {y for ys in req.values() if len({ext[y] for y in ys}) > 1 for y in ys}
        sliced = tuple(sorted((x, ext[min(ys)]) for x, ys in req.items()
                              if not (ys | {x}) & cut and ext[min(ys)] != g.axes[x].size))
        cuts = [(a, g.axes[a].size // ext[a]) for a in sorted(cut) if ext[a] != g.axes[a].size]
        if any(g.axes[a].size % f for a, f in cuts):
            raise ValueError(f"{op.name}: a block extent {ext} does not divide its axis")
        dims = tuple((f"_b{i}", f) for i, (_, f) in enumerate(cuts))
        if (sliced, dims) not in self._graphs:
            out = g
            for x, n in sliced:
                out = sliced_graph(out, x, n)
            if dims:
                if out is g:
                    out = copy.copy(g)
                    out.__dict__ = {k: v for k, v in g.__dict__.items() if not k.endswith("_memo")}
                out.mesh = Mesh(dims)
            self._graphs[(sliced, dims)] = out
        return self._graphs[(sliced, dims)], Tiling("mesh", op.name,
                                                    tuple((u, a, BLOCK) for (u, _), (a, _) in zip(dims, cuts)))

    def _leaf(self, op, ext, skip=()):
        gm, tiling = self._tiling(op, ext, skip)
        return op_time(gm, op, tiling, self.m, self.tab)

    def _causal(self, op, ext, region, rows, cols):
        """the sequence axes are positional (the pieces carry them): IR-0's per-row / per-key rates are taken with both
        whole; the output copies of a complete block with its rows"""
        g, m = self.g, self.m
        lop = library_op(g, op)
        flash = dispatch(g, op) == "flash"
        pieces = _attention_interval_pieces(rows, cols, True, prefix=flash)
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        if not _regional(g, lop):
            whole = visible_pairs(((0, g.axes[qa].size),), ((0, g.axes[ka].size),))
            pairs = sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces)
            return self._leaf(op, ext, (qa, ka)) * (pairs / whole) + len(pieces) * self.launch
        gm, tiling = self._tiling(op, ext, (qa, ka))
        complete = all(cov is None or covers(g, cov_boxes(cov), needed(g, op, o, project(g, op, region, o)))
                       for o in op.outputs for cov in [coverage(g, op, o, region)])
        if not complete:
            return _causal_piece_time(gm, lop, tiling, m, flash)(pieces, sum(hi - lo for lo, hi in rows))
        go, to = self._tiling(op, ext, (ka,))
        return _piece_compute(gm, lop, tiling, m, flash, pieces) + _attention_output_copies(go, lop, to, m)

    def summed(self, op, out, cov):
        """partials of op's output `out` with coverage cov merge by a plain sum"""
        return all(merge_label_of(self.g, op, out, a) == "sum" for a in _axes(cov))

    def _lse(self, op, out, cov):
        """the contract of those partials keeps a running max (online softmax)"""
        return any(c is not None and any(acc.kind == "max" for acc in c.accs)
                   for c in (partial_contract(self.g, op, out, a) for a in _axes(cov)))

    def state(self, op, out, cov, box):
        """bytes of a partial piece of op's output over box: the output dtype for a sum, else IR-0's fp32 state with
        its row statistics (price/serial.py:152-159 state_bytes)"""
        g = self.g
        b = nbytes(g, out, box)
        if self.summed(op, out, cov):
            return b
        n = b // g.tensors[out].esize
        inner = [g.axes[a].size for a in g.tensors[out].axes if g.axes[a].has("inner")]
        return 4 * (n + (2 * n // inner[0] if inner and self._lse(op, out, cov) else 0))

    def fold(self, op, out, cov, box, own):
        """seconds of folding one partial piece of op's output over box into an accumulator: a received piece by
        serial.py:348-351, an own step result of a derived contract by IR-0's accumulate fold (serial.py:301-309)"""
        g, m = self.g, self.m
        if self.summed(op, out, cov):
            b = nbytes(g, out, box)
            return stream_time(m, b + 8 * b // g.tensors[out].esize) + self.launch
        if not own:
            return stream_time(m, 2 * self.state(op, out, cov, box)) + self.launch
        ren = op.spec.get("rename", {})
        at = {ren.get(out, {}).get(x, x): ivs(g, box, x) for x in leaves(g, out)}
        acc = [(o, make_box(g, {x: at.get(ren.get(o, {}).get(x, x), ((0, g.axes[x].size),)) for x in leaves(g, o)}))
               for o in op.outputs if set(_axes(cov)) <= set(op.out_contract(o))]
        if op.kind == "attention" and op.spec.get("causal") and _regional(g, library_op(g, op)):
            return stream_time(m, 3 * 4 * sum(nbytes(g, o, b) // g.tensors[o].esize for o, b in acc)) + self.launch
        lse = [(o, b) for o, b in acc if self._lse(op, o, cov)]
        traffic = sum(5 * self.state(op, o, cov, b) + nbytes(g, o, b) for o, b in lse)
        return stream_time(m, traffic) + (3 * self.launch if lse else 0.0)


def _axes(cov):
    """the contract axes a coverage restricts"""
    return {a for c in cov_boxes(cov) for a, _ in c.ranges}


def _piece_compute(g, op, tiling, m, flash, pieces):
    """the per-piece compute lines of IR-0's regional attention calls, summed (max(pair compute, resident bytes) +
    launch per piece): copied from price/serial.py:69-81 and :92-97 (_causal_piece_time), without the region clear
    (:85-91) and the per-piece regional LSE merge (:98-101) of a step writing into a carried accumulator.
    test_cost.test_piece_compute_plus_regional_terms checks this + those terms == _causal_piece_time"""
    q, k, v = op.inputs
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    instances = math.prod(math.prod(local_size(g, op, tiling, a) for a in axes)
                          for axes in attention_roles(g, op, q)[1:3])
    score, value = (math.prod(local_size(g, op, tiling, a) for a in attention_roles(g, op, t)[4]) for t in (q, v))
    q_bytes = bytes_local(g, layout_of(g, q, tiling, "in")) / local_size(g, op, tiling, qa)
    kv_bytes = sum(bytes_local(g, layout_of(g, t, tiling, "in")) for t in (k, v)) / local_size(g, op, tiling, ka)
    out_bytes = instances * (value * g.tensors[q].esize + 4)
    hbm, tc, sms = m.memories["hbm"].peak, m.gpu.compute["tc"], m.gpu.sms
    dense_eff = 1.0 if flash else noncausal_attention_eff(m.name.split("x")[0], tc, hbm, sms)
    total = 0.0
    for _, rows, _, keys, causal in pieces:
        pairs = rows * (2 * keys - rows + 1) // 2 if causal else rows * keys
        eff = 1.0 if causal else dense_eff
        compute = 2 * (score + value) * instances * pairs / (tc * eff * attn_waves(rows, instances, sms))
        resident = (rows * (q_bytes + out_bytes) + keys * kv_bytes) / hbm
        total += max(compute, resident) + m.launch("graph")
    return total


def _regional(g, op):
    """IR-0 prices this causal attention per regional library call by shape (serial.py:56-62 _causal_step_uses_shape;
    its serial-axis condition holds for every block, which cuts both sequence axes)"""
    return (not op.spec.get("position_mask") and len(op.inputs) == 3
            and all(g.tensors[t].dtype in ("bf16", "fp16") for t in op.inputs)
            and dispatch(g, op) in ("cudnn", "flash"))


# ----------------------------------------------------------------------------------------------- moves
@dataclass
class Group:
    """one connected component of the Moves of one (tensor, step, values or partials)"""
    tensor: str
    step: int
    moves: list                       # plan task indices
    members: tuple
    n: int                            # devices taking part
    kind: str                         # rotation | all-to-all | reduce-scatter | all-reduce | all-gather | p2p
    options: dict                     # "ce" | "nccl:<kind>" -> seconds of the transfer
    ce_into: dict                     # receiver -> seconds of its copies (the "ce" realization)
    chosen: str = ""

    @property
    def seconds(self):
        return self.options[self.chosen]


def _rank_blocks(g, t, pieces):
    """the pieces (in group order) are consecutive single intervals of t's leading leaf axis and equal elsewhere: the
    layout a library collective reads / writes without a re-pack (transfer.py:149-157)"""
    lead, *rest = leaves(g, t)
    if any(ivs(g, p, a) != ivs(g, pieces[0], a) for p in pieces for a in rest):
        return False
    iv = [ivs(g, p, lead) for p in pieces]
    return all(len(x) == 1 for x in iv) and all(x[0][1] == y[0][0] for x, y in zip(iv, iv[1:]))


def _group(g, mesh, m, moves, idx, size, fold, summed):
    """the Group of `moves` (plan task indices idx; one component).  size(box): the bytes a move carries; fold(cov,
    box): the receiving fold of one partial piece; summed: the partials merge by a plain sum"""
    t, step, partials = moves[0].tensor, moves[0].step, moves[0].coverage is not None
    launch = m.launch("graph")
    members = tuple(sorted({x for mv in moves for x in (mv.src, mv.dst)}))
    n = len(members)
    dims = tuple(u for u in mesh.names if any(mesh.coord(mv.src, u) != mesh.coord(mv.dst, u) for mv in moves))
    rank = lambda d: mesh.index_in(d, dims)                     # noqa: E731
    sent, pair = defaultdict(list), defaultdict(list)
    ce, folds = defaultdict(float), defaultdict(float)
    for mv in moves:
        sent[mv.src].append(mv.box)
        pair[(mv.src, mv.dst)].append(mv.box)
        ce[mv.dst] += m.movers["peer_ce"].time(size(mv.box), bidir=True)
        if partials:
            folds[mv.dst] += fold(mv.coverage, mv.box)
    pair_bytes = {k: sum(size(b) for b in v) for k, v in pair.items()}
    srcs, dsts = Counter(s for s, _ in pair), Counter(d for _, d in pair)
    nccl = {}
    if n > 1 and all(srcs[d] == 1 and dsts[d] == 1 for d in members):
        ce = {d: piece_time(m, "ce", b) for (_, d), b in pair_bytes.items()}
        nccl["rotation"] = piece_time(m, "nccl", max(pair_bytes.values()), n)
    complete = len(pair) == n * (n - 1)
    if complete and len(set(pair_bytes.values())) == 1:
        held = next(iter(pair_bytes.values())) * n
        nccl["all-to-all"] = mover_time(m, NCCL_OF["all_to_all"], held, n) + stream_time(m, 2 * held) + launch
    if partials and summed and complete:
        box = {d: union_box(g, [b for s in members if s != d for b in pair[(s, d)]]) for d in members}
        if all(box[d] is not None and covers(g, pair[(s, d)], box[d]) for d in members for s in members if s != d):
            if len(set(box.values())) == 1:
                nccl["all-reduce"] = mover_time(m, NCCL_OF["all_reduce"], size(box[members[0]]), n)
            elif all(intersect(g, box[d], box[e]) is None for d in members for e in members if d < e):
                held = sum(size(b) for b in box.values())
                nccl["reduce-scatter"] = mover_time(m, NCCL_OF["reduce_scatter"], held, n) + (
                    0.0 if _rank_blocks(g, t, [box[d] for d in sorted(members, key=rank)])
                    else stream_time(m, 2 * held) + launch)
    piece = {s: union_box(g, bs) for s, bs in sent.items()}
    if len(piece) > 1 and all(p is not None for p in piece.values()) \
            and len({size(p) for p in piece.values()}) == 1 \
            and all(intersect(g, piece[s], piece[r]) is None for s in piece for r in piece if s < r):
        held = n * size(next(iter(piece.values())))
        nccl["all-gather"] = mover_time(m, NCCL_OF["all_gather"], held, n) + (
            0.0 if _rank_blocks(g, t, [piece[s] for s in sorted(piece, key=rank)])
            else stream_time(m, 2 * held) + launch)
    exact = complete and all(len({tuple(pair[(s, d)]) for d in members if d != s}) == 1 for s in members)
    kinds = ("rotation", "reduce-scatter", "all-reduce") + \
        (("all-gather", "all-to-all") if exact else ("all-to-all", "all-gather"))
    kind = next((k for k in kinds if k in nccl), "p2p")
    options = {"ce": max(ce.values()), **{f"nccl:{k}": v for k, v in nccl.items()}}
    left = max(folds.values(), default=0.0)

    def total(r):
        if r == "ce":
            return max(ce[d] + folds[d] for d in ce)
        return options[r] + (0.0 if r in REDUCING else left)
    return Group(t, step, list(idx), members, n, kind, options, dict(ce), min(options, key=total))


# ----------------------------------------------------------------------------------------------- the plan
@dataclass
class Node:
    """one launch on the timeline: a kernel (computes / merge), an NCCL collective, or a receiver's CE copies"""
    name: str
    kind: str                         # compute | merge | nccl | ce
    res: tuple                        # (("compute" | "copy", device), ...)
    order: tuple                      # (step, plan list position)
    tasks: list                       # plan task indices
    deps: set = field(default_factory=set)
    dur: float = 0.0
    saved: float = 0.0                # fusion savings (included in dur)
    start: float = 0.0
    finish: float = 0.0
    after: int | None = None          # the predecessor (dependence or resource) finishing last: what start waited for


@dataclass(eq=False)
class _Piece:
    tensor: str
    box: object
    cov: frozenset | None
    node: int | None                  # the creating node (None: a plan input)
    born: int
    last: int
    received: bool = False            # delivered by a move
    reduced: bool = False             # delivered by an NCCL reduction (its fold is done)
    readers: set = field(default_factory=set)
    folded: list = field(default_factory=list)


@dataclass
class Report:
    makespan: float
    critical: int                     # the device finishing last
    breakdown: dict                   # on the critical device: seconds of compute / merge / nccl (its compute stream),
                                      # idle (compute stream) = wait_comm (moves on the chain that ended a gap) +
                                      # wait_devices (other devices' launches on it), ce (its copy engine,
                                      # overlapped), fused (savings), kernels (launches on its compute stream), launch
                                      # (kernels x launch)
    busy: dict                        # device -> {"compute": s, "copy": s}
    peak_bytes: dict                  # device -> peak resident bytes (V3 bookkeeping)
    weight_bytes: dict                # device -> bytes of the parameters it starts with
    groups: list                      # Group per move component
    nodes: list                       # Node per launch


class _Run:
    def __init__(self, case, plan, blocks):
        self.case, self.plan, self.g, self.blocks = case, plan, case.g, blocks
        self.mesh = Mesh(tuple(tuple(d) for d in plan.mesh))
        self.choice = {**case.choice, **plan.choice}
        self.tasks = plan.tasks
        self.nodes, self.node_of, self.io = [], {}, {}
        self.held = defaultdict(list)                       # (device, tensor) -> [_Piece]
        self.pieces = []                                    # (device, _Piece), every piece
        self.folds = defaultdict(float)                     # merge node -> seconds
        self.kernels()
        self.groups = self.transfers()
        self.replay()
        self.durations()
        schedule(self.nodes)

    def producer(self, t):
        op = self.g.op_by_name(self.choice[t])
        return op, next(o for o in op.outputs if self.case.class_of[o] == t)

    def add(self, name, kind, res, order, tasks):
        self.nodes.append(Node(name, kind, tuple(res), order, list(tasks)))
        for i in tasks:
            self.node_of[i] = len(self.nodes) - 1

    def kernels(self):
        launches = defaultdict(list)
        for i, t in enumerate(self.tasks):
            if isinstance(t, (Compute, Merge)):
                launches[(t.dev, t.kernel)].append(i)
        for (dev, kernel), idx in launches.items():
            ts = [self.tasks[i] for i in idx]
            if len(ts) > 1 and (any(not isinstance(t, Compute) or self.g.op_by_name(t.op).kind in CONTRACTING
                                    for t in ts) or len({t.op for t in ts}) < len(ts)):
                raise ValueError(f"kernel {kernel} on device {dev}: {len(ts)} tasks with a contraction, a merge or "
                                 f"several blocks of one op (carried state is off)")
            kind = "merge" if isinstance(ts[0], Merge) else "compute"
            what = ts[0].tensor if kind == "merge" else "+".join(t.op for t in ts)
            self.add(f"{kind} {what} @{dev}", kind, [("compute", dev)], (min(t.step for t in ts), idx[0]), idx)

    def transfers(self):
        g, by = self.g, defaultdict(list)
        for i, t in enumerate(self.tasks):
            if isinstance(t, Move):
                by[(t.tensor, t.step, t.coverage is not None)].append(i)
        groups = []
        for (t, step, partials), idx in by.items():
            size, fold, summed = partial(nbytes, g, t), None, None
            if partials:
                op, out = self.producer(t)
                cov = self.tasks[idx[0]].coverage
                summed = all(self.blocks.summed(op, out, self.tasks[i].coverage) for i in idx)
                size, fold = partial(self.blocks.state, op, out, cov), partial(self.blocks.fold, op, out, own=False)
            for comp in _components([(i, self.tasks[i]) for i in idx]):
                grp = _group(g, self.mesh, self.blocks.m, [self.tasks[i] for i in comp], comp, size, fold, summed)
                groups.append(grp)
                if grp.chosen == "ce":
                    for d in grp.ce_into:
                        mine = [i for i in comp if self.tasks[i].dst == d]
                        self.add(f"ce {t} ->{d}", "ce", [("copy", d)], (step, mine[0]), mine)
                else:
                    self.add(f"{grp.chosen} {t}", "nccl", [("compute", d) for d in grp.members], (step, comp[0]), comp)
        return groups

    # ---- the plan's step semantics: moves read the end of the previous step and deliver at the end of theirs; a
    # device's computes and merges of one step run in list order
    def replay(self):
        g = self.g
        resident = {w: c for c, w in g.extraction.residents.items() if self.choice.get(c) == w}
        end = max((t.step for t in self.tasks), default=0) + 1
        for t, places in self.plan.inputs.items():
            for dev, box in places:
                self.keep(dev, _Piece(resident.get(t, t), make_box(g, dict(box.ranges)), None, None, -1, end))
        by = defaultdict(list)
        for i, t in enumerate(self.tasks):
            by[t.step].append(i)
        absorbed = {i for grp in self.groups if grp.chosen in REDUCING for i in grp.moves}
        for s in sorted(by):
            arriving = [self.move(i, i in absorbed) for i in by[s] if isinstance(self.tasks[i], Move)]
            for i in by[s]:
                if isinstance(self.tasks[i], Compute):
                    self.compute(i)
                elif isinstance(self.tasks[i], Merge):
                    self.merge(i)
            for dev, p in arriving:
                self.keep(dev, p)
        for dev, p in self.pieces:
            if p.tensor in self.plan.outputs and p.cov is None:
                p.last = end

    def keep(self, dev, p):
        self.held[(dev, p.tensor)].append(p)
        self.pieces.append((dev, p))

    def read(self, i, pieces, what):
        if not pieces:
            raise ValueError(f"task {i} {self.tasks[i]!r}: {what} not held")
        node = self.node_of[i]
        for p in pieces:
            p.last = max(p.last, self.tasks[i].step)
            p.readers.add(node)
            if p.node is not None and p.node != node:
                self.nodes[node].deps.add(p.node)
        return {p.node for p in pieces}

    def values(self, dev, t, box):
        return [p for p in self.held[(dev, t)] if p.cov is None and intersect(self.g, p.box, box) is not None]

    def compute(self, i):
        g, c = self.g, self.tasks[i]
        op = g.op_by_name(c.op)
        reads, writes = [], []
        for t in dict.fromkeys(op.inputs):
            need = project(g, op, c.region, t)
            got = self.values(c.dev, t, need)
            if not covers(g, [p.box for p in got], need):
                raise ValueError(f"task {i} {c!r}: {t}{need} not held as values")
            reads.append((nbytes(g, t, need), self.read(i, got, t)))
        for out in op.outputs:
            p = _Piece(self.case.class_of[out], project(g, op, c.region, out),
                       _canon(g, coverage(g, op, out, c.region)), self.node_of[i], c.step, c.step)
            self.keep(c.dev, p)
            writes.append((nbytes(g, out, p.box), p))
        self.io[i] = reads, writes

    def move(self, i, reduced):
        g, mv = self.g, self.tasks[i]
        box, cov = make_box(g, dict(mv.box.ranges)), _canon(g, mv.coverage)
        if cov is None:
            got = self.values(mv.src, mv.tensor, box)
            if not covers(g, [p.box for p in got], box):
                got = []
        else:
            got = [p for p in self.held[(mv.src, mv.tensor)] if p.cov == cov and covers(g, [p.box], box)][:1]
        self.read(i, got, f"{mv.tensor}{box} on {mv.src}")
        return mv.dst, _Piece(mv.tensor, box, cov, self.node_of[i], mv.step, mv.step, True, reduced and cov is not None)

    def merge(self, i):
        g, mg = self.g, self.tasks[i]
        box = make_box(g, dict(mg.box.ranges))
        parts = [p for p in self.held[(mg.dev, mg.tensor)] if p.cov is not None and covers(g, [p.box], box)
                 and not any(intersect(g, f, box) for f in p.folded)]
        self.read(i, parts, f"partials of {mg.tensor}{box}")
        for p in parts:
            p.folded.append(box)
        op, out = self.producer(mg.tensor)
        covs = [b for p in parts for b in p.cov]
        cov = None if covers(g, covs, needed(g, op, out, box)) else _canon(g, union_cov(g, covs))
        self.keep(mg.dev, _Piece(mg.tensor, box, cov, self.node_of[i], mg.step, mg.step))
        base = next((p for p in parts if not p.received), parts[0])          # the accumulator
        self.folds[self.node_of[i]] += sum(self.blocks.fold(op, out, p.cov, box, own=not p.received)
                                           for p in parts if p is not base and not p.reduced)

    def durations(self):
        bl, hbm = self.blocks, self.blocks.m.memories["hbm"].peak
        for k, node in enumerate(self.nodes):
            if node.kind == "merge":
                node.dur = self.folds[k]
            elif node.kind == "compute":
                cs = [self.tasks[i] for i in node.tasks]
                if len(cs) > 1:
                    node.saved = (len(cs) - 1) * bl.launch + self.fused(k) / hbm
                node.dur = sum(bl.compute(c.op, c.region) for c in cs) - node.saved
        for grp in self.groups:
            for i in grp.moves:
                self.nodes[self.node_of[i]].dur = grp.ce_into[self.tasks[i].dst] if grp.chosen == "ce" else grp.seconds

    def fused(self, k):
        """bytes a kernel of several computes does not move: reads of pieces it wrote itself, and writes of pieces
        read only inside it (case outputs excepted)"""
        out = 0
        for i in self.nodes[k].tasks:
            reads, writes = self.io[i]
            out += sum(b for b, creators in reads if creators == {k})
            out += sum(b for b, p in writes if p.readers and p.readers <= {k} and p.tensor not in self.plan.outputs)
        return out

    def report(self):
        nodes, launch = self.nodes, self.blocks.launch
        world = self.mesh.world
        busy = {d: {"compute": 0.0, "copy": 0.0} for d in range(world)}
        end = {d: 0.0 for d in range(world)}
        for node in nodes:
            for eng, d in node.res:
                busy[d][eng] += node.dur
                end[d] = max(end[d], node.finish)
        makespan = max(end.values(), default=0.0)
        crit = max(end, key=lambda d: (end[d], -d))
        mine = sorted((nd for nd in nodes if ("compute", crit) in nd.res), key=lambda nd: nd.order)
        parts = {k: sum((nd.dur for nd in mine if nd.kind == k), 0.0) for k in ("compute", "merge", "nccl")}
        wait, prev = {"wait_comm": 0.0, "wait_devices": 0.0}, 0.0

        def blame(t, b, floor):
            """split the wait (floor, t] along the chain of predecessors that ended it (each finishes when the next
            starts): a move's run counts as communication, another device's launch as waiting for that device"""
            while t > floor and b is not None:
                nd = nodes[b]
                wait["wait_comm" if nd.kind in ("ce", "nccl") else "wait_devices"] += t - max(nd.start, floor)
                t, b = nd.start, nd.after
        for nd in mine:
            blame(nd.start, nd.after, prev)
            prev = nd.finish
        last = max((k for k, nd in enumerate(nodes) if any(d == crit for _, d in nd.res)),
                   key=lambda k: nodes[k].finish)
        blame(makespan, last, prev)                         # after its last launch: copies into it still running
        breakdown = dict(parts, idle=makespan - sum(parts.values()), **wait, ce=busy[crit]["copy"],
                         fused=sum(nd.saved for nd in mine), kernels=len(mine), launch=len(mine) * launch)
        steps = sorted({t.step for t in self.tasks})
        peak = {}
        for d in range(world):
            mine = [(p.born, max(p.last, p.born), nbytes(self.g, p.tensor, p.box)) for dev, p in self.pieces
                    if dev == d]
            peak[d] = max((sum(b for lo, hi, b in mine if lo <= s <= hi) for s in steps), default=0)
        weights = {d: 0 for d in range(world)}
        resident = {w: c for c, w in self.g.extraction.residents.items() if self.choice.get(c) == w}
        for t, places in self.plan.inputs.items():
            if t in self.case.params:
                for dev, box in places:
                    weights[dev] += nbytes(self.g, resident.get(t, t), box)
        return Report(makespan, crit, breakdown, busy, peak, weights, self.groups, nodes)


def _components(moves):
    """index lists of the connected components of the moves' src -> dst graph, in plan order"""
    root = {}

    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x
    for _, mv in moves:
        root[find(mv.src)] = find(mv.dst)
    comps = defaultdict(list)
    for i, mv in moves:
        comps[find(mv.src)].append(i)
    return list(comps.values())


def schedule(nodes):
    """start / finish of every node: after its dependences and the previous node of each of its resources (in-order
    queues by Node.order); raises on a cycle (a kernel whose members wait for work that waits for the kernel)"""
    queues = defaultdict(list)
    for k, node in enumerate(nodes):
        for r in node.res:
            queues[r].append(k)
    preds = [set(node.deps) for node in nodes]
    for q in queues.values():
        q.sort(key=lambda k: nodes[k].order)
        for a, b in zip(q, q[1:]):
            preds[b].add(a)
    succ, left = defaultdict(list), [len(p) for p in preds]
    for k, ps in enumerate(preds):
        for p in ps:
            succ[p].append(k)
    ready = [k for k, n in enumerate(left) if n == 0]
    done = 0
    while ready:
        k = ready.pop()
        node = nodes[k]
        node.start, node.after = max(((nodes[p].finish, p) for p in preds[k]), default=(0.0, None))
        node.finish = node.start + node.dur
        done += 1
        for s in succ[k]:
            left[s] -= 1
            if left[s] == 0:
                ready.append(s)
    if done < len(nodes):
        raise ValueError(f"the plan's launches wait for each other in a cycle ({len(nodes) - done} unscheduled)")


def price(case, plan, m, tab, blocks=None) -> Report:
    """the timeline and bookkeeping of a full-size plan; blocks: a Blocks of (case, m, tab) to reuse its memo"""
    return _Run(case, plan, blocks or Blocks(case, m, tab)).report()
