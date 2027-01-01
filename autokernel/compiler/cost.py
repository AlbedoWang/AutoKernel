"""S1 of the Block IR search plan: the full-size plan pricer.  price(case, plan, m, tab) -> Report prices a common.plan.TaskGraph
lowered on the full-size case, on the machine (m, tab) = autokernel.price.machine.load(name).  Every price is IR-0's
price of the same library work (library tables and models only; nothing of ours is timed or fitted).  Model values,
for ranking plans.

Compute (a task: one block of one op; Blocks.compute)
  IR-0's price of the op on its block, replicated, on a copy of the graph whose axes have the block's extents
  (tools/check_ops.sliced_graph; a graph axis operands read as several op axes of different extents -- attention keys
  stored on the query axis -- is left whole and those op axes are cut over mesh dims instead: Blocks._tiling):
  price/leaf.op_time (leaf.py:259-314: an exact measured row of that local shape, else max(op_model, the
  launch floor); an op several library implementations can run (runtime/dispatch.capable_impls): the cheapest of
  the implementations priced this way, Blocks.leaf_impl).  So a GEMM is op_model's table at the block's (M, N, K)
  (leaf.py:413-446), a bandwidth-bound op stream_time of the block's bytes + launches (leaf.py:428, :445, :527-536), a
  non-causal or decode attention op_model's attention paths at the block's shape (leaf.py:447-531).
  Causal attention: op_model's x0.5 (leaf.py:452) is wrong for off-diagonal blocks, so the block's visible region is
  cut into diagonal / full pieces (runtime/dispatch.py:125 _attention_interval_pieces); its keys (positional, clipped
  to the last query) are not cut.  When the attention runs regional library calls (serial.py:56-62) the block is priced
  as the runtime runs it (Blocks._causal): one library call per piece, its measured row in tables/<host>/
  leaf_measured.jsonl (piece_key: a diagonal piece = a causal square leaf of its rows, a full piece = a non-causal rows
  x keys leaf, heads and head dims from the block; the H100 rows from h100_anchor/calib_micro.py), else the roofline
  line (_piece_compute, default misses counted in Blocks.fallback). Around the calls count the runtime's own kernels:
  a block cutting neither sequence axis and writing values is the batched call (runtime/lib._attention_batched) + the
  copy of each live output into the plan's buffer (_put; an unread statistic is omitted, runtime/interp); any other
  block is the regional leaf (runtime/lib._attention_region, _regional_time): region clear (3 kernels with cuDNN), per
  piece the call + its LSE merge (1 kernel; one non-causal piece alone: 2 copies), and, writing values, the copy of each
  live output out of the fp32 state.  Score-part forms: the whole leaf's price per visible pair at those heads x the
  block's visible pairs + a launch per piece (serial.py:124-127).
Merge
  folds every piece but one (an own piece is the accumulator); a piece an NCCL reduction delivered is already folded.
  Sum partials: the receiving fold of serial.py:348-351 (piece + its fp32 accumulator read and written).  Derived
  (online-softmax) partials are fp32 states (serial.py:152-159 state_bytes): a received piece 2 x its state bytes
  (:348-351); an own step result IR-0's accumulate fold (:301-309: 3 x 4 B per accumulated element after a regional
  causal call, else 5 x state + output bytes and 3 launches).  Partial Moves carry those state bytes (sum partials:
  the output dtype, transfer.lib_time's convention). A statistic used only by the merge is carried in its value
  output's state. A live statistic (e.g. the LSE saved for backward) has independent storage, moves and folds.
Moves
  the Moves of one (tensor, step, values or partials) form groups: the connected components of their src -> dst graph;
  n = the devices of a group (= the product of the mesh dims it crosses for every collective; on a flat mesh every
  move crosses the one dim, so a partner swap is a group of 2).  Realizations, by box algebra over the group (no names):
    rotation        every member sends to one member and receives from one: steps.piece_time (steps.py:43), NCCL or CE
    all-to-all      uniform exchanges of B bytes: one n B collective plus send concatenation and receiver writes
    reduce-scatter  sum partials, every member receives one box from every other member, the boxes disjoint (equal:
    / all-reduce    all-reduce): price packing and a final add unless replay proves a private dense scatter input
    all-gather      two or more sources, the pieces of each one box, disjoint across sources, equal in size: the NCCL
                    all-gather of them covers the group (receivers may need a subset: a causal gather), message n x the
                    box, re-pack unless the boxes are consecutive rank blocks of the tensor's leading axis
                    (transfer.py:149-157)
    p2p             profiled directed cross-host messages, with separate send and receive staging and local folds
    copy engine     node-local: per move its copies in the tensor's dense storage layout (ce_copies: the innermost
                    contiguous run as the row, nested axes merged, one 2-D copy per index of the others), each priced
                    by tables/<host>/peer_ce_2d.jsonl (ce_time; row width x bytes, measured as the harness's copies),
                    else peer_ce.time(b, bidir=True); a receiver's sum
  NCCL uses local subgroup tables or the remote group profile. Compare executable realizations by
  whole-program replay. Only sum collectives absorb receiver folds. Equivalent NCCL realizations with identical
  dependencies, queue and outputs are dominated by the cheapest one.
  price(realized=) prices named groups in a given realization instead (an executed plan's; the others on their legal defaults).
Kernels
  tasks of one device with one kernel id are one launch.  Several: contraction-free computes of distinct ops only (no
  carried state: carry is off), priced as the sum of their prices minus IR-0's fusion savings along flow edges
  (search/fusion.py:12-17, :162-220): per member read of a piece another member wrote, its bytes / hbm.peak; per member
  output whose every reader is in the kernel (not a case output), its bytes / hbm.peak; one launch per joined task.
Timeline
  per device a compute stream (computes, merges), a collective queue shared by all its process groups, a copy engine (CE
  copies, into the receiver) and a copy source ("copy_src": the CE copies pulled from it, which concurrent receivers
  share); one CE node per move, on its receiver's copy engine and its source's copy source; each resource in order of
  (step, plan list position) and, inside a CE move group, staggered by source: receiver r pulls from r+1, r+2, ...
  (mod W), as the H100 harness issues them; a task starts when its resources are free
  and the tasks that made its inputs present have finished (dependences = the creators of the pieces a task reads,
  replayed with the step semantics of ir/tasks.py); an NCCL collective starts when every member is ready.  The
  critical device's idle compute stream is split along the chain of predecessors that ended each gap (each finishing
  when the next starts): time a move (CE copy or NCCL collective) ran -> wait_comm, time another device's launch ran
  -> wait_devices.
Bookkeeping (ir/tasks.py V3): a piece lives from its creation to its last read, inputs and output values throughout
(a piece a Merge folds in part stays whole until its last read); weight bytes = TaskGraph.inputs of the parameters.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import partial

from autokernel.mesh.ir import BLOCK, Illegal, Mesh, Tiling, bytes_local, layout_of, local_size, merge_label_of
from autokernel.mesh.partial import partial_contract
from autokernel.price.hw import _loglog
from autokernel.price.leaf import (_victim, _attention_bwd_passes, _attention_output_copies, _attention_output_copy,
                                   attn_waves, leaf_key, measured, measured_time, noncausal_attention_eff, op_bytes,
                                   op_time)
from autokernel.price.leaf_tables import stream_time
from autokernel.price.serial import visible_pairs
from autokernel.runtime.dispatch import _attention_interval_pieces, _window_pieces, attention_roles, capable_impls, dispatch, library_op
from autokernel.tools.check_ops import sliced_graph
from autokernel.compiler.ir.geometry import (_axes, _causal_square, cov_boxes, coverage, covers, intersect, ivs, make_box,
                                            needed, project, union_box, union_cov)
from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.tasks import Compute, Merge, Move, TaskGraph, leaves
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler import topology
from autokernel.compiler.topology import WORLD, collective_group, collective_time, p2p_time, pair_price, remote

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
        self.training = bool(case.paired)
        self.launch = m.launch("graph")
        self._graphs, self._memo = {}, {}                  # (sliced axes, mesh dims) -> graph copy; block -> seconds
        self._impls = {}                                   # leaf block -> (implementation other than the default, s)
        self._attn_impls = {}                              # causal attention block -> its regional implementation
        self.host = m.name.split("x")[0]
        read = {t for n in case.ops for t in case.g.op_by_name(n).inputs}
        self.live = {o for n in case.ops for o in case.g.op_by_name(n).outputs
                     if case.class_of.get(o, o) in read or case.class_of.get(o, o) in case.outputs}
        self.fallback = Counter()           # missing default regional rows or unmeasured backward calls

    def _adjoint_products(self, m, n, widths):
        """Price a BF16 sum of products, either joined along K or accumulated into one private output."""
        k = sum(widths)
        pad = -k % 8
        k += pad
        joined = self.tab.gemm(m, n, k)
        for width in (k, pad):
            if width:
                joined += sum(stream_time(self.m, 4 * size * width) + self.launch for size in (m, n))
        # beta=1 reads the previous result; each GEMM already includes its output store.
        separate = sum(self.tab.gemm(m, n, width) for width in widths)
        separate += (len(widths) - 1) * stream_time(self.m, 2 * m * n)
        return min(joined, separate), joined <= separate

    def compute(self, op_name, region):
        """seconds of op over region (a Compute's block)"""
        g = self.g
        op = g.op_by_name(op_name)
        ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
        if self.training and op.kind == "attention_bwd" and op.spec.get("causal"):
            q, k = op.spec["query_axis"], op.spec["key_axis"]
            if any(ext[a] != g.axes[a].size for a in (q, k)):
                diagonal = _causal_square(g, op, region)
                key = (op_name, tuple(sorted(ext.items())), diagonal)
                if key not in self._memo:
                    self._memo[key] = self._backward_square(op, ext, diagonal)
                return self._memo[key]
        causal = op.kind == "attention" and op.spec.get("causal")
        key = (op_name, tuple(sorted(ext.items())),
               tuple(ivs(g, region, op.spec[a]) for a in ("query_axis", "key_axis")) if causal else ())
        if key not in self._memo:
            self._memo[key] = self._causal(op, ext, region, *key[2]) if causal else self._leaf(op, ext)
        return self._memo[key]

    def _backward_square(self, op, ext, diagonal):
        """Scale the same FA3 leaf's pair work, keeping launches and linear passes separate."""
        q, k = op.spec["query_axis"], op.spec["key_axis"]
        n, size = self.g.axes[q].size, ext[q]
        full = {**ext, q: n, k: n}
        _, reference = self.leaf_impl(op, full)

        def overhead(g, tiling):
            return (self.launch + _attention_bwd_passes(g, op, tiling, self.m)
                    + _attention_output_copies(g, op, tiling, self.m))

        gm, tile = self._tiling(op, ext)
        if "fa3" not in capable_impls(gm, op, tile):
            raise ValueError(("unsupported FA3 backward", op.name, ext))
        pair_time = (reference - overhead(*self._tiling(op, full))) / (n * (n + 1) // 2)
        if pair_time <= 0:
            raise ValueError(("invalid FA3 backward reference", op.name, full))
        pairs = size * (size + 1) // 2 if diagonal else size * size
        return overhead(gm, tile) + max(pair_time * pairs, op_bytes(gm, op, tile) / self.m.memories["hbm"].peak)

    def attention_impl(self, op_name, region):
        """the implementation S1 prices the causal attention block of op over region with (None: the dispatch
        default): a regional block's (_causal: _regional_calls), else the whole-sequence leaf's (leaf_impl)"""
        g = self.g
        op = g.op_by_name(op_name)
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
        if not _regional(g, library_op(g, op)):
            return self.leaf_impl(op, ext, (qa, ka))[0]
        self.compute(op_name, region)
        return self._attn_impls[(op_name, tuple(sorted(ext.items())), ivs(g, region, qa), ivs(g, region, ka))]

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
        return self.leaf_impl(op, ext, skip)[1]

    def leaf_impl(self, op, ext, skip=()):
        """(impl, seconds) of op on the block as one library leaf: the cheapest of runtime/dispatch.capable_impls --
        each at price/leaf.op_time (its own measured row, else the model). On ties keep the dispatch default
        (impl None), which the runtime picks where the op runs."""
        key = (op.name, tuple(sorted(ext.items())), tuple(skip))
        if key not in self._impls:
            gm, tiling = self._tiling(op, ext, skip)
            if self.training and op.kind == "attention_bwd":
                seconds = measured_time(gm, op, tiling, self.m, "fa3")
                if seconds is None or "fa3" not in capable_impls(gm, op, tiling):
                    raise (Illegal if self.g.mesh.world > WORLD else ValueError)(("missing FA3 backward", key))
                self._impls[key] = ("fa3", seconds)
                return self._impls[key]
            best = (None, op_time(gm, op, tiling, self.m, self.tab))
            alternatives = capable_impls(gm, op, tiling)[1:]
            for impl in alternatives:
                t = op_time(gm, op, tiling, self.m, self.tab, impl=impl)
                if t < best[1]:
                    best = (impl, t)
            if op.kind == "attention_bwd" and all(measured_time(gm, op, tiling, self.m, i) is None
                                                  for i in (None, *alternatives)):
                self.fallback[(op.name, key[1])] += 1           # an attention backward priced without a library row
            self._impls[key] = best
        return self._impls[key]

    def _causal(self, op, ext, region, rows, cols):
        """the sequence axes are positional (the pieces carry them).  The block runs as the runtime runs it: a block
        cutting neither sequence axis and writing values is one batched library call (runtime/lib._attention_batched)
        and its live outputs copied into the plan's buffers (_put; an unread statistic is omitted, runtime/interp
        _unused_attention_stats); any other block is the regional leaf (lib._attention_region): region clear, per piece
        a library call and its LSE merge (_regional_time), and, writing values, its live outputs copied out of the fp32
        state.  Each library call is its measured row (piece_key) when tables/<host>/leaf_measured.jsonl has one, else
        the roofline line (_piece_compute). Default misses remain visible in self.fallback."""
        g, m = self.g, self.m
        lop = library_op(g, op)
        flash = dispatch(g, op) == "flash"
        start = op.spec.get("key_position_start", 0)
        positions = tuple((lo + start, hi + start) for lo, hi in cols) if start else cols
        pieces = (_window_pieces(rows, cols, op.spec["window_size"]) if "window_size" in op.spec
                  else _attention_interval_pieces(rows, positions, True, prefix=flash))
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        if not _regional(g, lop):
            whole = visible_pairs(((0, g.axes[qa].size),), ((start, start + g.axes[ka].size),))
            pairs = sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces)
            return self._leaf(op, ext, (qa, ka)) * (pairs / whole) + len(pieces) * self.launch
        gm, tiling = self._tiling(op, ext, (qa, ka))
        complete = all(cov is None or covers(g, cov_boxes(cov), needed(g, op, o, project(g, op, region, o)))
                       for o in op.outputs for cov in [coverage(g, op, o, region)])
        heads = tuple(sorted((a, n) for a, n in ext.items() if a not in (qa, ka)))
        impl, calls = self._regional_calls(gm, op, lop, tiling, flash, pieces, heads)
        self._attn_impls[(op.name, tuple(sorted(ext.items())), rows, cols)] = impl
        copies = 0.0
        if complete or any(o in self.live for o in op.stats):
            go, to = self._tiling(op, ext, (ka,))
            copies = sum(_attention_output_copy(go, layout_of(go, o, to, "out"), m) for o in op.outputs
                         if o in self.live and (complete or o in op.stats))
        if complete and not start and rows == ((0, g.axes[qa].size),) and cols == ((0, g.axes[ka].size),):
            return sum(calls) + copies
        return _regional_time(gm, lop, tiling, m, flash, pieces, sum(hi - lo for lo, hi in rows), calls) + copies

    def _regional_calls(self, gm, op, lop, tiling, flash, pieces, heads):
        """(impl, seconds of each library call) of a block's pieces under the cheapest implementation able to run them
        (runtime/dispatch.capable_impls, D3). Price each missing piece by its geometry. Ties keep the default."""
        if "window_size" in op.spec:
            if "fa3" not in capable_impls(gm, op, tiling):
                raise ValueError(("unsupported FA3 window", op.name, heads))
            return "fa3", [_piece_compute(gm, lop, tiling, self.m, flash, [p]) for p in pieces]
        rows = measured(self.host).t
        if self.training:
            calls = [rows.get(piece_key(gm, op, tiling, n, k, d, "fa3")) for _, n, _, k, d in pieces]
            if None in calls or "fa3" not in capable_impls(gm, op, tiling):
                raise (Illegal if self.g.mesh.world > WORLD else ValueError)(("missing FA3 forward", op.name, heads, pieces))
            return "fa3", calls
        best = (None, [self._call(gm, op, lop, tiling, flash, p, heads) for p in pieces])
        for impl in capable_impls(gm, op, tiling)[1:]:
            ts = [self._call(gm, op, lop, tiling, flash, p, heads, impl) for p in pieces]
            if sum(ts) < sum(best[1]):
                best = (impl, ts)
        return best

    def _call(self, gm, op, lop, tiling, flash, piece, heads, impl=None):
        """seconds of one library call of the block's pieces: its measured row, else the roofline line"""
        _, n, _, k, diagonal = piece
        t = measured(self.host).t.get(piece_key(gm, op, tiling, n, k, diagonal, impl))
        if t is not None:
            return t
        if impl is None:
            self.fallback[(op.name, heads, n, k, bool(diagonal))] += 1
        return _piece_compute(gm, lop, tiling, self.m, flash, [piece])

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

    def carried(self, op, out, cov):
        """output `out` is a statistic of derived partials over cov's axes (no INNER axis, a running max in its merge)
        beside an output with an INNER axis merged the same way, whose partial state carries the row statistics
        (state): its own folds and partial moves cost nothing -- the value's price them once"""
        g = self.g

        def derived(o):
            return set(_axes(cov)) <= set(op.out_contract(o)) and self._lse(op, o, cov)

        def inner(o):
            return any(g.axes[a].has("inner") for a in g.tensors[o].axes)
        return (out not in self.live and not inner(out) and derived(out)
                and any(o != out and inner(o) and derived(o) for o in op.outputs))

    def fold(self, op, out, cov, box, own):
        """seconds of folding one partial piece of op's output over box into an accumulator: a received piece by
        serial.py:348-351, an own step result of a derived contract by IR-0's accumulate fold (serial.py:301-309); a
        carried statistic's: 0 (its value's fold accumulates it)"""
        g, m = self.g, self.m
        if self.carried(op, out, cov):
            return 0.0
        if out in op.stats:
            return stream_time(m, 3 * self.state(op, out, cov, box)) + self.launch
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
        if "window_size" in op.spec:
            left, right = causal
            offset = keys - rows
            pairs = (visible_pairs(((offset + right, keys + right),), ((0, keys),))
                     - visible_pairs(((offset - left - 1, keys - left - 1),), ((0, keys),)))
        else:
            pairs = rows * (2 * keys - rows + 1) // 2 if causal else rows * keys
        eff = 1.0 if causal else dense_eff
        compute = 2 * (score + value) * instances * pairs / (tc * eff * attn_waves(rows, instances, sms))
        resident = (rows * (q_bytes + out_bytes) + keys * kv_bytes) / hbm
        total += max(compute, resident) + m.launch("graph")
    return total


def piece_key(g, op, tiling, rows, keys, diagonal, impl=None):
    """price/leaf.leaf_key of one library call of a block of attention op (graph g / tiling: the block's head extents,
    its query and key axes whole): a diagonal piece is a causal square leaf of `rows`, a full piece a non-causal
    rows x keys leaf -- the key of its row in tables/<host>/leaf_measured.jsonl; impl: run by that implementation
    (runtime/dispatch.capable_impls; leaf_key's "|impl:" tag), default the dispatch default"""
    qa, ka = op.spec["query_axis"], op.spec["key_axis"]
    parts = leaf_key(g, op, tiling, impl).split("|")
    n_in = len(library_op(g, op).inputs)
    out = parts[:2] + [str(bool(diagonal))]
    for part in parts[3:3 + n_in]:
        shape, dtype, axes = part.split(":")
        names = axes.split(",")
        if qa not in names and ka not in names:
            raise ValueError(f"{op.name}: no sequence axis in the key part {part}")
        dims = [rows if a == qa else keys if a == ka else int(x) for x, a in zip(shape.split("x"), names)]
        out.append(f"{'x'.join(map(str, dims))}:{dtype}:{axes}")
    return "|".join(out + parts[3 + n_in:])


def _regional_time(g, op, tiling, m, flash, pieces, total_rows, calls):
    """IR-0's regional step (price/serial.py:65-104, _causal_piece_time) with each piece's library call priced by
    `calls`: the region clear (cuDNN: O and LSE zeroed, LSE set to -inf, three kernels; flash: once, when the pieces
    leave rows empty) and per piece the LSE merge into the state (one kernel; one non-causal piece alone: its value and
    LSE copied, two kernels) are the kernels runtime/lib._attention_region launches around the calls"""
    q, _, v = op.inputs
    instances = math.prod(math.prod(local_size(g, op, tiling, a) for a in axes)
                          for axes in attention_roles(g, op, q)[1:3])
    value = math.prod(local_size(g, op, tiling, a) for a in attention_roles(g, op, v)[4])
    out_bytes = instances * (value * g.tensors[q].esize + 4)
    work_bytes = instances * (4 * value + 4)            # fp32 O and LSE in the regional workspace
    launch = m.launch("graph")
    if not flash:
        seconds = stream_time(m, total_rows * (work_bytes + 4 * instances)) + 3 * launch
    elif sum(rows for _, rows, _, _, _ in pieces) != total_rows:
        seconds = stream_time(m, total_rows * work_bytes) + 2 * launch
    else:
        seconds = 0.0
    for (_, rows, _, _, causal), call in zip(pieces, calls):
        seconds += call
        if flash or (len(pieces) == 1 and not causal):
            seconds += stream_time(m, rows * (out_bytes + work_bytes)) + 2 * launch
        else:
            seconds += stream_time(m, rows * (out_bytes + 2 * work_bytes)) + launch
    return seconds


def _regional(g, op):
    """IR-0 prices this causal attention per regional library call by shape (serial.py:56-62 _causal_step_uses_shape;
    its serial-axis condition holds for every block, which cuts both sequence axes)"""
    return (not op.spec.get("position_mask") and len(op.inputs) == 3
            and all(g.tensors[t].dtype in ("bf16", "fp16") for t in op.inputs)
            and dispatch(g, op) in ("cudnn", "flash", "fa3"))


# ----------------------------------------------------------------------------------------------- moves
_PEER_CE_2D = {}


def peer_ce_2d(host):
    """tables/<host>/peer_ce_2d.jsonl (see its header): {row bytes (0: contiguous): [(bytes, seconds)]}, or None"""
    if host not in _PEER_CE_2D:
        import json
        import os
        from autokernel import paths
        path, tab = paths.table(host, "peer_ce_2d"), None
        if os.path.exists(path):
            tab = defaultdict(list)
            for ln in open(path):
                if ln.startswith("{"):
                    r = json.loads(ln)
                    if r.get("probe") == "peer_ce_2d":
                        tab[r["row_bytes"]].append((r["bytes"], r["us"] * 1e-6))
            for v in tab.values():
                v.sort()
            tab = dict(tab)
        _PEER_CE_2D[host] = tab
    return _PEER_CE_2D[host]


def ce_copies(g, t, box):
    """the copy-engine copies of box of tensor t in the tensor's dense storage layout (leaf axes): [(row bytes,
    rows)] -- per combination of the box's intervals on axes cut into several, the innermost run it holds
    contiguously as the row, the outer axes merged where they nest (the inner one whole), the longest of them as the
    rows, one copy per index of the others (the harness's copy decomposition, h100_anchor/execute.ce_blocks)"""
    es = g.tensors[t].esize
    axes = leaves(g, t)
    sizes = [g.axes[a].size for a in axes]
    out = []
    for combo in itertools.product(*(ivs(g, box, a) for a in axes)):
        ext = [hi - lo for lo, hi in combo]
        width, j = es, len(axes) - 1
        while j >= 0 and (j == len(axes) - 1 or ext[j + 1] == sizes[j + 1]):
            width *= ext[j]
            j -= 1
            if ext[j + 1] != sizes[j + 1]:
                break
        dims = []
        for i in range(j + 1):
            if ext[i] == 1:
                continue
            if dims and dims[-1][1] == i - 1 and all(ext[x] == sizes[x] for x in range(i, j + 1)
                                                      if x > dims[-1][1]) and ext[i] == sizes[i]:
                dims[-1] = (dims[-1][0] * ext[i], i)
            else:
                dims.append((ext[i], i))
        if not dims:
            out.append((width, 1))
            continue
        rows = max(n for n, _ in dims)
        out += [(width, rows)] * (math.prod(n for n, _ in dims) // rows)
    return out


def ce_time(m, copies, host):
    """seconds of a receiver's copy-engine copies [(row bytes, rows)]: per copy the peer_ce_2d table (one row:
    contiguous; else interpolated in log row bytes between the measured row classes, log-log in bytes), else the
    machine's peer_ce curve (bidirectional)"""
    tab = peer_ce_2d(host)
    total = 0.0
    for width, rows in copies:
        nbytes = width * rows
        if tab is None:
            total += m.movers["peer_ce"].time(nbytes, bidir=True)
        elif rows == 1:
            total += _loglog(tab[0], nbytes)
        else:
            ws = sorted(w for w in tab if w > 0)
            w = min(max(width, ws[0]), ws[-1])
            hi = next(x for x in ws if x >= w)
            lo = max(x for x in ws if x <= w)
            a = 0.0 if hi == lo else (math.log(w) - math.log(lo)) / (math.log(hi) - math.log(lo))
            total += math.exp((1 - a) * math.log(_loglog(tab[lo], nbytes)) + a * math.log(_loglog(tab[hi], nbytes)))
    return total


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
    move_s: dict = field(default_factory=dict)   # plan task index -> seconds of the move's CE copies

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


def _p2p_pattern(case, moves, size):
    """A phase-local parameter receiver cannot borrow a gradient or activation timing."""
    first = moves[0]
    if first.coverage is not None:
        kind = "partial"
    elif first.tensor in case.params or case.choice.get(first.tensor) in case.params:
        kind = "parameter"
    else:
        kind = "value"
    edges = [(mv.src, mv.dst, size(mv.box)) for mv in moves]
    signature, peak, traffic = topology.pattern(edges, WORLD)
    return f"{kind}/{signature}", peak, traffic


def pair_payload(g, moves):
    """Identical ordered BF16 messages in opposite directions, including packed projections."""
    a, b = moves[0].src, moves[0].dst
    if not remote((a, b)) or any(g.tensors[m.tensor].dtype != "bf16" for m in moves):
        return None
    if any((m.src, m.dst) not in ((a, b), (b, a)) for m in moves):
        return None
    def parts(rank):
        return [(m.tensor, nbytes(g, m.tensor, m.box)) for m in moves if m.src == rank]

    left = parts(a)
    if left == parts(b) and len(left) == len({t for t, _ in left}):
        return sum(n for _, n in left)
    return None


def _group(case, mesh, m, moves, idx, size, summed, move_time):
    """the Group of `moves` (plan task indices idx; one component), with CE and legal collective options.  size(box): the bytes a move carries; summed: the partials merge by a plain sum;
    move_time(move): seconds of the move's copy-engine copies (ce_time)"""
    g = case.g
    t, step, partials = moves[0].tensor, moves[0].step, moves[0].coverage is not None
    launch = m.launch("graph")
    members = tuple(sorted({x for mv in moves for x in (mv.src, mv.dst)}))
    n = len(members)
    dims = tuple(u for u in mesh.names if any(mesh.coord(mv.src, u) != mesh.coord(mv.dst, u) for mv in moves))
    rank = lambda d: mesh.index_in(d, dims)                     # noqa: E731
    sent, pair = defaultdict(list), defaultdict(list)
    ce, move_s = defaultdict(float), {}
    local = not remote(members)
    for i, mv in zip(idx, moves):
        sent[mv.src].append(mv.box)
        pair[(mv.src, mv.dst)].append(mv.box)
        if local:
            move_s[i] = move_time(mv)
            ce[mv.dst] += move_s[i]
    pair_bytes = {k: sum(size(b) for b in v) for k, v in pair.items()}
    srcs, dsts = Counter(s for s, _ in pair), Counter(d for _, d in pair)
    def stream(traffic):
        return stream_time(m, traffic) + launch

    nccl = {}
    if not local and (not partials or summed) and all(size(mv.box) > 0 for mv in moves):
        signature, peak, _ = _p2p_pattern(case, moves, size)
        seconds = p2p_time(signature, peak)
        if seconds is not None:
            # This isolated table measures the complete Executor transfer, including staging.
            # The reduction is a separate Merge node.
            nccl["p2p"] = seconds
            if not collective_group(members):
                return Group(t, step, list(idx), members, n, "p2p", {"nccl:p2p": nccl["p2p"]}, {}, "nccl:p2p")
    single = all(len(bs) == 1 for bs in pair.values())
    if not partials and single and n > 1 and all(srcs[d] == 1 and dsts[d] == 1 for d in members):
        block = max(pair_bytes.values())
        nccl["rotation"] = collective_time(m, "rotation", block, members) + stream(2 * block)
    complete = len(pair) == n * (n - 1)
    uniform = single and complete and len(set(pair_bytes.values())) == 1
    if not partials and uniform:
        # Executor.all_to_all concatenates nonlocal sends and writes one slice per source.
        block = next(iter(pair_bytes.values()))
        pack = stream(2 * (n - 1) * block) if n > 2 else 0.
        nccl["all-to-all"] = collective_time(m, "all_to_all", block * n, members) + pack + (n - 1) * stream(2 * block)
    if partials and summed and uniform and all(len({mv.coverage for mv in moves if mv.src == d}) == 1 for d in members):
        box = {d: union_box(g, [b for s in members if s != d for b in pair[(s, d)]]) for d in members}
        if all(box[d] is not None and covers(g, pair[(s, d)], box[d]) for d in members for s in members if s != d):
            if len(set(box.values())) == 1:
                nccl["all-reduce"] = collective_time(m, "all_reduce", size(box[members[0]]), members)
            elif all(intersect(g, box[d], box[e]) is None for d in members for e in members if d < e):
                # The packed input has a zero local slot. One final add combines the reduced peers with it.
                block = next(iter(pair_bytes.values()))
                nccl["reduce-scatter"] = (collective_time(m, "reduce_scatter", block * n, members)
                                          + stream(block) + (n - 1) * stream(2 * block) + stream(3 * block))
    piece = {s: union_box(g, bs) for s, bs in sent.items()}
    if not partials and len(piece) > 1 and all(p is not None for p in piece.values()) \
            and len({size(p) for p in piece.values()}) == 1 \
            and all(intersect(g, piece[s], piece[r]) is None for s in piece for r in piece if s < r):
        held = n * size(next(iter(piece.values())))
        nccl["all-gather"] = collective_time(m, "all_gather", held, members) + (
            0.0 if _rank_blocks(g, t, [piece[s] for s in sorted(piece, key=rank)])
            else stream_time(m, 2 * held) + launch)
    exact = complete and all(len({tuple(pair[(s, d)]) for d in members if d != s}) == 1 for s in members)
    kinds = ("rotation", "reduce-scatter", "all-reduce") + \
        (("all-gather", "all-to-all") if exact else ("all-to-all", "all-gather"))
    kind = next((k for k in kinds if k in nccl), "p2p")
    options = {"ce": max(ce.values())} if local else {}
    options.update((f"nccl:{k}", v) for k, v in nccl.items())
    if not options:
        raise Illegal(f"{t} step {step}: no collective for cross-node moves on {members}")
    chosen = "ce" if local else min(options, key=options.get)
    # For a two-rank scatter, each rank can send just the peer's partial and
    # complete the sum locally. Keep the native reduction as the base route.
    if not local and n == 2 and "nccl:reduce-scatter" in options:
        block = next(iter(pair_bytes.values()))
        options["nccl:rotation"] = collective_time(m, "rotation", block, members) + 2 * stream(2 * block)
    return Group(t, step, list(idx), members, n, kind, options, dict(ce), chosen, move_s)


# ----------------------------------------------------------------------------------------------- the plan
@dataclass
class Node:
    """one launch on the timeline: a kernel (computes / merge), an NCCL collective, or a receiver's CE copies"""
    name: str
    kind: str                         # compute | merge | nccl | ce
    res: tuple                        # (("compute" | "nccl" | "copy" | "copy_src", device), ...)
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
    breakdown: dict                   # on the critical device: seconds of compute / merge / serialized NCCL,
                                      # idle (compute stream) = wait_comm (moves on the chain that ended a gap) +
                                      # wait_devices (other devices' launches on it), ce (its copy engine,
                                      # overlapped), fused (savings), kernels (launches on its compute stream), launch
                                      # (kernels x launch)
    busy: dict                        # device -> engine -> seconds, including overlapped service
    peak_bytes: dict                  # device -> peak resident bytes (V3 bookkeeping)
    weight_bytes: dict                # device -> bytes of the parameters it starts with
    groups: list                      # Group per move component
    nodes: list                       # Node per launch


def _boundary_deps(case, plan, node_of, nodes, output, grad):
    """Release one external input after all devices have the output. Keep only queue endpoints."""
    makers, sends, reads, uses = set(), {}, {}, set()
    for i, task in enumerate(plan.tasks):
        k = node_of[i]
        if isinstance(task, Compute):
            op = case.g.op_by_name(task.op)
            if output in (case.class_of[t] for t in op.outputs):
                makers.add(k)
            if grad in op.inputs:
                uses.add(k)
        if isinstance(task, Move) and task.tensor in (output, grad):
            group = sends if task.tensor == output else reads
            node = nodes[k]
            resources = node["res"] if isinstance(node, dict) else node.res
            group.setdefault((task.dst, resources[0][0]), []).append(k)
    if not makers or not uses:
        raise ValueError((output, grad))
    def order(k):
        nd = nodes[k]
        return nd["order"] if isinstance(nd, dict) else nd.order
    last = {max(ks, key=order) for ks in sends.values()}
    first = {min(ks, key=order) for ks in reads.values()}
    arrived = {k for ks in reads.values() for k in ks}
    for k in uses:
        deps = nodes[k]["deps"] if isinstance(nodes[k], dict) else nodes[k].deps
        if not arrived.intersection(deps):
            first.add(k)
    return {k: makers | last for k in first}


class ScheduledGraph:
    """A lowered Task Graph with move groups, launch dependencies and a priced queue order."""

    def __init__(self, case: Region, plan: TaskGraph, blocks: Blocks, realized=None, *, serial=False):
        self.serial = serial
        self.case, self.plan, self.g, self.blocks = case, plan, case.g, blocks
        self.realized = realized or {}
        self.mesh = Mesh(tuple(tuple(d) for d in plan.mesh))
        self.choice = {**case.choice, **plan.choice}
        self.tasks = plan.tasks
        self.nodes, self.node_of, self.io = [], {}, {}
        self.held = defaultdict(list)                       # (device, tensor) -> [_Piece]
        self.pieces = []                                    # (device, _Piece), every piece
        self.folds = defaultdict(float)                     # merge node -> seconds
        self.fold_terms = defaultdict(list)
        self.kernels()
        self.nkernels = len(self.nodes)
        self.groups = self.transfers()
        self.replay()
        self.durations()
        self._timeline()

    def _timeline(self):
        case, plan = self.case, self.plan
        self.direct = {}
        # Deliver the boundary output before the external gradient on same-step copy queues.
        for i, task in enumerate(self.tasks):
            if case.paired and isinstance(task, Move) and task.tensor == "X1":
                nd = self.nodes[self.node_of[i]]
                nd.order = (task.step, -1, *nd.order[1:])
        if case.paired and case.paired.keys() <= plan.outputs.keys():
            for k, deps in _boundary_deps(case, plan, self.node_of, self.nodes, "X1", "dX1").items():
                self.direct[k] = self.nodes[k].deps
                self.nodes[k].deps = self.nodes[k].deps | deps
        schedule(self.nodes)
        self.solo = tuple(n.dur for n in self.nodes)
        if not self.serial and any(n.kind == "nccl" for n in self.nodes):
            self._overlap()

    def _p2p(self, node):
        moves = [self.tasks[i] for i in node.tasks]
        return _p2p_pattern(self.case, moves, partial(nbytes, self.g, moves[0].tensor))

    def _wire(self, node):
        """One direction per member. Ring-equivalent payload, not an NCCL protocol or SM count."""
        if node.name.startswith("nccl:p2p "):
            return self._p2p(node)[1]
        first = self.tasks[node.tasks[0]]
        size = nbytes(self.g, first.tensor, first.box)
        if node.kind == "ce" or (self.mesh.world <= WORLD and node.name.startswith("nccl:rotation ")):
            return size
        if self.mesh.world > WORLD and node.name.startswith(("nccl:rotation ", "nccl:all-reduce ")):
            size = sum(nbytes(self.g, mv.tensor, mv.box) for j in node.tasks
                       if (mv := self.tasks[j]).src == first.src and mv.dst == first.dst)
            if node.name.startswith("nccl:rotation "):
                return size
        n = len(node.res)
        if node.name.startswith("nccl:all-reduce "):
            return 2 * size * (n - 1) / n
        if node.name.startswith("nccl:all-gather "):
            sent = [self.tasks[i].box for i in node.tasks if self.tasks[i].src == first.src]
            size = nbytes(self.g, first.tensor, union_box(self.g, sent))
        return size * (n - 1)

    def _overlap(self):
        """One sweep over independent intervals, then replay queue delays once. A multi-rank launch
        waits for its slowest member. The machine's directional AG factors apply only to active payload."""
        m = self.blocks.m
        hbm, link = m.memories["hbm"].peak, m.movers["peer_ce"].curve.peak
        events = defaultdict(list)
        for k, node in enumerate(self.nodes):
            if node.dur > 0:
                for engine, d in node.res:
                    events[d].extend(((node.start, 1, engine, k), (node.finish, 0, engine, k)))
        extra, wire, traffic, classes = Counter(), {}, {}, {}
        offnode = {i for i, node in enumerate(self.nodes)
                   if node.kind == "nccl" and remote(tuple(d for _, d in node.res))}
        batches = {i: self._p2p(self.nodes[i])[2] for i in offnode if self.nodes[i].name.startswith("nccl:p2p ")
                   and not (self.blocks.training and len(self.nodes[i].res) == 2
                            and (size := pair_payload(self.g, [self.tasks[j] for j in self.nodes[i].tasks]))
                            and pair_price("p2p", size))}
        for rank, queue in events.items():
            active, delay, prev = {}, Counter(), 0.
            for at, start, engine, k in sorted(queue):
                dt = at - prev
                prev = at
                if dt > 0 and "nccl" in active and len(active) > 1:
                    comm = active["nccl"]
                    comp = active.get("compute")
                    for e, i in active.items():
                        if i in batches:
                            # One NCCL access plus one staging read and write per byte on this rank.
                            traffic[i] = min(1., 3 * batches[i][rank] / (hbm * self.nodes[i].dur))
                            continue
                        if i in traffic:
                            continue
                        n = self.nodes[i]
                        if e == "compute":
                            size = sum(b for j in n.tasks for entries in self.io.get(j, ()) for b, _ in entries)
                            size -= self.fused(i) if len(n.tasks) > 1 else 0
                            classes[i] = (_victim(self.g, self.g.op_by_name(self.tasks[n.tasks[0]].op))
                                          if n.kind == "compute" else "hbm_528")
                        else:
                            size = self._wire(n)
                            wire[i] = 0. if i in offnode else min(1., size / (link * n.dur))
                            if e == "nccl":
                                size *= 2
                        traffic[i] = min(1., size / (hbm * n.dur))
                    load = sum(traffic[i] for i in active.values())
                    for e, i in active.items():
                        # For a competing GEMM, charge the later operation for waiting to start.
                        # Use the observed interval only once. No blanket multiplier for dependent sends.
                        if comm in batches and comp is not None and self.nodes[comp].kind == "compute":
                            if self.g.op_by_name(self.tasks[self.nodes[comp].tasks[0]].op).kind == "einsum":
                                later = comm if self.nodes[comm].start >= self.nodes[comp].start else comp
                                if i == later:
                                    delay[i] += dt
                                    continue
                        pressure = max(1., load)
                        if e != "compute" and comm not in offnode:
                            peer = max((wire[j] for q, j in active.items() if q.startswith("copy")), default=0.)
                            pressure = max(pressure, wire[comm] + (peer if e == "nccl" else wire[i]))
                        # The measured peer-link and directional AG factors are local. HBM is shared in both cases.
                        if (comm not in offnode and comp is not None and e in ("compute", "nccl")
                                and self.nodes[comm].name.startswith("nccl:all-gather ")):
                            pair = classes[comp], "nccl_ag"
                            gamma = m.gamma(*(pair if e == "compute" else pair[::-1]))
                            pressure = max(pressure, 1 + (gamma - 1) * wire[comm])
                        delay[i] += dt * (1 - 1 / pressure)
                if start:
                    active[engine] = k
                else:
                    del active[engine]
            for i, dt in delay.items():
                extra[i] = max(extra[i], dt)
        if extra:
            for i, dt in extra.items():
                self.nodes[i].dur += dt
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
        m, host = self.blocks.m, self.blocks.host
        for (t, step, partials), idx in by.items():
            size, summed = partial(nbytes, g, t), None
            move_time = lambda mv, t=t: ce_time(m, ce_copies(g, t, mv.box), host)          # noqa: E731
            if partials:
                op, out = self.producer(t)
                cov = self.tasks[idx[0]].coverage
                summed = all(self.blocks.summed(op, out, self.tasks[i].coverage) for i in idx)
                size = partial(self.blocks.state, op, out, cov)
                move_time = lambda mv, size=size: ce_time(m, [(size(mv.box), 1)], host)     # noqa: E731 (one state)
                if self.blocks.carried(op, out, cov):           # in its value's state: moved with it
                    size, move_time = (lambda box: 0), (lambda mv: 0.0)
            for comp in _components([(i, self.tasks[i]) for i in idx]):
                grp = _group(self.case, self.mesh, m, [self.tasks[i] for i in comp], comp, size, summed, move_time)
                if self.blocks.training and grp.n == 2 and remote(grp.members):
                    payload = pair_payload(g, [self.tasks[i] for i in comp])
                    if payload and all(size(self.tasks[i].box) == payload for i in comp):
                        for op in grp.options:
                            measured = pair_price(op, payload)
                            if measured is not None:
                                grp.options[op] = measured[1]
                        grp.chosen = min(grp.options, key=grp.options.get)
                self._emit(grp)
                groups.append(grp)
        return groups

    def _emit(self, grp):
        comp, t, step, world = grp.moves, grp.tensor, grp.step, self.mesh.world
        forced = self.realized.get(tuple(sorted(comp)))
        if forced is not None:
            if forced not in grp.options:
                raise ValueError(f"group {t} step {step}: realization {forced} not among {sorted(grp.options)}")
            grp.chosen = forced
        if grp.chosen == "ce":
            # one node per move on its receiver's copy engine and its source's ("copy_src": the source's
            # NVLink egress, measured to serialize concurrent pulls), staggered by source inside the group:
            # receiver r pulls from r+1, r+2, ... (mod W), as the harness issues them
            for i in comp:
                mv = self.tasks[i]
                self.add(f"ce {t} {mv.src}->{mv.dst}", "ce", [("copy", mv.dst), ("copy_src", mv.src)],
                         (step, comp[0], (mv.src - mv.dst) % world, i), [i])
        else:
            engine = "compute" if self.serial else "nccl"
            self.add(f"{grp.chosen} {t}", "nccl", [(engine, d) for d in grp.members], (step, comp[0]), comp)

    def _finish(self, choices, serial):
        """Contract the baseline replay for one trial. Only queue membership and absorbed folds change.
        Keep the data edges separate from the queue endpoints, which depend on the realization."""
        trial = copy.copy(self)
        trial.realized, trial.serial = choices, serial
        trial.nodes = [copy.copy(n) for n in self.nodes[:self.nkernels]]
        trial.node_of = self.node_of.copy()
        folded = set()
        for group in self.groups:
            opt = copy.copy(group)
            trial._emit(opt)
            for i in opt.moves:
                trial.nodes[trial.node_of[i]].dur = opt.move_s[i] if opt.chosen == "ce" else opt.seconds
            if opt.chosen in REDUCING:
                folded.update(self.node_of[i] for i in opt.moves)
        remap = [trial.node_of[n.tasks[0]] for n in self.nodes]
        for i, n in enumerate(self.nodes):
            deps = {remap[k] for k in self.direct.get(i, n.deps)}
            target = trial.nodes[remap[i]]
            if i < self.nkernels:
                target.deps = deps
                # Mandatory cross-host collectives may have inflated the baseline.
                # Each trial charges contention once on its own queue order.
                if self.mesh.world > WORLD:
                    target.dur = self.solo[i]
            else:
                target.deps.update(deps)
        for i, terms in self.fold_terms.items():
            trial.nodes[i].dur = sum(t for origin, t in terms if origin not in folded)
        trial._timeline()
        return max(n.finish for n in trial.nodes)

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
        self._partials, self._sums = {}, {}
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

        for group in self.groups:
            if "nccl:reduce-scatter" in group.options and self._direct_scatter(group):
                size = nbytes(g, group.tensor, self.tasks[group.moves[0]].box) * group.n
                if (self.blocks.training and group.n == 2 and remote(group.members)
                        and g.tensors[group.tensor].dtype == "bf16" and pair_price("reduce_scatter", size // 2)):
                    continue
                group.options["nccl:reduce-scatter"] = collective_time(
                    self.blocks.m, "reduce_scatter", size, group.members)
        del self._partials, self._sums

    def _direct_scatter(self, group):
        """Sufficient conditions for the executor's in-place path on every rank, independent of queue contraction."""
        slots = {self.tasks[i].dst: self.tasks[i].box for i in group.moves}
        ordered = [slots[d] for d in group.members]
        if not _rank_blocks(self.g, group.tensor, ordered):
            return False
        full = union_box(self.g, ordered)
        for d in group.members:
            sends = [i for i in group.moves if self.tasks[i].src == d]
            sources = {self._partials[i][0] for i in sends}
            if len(sources) != 1:
                return False
            src, = sources
            if src.box != full or self.nodes[src.node].kind != "compute":
                return False
            merge, parts = self._sums.get((src, slots[d]), (None, None))
            received = {self._partials[i][1] for i in group.moves if self.tasks[i].dst == d}
            if parts != received or src.readers != {merge, *(self.node_of[i] for i in sends)}:
                return False
        return True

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
        received = _Piece(mv.tensor, box, cov, self.node_of[i], mv.step, mv.step, True, reduced and cov is not None)
        if cov is not None:
            self._partials[i] = got[0], received
        return mv.dst, received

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
        if cov is None and not base.received:
            self._sums[base, box] = self.node_of[i], set(parts) - {base}
        for p in parts:
            if p is not base and not p.reduced:
                elapsed = self.blocks.fold(op, out, p.cov, box, own=not p.received)
                self.folds[self.node_of[i]] += elapsed
                self.fold_terms[self.node_of[i]].append((p.node, elapsed))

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
                self.nodes[self.node_of[i]].dur = grp.move_s[i] if grp.chosen == "ce" else grp.seconds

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
        busy = {d: {"compute": 0.0, "copy": 0.0, "copy_src": 0.0, "nccl": 0.0} for d in range(world)}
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


def price(case: Region, plan: TaskGraph, m, tab, blocks=None, realized=None) -> Report:
    """Replay the specified move choices, or select by the complete queued schedule."""
    blocks = blocks or Blocks(case, m, tab)
    if realized is not None:
        return ScheduledGraph(case, plan, blocks, realized).report()
    return _select(case, plan, blocks).report()


def _native_routes(groups):
    """Keep required P2P, but offer the native implementation of every optional transfer."""
    routes = {}
    for group in groups:
        if "nccl:p2p" not in group.options or len(group.options) == 1:
            continue
        # The two-rank partial exchange is an alternative to the native reduce-scatter.
        native = [opt for opt in group.options if opt != "nccl:p2p"
                  and not (opt == "nccl:rotation" and "nccl:reduce-scatter" in group.options)]
        routes[tuple(sorted(group.moves))] = min(native, key=group.options.get)
    return routes


def _collectives(groups):
    """Group optional local CE-to-NCCL switches. Remote groups already use a collective."""
    units = defaultdict(dict)
    for grp in groups:
        if "ce" not in grp.options:
            continue
        options = [r for r in grp.options if r != "ce"]
        if options:
            best = min(options, key=grp.options.get)
            units[grp.tensor, best][tuple(sorted(grp.moves))] = best
    return units


def _routes(base):
    """Evaluate both queue policies on the same materialized graph, retaining the CE control."""
    yield max(n.finish for n in base.nodes), {}, False
    units = _collectives(base.groups)
    if not units:
        return

    def improve(choices, serial):
        chosen = {}
        end = max(n.finish for n in base.nodes)
        better = True
        while better:
            better = False
            for flip in choices:
                proposal = ({k: r for k, r in chosen.items() if k not in flip}
                            if flip.keys() <= chosen.keys() else {**chosen, **flip})
                finish = base._finish(proposal, serial)
                if finish < end:
                    chosen, end, better = proposal, finish, True
        return end, chosen

    for flips, serial in ((units, False), (reducing_units(base.groups), True)):
        end, chosen = improve(flips.values(), serial)
        if chosen:
            yield end, chosen, serial


def _select(case: Region, plan: TaskGraph, blocks: Blocks) -> ScheduledGraph:
    base = ScheduledGraph(case, plan, blocks)
    end, chosen, serial = min(_routes(base), key=lambda row: row[0])
    if not chosen:
        return base
    run = ScheduledGraph(case, plan, blocks, chosen, serial=serial)
    if not math.isclose(end, max(n.finish for n in run.nodes), rel_tol=1e-12):
        raise ValueError("collective replay disagrees with the selected queue schedule")
    return run


def reducing_units(groups):
    """tensor class -> {sorted move indices: its reducing option} of the groups with one (a group has at most one:
    all-reduce needs one box for every receiver, reduce-scatter disjoint boxes)"""
    out = defaultdict(dict)
    for grp in groups:
        for r in REDUCING:
            if "ce" in grp.options and r in grp.options:
                out[grp.tensor][tuple(sorted(grp.moves))] = r
                break
    return dict(out)
