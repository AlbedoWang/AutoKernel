"""H100 anchor calibration, step 2: one harness that executes every lowered plan (plans.py JSON) task by task on the 8
GPUs, checks its output against the single-GPU reference of the traced layer, and times CUDA-graph replays.

What runs (per device, mirroring S1's timeline, common/cost.py):
  queues   S1's nodes, from the plan JSON: compute, collective (or legacy serialized), and copy queues for the CE nodes
           into it (one per move group and receiver) on its copy stream, each queue in S1's (step, plan position) order;
           every plan task is in exactly one node and runs once
  deps     the creators of the pieces a task reads, from a replay of the plan's step semantics (common/plan.py) done here;
           checked equal to S1's node dependences before anything runs.  A device uses stream order or a CUDA event. A remote
           dependency uses a flag word in symmetric memory (runtime/sync.write_value into the
           consumer's flags after the creator, wait_value before the consumer)
  compute  the op's library leaf (runtime/lib) on the block: einsum / elementwise / rowwise on a copy of the graph sliced to
           the block's extents (common/cost.Blocks._tiling, as S1 prices them); attention on the full graph with the
           implementation S1 priced the block with (Executor.impl: common/cost.Blocks.attention_impl / leaf_impl's
           choice -- e.g. FlashAttention-3 where its measured rows are cheaper -- else the runtime's dispatch): the
           batched call (lib._attention_batched, unread statistic omitted) when the block cuts
           neither sequence axis, else the regional leaf (lib._attention_region: a library call per causal piece, LSE
           merges) into an fp32 state
  fused    a compute node of several tasks (S1's launch-group of one "group:" kernel: contraction-free ops, distinct, no
           partial output; checked when the executor is made) runs as ONE PyTorch Inductor-compiled function
           (h100_anchor/fused_group.py: the members' expressions resolved when built, mode "default" without inner CUDA
           graphs, cached by structure and layout): its external inputs read as for a single task, its external outputs
           written into their arena views by the function; a piece only members read (and no plan output meets) is a
           local of the function and has no arena tile.  Compiled and run twice per node (warm_fused) before the first
           iteration, on every rank before the barrier that precedes it
  moves    S1's realization per group: "ce" = receiver-issued copies from the peer's symmetric buffer on its copy stream:
           a box contiguous on both sides one copy_ (cudaMemcpyAsync, as runtime/serial_exec's CE fetch), a strided box one
           cuMemcpy2DAsync per regular 2-D block (still the copy engine; copy_ of a strided view would run an SM kernel);
           "nccl:<kind>" = one NCCL collective on its assigned stream over the group's members -- the world's default
           process group, or a subgroup made once per member set (Executor.build, _process_group) -- all-to-all /
           all-gather / reduce-scatter (packed send buffer by member rank, received blocks unpacked) and all-reduce
  merges   LSE partials folded into S1's accumulator piece by runtime/merge.lse_merge, sum partials added; a complete
           result written as values in the tensor's dtype
Buffers: per (device, tensor) value tiles: dense, storage order with composite axes split into their leaf axes, one per
group of overlapping boxes the device holds or reads; along an axis cut into several intervals the intervals are ordered so
that the most timed accesses are one run, each in increasing order.  An access still several runs goes through a dense
temporary (layout copies, counted).  A partial piece: a dense buffer of its own.  All in one symmetric arena per device
(the same size on every rank, shared by the plans of a run; arena_plan_GiB: the plan's own size, without the
group-internal pieces of its fused nodes).
Iteration: fork the copy stream, every node, join, zero the own flag words, runtime/symm.KernBarrier (no device overwrites
a buffer a peer still reads in the previous replay); the empty iteration (join + reset + barrier) is timed on its own.
Timing: runtime/harness.time_graph (CUDA graph, 3 warm replays, trials of n back-to-back replays, slowest rank).
Case and mesh: every plan JSON's top-level `case` and `mesh` (written by h100_anchor/plans.py and step3/d6_plans.py;
the run scripts' --case / --mesh names): one case and mesh for all the plans of a run, the mesh equal to each Plan's;
a plan JSON without them (written before the full-layer gate) stops the run.  The sub-layer cases C2 / C5 are frozen
(CLAUDE.md, Hard Scope Gate): run only with --legacy-sublayer-override.
A plan JSON pair of one program (plans.py records with one `name`, `fused` false / true, e.g. twostage/export_plans.py)
in one run: the second's row has the relative difference of the two plans' outputs (graph replay; rank 0).
--rotary EXPORT.pt: the rotary inputs cos / sin from a native_baselines/export.py file (the upstream module's tables
for positions 0..S-1) instead of their seeded values (standard normal, as every input), so that this run's reference
and inputs are the native baselines' (P3 / P4); weights and X0 stay the seeded values.
usage: torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute OUT.jsonl PLAN.json [...] [--replays N]
       [--trials T] [--profile] [--no-check] [--rotary EXPORT.pt] [--legacy-sublayer-override]   (unset
       LD_LIBRARY_PATH; AK_MACHINE=h100x8; PYTHONHASHSEED=0)"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

import torch
import torch.distributed as dist

from proto.ir_study.common.cases import WORLD
from proto.ir_study.common.builders import _causal_square, cov_boxes, coverage, covers, intersect, ivs, make_box, \
    merge_ivs, needed, project, union_box, union_cov
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.common.signature import CONTRACTING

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


# ----------------------------------------------------------------------------------------------- copy engine 2-D
class _M2D(ctypes.Structure):
    _fields_ = [("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t), ("srcMemoryType", ctypes.c_int),
                ("srcHost", ctypes.c_void_p), ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p),
                ("srcPitch", ctypes.c_size_t), ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t),
                ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p), ("dstDevice", ctypes.c_uint64),
                ("dstArray", ctypes.c_void_p), ("dstPitch", ctypes.c_size_t), ("WidthInBytes", ctypes.c_size_t),
                ("Height", ctypes.c_size_t)]


_CU = []


def memcpy2d(dst, dpitch, src, spitch, width, height):
    """cuMemcpy2DAsync_v2 on the current stream (device memory on both sides; src may be a peer's mapped buffer)"""
    if not _CU:
        _CU.append(ctypes.CDLL("libcuda.so.1"))
    d = _M2D(srcMemoryType=2, srcDevice=src, srcPitch=spitch, dstMemoryType=2, dstDevice=dst, dstPitch=dpitch,
             WidthInBytes=width, Height=height)
    rc = _CU[0].cuMemcpy2DAsync_v2(ctypes.byref(d), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc:
        raise RuntimeError(f"cuMemcpy2DAsync rc={rc} (width {width}, height {height}, pitches {spitch} / {dpitch})")


def ce_blocks(dst, src):
    """the 2-D copies moving the strided view src into dst (same shape): [(dst ptr, dst pitch, src ptr, src pitch,
    width bytes, height)] -- the innermost run contiguous on both sides as the width; the other dimensions merged
    wherever both sides nest them (outer stride = inner size x inner stride); the longest merged dimension as the rows
    (the fewest copies), one copy per index of the others"""
    es = dst.element_size()
    dims = [k for k in range(dst.dim()) if dst.shape[k] > 1]
    width, k = es, len(dims) - 1
    while k >= 0 and dst.stride(dims[k]) * es == width and src.stride(dims[k]) * es == width:
        width *= dst.shape[dims[k]]
        k -= 1
    rest = []                                           # (size, dst stride, src stride) in bytes, outer to inner
    for d in dims[:k + 1]:
        size, ds, ss = dst.shape[d], dst.stride(d) * es, src.stride(d) * es
        if rest and rest[-1][1] == size * ds and rest[-1][2] == size * ss:
            rest[-1] = (rest[-1][0] * size, ds, ss)
        else:
            rest.append((size, ds, ss))
    rows = max(range(len(rest)), key=lambda j: rest[j][0]) if rest else None
    outer = [rest[j] for j in range(len(rest)) if j != rows]
    out = []
    for idx in itertools.product(*(range(n) for n, _, _ in outer)):
        doff = sum(i * ds for i, (_, ds, _) in zip(idx, outer))
        soff = sum(i * ss for i, (_, _, ss) in zip(idx, outer))
        if rows is None:
            out.append((dst.data_ptr() + doff, width, src.data_ptr() + soff, width, width, 1))
        else:
            n, ds, ss = rest[rows]
            out.append((dst.data_ptr() + doff, ds, src.data_ptr() + soff, ss, width, n))
    return out


class _MemOp(ctypes.Structure):
    """CUstreamBatchMemOpParams (48 bytes; the wait-value and write-value members share this layout)"""
    _fields_ = [("operation", ctypes.c_uint), ("pad", ctypes.c_uint), ("address", ctypes.c_uint64),
                ("value", ctypes.c_uint64), ("flags", ctypes.c_uint), ("pad2", ctypes.c_uint),
                ("alias", ctypes.c_uint64), ("rest", ctypes.c_uint64)]


WAIT_VALUE_32, WRITE_VALUE_32 = 1, 2                  # CUstreamBatchMemOpType; flags 0: wait >= value, plain write


def mem_ops(ops):
    """the flag waits / writes of runtime/sync (cuStreamWaitValue32 >= v, cuStreamWriteValue32) as one
    cuStreamBatchMemOp on the current stream: [(operation, address, value)].  In a CUDA graph one op alone costs
    2.9 us (wait) / 3.3 us (write to a peer), batched 0.9 / 1.4 us per op (results/search/h100_calib/memop_probe.log)"""
    if not _CU:
        _CU.append(ctypes.CDLL("libcuda.so.1"))
    arr = (_MemOp * len(ops))(*(_MemOp(operation=op, address=addr, value=v, flags=0) for op, addr, v in ops))
    rc = _CU[0].cuStreamBatchMemOp_v2(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), len(ops), arr, 0)
    if rc:
        raise RuntimeError(f"cuStreamBatchMemOp rc={rc}")


# ----------------------------------------------------------------------------------------------- the executor
_GROUPS = {}                    # sorted member ranks -> the NCCL process group (None: the world's default group)


def _process_group(members, world):
    """the process group of an NCCL collective over `members`: the default group for the whole world, else one
    torch.distributed.new_group per member set, made once (new_group is collective: every rank calls it, in the same
    order -- Executor.build asks for every set its plan needs, sorted, on every rank)"""
    key = tuple(sorted(members))
    if key == tuple(range(world)):
        return None
    if key not in _GROUPS:
        _GROUPS[key] = dist.new_group(ranks=list(key))
    return _GROUPS[key]


class Executor:
    def __init__(self, case, plan, s1, blocks, rank, world):
        from autokernel.runtime.expression import TORCH_DT
        self.case, self.g, self.plan, self.s1, self.blocks = case, case.g, plan, s1, blocks
        self.rank, self.world = rank, world
        g = self.g
        self.rp = Replay(case, plan)
        self.dtypes = {t: TORCH_DT[g.tensors[t].dtype] for t in g.tensors}
        self.partial_outputs = defaultdict(dict)
        self.fused, internal = self.fused_groups()
        self.fused_fn = {}                  # node -> its compiled callable (fused_group.build_fused_callable)
        self.L = Layout(case, plan, self.rp, self.dtypes, internal)
        self.static = self.L
        self.stats = Counter()
        self.constant_inputs = {}
        self.indexed_writes = {}
        self.ce_log = []                    # per CE op of the counted iteration: (node, task, src, row bytes, rows)
        self._node = None
        self.plan_order = False             # CE moves of a node in plan order instead of staggered (ce_order)
        self.reduced_away = set()           # id of a received partial an NCCL reduction folded into another
        for i, tk in enumerate(plan.tasks):        # partial buffers, plan order (the same offsets on every rank)
            for p in self.rp.writes[i]:
                if p.cov is None:
                    continue
                if isinstance(tk, Merge):           # folded in place into the accumulator
                    p.buf = self.rp.base(i).buf
                    continue
                op, out = self.rp.producer(p.tensor)
                if out in op.stats:
                    if out in self.blocks.live:
                        p.buf = self.L.state(p, [(p.tensor, torch.float32)])
                elif self.blocks._lse(op, out, p.cov):
                    stat = next(o for o in op.outputs if o in op.stats)
                    p.buf = self.L.state(p, [(p.tensor, torch.float32), (case.class_of[stat], torch.float32)])
                else:
                    p.buf = self.L.state(p, [(p.tensor, self.dtypes[p.tensor])])
        # Only a terminal, rank-local fold may consume a private receive buffer.
        self.host_reductions = {}
        self.private_receives = {}
        self.local_folds = set()
        if world > WORLD:
            other = set()
            for j, reads in self.rp.reads.items():
                local = isinstance(plan.tasks[j], Merge) and self.rp.writes[j][0].cov is None
                for p, _ in reads:
                    if p.received and p.cov is not None:
                        (self.local_folds if local else other).add(p.maker)
            self.local_folds.difference_update(other)
        self.check_deps()
        self.replica_moves = {i for gr in s1["groups"] if gr["chosen"] == "ce" and "nccl:all-reduce" in gr["options"]
                              for i in gr["moves"]}
        # every member set of the plan's NCCL collectives: its group, made here on every rank in one sorted order
        self.groups = sorted({tuple(sorted(gr["members"])) for gr in s1["groups"] if gr["chosen"].startswith("nccl:")})

    def fused_groups(self):
        """S1's compute nodes of several tasks: {node: (members in replay order, external input keys [(tensor, need
        box)], external output keys [(tensor, box)], per member dict(reads, writes, classes))} and the ids of the
        group-internal pieces (values pieces every reader of which is a member of their maker's node and that no plan
        output meets).  Every member: a Compute of a contraction-free op, distinct ops, complete values or
        externally merged additive outputs held in the ordinary partial buffers"""
        g, plan, rp = self.g, self.plan, self.rp
        readers = defaultdict(set)
        for i in range(len(plan.tasks)):
            for p, _ in rp.reads[i]:
                readers[id(p)].add(i)
        outs = defaultdict(list)
        for t, places in plan.outputs.items():
            for dev, box in places:
                outs[(dev, t)].append(make_box(g, dict(box.ranges)))
        fused, internal = {}, set()
        for k, nd in enumerate(self.s1["nodes"]):
            if nd["kind"] != "compute" or len(nd["tasks"]) < 2:
                continue
            if self.world > WORLD and all(g.op_by_name(plan.tasks[j].op).kind == "einsum" for j in nd["tasks"]):
                continue  # matrix products are realized directly by the training stack
            members = sorted(nd["tasks"], key=lambda i: (plan.tasks[i].step, i))
            mset = set(members)
            for i in members:
                c = plan.tasks[i]
                if not isinstance(c, Compute) or g.op_by_name(c.op).kind in CONTRACTING:
                    raise NotImplementedError(f"node {nd['name']}: task {i} is not a contraction-free compute")
                op = g.op_by_name(c.op)
                for out, piece in zip(op.outputs, rp.writes[i], strict=True):
                    if piece.cov is None:
                        continue
                    if readers[id(piece)] & mset or not self.blocks.summed(op, out, piece.cov):
                        raise NotImplementedError(f"node {k}: partial requires an external sum")
                    key = piece.tensor, piece.box
                    if key in self.partial_outputs[k]:
                        raise ValueError(f"node {k}: duplicate output region")
                    self.partial_outputs[k][key] = piece
            if len({plan.tasks[i].op for i in members}) != len(members):
                raise NotImplementedError(f"node {nd['name']}: several blocks of one op")
            for i in members:
                for p in rp.writes[i]:
                    if p.cov is None and readers[id(p)] <= mset and not any(intersect(g, p.box, b) is not None
                                                          for b in outs[(p.dev, p.tensor)]):
                        internal.add(id(p))
            ext_in, ext_out, meta = [], [], []
            for i in members:
                c = plan.tasks[i]
                op = g.op_by_name(c.op)
                reads = {}
                for t in dict.fromkeys(op.inputs):
                    reads[t] = need = project(g, op, c.region, t)
                    pieces = [p for p, _ in rp.reads[i] if p.tensor == t]
                    inner = [p for p in pieces if p.maker in mset]
                    if inner and len(inner) != len(pieces):
                        raise NotImplementedError(f"node {nd['name']}: task {i} reads {t} partly from the group")
                    if not inner and (t, need) not in ext_in:
                        ext_in.append((t, need))
                writes = dict(zip(op.outputs, rp.writes[i]))
                ext_out += [(p.tensor, p.box) for p in writes.values() if id(p) not in internal]
                meta.append(dict(reads=reads, writes={o: p.box for o, p in writes.items()},
                                 classes={o: p.tensor for o, p in writes.items()}))
            fused[k] = (members, ext_in, ext_out, meta)
        return fused, internal

    # ---- buffers
    def bind(self, arena, peer_arena, symm):
        self.arena, self.peer_arena, self.symm = arena, peer_arena, symm

    def tensor(self, tl, dev):
        if dev == self.rank and id(tl) in self.private_receives:
            return self.private_receives[id(tl)]
        base = self.arena if dev == self.rank else self.peer_arena[dev]
        return base.narrow(0, tl.offset, tl.nbytes).view(tl.dtype).view(tl.shape)

    def maps(self, tl, box, dense=False):
        """per axis the axis_map of box between tile tl and box's dense sorted order (dense: box -> tile)"""
        g = self.g
        return [axis_map(ivs(g, box, x), at, ivs(g, box, x)) if dense else axis_map(at, ivs(g, box, x), ivs(g, box, x))
                for x, at in zip(tl.axes, tl.atoms)]

    def view(self, tl, dev, box):
        """box of tile tl on dev as one strided view in the box's sorted order, or None"""
        mp = self.maps(tl, box)
        if any(len(m) != 1 for m in mp):
            return None
        v = self.tensor(tl, dev)
        for k, ((p, _, n),) in enumerate(mp):
            v = v.narrow(k, p, n)
        return v

    def read(self, tl, dev, box):
        """box of tile tl: a view, or a dense temporary filled by layout copies"""
        v = self.view(tl, dev, box)
        if v is not None:
            return v
        mp = self.maps(tl, box)
        out = torch.empty([sum(n for _, _, n in m) for m in mp], dtype=tl.dtype, device="cuda")
        src = self.tensor(tl, dev)
        for combo in itertools.product(*mp):
            s, o = src, out
            for k, (ps, pd, n) in enumerate(combo):
                s, o = s.narrow(k, ps, n), o.narrow(k, pd, n)
            o.copy_(s)
            self.stats["layout_copies"] += 1
        return out

    def write(self, tl, box, value):
        """value (dense, box's sorted order) into tile tl of this device"""
        dst = self.tensor(tl, self.rank)
        for combo in itertools.product(*self.maps(tl, box, dense=True)):
            s, o = value, dst
            for k, (ps, pd, n) in enumerate(combo):
                s, o = s.narrow(k, ps, n), o.narrow(k, pd, n)
            o.copy_(s)
            self.stats["layout_copies"] += 1

    def storage(self, g, t, x):
        """a leaf-shaped view as tensor t's storage shape on graph g (composite leaf dims merged): (tensor, copied)"""
        shp, k = [], 0
        for a in g.tensors[t].axes:
            n = len(g.axes[a].parts) or 1
            shp.append(math.prod(x.shape[k:k + n]))
            k += n
        try:
            return x.view(shp), False
        except RuntimeError:
            return x.reshape(shp), True

    # ---- dependences: the replay against S1's nodes
    def check_deps(self):
        nodes = self.s1["nodes"]
        self.node_of = {i: k for k, nd in enumerate(nodes) for i in nd["tasks"]}
        if sorted(self.node_of) != list(range(len(self.plan.tasks))) or \
                sum(len(nd["tasks"]) for nd in nodes) != len(self.plan.tasks):
            raise ValueError("S1's nodes do not hold every plan task exactly once")
        mine = defaultdict(set)
        for i in range(len(self.plan.tasks)):
            k = self.node_of[i]
            for p, _ in self.rp.reads[i]:
                if p.maker is not None and self.node_of[p.maker] != k:
                    mine[k].add(self.node_of[p.maker])
        if self.case.paired:
            from proto.ir_study.common.cost import _boundary_deps
            for k, deps in _boundary_deps(self.case, self.plan, self.node_of, nodes, "X1", "dX1").items():
                mine[k].update(deps)
        bad = [k for k, nd in enumerate(nodes) if set(nd["deps"]) != mine[k]]
        if bad:
            nd = nodes[bad[0]]
            raise ValueError(f"{len(bad)} nodes' dependences differ from S1's, e.g. node {bad[0]} {nd['name']}: "
                             f"S1 {sorted(nd['deps'])}, replay {sorted(mine[bad[0]])}")
        self.deps = mine

    # ---- this rank's schedule
    def _remote_edges(self):
        """One cross-rank dependency before per-launch flag batching."""
        nodes = self.s1["nodes"]
        # A peer copy pulls from the writer's rank, even when both ranks participated in the collective.
        # A collective waits locally for the operands of all its members through their PG launches.
        for k, nd in enumerate(nodes):
            ranks = {d for e, d in nd["res"] if e != "copy_src"}
            for p in sorted(self.deps[k]):
                writers = {d for e, d in nodes[p]["res"] if e != "copy_src"}
                if nd["kind"] == "ce" and nodes[p]["kind"] == "nccl":
                    src = self.plan.tasks[nd["tasks"][0]].src
                    if src in writers:
                        writers = {src}
                if writers & ranks:
                    continue
                src, dst = min(writers), min(ranks)
                yield k, p, src, dst

    def build(self, symm):
        self.pgs = {key: _process_group(key, self.world) for key in self.groups}
        nodes, r = self.s1["nodes"], self.rank
        q = {e: sorted((k for k, nd in enumerate(nodes) if [e, r] in nd["res"]), key=lambda k: nodes[k]["order"])
             for e in ("compute", "copy", "nccl")}
        self.consumers = defaultdict(set)
        self.remote = defaultdict(set)
        per_dev, self.flag_of = Counter(), {}
        for k, p, src, dst in self._remote_edges():
            if src // symm.world != dst // symm.world:
                raise ValueError(("remote flag dependency", k, p, src, dst))
            key = dst, p, src
            if key not in self.flag_of:
                self.flag_of[key] = per_dev[dst]
                per_dev[dst] += 1
            if r == src:
                self.consumers[p].add(dst)
            if r == dst:
                self.remote[k].add(self.flag_of[key])
        self.nflags = max(per_dev.values(), default=0) + 1
        self.flags, self.peer_flags = symm.flags(self.nflags)
        self.events = {k: torch.cuda.Event() for e in q for k in q[e]}
        self.engine = {k: e for e in q for k in q[e]}
        pos, issued, order = {e: 0 for e in q}, set(), []
        while any(pos[e] < len(q[e]) for e in q):
            ready = []
            for e in q:
                if pos[e] < len(q[e]):
                    k = q[e][pos[e]]
                    if all(p in issued for p in self.deps[k] if self.local(p) and self.engine[p] != e):
                        ready.append((nodes[k]["start"], nodes[k]["order"], e, k))
            if not ready:
                raise ValueError("the queues of this device wait for each other")
            _, _, e, k = min(ready)
            order.append((e, k))
            issued.add(k)
            pos[e] += 1
        self.order = order
        self.copy_stream = torch.cuda.Stream()
        self.nccl_stream = torch.cuda.Stream() if q["nccl"] else None
        self.signal_stream = torch.cuda.Stream()

    def local(self, p):
        return p in self.engine

    def _streams(self, comp):
        streams = {"compute": comp, "copy": self.copy_stream}
        if self.nccl_stream is not None:
            streams["nccl"] = self.nccl_stream
        return streams

    # ---- one iteration
    def iteration(self, nvtx=False):
        """nvtx: an NVTX range per node (eager profiling: kernels attributed to S1's nodes).  A node's flag waits are one
        batched mem-op on its stream; its flag writes to the consumers' devices one batched mem-op on the signal stream
        after the node's event (not on the stream that runs the next node)"""
        comp = torch.cuda.current_stream()
        streams = self._streams(comp)
        for stream in streams.values():
            if stream is not comp:
                stream.wait_stream(comp)
        self.signal_stream.wait_stream(comp)
        self._submit(self.order, streams, nvtx)
        if self.host_reductions:
            rma, _, _ = next(iter(self.host_reductions.values()))
            rma.lib.quiet(self.nccl_stream.cuda_stream)
        for stream in streams.values():
            if stream is not comp:
                comp.wait_stream(stream)
        comp.wait_stream(self.signal_stream)
        self.flags.zero_()
        self.symm.barrier()

    signal_on_source = False

    def _submit(self, order, streams, nvtx):
        nodes = self.s1["nodes"]
        for e, k in order:
            st = streams[e]
            with torch.cuda.stream(st):
                for p in sorted(self.deps[k]):
                    if self.local(p) and self.engine[p] != e:
                        st.wait_event(self.events[p])
                        self.stats["event_waits"] += 1
                waits = [(WAIT_VALUE_32, self.flags.data_ptr() + 4 * slot, 1) for slot in sorted(self.remote[k])]
                if waits:
                    mem_ops(waits)
                    self.stats["flag_wait_calls"] += 1
                    self.stats["flag_wait_ops"] += len(waits)
                if nvtx:
                    torch.cuda.nvtx.range_push(f"node {k}")
                self.run_node(k)
                if nvtx:
                    torch.cuda.nvtx.range_pop()
                self.events[k].record(st)
            if self.consumers.get(k):
                target = st if self.signal_on_source else self.signal_stream
                with torch.cuda.stream(target):
                    if target is not st:
                        target.wait_event(self.events[k])
                    mem_ops([(WRITE_VALUE_32, self.peer_flags[dev].data_ptr() + 4 * self.flag_of[(dev, k, self.rank)], 1)
                             for dev in sorted(self.consumers[k])])
                    self.stats["flag_write_calls"] += 1
                    self.stats["flag_write_ops"] += len(self.consumers[k])

    def empty(self):
        comp = torch.cuda.current_stream()
        streams = self._streams(comp)
        for stream in streams.values():
            if stream is not comp:
                stream.wait_stream(comp)
        self.signal_stream.wait_stream(comp)
        for stream in streams.values():
            if stream is not comp:
                comp.wait_stream(stream)
        comp.wait_stream(self.signal_stream)
        self.flags.zero_()
        self.symm.barrier()

    def run_node(self, k):
        nd = self.s1["nodes"][k]
        self._node = k
        if nd["kind"] == "compute" and k in self.fused:
            self.fused_compute(k)
        elif nd["kind"] == "compute":
            for i in nd["tasks"]:
                self.compute(i)
        elif nd["kind"] == "merge":
            for i in nd["tasks"]:
                self.merge(i)
        elif nd["kind"] == "ce":
            for i in self.ce_order(nd["tasks"]):
                self.ce(i)
        elif nd["kind"] == "nccl":
            grp = next(gr for gr in self.s1["groups"] if gr["moves"][0] in nd["tasks"])
            members = sorted(grp["members"])
            pg = self.pgs[tuple(members)]
            if grp["chosen"] == "nccl:p2p":
                self._p2p(pg, nd["tasks"])
            elif grp["chosen"] in ("nccl:all-to-all", "nccl:rotation"):
                self.all_to_all(members, pg, nd["tasks"])
            elif grp["chosen"] == "nccl:all-gather":
                self.all_gather(members, pg, nd["tasks"])
            elif grp["chosen"] == "nccl:reduce-scatter":
                self.reduce_scatter(members, pg, nd["tasks"])
            elif grp["chosen"] == "nccl:all-reduce":
                self.all_reduce(pg, nd["tasks"])
            else:
                raise NotImplementedError(f"NCCL realization {grp['chosen']}")
        else:
            raise ValueError(nd["kind"])

    # ---- tasks
    def fused_compute(self, k):
        """fused node k: its external inputs read (views, or dense temporaries by layout copies), its external outputs
        as their arena views (a tile run that is no single view: a dense temporary written back, counted), one call of
        the node's compiled function (built at the first call, from the layouts of these tensors)"""
        from proto.ir_study.h100_anchor.fused_group import build_fused_callable
        dev = self.rank
        members, ext_in, ext_out, meta = self.fused[k]
        ins = [self.constant_inputs[t] if t in self.constant_inputs and not box.ranges
               else self.read(self.L.tile(dev, t, box), dev, box) for t, box in ext_in]
        outs, after = [], []
        partials = self.partial_outputs.get(k, {})
        for t, box in ext_out:
            piece = partials.get((t, box))
            if piece is not None:
                buf, = self.fields(piece)
                outs.append(self.tensor(buf, dev))
                continue
            tl = self.L.tile(dev, t, box)
            v = self.view(tl, dev, box)
            if v is None:
                v = torch.empty([sum(n for _, _, n in m) for m in self.maps(tl, box)], dtype=tl.dtype, device="cuda")
                after.append((tl, box, v))
            outs.append(v)
        if k in self.indexed_writes:
            update, dim, first, count = self.indexed_writes[k]
            members, meta = members[:-1], meta[:-1]
            ext_out = [update]
            outs = [outs[0].narrow(dim, first, count)]
        fn = self.fused_fn.get(k)
        if fn is None:
            layouts = tuple(tuple((tuple(x.stride()), x.data_ptr() % 16 == 0) for x in xs) for xs in (ins, outs))
            fn, fp = build_fused_callable(self.g, [self.plan.tasks[i] for i in members], ext_in, ext_out, meta, layouts)
            for x, (t, shape, dt) in zip(ins + outs, fp.ext_in_specs + fp.ext_out_specs):
                if tuple(x.shape) != tuple(shape) or str(x.dtype) != dt:
                    raise ValueError(f"node {k}: {t} is {tuple(x.shape)} {x.dtype}, the function's {shape} {dt}")
            self.fused_fn[k] = fn
        fn(ins, outs)
        self.stats["fused_launches"] += 1
        for tl, box, v in after:
            self.write(tl, box, v)
            self.stats["fused_output_layout_writes"] += 1

    def warm_fused(self):
        """compile this rank's fused nodes and run each twice, outside any capture, on the arena (every iteration
        writes the values a node reads before it reads them): (seconds, number of local fused nodes)"""
        t0, n = time.time(), 0
        for _, k in self.order:
            if k in self.fused:
                n += 1
                for _ in range(2):
                    self.fused_compute(k)
        torch.cuda.synchronize()
        return time.time() - t0, n

    def impl(self, op, region):
        """the library implementation of attention op's block over region: the one S1 priced it with
        (common/cost.Blocks.attention_impl for a causal block -- the cheapest implementation of its regional pieces or
        of its whole-sequence leaf; Blocks.leaf_impl for a block priced as one leaf), else the runtime's dispatch
        default"""
        from autokernel.runtime.dispatch import dispatch
        g = self.g
        if op.spec.get("causal"):
            chosen = self.blocks.attention_impl(op.name, region)
        else:
            ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
            chosen, _ = self.blocks.leaf_impl(op, ext)
        impl = chosen if chosen is not None else dispatch(g, op)
        self.stats[f"attention:{op.name}:{impl}"] += 1
        return impl

    def _whole_attention(self, op, region, impl):
        q, k = op.spec["query_axis"], op.spec["key_axis"]
        if any(a is not None and ivs(self.g, region, a) != ((0, self.g.axes[a].size),) for a in (q, k)):
            return False
        start = op.spec.get("key_position_start")
        if not start:
            return True
        # FA3 aligns the last query to the last key, including a cached prefix.
        return (self.world > WORLD and impl in ("fa3", "fa3_qv") and op.spec.get("causal")
                and not op.spec.get("position_mask") and "window_size" not in op.spec
                and start < 0 and start + self.g.axes[k].size == self.g.axes[q].size)

    def compute(self, i):
        from autokernel.runtime import lib
        from autokernel.runtime.dispatch import library_op
        g, c = self.g, self.plan.tasks[i]
        op = g.op_by_name(c.op)
        dev = self.rank
        if op.kind == "attention":
            gm = g
            impl = "fa3" if self.case.paired else self.impl(op, c.region)
        else:
            ext = {a: sum(hi - lo for lo, hi in ivs(g, c.region, a)) for a in op.iter_axes}
            gm, tiling = self.blocks._tiling(op, ext)
            if tiling.map:
                raise NotImplementedError(f"{op.name}: operands read one axis under several extents")
        ins = {}
        for t in dict.fromkeys(op.inputs):
            need = project(g, op, c.region, t)
            x = self.read(self.L.tile(dev, t, need), dev, need)
            if op.kind == "attention":
                ins[t] = x
            else:
                ins[t], copied = self.storage(gm, t, x)
                self.stats["leaf_input_reshape_copies"] += copied
        outs, after = {}, []
        writes = dict(zip(op.outputs, self.rp.writes[i]))
        partial = any(p.cov is not None for p in writes.values())
        for o, p in writes.items():
            if p.cov is not None:
                if o in op.stats:
                    continue
                fields = self.fields(p)
                outs[o] = self.tensor(fields[0], dev)
                if len(fields) > 1:
                    outs[next(x for x in op.outputs if x in op.stats)] = self.tensor(fields[1], dev)
                continue
            if o in op.stats and o not in self.blocks.live:
                continue
            tl = self.L.tile(dev, p.tensor, p.box)
            v = self.view(tl, dev, p.box)
            if v is not None:
                sv, copied = self.storage(gm, o, v) if op.kind != "attention" else (v, False)
                if not copied:
                    outs[o] = sv
                    continue
            after.append((o, tl, p.box, v))
        lop = library_op(gm, gm.op_by_name(op.name))
        if op.kind != "attention":
            meta = dict(impl="fa3") if op.kind == "attention_bwd" else None
            if meta and partial and op.spec.get("causal"):
                lop = replace(lop, spec=dict(lop.spec, causal=_causal_square(g, op, c.region)))
            res = lib._run_bound_op(gm, lop, ins, outs, meta=meta)
        elif self._whole_attention(op, c.region, impl):
            # A non-affine destination still has local head extents. Without a
            # destination the attention library assumes global reference shapes.
            for o, tl, box, _ in after:
                outs[o] = torch.empty(self.dense_shape(tl.tensor, box), dtype=tl.dtype, device=ins[op.inputs[0]].device)
            meta = dict(impl=impl, omit_lse=not any(o in self.blocks.live for o in op.stats))
            res = lib._run_bound_op(g, lop, ins, outs, meta=meta)
        else:
            if not partial:                         # a complete regional block: fp32 work state, then the values
                for o in op.outputs:
                    shape = [sum(hi - lo for lo, hi in ivs(g, project(g, op, c.region, o), x)) for x in leaves(g, o)]
                    if o in outs:
                        after.append((o, self.L.tile(dev, writes[o].tensor, writes[o].box), writes[o].box, outs[o]))
                    outs[o] = torch.empty(shape, dtype=torch.float32, device="cuda")
                after = [a for a in after if a[0] not in op.stats or a[0] in self.blocks.live]
            if any(g.axes[ax].parts for t in op.inputs for ax in g.tensors[t].axes):
                raise NotImplementedError(f"{op.name}: regional attention over a composite axis")
            regions = {t: tuple((ax, ivs(g, project(g, op, c.region, t), ax)) for ax in g.tensors[t].axes)
                       for t in op.inputs}
            res = lib._run_bound_op(g, lop, ins, outs, meta=dict(impl=impl, regions=regions,
                                                                 workspace=None, merge_contract=None))
            # A live statistic can have a different destination and lifetime from the O accumulator.
            for o in op.stats:
                if writes[o].cov is not None and o in self.blocks.live:
                    self.tensor(writes[o].buf[0], dev).copy_(outs[o])
        for o, tl, box, v in after:
            val = res[o]
            if v is not None:
                v.copy_(val.reshape(v.shape))
                self.stats["output_copies"] += 1
            else:
                self.write(tl, box, val.reshape([sum(n for _, _, n in m) for m in self.maps(tl, box)]))

    def fields(self, p):
        return p.buf

    def merge(self, i):
        from autokernel.runtime import lib
        from autokernel.runtime.merge import lse_merge
        g, mg = self.g, self.plan.tasks[i]
        dev = self.rank
        parts = [p for p, _ in self.rp.reads[i] if id(p) not in self.reduced_away]
        base = self.rp.base(i)
        box = make_box(g, dict(mg.box.ranges))
        out, = self.rp.writes[i]
        op, o_name = self.rp.producer(mg.tensor)
        if out.cov is None and any(p.maker in self.replica_moves for p in parts):
            # Every replica must sum the same BF16 partials in the same order. The local slot differs by rank.
            parts.sort(key=lambda p: sorted(b.ranges for b in p.cov))
            base = parts[0]
        acc = [self.view(tl, dev, box) for tl in base.buf]
        if o_name in op.stats:
            result = acc[0]
            for p in parts:
                if p is not base:
                    torch.logaddexp(result, self.view(p.buf[0], dev, box), out=result)
        elif len(base.buf) == 2:                    # online-softmax states
            stat = next(o for o in op.outputs if o in op.stats)
            o4, l4 = lib._to4(g, op, o_name, acc[0]), lib._to4(g, op, stat, acc[1]).unsqueeze(-1)
            for p in parts:
                if p is not base:
                    po, pl = (self.view(tl, dev, box) for tl in p.buf)
                    lse_merge(o4, l4, lib._to4(g, op, o_name, po), lib._to4(g, op, stat, pl).unsqueeze(-1))
            result = acc[0]
        else:
            others = [self.view(p.buf[0], dev, box) for p in parts if p is not base]
            if out.cov is None and others:
                tl = self.L.tile(dev, out.tensor, box)
                dst = self.view(tl, dev, box)
                if dst is not None:
                    # Other ranks may still be pulling the unmodified local contribution.
                    if self.world > WORLD and dst.dtype == torch.bfloat16 and len(others) > 1:
                        # Round once after reducing all contributions to a completed tensor.
                        torch.sum(torch.stack([acc[0], *others]), dim=0, out=dst)
                        return
                    torch.add(acc[0], others[0], out=dst)
                    for x in others[1:]:
                        dst.add_(x)
                    return
                acc[0] = acc[0].clone()
            for x in others:
                acc[0].add_(x)
            result = acc[0]
        if out.cov is None:
            tl = self.L.tile(dev, out.tensor, box)
            dst = self.view(tl, dev, box)
            if dst is None:
                self.write(tl, box, result.to(tl.dtype))
            else:
                dst.copy_(result)

    def ce_order(self, moves):
        """a receiver's moves of one CE node (S1 prices their sum; the plan leaves their order open), staggered by
        source: receiver r pulls from r + 1, r + 2, ... (mod W), so that at any time each source serves one receiver.
        Plan order (sources in rank order on every receiver) makes all receivers pull from one source at once
        (micro.py's ce groups measure both)"""
        if self.plan_order:
            return list(moves)
        return sorted(moves, key=lambda i: ((self.plan.tasks[i].src - self.rank) % self.world, i))

    def ce(self, i, region=None):
        """move i into this device, on its copy stream: from the source's buffer (a peer view) into this device's"""
        mv = self.plan.tasks[i]
        (src_p, box), = self.rp.reads[i][:1]
        dst_p, = self.rp.writes[i]
        if region is not None:
            if mv.coverage is not None or intersect(self.g, box, region) != region:
                raise ValueError("partial transfer outside the source")
            box = region
        if mv.coverage is None:
            pairs = [(self.L.tile(mv.src, mv.tensor, box), self.L.tile(mv.dst, mv.tensor, box))]
        else:
            fs, fd = src_p.buf, dst_p.buf
            g = self.g
            whole = all(tl.atoms == tuple(ivs(g, box, x) for x in tl.axes) for tl in fs + fd)
            adjacent = all(b.offset == a.offset + a.nbytes for side in (fs, fd) for a, b in zip(side, side[1:]))
            if whole and adjacent:                  # the whole state: one contiguous copy
                n = sum(tl.nbytes for tl in fs)
                self.arena.narrow(0, fd[0].offset, n).copy_(self.peer_arena[mv.src].narrow(0, fs[0].offset, n))
                self.stats["ce_ops"] += 1
                self.ce_log.append((self._node, i, mv.src, n, 1))
                return
            pairs = list(zip(fs, fd))
        g = self.g
        for ts, td in pairs:
            mp = [axis_map(a, b, ivs(g, box, x)) for x, a, b in zip(ts.axes, ts.atoms, td.atoms)]
            for combo in itertools.product(*mp):
                s, d = self.tensor(ts, mv.src), self.tensor(td, self.rank)
                for k, (ps, pd, n) in enumerate(combo):
                    s, d = s.narrow(k, ps, n), d.narrow(k, pd, n)
                if not s.is_contiguous() or not d.is_contiguous():
                    # Unit axes carry no address information and may have unrelated strides on the two ranks.
                    s, d = s.squeeze(), d.squeeze()
                    axes = sorted(range(s.ndim), key=lambda axis: -s.stride(axis))
                    if axes == sorted(axes, key=lambda axis: -d.stride(axis)):
                        s, d = s.permute(axes), d.permute(axes)
                if s.is_contiguous() and d.is_contiguous():
                    d.copy_(s)
                    self.stats["ce_ops"] += 1
                    self.ce_log.append((self._node, i, mv.src, d.numel() * d.element_size(), 1))
                    continue
                for dp, dpitch, sp, spitch, w, h in ce_blocks(d, s):
                    memcpy2d(dp, dpitch, sp, spitch, w, h)
                    self.stats["ce_ops"] += 1
                    self.stats["ce_2d_ops"] += h > 1
                    self.ce_log.append((self._node, i, mv.src, w, h))

    def restrict(self, t, val, outer, inner):
        """the dense values of box `inner` out of `val`, the dense values of box `outer` (inner within outer)"""
        g = self.g
        mp = [axis_map(ivs(g, outer, x), ivs(g, inner, x), ivs(g, inner, x)) for x in leaves(g, t)]
        if all(len(m) == 1 for m in mp):
            v = val
            for k, ((ps, _, n),) in enumerate(mp):
                v = v.narrow(k, ps, n)
            return v
        out = torch.empty([sum(n for _, _, n in m) for m in mp], dtype=val.dtype, device=val.device)
        for combo in itertools.product(*mp):
            v, o = val, out
            for k, (ps, pd, n) in enumerate(combo):
                v, o = v.narrow(k, ps, n), o.narrow(k, pd, n)
            o.copy_(v)
        return out

    def dense_shape(self, t, box):
        return [sum(hi - lo for lo, hi in ivs(self.g, box, x)) for x in leaves(self.g, t)]

    def _received(self, i):
        return make_box(self.g, dict(self.plan.tasks[i].box.ranges))

    def all_gather(self, members, pg, idx):
        """S1's nccl:all-gather: every source's piece (the union of the boxes it sends: one box, the same bytes for every
        source) to every member by one all_gather_into_tensor over the members' group (a member sending nothing
        contributes zeros); each move into this device taken from its source's block"""
        r, g = self.rank, self.g
        tasks = [self.plan.tasks[i] for i in idx]
        t = tasks[0].tensor
        sent = defaultdict(list)
        for mv in tasks:
            sent[mv.src].append(mv.box)
        piece = {s: union_box(g, [make_box(g, dict(b.ranges)) for b in bs]) for s, bs in sent.items()}
        blk, = {math.prod(self.dense_shape(t, b)) for b in piece.values()}
        if r not in piece:
            sbuf = torch.zeros(blk, dtype=self.dtypes[t], device="cuda")
        else:
            boxes = self.static.meeting(r, t, piece[r])
            if len(boxes) == 1:
                sbuf = self.read(boxes[0][0], r, piece[r]).contiguous().view(-1)
            else:
                packed = torch.empty(self.dense_shape(t, piece[r]), dtype=self.dtypes[t], device="cuda")
                for tile, part in boxes:
                    maps = [axis_map(at, ivs(g, piece[r], x), ivs(g, part, x))
                            for x, at in zip(tile.axes, tile.atoms, strict=True)]
                    for combo in itertools.product(*maps):
                        src, dst = self.tensor(tile, r), packed
                        for axis, (a, b, n) in enumerate(combo):
                            src, dst = src.narrow(axis, a, n), dst.narrow(axis, b, n)
                        dst.copy_(src)
                sbuf = packed.view(-1)
        # In-place NCCL requires the send pointer at exactly the local slot. Do not write padding,
        # slices for other consumers, or a double-buffered weight tile filled by a different stream.
        if len(piece) == len(members) and self.L.tiles[r, t] is self.static.tiles[r, t]:
            incoming = {r: [piece[r]]}
            for mv in tasks:
                if mv.dst == r:
                    incoming.setdefault(mv.src, []).append(mv.box)
            if all(covers(g, incoming.get(d, []), piece[d]) for d in members):
                tiles = [tl for tl in self.L.tiles[r, t] if all(tl.holds(g, b) for b in piece.values())]
                if len(tiles) == 1:
                    views = [self.view(tiles[0], r, piece[d]) for d in members]
                    if all(v is not None and v.is_contiguous() for v in views):
                        offset = views[0].storage_offset()
                        if (all(v.storage_offset() == offset + j * blk for j, v in enumerate(views))
                                and views[members.index(r)].data_ptr() == sbuf.data_ptr()):
                            out = views[0].as_strided((len(members) * blk,), (1,))
                            dist.all_gather_into_tensor(out, sbuf, group=pg)
                            return
        rbuf = torch.empty(len(members) * blk, dtype=self.dtypes[t], device="cuda")
        dist.all_gather_into_tensor(rbuf, sbuf, group=pg)
        for i, mv in zip(idx, tasks, strict=True):
            if mv.dst != r:
                continue
            box = self._received(i)
            if box is None:
                continue
            got = rbuf.narrow(0, members.index(mv.src) * blk, blk)
            val = self.restrict(t, got.view(self.dense_shape(t, piece[mv.src])),
                                piece[mv.src], box)
            tl = self.L.tile(r, t, box)
            v = self.view(tl, r, box)
            if v is not None:
                v.copy_(val)
            else:
                self.write(tl, box, val)

    def _scatter_input(self, tasks, members, mine):
        """Use the existing local partial only when its own slot is private to this complete sum."""
        from proto.ir_study.common.cost import _rank_blocks

        r, g = self.rank, self.g
        sent = {self.rp.reads[i][0][0] for i, mv in tasks if mv.src == r}
        if len(sent) != 1:
            return None
        src, = sent
        if src.maker is None or not isinstance(self.plan.tasks[src.maker], Compute):
            return None
        slots = {mv.dst: mv.box for _, mv in tasks}
        pieces = [slots[d] for d in members]
        if not _rank_blocks(g, src.tensor, pieces):
            return None
        users = [i for i, reads in self.rp.reads.items()
                 if any(p is src and intersect(g, box, slots[r]) is not None for p, box in reads)]
        if len(users) != 1 or not isinstance(self.plan.tasks[users[0]], Merge):
            return None
        j, = users
        result, = self.rp.writes[j]
        if (result.cov is not None or result.box != slots[r] or self.rp.base(j) is not src
                or {p.maker for p, _ in self.rp.reads[j] if p is not src} != set(mine)):
            return None
        full = union_box(g, pieces)
        if full is None or not covers(g, [src.box], full):
            return None
        data = self.view(src.buf[0], r, full)
        return data.view(-1) if data is not None and data.is_contiguous() else None

    def reduce_scatter(self, members, pg, idx):
        """S1's nccl:reduce-scatter of sum partials: every member sends every other member its partial over that member's
        box. Reduce in place when the rank slots form a private contiguous input. Otherwise zero the own slot.
        The peer sum then lands in the first receive buffer for a local fold with this rank's own partial."""
        r, g = self.rank, self.g
        tasks = [(i, self.plan.tasks[i]) for i in idx]
        t = tasks[0][1].tensor
        blk, = {math.prod(self.dense_shape(t, mv.box)) for _, mv in tasks}
        mine = sorted(i for i, mv in tasks if mv.dst == r)
        direct = self._scatter_input(tasks, members, mine)
        if direct is not None:
            dist.reduce_scatter_tensor(direct.narrow(0, members.index(r) * blk, blk), direct, group=pg)
            self.reduced_away.update(id(self.rp.writes[i][0]) for i in mine)
            return
        sbuf = torch.empty(len(members) * blk, dtype=self.dtypes[t], device="cuda")
        sbuf.narrow(0, members.index(r) * blk, blk).zero_()
        for i, mv in tasks:
            if mv.src == r:
                (src_p, box), = self.rp.reads[i][:1]
                sbuf.narrow(0, members.index(mv.dst) * blk, blk).copy_(self.view(src_p.buf[0], r, box).reshape(-1))
        first, = self.rp.writes[mine[0]]
        out = self.view(first.buf[0], r, first.box).view(blk)
        dist.reduce_scatter_tensor(out, sbuf, group=pg)
        for i in mine[1:]:
            self.reduced_away.add(id(self.rp.writes[i][0]))

    def all_reduce(self, pg, idx):
        """S1's nccl:all-reduce of sum partials: every member sends every other member its partial over one box (the
        same for every member); one all_reduce of this device's own partial over that box, in place, over the
        members' group -- the own partial, the accumulator of its merge (Replay.base), then holds every member's sum,
        and the merge skips every piece of the group this device receives (cost.py: a piece an NCCL reduction
        delivered is already folded)"""
        r, g = self.rank, self.g
        tasks = [(i, self.plan.tasks[i]) for i in idx]
        own = {id(self.rp.reads[i][0][0]): self.rp.reads[i][0][0] for i, mv in tasks if mv.src == r}
        src_p, = own.values()
        box = union_box(g, [make_box(g, dict(mv.box.ranges)) for _, mv in tasks if mv.src == r])
        v = self.view(src_p.buf[0], r, box)
        if v is None:
            raise NotImplementedError(f"all-reduce of {src_p.tensor}{box}: the own partial is not one view")
        buf = v.contiguous()
        if self._node in self.host_reductions:
            rma, key, local = self.host_reductions[self._node]
            flat = buf.view(-1)
            part = flat[:rma.slots[key][2] // buf.element_size()]
            if local is None:
                flat.add_(rma.exchange(key, 0, [flat]))
            else:
                shard = rma.private_source(key, part)
                dist.reduce_scatter_tensor(shard, flat, group=local)
                total = rma.exchange(key, 0, [shard]).add_(shard)
                dist.all_gather_into_tensor(flat, total, group=local)
        else:
            dist.all_reduce(buf, group=pg)
        if buf.data_ptr() != v.data_ptr():
            v.copy_(buf)
        for i, mv in tasks:
            if mv.dst == r:
                self.reduced_away.add(id(self.rp.writes[i][0]))

    def _p2p(self, pg, idx):
        """Pack like-shaped sends together and land dense partials in their own Merge buffers."""
        from proto.ir_study.common.p2p import exchange

        messages, receives, sends = [], [], defaultdict(list)
        for i in idx:
            mv = self.plan.tasks[i]
            if mv.src == self.rank:
                if mv.coverage is None:
                    tile = self.static.tile(self.rank, mv.tensor, mv.box)
                else:
                    (source, _), = self.rp.reads[i]
                    tile, = source.buf
                view = self.read(tile, self.rank, mv.box)
                sends[view.dtype, view.shape].append((len(messages), view))
                buf = None
            elif mv.dst == self.rank:
                buf = None
                if i in self.local_folds:
                    target, = self.rp.writes[i][0].buf
                    shape = self.dense_shape(mv.tensor, mv.box)
                    if tuple(shape) == tuple(target.shape) and target.dtype == self.dtypes[mv.tensor]:
                        if id(target) not in self.private_receives:
                            self.private_receives[id(target)] = torch.empty(shape, dtype=target.dtype, device=self.arena.device)
                        buf = self.private_receives[id(target)]
                if buf is None:
                    buf = torch.empty(self.dense_shape(mv.tensor, mv.box), dtype=self.dtypes[mv.tensor],
                                      device=self.arena.device)
                    receives.append((i, mv, buf))
            else:
                continue
            messages.append((mv.src, mv.dst, buf))
        for group in sends.values():
            indices, views = zip(*group)
            if len(group) == 1:
                buffers = (views[0].clone(memory_format=torch.contiguous_format),)
            else:
                buffers = torch.stack(views).unbind()
            for k, buf in zip(indices, buffers, strict=True):
                src, dst, _ = messages[k]
                messages[k] = src, dst, buf
        exchange(pg, self.rank, messages)
        for i, mv, buf in receives:
            if mv.coverage is not None:
                target, = self.rp.writes[i][0].buf
                self.write(target, mv.box, buf)
            else:
                box = self._received(i)
                if box is not None:
                    self.write(self.L.tile(self.rank, mv.tensor, box), box,
                               self.restrict(mv.tensor, buf, mv.box, box))

    def all_to_all(self, members, pg, idx):
        """Equal-block exchange, or a rotation with one nonempty split per sender and receiver."""
        r = self.rank
        if self.plan.tasks[idx[0]].coverage is not None:
            # Send the peer's slice of a partial, keeping the original Merge.
            if len(members) != 2 or len(idx) != 2:
                raise ValueError("partial exchange requires a single peer")
            send_id, = (i for i in idx if self.plan.tasks[i].src == r)
            recv_id, = (i for i in idx if self.plan.tasks[i].dst == r)
            (src, box), = self.rp.reads[send_id]
            dst, = self.rp.writes[recv_id]
            source, = src.buf
            target, = dst.buf
            # Use ordinary CUDA storage for EFA even when the source is symmetric.
            data = self.read(source, r, box).clone(memory_format=torch.contiguous_format).view(-1)
            out = torch.empty_like(data)
            splits = [0 if d == r else data.numel() for d in members]
            dist.all_to_all_single(out, data, splits, splits, group=pg)
            self.write(target, dst.box, out.view(self.dense_shape(dst.tensor, dst.box)))
            return
        send = {self.plan.tasks[i].dst: self.plan.tasks[i] for i in idx if self.plan.tasks[i].src == r}
        recv = {self.plan.tasks[i].src: i for i in idx if self.plan.tasks[i].dst == r}
        t = self.plan.tasks[idx[0]].tensor
        inputs = [math.prod(self.dense_shape(t, send[d].box)) if d in send else 0 for d in members]
        outputs = [math.prod(self.dense_shape(t, self.plan.tasks[recv[d]].box)) if d in recv else 0 for d in members]
        chunks = [self.read(self.static.tile(r, t, send[d].box), r, send[d].box).reshape(-1)
                  for d in members if d in send]
        # Use an ordinary packed CUDA allocation for cross-host NCCL sends, including a single split.
        if len(chunks)>1 or min(members)//self.symm.world != max(members)//self.symm.world:
            sbuf = torch.cat(chunks)
        else:
            sbuf = chunks[0].contiguous()
        rbuf = torch.empty(sum(outputs), dtype=self.dtypes[t], device="cuda")
        dist.all_to_all_single(rbuf, sbuf, outputs, inputs, group=pg)
        for src, block in zip(members, rbuf.split(outputs), strict=True):
            if src not in recv:
                continue
            i = recv[src]
            box = self._received(i)
            if box is None:
                continue
            outer = self.plan.tasks[i].box
            val = self.restrict(t, block.view(self.dense_shape(t, outer)), outer, box)
            self.write(self.L.tile(r, t, box), box, val)

    # ---- data in and out
    def place_inputs(self, values):
        # AOTAutograd cannot functionalize mixed-dtype views of a mutated arena.
        # A captured graph retains these addresses through subsequent arena resets.
        for t in self.case.traced.meta.get("torch", {}).get("consts", {}):
            if t not in self.plan.inputs:
                continue
            value = values[t].reshape([self.g.axes[a].size for a in leaves(self.g, t)])
            if t not in self.constant_inputs:
                self.constant_inputs[t] = torch.empty_like(value, device="cuda")
            self.constant_inputs[t].copy_(value)
        for t in self.plan.inputs:
            self.place_input(t, values[t])

        if self.world > WORLD and not self.case.paired:
            self._place_indexed_outputs()

    def _place_indexed_outputs(self):
        """Initialize unchanged rows once. A terminal contiguous index_copy can
        then write its producer directly into the same output slice on each replay."""
        r = self.rank
        for k, (members, _, outputs, meta) in self.fused.items():
            if not self.local(k) or len(outputs) != 1:
                continue
            op = self.g.op_by_name(self.plan.tasks[members[-1]].op)
            if op.kind != "scatter" or op.spec["fn"] != "index_copy" or op.spec["point"]:
                continue
            state, index, update = op.inputs
            t, box = outputs[0]
            reads = meta[-1]["reads"]
            if (box.ranges or t != meta[-1]["classes"][op.outputs[0]]
                    or (r, box) not in self.plan.outputs.get(t, ()) or (r, box) not in self.plan.inputs.get(state, ())
                    or reads[state].ranges or reads[index].ranges or index not in self.constant_inputs
                    or not any(c == update and meta[-2]["writes"].get(o) == reads[update]
                               for o, c in meta[-2]["classes"].items())):
                continue
            positions = self.constant_inputs[index].flatten().tolist()
            count = len(positions)
            if not count or positions != list(range(positions[0], positions[0] + count)):
                continue
            dim, first = op.spec["dim"], positions[0]
            dst = self.view(self.L.tile(r, t, box), r, box)
            if dst is None or first < 0 or first + count > dst.size(dim):
                continue
            target = dst.narrow(dim, first, count)
            if list(target.shape) != self.dense_shape(update, reads[update]) or target.dtype != self.dtypes[update]:
                continue
            dst.copy_(self.read(self.L.tile(r, state, box), r, box))
            self.indexed_writes[k] = (update, reads[update]), dim, first, count

    def place_input(self, t, value):
        g, r = self.g, self.rank
        tt = self.rp.resident.get(t, t)
        for dev, box in self.plan.inputs[t]:
            if dev != r:
                continue
            for tl, part in self.L.meeting(r, tt, make_box(g, dict(box.ranges))):
                x = value.reshape([g.axes[a].size for a in leaves(g, tt)])
                for k, a in enumerate(leaves(g, tt)):
                    spans = ivs(g, part, a)
                    if len(spans) == 1:
                        lo, hi = spans[0]
                        x = x.narrow(k, lo, hi - lo)
                    else:
                        x = torch.cat([x.narrow(k, lo, hi - lo) for lo, hi in spans], dim=k)
                self.write(tl, part, x.contiguous().to(device="cuda", dtype=tl.dtype))

    def output(self, t, box):
        """the values t[box] of this device as one dense tensor (several tiles assembled: untimed)"""
        g = self.g
        parts = self.L.meeting(self.rank, t, box)
        if len(parts) == 1 and parts[0][1] == box:
            return self.read(parts[0][0], self.rank, box)
        out = torch.empty([sum(hi - lo for lo, hi in ivs(g, box, x)) for x in leaves(g, t)], dtype=parts[0][0].dtype,
                          device="cuda")
        for tl, part in parts:
            val = self.read(tl, self.rank, part)
            mp = [axis_map(ivs(g, part, x), ivs(g, box, x), ivs(g, part, x)) for x in leaves(g, t)]
            for combo in itertools.product(*mp):
                v, o = val, out
                for k, (ps, pd, n) in enumerate(combo):
                    v, o = v.narrow(k, ps, n), o.narrow(k, pd, n)
                o.copy_(v)
        return out


# ----------------------------------------------------------------------------------------------- driver
class _Timed:
    """what runtime/harness.time_graph replays"""

    def __init__(self, graph, pred_us):
        self.graph = graph
        self.plan = type("P", (), {"pred_us": pred_us})()

    def replay(self):
        self.graph.replay()


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return gr


def rel_error(x, ref):
    x, ref = x.float(), ref.float()
    return float((x - ref).norm() / (ref.norm() + 1e-30))


def target_of(paths, override):
    """(case name, mesh) of the plan JSONs: their top-level case and mesh, one for all, through the full-layer gate"""
    from proto.ir_study.common.cases import SEARCH_MESHES, full_layer_gate
    seen = set()
    for p in paths:
        d = json.load(open(p))
        if "case" not in d or "mesh" not in d:
            raise SystemExit(f"{p}: no top-level 'case' / 'mesh' (a plan JSON written before the full-layer "
                             f"gate); write it again with h100_anchor/plans.py or step3/d6_plans.py")
        if d["mesh"] not in SEARCH_MESHES:
            raise SystemExit(f"{p}: mesh {d['mesh']!r} is not one of {sorted(SEARCH_MESHES)}")
        seen.add((d["case"], d["mesh"]))
    if len(seen) != 1:
        raise SystemExit(f"the plans are for several cases / meshes: {sorted(seen)}")
    (name, mesh), = seen
    return full_layer_gate(name, override), SEARCH_MESHES[mesh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("plans", nargs="+")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--profile", action="store_true", help="5 replays inside cudaProfilerStart / Stop (nsys), no timing")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--rotary", help="native_baselines/export.py file whose cos / sin replace the seeded ones")
    ap.add_argument("--legacy-sublayer-override", action="store_true",
                    help="allow plans of the frozen sub-layers C2 / C5 (CLAUDE.md, Hard Scope Gate)")
    args = ap.parse_args()
    from autokernel.mesh.ir import Mesh
    from proto.ir_study.common.cases import case
    case_name, mesh = target_of(args.plans, args.legacy_sublayer_override)
    if Mesh(mesh).world > WORLD and case_name not in ("C4", "C7"):
        ap.error("use the training entry point for multi-node training")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.price.machine import load as machine
    from autokernel.runtime import harness, lib
    from proto.ir_study.h100_anchor.mesh import symmetric_group
    from proto.ir_study.common.cost import Blocks
    from proto.ir_study.h100_anchor.plans import load
    torch.set_grad_enabled(False)
    cs = case(case_name, "full", mesh)
    m, tab = machine("h100x8")
    if cs.paired:
        from proto.ir_study.h100_anchor import training
        torch.autograd.set_multithreading_enabled(False)
        return training.run(args, cs, mesh, m, tab)
    blocks = Blocks(cs, m, tab)
    out_name = cs.outputs[0]
    multi = len(cs.outputs) > 1
    if multi and not args.rotary and not args.no_check:
        raise ValueError("multi-output validation requires exported references via --rotary")
    t0 = time.time()
    loaded = [(p, *load(p)) for p in args.plans]
    for p, plan, _, _ in loaded:
        if (plan.case, tuple(tuple(d) for d in plan.mesh)) != (case_name, mesh):
            raise SystemExit(f"{p}: its Plan is case {plan.case}, mesh {plan.mesh}; the record says {case_name}, "
                             f"{mesh}")
    if Mesh(mesh).world != world:
        raise SystemExit(f"mesh {mesh} has {Mesh(mesh).world} devices; WORLD_SIZE is {world}")
    exs = [Executor(cs, plan, s1, blocks, rank, world) for _, plan, s1, _ in loaded]
    from torch._dynamo.utils import counters
    size = max(max(ex.L.size.values()) for ex in exs)
    symm = symmetric_group()
    reductions = None
    if world == 2 * WORLD:
        from proto.ir_study.h100_anchor.efa_rma import _bind_reductions
        reductions = _bind_reductions(exs)
    arena, peer_arena = symm.tensor((size,), torch.uint8)
    for ex in exs:
        ex.bind(arena, peer_arena, symm)
    if rank == 0:
        print(f"{len(exs)} plans: replay + layout {time.time() - t0:.1f} s; arena {size / 2**30:.2f} GiB", flush=True)
    values = harness.seeded_values(cs.traced, seed=0)
    if args.rotary:
        tables = torch.load(args.rotary, mmap=True, weights_only=True)
        for t in ("cos", "sin"):
            if tables["case"] != case_name or tuple(tables[t].shape) != tuple(values[t].shape):
                raise SystemExit(f"{args.rotary}: case {tables['case']}, {t} {tuple(tables[t].shape)}; this run needs "
                                 f"{case_name}, {tuple(values[t].shape)}")
            values[t] = tables[t]
    ref = None
    if rank == 0 and not args.no_check:
        t0 = time.time()
        r32 = lib.reference(cs.traced, values, dtype=torch.float32)
        ref = r32[cs.traced_names[out_name]].float().cpu()
        for t in cs.outputs if multi else ():
            ref_diff = rel_error(r32[cs.traced_names[t]].float().cpu(), tables["refs"][t])
            print("reference cross-check", t, ref_diff, flush=True)
            assert ref_diff <= 1e-5
        del r32
        r16 = lib.reference(cs.traced, values, dtype=torch.bfloat16)
        ref16 = r16[cs.traced_names[out_name]].float().cpu()
        del r16
        torch.cuda.empty_cache()
        print(f"reference {time.time() - t0:.1f} s; bf16 reference vs fp32 reference: {rel_error(ref16, ref):.3e}",
              flush=True)
        if args.rotary:
            print(f"fp32 reference vs {args.rotary}'s: {rel_error(ref, tables['ref']):.3e}", flush=True)
    dist.barrier()
    assembled = {}                          # rank 0: (name, fused) -> the plan's output (the last check)
    for (path, plan, s1, rec), ex in zip(loaded, exs):
        t0 = time.time()
        ex.build(symm)
        arena.zero_()
        from autokernel.runtime.expression import DefinedValues
        ex.place_inputs(DefinedValues(cs.g, values, "cpu"))
        torch.cuda.reset_peak_memory_stats()
        warm_s, nfused = ex.warm_fused()
        torch.cuda.synchronize()
        compiled = [None] * world
        dist.all_gather_object(compiled, dict(fused_nodes=nfused, warm_s=warm_s,
                                              graph_breaks=sum(counters["graph_break"].values()),
                                              unique_graphs=counters["stats"]["unique_graphs"]))
        dist.barrier()
        row = dict(label=rec["label"], name=rec["name"], plan=os.path.basename(path), fused=bool(rec.get("fused")),
                   s1_ms=s1["makespan"] * 1e3, arena_GiB=size / 2**30,
                   arena_plan_GiB=max(ex.L.size.values()) / 2**30, flag_words=ex.nflags, nodes_here=len(ex.order),
                   build_s=time.time() - t0, fused_compile_per_rank=compiled, rotary=args.rotary)
        ex.stats.clear()
        ex.ce_log.clear()
        ex.iteration()
        torch.cuda.synchronize()
        row["stats_rank0_iteration"] = dict(ex.stats)
        per_rank = [None] * world
        dist.all_gather_object(per_rank, (dict(ex.stats), list(ex.ce_log)))
        row["stats_per_rank"] = [x[0] for x in per_rank]
        row["ce_log_per_rank"] = [x[1] for x in per_rank]          # (node, task, src, row bytes, rows) per CE op
        err = ex.symm.check_err()

        def check():
            if not multi:
                parts = [(box, ex.output(out_name, make_box(cs.g, dict(box.ranges))).float().cpu())
                         for dev, box in plan.outputs[out_name] if dev == rank]
                got = [None] * world if rank == 0 else None
                dist.gather_object(parts, got, dst=0)
                if rank != 0:
                    return None
                full = torch.empty_like(ref)
                for lst in got:
                    for box, x in lst:
                        idx = []
                        for a in leaves(cs.g, out_name):
                            (lo, hi), = ivs(cs.g, box, a)
                            idx.append(slice(lo, hi))
                        full[tuple(idx)] = x.reshape(full[tuple(idx)].shape)
                assembled[(rec["name"], bool(rec.get("fused")))] = full
                return rel_error(full, ref)
            metrics = {}
            for t in cs.outputs:
                box, = (b for d, b in plan.outputs[t] if d == rank)
                assert not box.ranges
                expected = tables["refs"][t]
                full = ex.output(t, make_box(cs.g, dict(box.ranges))).float().cpu().reshape_as(expected)
                metrics[t] = rel_error(full, expected)
                if t == out_name:
                    assembled[(rec["name"], bool(rec.get("fused")))] = full
                else:
                    op, = (o for o in cs.traced.ops if t in o.outputs and o.kind == "scatter")
                    state, index, _ = op.inputs
                    slots = values[index].reshape(-1).long()
                    dim = op.spec["dim"]
                    slot = full.size(dim) - slots.numel()
                    assert torch.equal(slots, torch.arange(slot, full.size(dim)))
                    metrics[t + "_last"] = rel_error(full.index_select(dim, slots), expected.index_select(dim, slots))
                    prefix = values[state].narrow(dim, 0, slot).bfloat16().float()
                    assert torch.equal(full.narrow(dim, 0, slot), prefix), (rank, t)
            errors = [None] * world
            dist.all_gather_object(errors, metrics)
            if rank == 0:
                print("all outputs, prefix exact", errors, flush=True)
            assert all(0 <= v <= 0.025 for e in errors for v in e.values())
            return max(v for e in errors for v in e.values())
        if not args.no_check:
            row["rel_err_eager"] = check()
        gr = capture(ex.iteration)
        gr.replay()
        torch.cuda.synchronize()
        if not args.no_check:
            row["rel_err_graph"] = check()
            other = assembled.get((rec["name"], not rec.get("fused"))) if rank == 0 else None
            if other is not None:
                mine = assembled[(rec["name"], bool(rec.get("fused")))]
                row["rel_diff_vs_pair"] = rel_error(mine, other)
                row["max_abs_diff_vs_pair"] = float((mine - other).abs().max())
                row["max_abs_output"] = float(other.abs().max())
        if args.profile:
            # inside the profiler range: 2 eager iterations with an NVTX range per S1 node (kernels per node), then 5
            # graph replays (the timeline); each separated by a barrier
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(2):
                ex.iteration(nvtx=True)
                torch.cuda.synchronize()
                dist.barrier()
            torch.cuda.nvtx.range_push("graph replays")
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
            dist.barrier()
        else:
            samples = []
            row.update(harness.time_graph(_Timed(gr, s1["makespan"] * 1e6), n_replays=args.replays,
                                          trials=args.trials, warm=3, samples=samples))
            row["samples_ms"] = samples
            if not args.no_check:
                print("post check", check(), flush=True)
            ge = capture(ex.empty)
            row["empty"] = harness.time_graph(_Timed(ge, 10.0), n_replays=args.replays, trials=args.trials, warm=3)
            del ge
        row["err"] = bool(err or ex.symm.check_err())
        row["max_allocated_GiB_rank0"] = torch.cuda.max_memory_allocated() / 2**30
        if rank == 0:
            print(json.dumps({k: v for k, v in row.items() if k != "samples_ms"}), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
        del gr
        torch.cuda.synchronize()
        dist.barrier()
    if reductions is not None:
        reductions.close()
    sys.stdout.flush()
    torch.cuda.cudart().cudaProfilerStop()
    os._exit(0)


if __name__ == "__main__":
    main()
