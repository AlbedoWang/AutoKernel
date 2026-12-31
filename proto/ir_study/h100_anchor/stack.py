"""Replay the decoder stack with per-step reuse of compatible remote parameter tiles."""
import copy
import math
from bisect import insort
from dataclasses import replace
from collections import Counter, defaultdict

import torch
import torch.distributed as dist

from proto.ir_study.common.cases import leaves
from proto.ir_study.common.cost import Node, _rank_blocks, nbytes, schedule
from proto.ir_study.common.plan import Box, Compute, Move
from proto.ir_study.common.topology import remote
from proto.ir_study.h100_anchor.execute import (
    WAIT_VALUE_32, WRITE_VALUE_32, Executor, intersect, ivs, make_box, mem_ops, merge_ivs, project,
)


def _fill_gaps(nodes, deps, active, loads, acquire=None):
    """Place independent lookahead copies in free intervals of both sender and receiver."""
    ids = sorted(active)
    local = {k: i for i, k in enumerate(ids)}
    def node(k):
        n = nodes[k]
        return Node(n["name"], n["kind"], tuple(map(tuple, n["res"])), tuple(n["order"]),
                    n["tasks"], {local[p] for p in deps[k]}, n["dur"])

    work = [node(k) for k in ids]
    schedule(work)
    calendar = defaultdict(list)
    starts = {k: n.start for k, n in zip(ids, work)}
    for n in work:
        for r in n.res:
            calendar[r].append((n.start, n.finish))
    for times in calendar.values():
        times.sort()
    current = {}
    if acquire is not None:
        deadlines = {}
        for u in ids:
            for p in acquire[u]:
                deadlines[p] = min(deadlines.get(p, starts[u]), starts[u])
        # Fit the incoming transfers backwards from first use. Negative starts represent cold startup.
        for p in sorted(deadlines, key=lambda k: (deadlines[k], nodes[k]["order"]), reverse=True):
            n = node(p)
            end = deadlines[p]
            for lo, hi in sorted((iv for r in n.res for iv in calendar[r]), key=lambda iv: iv[1], reverse=True):
                if hi <= end - n.dur:
                    break
                if lo < end:
                    end = lo
            current[p] = end - n.dur
            for r in n.res:
                insort(calendar[r], (current[p], end))
    horizon = max(n.finish for n in work)
    for k in sorted(loads, key=lambda k: (-nodes[k]["dur"], nodes[k]["order"])):
        n = node(k)
        at = max(0., current[k] + n.dur) if k in current else 0.
        holes = []
        for lo, hi in sorted(iv for r in n.res for iv in calendar[r]):
            if at + n.dur <= min(lo,horizon):
                holes.append((at,min(lo,horizon)))
            at = max(at,hi)
        if at + n.dur <= horizon:
            holes.append((at,horizon))
        if holes:
            at = max(holes, key=lambda pair: (pair[1] - pair[0], pair[0]))[0]
        starts[k] = at
        for r in n.res:
            insort(calendar[r], (at, at + n.dur))
    return starts, current


def _frontier(nodes, phase, deps):
    """Incoming data needed to start each compute queue. Leave later readers in their own windows."""
    urgent = set()
    seen = set()
    for k in sorted(phase,key=lambda k:nodes[k]["order"]):
        for r in nodes[k]["res"]:
            if r[0]!="compute" or (phase[k],r[1]) in seen:
                continue
            seen.add((phase[k],r[1]))
            todo=list(deps[k])
            while todo:
                p=todo.pop()
                if p in urgent:
                    continue
                urgent.add(p)
                todo.extend(deps[p])
    return urgent


def _first_use(nodes,active,acquire,current):
    """The initial negative-time wave has no intra-phase work. Place current copies in reader order."""
    release={}
    for k in sorted(active,key=lambda k:nodes[k]["order"]):
        for p in acquire[k]:
            release.setdefault(p,nodes[k]["order"])
    early=[k for k,t in current.items() if t<0.]
    end=defaultdict(float)
    times={}
    for k in sorted(early,key=lambda k:(release[k],nodes[k]["order"])):
        resources=list(map(tuple,nodes[k]["res"]))
        times[k]=max(end[r] for r in resources)
        for r in resources:
            end[r]=times[k]+nodes[k]["dur"]
    width=max(end.values(),default=0.)
    return {**current,**{k:t-width for k,t in times.items()}}


def _matrix_view(x, axes, rows, cols):
    """Collapse each axis group only when it is a single affine dimension."""
    if x is None or len(axes) != x.ndim or len(set(axes)) != x.ndim:
        return None
    dims = {key: (size, stride) for key, size, stride in zip(axes, x.shape, x.stride())}
    for group in (rows, cols):
        active = [(dims[key]) for key in group if dims[key][0] > 1]
        if any(s0 != n1*s1 for (_, s0), (n1, s1) in zip(active, active[1:])):
            return None
    m = math.prod(dims[key][0] for key in rows)
    n = math.prod(dims[key][0] for key in cols)
    result = x.permute([axes.index(key) for key in rows + cols]).view(m, n)
    a, b = result.stride()
    return result if (a == 1 and b >= m) or (b == 1 and a >= n) else None


def _cross_phase(ex):
    """Values and partial accumulators needed after a layer's forward arena is reused."""
    values = set(ex.plan.inputs) | set(ex.plan.outputs)
    saved, cursor = {}, Counter()
    for i in range(len(ex.plan.tasks)):
        if not ex.phase.get(ex.node_of[i]):
            continue
        for p, _ in ex.rp.reads[i]:
            if p.maker is None or ex.phase.get(ex.node_of[p.maker], True):
                continue
            if p.cov is None:
                values.add(p.tensor)
            else:
                # Several in-place merge stages can share one accumulator.
                for tile in p.buf or ():
                    if id(tile) not in saved:
                        saved[id(tile)] = cursor[p.dev]
                        cursor[p.dev] += (tile.nbytes + 255) // 256 * 256
    return values, saved, cursor


def _direct_exchanges(ex):
    """Private peer partials can be produced into and consumed from ordinary NCCL buffers."""
    _, saved, _ = _cross_phase(ex)
    users = defaultdict(set)
    for j, task in enumerate(ex.plan.tasks):
        if isinstance(task, Move):
            for piece, _ in ex.rp.reads[j]:
                for tile in piece.buf or ():
                    users[id(tile)].add(ex.node_of[j])
    for k, node in enumerate(ex.s1["nodes"]):
        js = node["tasks"]
        if (not node["name"].startswith("nccl:rotation ") or len(node["res"]) != 2
                or not remote([d for _, d in node["res"]]) or ex.plan.tasks[js[0]].coverage is None):
            continue
        direct = len(js) == 2
        for j in js:
            (src, box), = ex.rp.reads[j]
            dst, = ex.rp.writes[j]
            if (len(src.buf) != 1 or len(dst.buf) != 1 or users[id(dst.buf[0])]
                    or users[id(src.buf[0])] != {k} or not isinstance(ex.plan.tasks[src.maker], Compute)):
                break
            if id(dst.buf[0]) in saved:
                break
            tile = src.buf[0]
            direct &= id(tile) not in saved
            direct &= all(ivs(ex.g, box, a) == intervals
                          for a, intervals in zip(tile.axes[1:], tile.atoms[1:], strict=True))
            direct &= len(ivs(ex.g, box, tile.axes[0])) == 1
        else:
            yield k, direct


def _gradient_nodes(ex, exchanges):
    """Only private exchanges ending in terminal gradient folds use the gradient stream."""
    nodes = ex.s1["nodes"]
    private = set(exchanges)
    if ex.local_folds:
        private.update(k for k, node in enumerate(nodes) if ex.phase.get(k)
                       and node["name"].startswith("nccl:p2p ")
                       and remote([d for _, d in node["res"]])
                       and ex.local_folds.issuperset(node["tasks"]))
    if not private:
        return set()
    users = defaultdict(set)
    for k, parents in ex.deps.items():
        for parent in parents:
            users[parent].add(k)
    group = set()
    for k in private:
        folds = users[k]
        if folds and all(not users[f] and nodes[f]["kind"] == "merge"
                         and all(getattr(ex.plan.tasks[j], "tensor", None) in ex.case.paired
                                 and ex.rp.writes[j][0].cov is None for j in nodes[f]["tasks"])
                         for f in folds):
            group.add(k)
            group.update(folds)
    return group


def _reuse(ex, layers):
    """Identify repeated RDMA reads in a training stack before placing its prefetches."""
    if not remote(range(ex.world)):
        return set(), set()
    nodes = ex.s1["nodes"]
    transfers = {k: {ex.plan.tasks[j].tensor for j in n["tasks"]} for k, n in enumerate(nodes)
                 if n["kind"] == "nccl" and remote([d for _, d in n["res"]])}
    fixed = {k for k, ts in transfers.items() if ts <= set(ex.case.inputs) - {"X0", "dX1"}
             and not nodes[k]["deps"] and nodes[k]["name"].startswith("nccl:all-gather ")}
    fwd, bwd = ex.fetch_phase
    shared = {t for k in fwd & bwd for t in transfers.get(k, ())}
    names = shared.difference(ex.plan.tasks[j].tensor for k in fwd ^ bwd for j in nodes[k]["tasks"])
    # Matching reads and transfer sets imply identical packed receivers on every rank.
    reads = [defaultdict(set), defaultdict(set)]
    saved, _, live = _cross_phase(ex)
    for i, task in enumerate(ex.plan.tasks):
        side = ex.phase.get(ex.node_of[i])
        if side is None:
            continue
        for p, box in ex.rp.reads[i]:
            if p.tensor in shared and isinstance(task, Compute):
                reads[side][p.tensor].add((task.dev, box))

    # A backward-only fetch can subsume the part of a forward exchange
    # referenced by the backward graph. Drop only whole redundant launches.
    from proto.ir_study.common.builders import covers
    fresh = defaultdict(lambda: defaultdict(list))
    for k in bwd - fwd:
        for j in nodes[k]["tasks"]:
            mv = ex.plan.tasks[j]
            if mv.tensor in shared:
                fresh[mv.tensor][mv.dst].append(mv.box)
    redundant = set()
    for t, supplied in fresh.items():
        for d, box in ex.plan.inputs[t]:
            supplied[d].append(box)
        if reads[1][t] and all(covers(ex.g, supplied[d], box) for d, box in reads[1][t]):
            redundant.add(t)
    bwd.difference_update(k for k in fwd & bwd if k in transfers and transfers[k] <= redundant)
    names = {t for t in names if reads[0][t] and reads[0][t] == reads[1][t]}
    # A packed collective can be elided only as a whole on every rank.
    before = None
    while names != before:
        before = names.copy()
        for k in fwd & bwd:
            ts = transfers.get(k, set())
            if not ts <= names:
                names.difference_update(ts)
    # Bound each receiver by the full enclosing tile. Account for the temporary arena,
    # persistent layer values, BF16 shards and four FP32 Adam/gradient buffers.
    receivers = Counter()
    for (d, t), tiles in ex.static.tiles.items():
        if t in ex.case.params:
            receivers[d] += sum(tl.nbytes for tl in tiles) * (layers if t in names else 2)
        elif t in saved:
            live[d] += sum((tl.nbytes + 255) // 256 * 256 for tl in tiles)
    per_layer = max(live.values(), default=0) + 9 * max(ex.s1["weight_bytes"].values())
    if max(ex.static.size.values()) + layers * per_layer + max(receivers.values(), default=0) > ex.blocks.m.gpu.hbm_bytes:
        names.clear()
    return names, fixed


def _direct_gathers(ex, retained):
    """Full, rank-ordered parameter gathers with an exclusive phase receiver.

    Every reader must depend on the same gather, including readers of the
    local shard. Otherwise the local prefetch cannot be removed.
    """
    if not retained:
        return {}
    ranks, tasks, nodes = tuple(range(ex.world)), ex.plan.tasks, ex.s1["nodes"]
    direct = {}
    for k in ex.fetch_phase[0] & ex.fetch_phase[1]:
        node = nodes[k]
        if len(node["res"]) != ex.world or not node["name"].startswith("nccl:all-gather "):
            continue
        moves = [tasks[j] for j in node["tasks"]]
        t = moves[0].tensor
        if t not in retained or len(moves) != ex.world * (ex.world - 1):
            continue
        parts = dict(ex.plan.inputs[t])
        if (set(parts) != set(ranks) or len(parts) != len(ex.plan.inputs[t])
                or not _rank_blocks(ex.g, t, [parts[d] for d in ranks])
                or any(nbytes(ex.g, t, b) * ex.world != nbytes(ex.g, t, Box()) for b in parts.values())):
            continue
        if (any(m.tensor != t or m.src == m.dst or m.box != parts[m.src] for m in moves)
                or len({(m.src, m.dst) for m in moves}) != len(moves)):
            continue
        # Each layer has a distinct, dense receiver which is retained through backward.
        for j, task in enumerate(tasks):
            if not isinstance(task, Compute):
                continue
            op = ex.g.op_by_name(task.op)
            if t in op.inputs and (k not in nodes[ex.node_of[j]]["deps"]
                                   or project(ex.g, op, task.region, t) != Box()):
                break
        else:
            direct[k] = t
    return direct


def _gather_batches(ex):
    """Group equal-shard broadcasts, including all-to-alls with identical sends per source."""
    batches = defaultdict(list)
    tasks = ex.plan.tasks
    for k in sorted(ex.fetch_phase[0]):
        node = ex.s1["nodes"][k]
        if node["kind"] != "nccl" or k in ex.direct_gathers or node["deps"]:
            continue
        members = tuple(sorted(d for _, d in node["res"]))
        op = node["name"].split()[0]
        if len(members) <= 2 or not remote(members) or op not in ("nccl:all-gather", "nccl:all-to-all"):
            continue
        js = node["tasks"]
        t = tasks[js[0]].tensor
        if t not in ex.retained or any(tasks[j].tensor != t for j in js):
            continue
        pieces = {(tasks[j].src, ex.rp.reads[j][0][1]) for j in js}
        edges = {(tasks[j].src, tasks[j].dst) for j in js}
        if (len(pieces) != len(members) or len(edges) != len(js)
                or edges != {(a, b) for a in members for b in members if a != b}
                or len({nbytes(ex.g, t, box) for _, box in pieces}) != 1
                or any(len(ex.static.meeting(d, t, box)) != 1 for d, box in pieces)):
            continue
        batches[members, ex.dtypes[t], op].append(k)
    return {k: group for group in batches.values() if len(group) > 1 for k in group}


def _shard_runs(targets):
    """Consecutive rank rows forming one affine view of a receiver tile."""
    targets.sort(key=lambda p: p[0])
    i = 0
    while i < len(targets):
        first, dst = targets[i]
        stop, step = i + 1, 0
        while stop < len(targets):
            rank, view = targets[stop]
            delta = view.storage_offset() - dst.storage_offset()
            if stop == i + 1:
                step = delta
            if (rank != first + stop - i or step <= 0 or delta != step * (stop - i)
                    or view.shape != dst.shape or view.stride() != dst.stride()):
                break
            stop += 1
        count = stop - i
        run = dst if count == 1 else dst.as_strided((count, *dst.shape), (step, *dst.stride()))
        yield first, count, run
        i = stop


def _boundary_transfers(out, middle):
    """Move independent RDMA reads and terminal gradient folds across the stack."""
    early, late = set(), set()
    if not remote(range(out.world)):
        return early, late
    nodes = out.s1["nodes"]
    users = defaultdict(set)
    for k, parents in out.deps.items():
        for parent in parents:
            users[parent].add(k)
    # Leave cross-rank flag lifetimes inside their original section.
    flags = {i for k, p, _, _ in out._remote_edges() for i in (k, p)}
    for k in middle - flags:
        node = nodes[k]
        if node["kind"] != "nccl" or not remote([d for _, d in node["res"]]):
            continue
        names = {out.plan.tasks[j].tensor for j in node["tasks"]}
        if not out.deps[k] and names <= set(out.case.params):
            early.add(k)
        elif names <= out.pairing.keys() and all(
            f in middle and f not in flags and nodes[f]["kind"] == "merge" and not users[f]
            and all(out.plan.tasks[j].tensor in names for j in nodes[f]["tasks"])
            for f in users[k]
        ):
            late.add(k)
            late.update(users[k])
    return early, late


def _assemble(owner, tensor, placements, blocks):
    """Untimed readback. Equal boxes must contain identical data before de-duplication."""
    from proto.ir_study.common.builders import covers

    g = owner.g
    parts = blocks.chunk(owner.world)
    axes = leaves(g, tensor)
    dense = blocks.new_empty([g.axes[a].size for a in axes])
    regions = {}
    if sorted(r for r, _ in placements) != list(range(owner.world)):
        raise ValueError(("invalid rank coverage", tensor))
    for rank, box in placements:
        if box in regions:
            if not torch.equal(parts[rank], parts[regions[box]]):
                raise ValueError(("replicas disagree", tensor, rank, regions[box]))
            continue
        regions[box] = rank
        dst = dense
        for dim, axis in enumerate(axes):
            (lo, hi), = ivs(g, box, axis)
            dst = dst.narrow(dim, lo, hi-lo)
        if dst.shape != parts[rank].shape:
            raise ValueError(("local shape", tensor, rank))
        dst.copy_(parts[rank])
    if (len(regions)*parts[0].numel() != dense.numel()
            or not covers(g, list(regions), make_box(g, {}))):
        raise ValueError(("incomplete partition", tensor))
    return dense


class Stack(Executor):
    """Replicate a lowered graph across the actual forward/backward producer-consumer chain."""

    temporary = None
    head = None

    def storage_pool(self, symm, count):
        self._cut()
        required, self.saved, cursor = _cross_phase(self)
        # Every rank uses the same local offsets as all its peers.
        self.owned = []
        for (d,t),tiles in sorted(self.L.tiles.items()):
            if t in required:
                for tile in tiles:
                    self.saved[id(tile)] = cursor[d]
                    if t in self.case.params:
                        box = dict(self.plan.inputs[t])[d]
                        atoms = tuple(ivs(self.g,box,a) for a in tile.axes)
                        if len(tiles) != 1 or not tile.holds(self.g,box):
                            raise ValueError(("non-dense parameter",d,t))
                        self.owned.append((tile,atoms))
                        extent = replace(tile,atoms=atoms).nbytes
                    else:
                        extent = tile.nbytes
                    cursor[d] += (extent+255)//256*256
        stride = max(cursor.values())
        if not self.rank:
            print('AK arenas',stride,count,max(self.L.size.values()),flush=True)
        self.temporary = symm.tensor((max(self.L.size.values()),),torch.uint8)
        self.temporary[0].fill_(255)
        a,p = symm.tensor((count*stride,),torch.uint8)
        return [(a[i:i+stride], {d:x[i:i+stride] for d,x in p.items()}) for i in range(0,count*stride,stride)]

    def bind(self, arena, peers, symm):
        self.permanent = arena, peers
        if self.temporary is None:
            super().bind(arena, peers, symm)
        else:
            super().bind(*self.temporary, symm)

    def _cut(self):
        # Trace backwards from all forward outputs. Split parameter fetches from each of their consumers.
        nodes = self.s1["nodes"]
        self.fetches = set()
        for k, n in enumerate(nodes):
            tasks = [self.plan.tasks[j] for j in n["tasks"]]
            if all(isinstance(t, Move) and t.tensor in self.case.params for t in tasks):
                if n["kind"] not in ("ce", "nccl") or self.deps[k]:
                    raise ValueError(("parameter transfer is not independent", k))
                self.fetches.add(k)
        need = {self.node_of[i] for i, pieces in self.rp.writes.items()
                if any(p.tensor == "X1" for p in pieces)}
        work = list(need)
        while work:
            k = work.pop()
            for pred in self.deps[k] - need:
                need.add(pred)
                work.append(pred)
        self.phase = {k: k not in need for k in range(len(nodes)) if k not in self.fetches}
        self.fetch_phase = [set(), set()]
        self.acquire = {}
        for k, side in self.phase.items():
            self.acquire[k] = sorted(self.deps[k] & self.fetches)
            self.fetch_phase[side].update(self.acquire[k])
            for j in nodes[k]["tasks"]:
                for piece, _ in self.rp.reads[j]:
                    if not side and piece.tensor == "dX1":
                        raise ValueError("external derivative required before stack output")
            self.deps[k] = {p for p in self.deps[k] if p in self.phase and self.phase[p] == side}
        if set.union(*self.fetch_phase) != self.fetches:
            raise ValueError("unused parameter transfer")

    def _matrix_orders(self):
        """Group row and column axes of internal operands. Keep the innermost axis innermost."""
        from autokernel.runtime.lib import _op_axes

        votes = defaultdict(Counter)
        for task in self.plan.tasks:
            if not isinstance(task, Compute):
                continue
            op = self.g.op_by_name(task.op)
            if op.kind != "einsum" or len(op.inputs) != 2 or len(op.outputs) != 1:
                continue
            a, b, y = (_op_axes(self.g, op, t) for t in (*op.inputs, *op.outputs))
            contracted = set(a).intersection(b)
            if not contracted or contracted.intersection(y):
                continue
            for name, axes in zip(op.inputs, (a,b)):
                if name in self.plan.inputs or name in self.plan.outputs:
                    continue
                if len(axes) < 3 or len(axes) != len(self.g.tensors[name].axes):
                    continue
                inner = axes[-1] in contracted
                order = tuple(sorted(range(len(axes)), key=lambda i: (axes[i] in contracted) == inner))
                box = project(self.g, op, task.region, name)
                votes[name][order] += nbytes(self.g, name, box)
        result = {}
        for name, counts in votes.items():
            order = min(counts, key=lambda key: (-counts[key], key))
            if order == tuple(range(len(order))):
                continue
            for r in range(self.world):
                for tl in self.L.tiles[r, name]:
                    result[id(tl)] = order
        return result

    def tensor(self, tl, dev):
        if dev == self.rank and self.active is not None and id(tl) in self.partials:
            value = self.partials[id(tl)]
            if isinstance(value, tuple):
                return value[self.rma.slot_index(self.active_layer)]
            return value
        if dev == self.rank and self.active is not None and id(tl) in self.scratch:
            slot = self.active_layer if tl.tensor in self.retained else self.active
            x = self.scratch[id(tl)][slot]
        elif self.temporary is not None and id(tl) in self.saved:
            local, peers = self.permanent
            base = local if dev == self.rank else peers[dev]
            x = base.narrow(0, self.saved[id(tl)], tl.nbytes).view(tl.dtype).view(tl.shape)
        else:
            x = super().tensor(tl, dev)
        order = self.matrix_orders.get(id(tl))
        if order is None:
            return x
        return x.view([tl.shape[i] for i in order]).permute([order.index(i) for i in range(len(order))])

    def _receiver_geometry(self):
        # Rank-local writes can be packed independently of the permanent peer-visible shards.
        self.static = self.L
        self.layouts = [copy.copy(self.L) for _ in self.fetch_phase]
        self.own = [[] for _ in self.layouts]
        self.scratch = {}
        self.parts = [{} for _ in self.layouts]
        r = self.rank
        for side, layout in enumerate(self.layouts):
            layout.tiles = self.L.tiles.copy()
            incoming = defaultdict(list)
            for k in self.fetch_phase[side]:
                for i in self.s1["nodes"][k]["tasks"]:
                    move = self.plan.tasks[i]
                    if move.dst == r:
                        incoming[id(self.L.tile(r, move.tensor, self.rp.reads[i][0][1]))].append(i)
            reads = defaultdict(list)
            for i, task in enumerate(self.plan.tasks):
                if not isinstance(task, Compute) or task.dev != r or self.phase[self.node_of[i]] != side:
                    continue
                op = self.g.op_by_name(task.op)
                for t in set(op.inputs).intersection(self.case.params):
                    box = project(self.g, op, task.region, t)
                    reads[id(self.L.tile(r, t, box))].append(box)
            for t in self.case.params:
                targets = []
                for src in self.L.tiles[r, t]:
                    if id(src) not in incoming:
                        targets.append(src)
                        continue
                    need = reads[id(src)]
                    if not need:
                        if any(self.s1["nodes"][self.node_of[j]]["kind"] != "nccl" for j in incoming[id(src)]):
                            raise ValueError(("unused fetch", t, side))
                        targets.append(src)
                        continue
                    atoms = tuple(merge_ivs(iv for box in need for iv in ivs(self.g, box, x)) for x in src.axes)
                    dst = replace(src, atoms=atoms)
                    if id(src) in self.matrix_orders:
                        self.matrix_orders[id(dst)] = self.matrix_orders[id(src)]
                    targets.append(dst)
                    region = make_box(self.g, dict(zip(dst.axes, atoms)))
                    for j in incoming[id(src)]:
                        part = intersect(self.g, region, self.rp.reads[j][0][1])
                        if part is None:
                            if self.s1["nodes"][self.node_of[j]]["kind"] == "nccl":
                                continue
                            raise ValueError(("fetch without a reader", j))
                        self.parts[side][j] = part
                    for d, b in self.plan.inputs[t]:
                        if d == r:
                            part = intersect(self.g, region, make_box(self.g, dict(b.ranges)))
                            if part is not None:
                                self.own[side].append((src, dst, part))
                layout.tiles[r, t] = targets

    def _receivers(self, exchanges):
        self._receiver_geometry()
        r = self.rank
        for t in self.case.params:
            for src, *targets in zip(self.L.tiles[r,t], *(v.tiles[r,t] for v in self.layouts), strict=True):
                live = [tl for tl in targets if tl is not src]
                if not live:
                    continue
                n = max(math.prod(tl.shape) for tl in live)
                count = 2
                if t in self.retained:
                    if len(live) != 2 or live[0].atoms != live[1].atoms:
                        raise ValueError(("incompatible receivers", t))
                    count = len(self.arenas)
                slots = [torch.empty(n, dtype=src.dtype, device="cuda") for _ in range(count)]
                for tl in live:
                    self.scratch[id(tl)] = [x[:math.prod(tl.shape)].view(tl.shape) for x in slots]

        self.partials, self.exchanges = {}, {}
        if not remote(range(self.world)):
            return
        for k, direct in exchanges.items():
            if not self.local(k):
                continue
            js = self.s1["nodes"][k]["tasks"]
            send = [j for j in js if self.plan.tasks[j].src == r]
            recv = [j for j in js if self.plan.tasks[j].dst == r]
            tiles = [self.rp.writes[j][0].buf[0] for j in recv]
            lengths = [math.prod(t.shape) for t in tiles]
            rma = self.rma is not None and k in self.rma.slots
            if rma:
                result = None
                buffers = [self.rma.receive(k, i, tiles[0].dtype).split(lengths)
                           for i in ([0, 1, len(self.arenas) - 1] if len(self.arenas) % 2 else [0, 1])]
                for tile, *views in zip(tiles, *buffers, strict=True):
                    self.partials[id(tile)] = tuple(v.view(tile.shape) for v in views)
            else:
                result = torch.empty(sum(lengths), dtype=tiles[0].dtype, device="cuda")
                for tile, view in zip(tiles, result.split(lengths), strict=True):
                    self.partials[id(tile)] = view.view(tile.shape)
            if direct:
                source, _ = self.rp.reads[send[0]][0]
                tile, = source.buf
                value = self.rma.private_source(k, tile) if rma else None
                if value is None:
                    value = torch.empty(tile.shape, dtype=tile.dtype, device="cuda")
                self.partials[id(tile)] = value
            self.exchanges[k] = result, direct
        if self.rank == 0:
            print("AK private exchanges", len(self.exchanges), "direct sends",
                  sum(direct for _, direct in self.exchanges.values()), flush=True)

    def _activate(self, idx):
        i, side = self.steps[idx]
        self.bind(*self.arenas[i], self.symm)
        self.active_layer = i
        self.active = idx % 2
        self.L = self.layouts[side]
        self.side = side

    def ce(self, i):
        super().ce(i, self.parts[self.side].get(i))

    def _received(self, i):
        if self.node_of[i] in self.fetches:
            return self.parts[self.side].get(i)
        return super()._received(i)

    signal_on_source = True

    def _flag_launches(self):
        """Each queue batches its peer flags into one graph launch per producer or consumer."""
        waits, writes = set(), set()
        for k, p, _, _ in self._remote_edges():
            if k in self.phase and self.phase.get(p) == self.phase[k]:
                waits.add(k)
                writes.add(p)
        return Counter(waits) + Counter(writes)

    def _placement_nodes(self):
        nodes = list(self.s1["nodes"])
        for k, count in self._flag_launches().items():
            nodes[k] = dict(nodes[k], dur=nodes[k]["dur"] + count * self.blocks.launch)
        return nodes

    def build_stack(self, values, symm, arenas):
        self.matrix_orders = self._matrix_orders()
        if self.temporary is None:
            self._cut()
            self.owned = []
        self.retained, self.fixed = _reuse(self, len(values))
        for k in self.fixed:
            self.phase.pop(k)
        for parents in self.deps.values():
            parents.difference_update(self.fixed)
        self.build(symm)
        self.arenas = arenas
        nodes = list(self.s1["nodes"]) if remote(range(self.world)) else self._placement_nodes()
        self.efa_stream = None
        for k, node in enumerate(nodes):
            if node["kind"] != "nccl" or node["res"][0][0] != "nccl":
                continue
            if remote(tuple(d for _, d in node["res"])):
                nodes[k] = dict(node, res=[("efa", d) for _, d in node["res"]])
                if self.local(k):
                    self.engine[k] = "efa"
        if "efa" in self.engine.values():
            self.efa_stream = torch.cuda.Stream()
            self.order = [(self.engine[k], k) for _, k in self.order]
        self.active = None
        self.bind(*arenas[0], symm)
        self.fetch_stream = torch.cuda.Stream()
        # Ownership stays sharded. Each forward refreshes its own slot before any backward reads.
        backward = {k for k in self.fetch_phase[1]
                    if self.plan.tasks[nodes[k]["tasks"][0]].tensor not in self.retained}
        self.rma = None
        if remote(range(self.world)):
            from proto.ir_study.h100_anchor.efa_rma import Exchanges, _input_permutations, _exchange_batches, layout
            self.exchange_batches = _exchange_batches(self, nodes) if len(arenas) >= 2 else {}
            transfers = nodes.copy()
            skip = set()
            for k, (leader, js) in self.exchange_batches.items():
                if k == leader:
                    transfers[k] = dict(nodes[k], tasks=js)
                else:
                    skip.add(k)
            slots, size = layout(self.g, self.plan.tasks, transfers, self.world, len(arenas),
                                 (self.fetch_phase[0] & backward) | self.fixed | skip)
            permutations, size = _input_permutations(self, len(arenas), size)
            if size:
                self.rma = Exchanges(self.rank, self.world, len(arenas), slots, size, permutations)
        exchanges = dict(_direct_exchanges(self)) if remote(range(self.world)) else {}
        self._receivers(exchanges)
        self.direct_gathers = _direct_gathers(self, self.retained)
        if self.direct_gathers:
            self.own[0] = [p for p in self.own[0] if p[0].tensor not in self.direct_gathers.values()]
        self.gather_batches = _gather_batches(self) if self.retained else {}
        if self.gather_batches:
            # Only the charged leader may launch a batch. Its event satisfies
            # every reader, including cold-start readers of a different member.
            leaders = {k: group[0] for k, group in self.gather_batches.items()}
            self.fetch_phase[0].difference_update(leaders.keys() - set(leaders.values()))
            for k, needs in self.acquire.items():
                if not self.phase.get(k):
                    self.acquire[k] = sorted({leaders.get(p, p) for p in needs})
        gradients = _gradient_nodes(self, exchanges)
        for k in gradients:
            nodes[k] = dict(nodes[k], res=[("gradient", d) for _, d in nodes[k]["res"]])
        self.grad_queue = gradients.intersection(self.engine)
        if self.grad_queue:
            self.grad_stream = torch.cuda.Stream()
        if self.rank == 0 and self.exchanges:
            print("AK deferred gradient groups", len(self.grad_queue & self.exchanges.keys()), flush=True)
        self.fetch_phase[1] = backward
        self.own[1] = [item for item in self.own[1] if item[0].tensor not in self.retained]
        if self.rank == 0 and self.efa_stream is not None:
            print("AK step reuse", sorted(self.retained), "fixed collectives", len(self.fixed), flush=True)
        # Consumers now reference their phase-specific tiles. Narrow only permanent sources.
        for source, atoms in self.owned:
            source.atoms = atoms
        self.orders = [[(e,k) for e,k in self.order if self.phase.get(k) == side] for side in (False, True)]
        self.loads = [[k for _,k in self.order if k in f] for f in self.fetch_phase]
        self.steps = [(i, False) for i in range(len(values))] + [(i, True) for i in reversed(range(len(values)))]
        self.lookahead = {}
        for (_, side), (_, following) in zip(self.steps, self.steps[1:]):
            if (side, following) in self.lookahead:
                continue
            work = {k for k, stage in self.phase.items() if stage == side}
            starts, _ = _fill_gaps(nodes, self.deps, work, self.fetch_phase[following])
            order = self.orders[side] + [(self.engine[k], k) for k in self.loads[following]]
            self.lookahead[side, following] = sorted(order, key=lambda item: (starts[item[1]], self.s1["nodes"][item[1]]["order"]))
        self.available = {k: torch.cuda.Event() for k in self.loads[0]}
        active = {k for k, side in self.phase.items() if not side}
        follow = self.steps[1][1]
        future, current = _fill_gaps(nodes, self.deps, active, self.fetch_phase[follow], self.acquire)
        current = _first_use(nodes, active, self.acquire, current)
        scheduled = [(future[k], e, k) for e, k in self.orders[0]]
        scheduled.extend((when[k], self.engine[k], k) for when, side in ((current, 0), (future, follow)) for k in self.loads[side])
        scheduled.sort(key=lambda v: (v[0], nodes[v[2]]["order"]))
        # For equal-size transfers with the same endpoints, give the current wave the first slots.
        positions = defaultdict(list)
        for offset, (at, _, k) in enumerate(scheduled):
            if k in current and nodes[k]["kind"] == "ce":
                size = sum(nbytes(self.g, self.plan.tasks[j].tensor, self.parts[0][j]) for j in nodes[k]["tasks"])
                endpoints = tuple(map(tuple, nodes[k]["res"]))
                positions[endpoints, size].append((offset, k, at != current[k]))
        for slots in positions.values():
            for (offset, _, _), (_, k, _) in zip(slots, sorted(slots, key=lambda x: x[2]), strict=True):
                scheduled[offset] = scheduled[offset][0], "copy", k
        self.initial = [(e,k) for _,e,k in scheduled]
        self.local_ready = {}
        # Stable local copy order by first real reader. One event per input after its last local piece.
        wanted = {src.tensor for src, _, _ in self.own[0]}
        for e,k in self.initial:
            if k in self.fetches:
                continue
            names = {p.tensor for j in nodes[k]["tasks"] for p,_ in self.rp.reads[j]} & wanted
            for name in sorted(names):
                self.local_ready[name] = (k,torch.cuda.Event())
            wanted -= names
        if wanted:
            raise ValueError(("unconsumed initial local slices", wanted))
        self.channels = [(self.flags, self.peer_flags)] + [symm.flags(self.nflags) for _ in self.steps[1:]]
        self._routes()
        self.link_flags, self.peer_link_flags = symm.flags(len(self.steps) * self.world)
        self.reset_stack(values)
        if self.temporary is None:
            self.warm_fused()
            return
        # Warm against the very layouts used in each execution phase.
        for _, k in self.order:
            if k in self.fused:
                self._activate(len(values) if self.phase[k] else 0)
                self.fused_compute(k)
                self.fused_compute(k)
        self.active = None
        self.L = self.static
        torch.cuda.synchronize()

    def _routes(self):
        self.remote_inputs = {}
        self.readers = [set(),set()]
        self.producers = [set(),set()]
        urgent = _frontier(self.s1["nodes"],self.phase,self.deps)
        for k,side in self.phase.items():
            node = self.s1["nodes"][k]
            src,dst = ("dX0","dX1") if side else ("X1","X0")
            if any(p.tensor==src for j in node["tasks"] for p in self.rp.writes[j]):
                self.producers[side].add(k)
            if k not in urgent or node["kind"]!="ce" or self.deps[k] or self.acquire[k]:
                continue
            tasks = [self.plan.tasks[j] for j in node["tasks"]]
            if not all(t.tensor==dst and t.coverage is None for t in tasks):
                continue
            if any(p.maker is not None for j in node["tasks"] for p,_ in self.rp.reads[j]):
                continue
            for t in tasks:
                if t.src==self.rank:
                    self.readers[side].add(t.dst)
                if t.dst==self.rank:
                    self.remote_inputs.setdefault(k,set()).add(t.src)

    def _publish(self, side, idx):
        pos = idx*self.world+self.rank
        if self.readers[side]:
            mem_ops([(WRITE_VALUE_32,self.peer_link_flags[d].data_ptr()+4*pos,1)
                     for d in sorted(self.readers[side])])

    def _link(self, idx, side):
        src,dst = ("dX0","dX1") if side else ("X1","X0")
        box = self._edge(src,self.plan.outputs)
        if box!=self._edge(dst,self.plan.inputs):
            raise ValueError("interlayer boundary requires reshard")
        value = self.output(src,box)
        self.bind(*self.arenas[self.steps[idx+1][0]],self.symm)
        self.write(self.L.tile(self.rank,dst,box),box,value)
        self._activate(idx)

    def reset_stack(self, values):
        self.active = None
        self.L = self.static
        for i, (buffers, layer) in enumerate(zip(self.arenas, values, strict=True)):
            self.bind(*buffers, self.symm)
            self.permanent[0].fill_(255)
            self.place_inputs(dict(layer, dX1=values[0]["dX1"]))
            for t, external in (("X0", i == 0), ("dX1", i == len(values)-1)):
                if not external:
                    for tl in self.L.tiles[self.rank, t]:
                        self.tensor(tl, self.rank).fill_(float("nan"))
        if self.fixed:
            # Inputs shared by identity are immutable across the stack. Complete their
            # remote gathers once at initialization and populate the layer-local views.
            self.bind(*self.arenas[0], self.symm)
            shared = set()
            for k in sorted(self.fixed):
                if not self.local(k):
                    continue
                t = self.plan.tasks[self.s1["nodes"][k]["tasks"][0]].tensor
                if not all(layer[t] is values[0][t] for layer in values):
                    raise ValueError(("expected shared input", t))
                super().run_node(k)
                shared.add(t)
            sources = [(tl, self.tensor(tl, self.rank)) for t in sorted(shared)
                       for tl in self.L.tiles[self.rank, t]]
            for buffers in self.arenas[1:]:
                self.bind(*buffers, self.symm)
                for tl, source in sources:
                    self.tensor(tl, self.rank).copy_(source)
        for buffers in self.scratch.values():
            for x in buffers:
                x.fill_(float("nan"))
        torch.cuda.synchronize()
        dist.barrier()

    def _prefetch(self, idx):
        _, side = self.steps[idx]
        self._activate(idx)
        if idx:
            for src, dst, part in self.own[side]:
                self.write(dst, part, self.read(src, self.rank, part))
            return
        for name, (_, event) in self.local_ready.items():
            for src, dst, part in self.own[side]:
                if src.tensor == name:
                    self.write(dst, part, self.read(src, self.rank, part))
            event.record()

    def _edge(self, t, placements):
        box, = [make_box(self.g, dict(b.ranges)) for d,b in placements[t] if d == self.rank]
        return box

    def _submit(self, order, streams, nvtx):
        """Release lookahead on the spare stream only after preceding data copies are ready."""
        future = {**streams, "copy": self.signal_stream}
        for engine, k in order:
            if k in self.grad_queue:
                # A separate queue must acquire even same-engine producer events.
                super()._submit([("gradient", k)], {"gradient": self.grad_stream}, nvtx)
                continue
            if k not in self.fetches or k in self.pending:
                super()._submit([(engine, k)], streams, nvtx)
                if engine == "copy":
                    self.frontier = self.events[k]
                continue
            if self.deps[k] or self.consumers.get(k):
                raise ValueError("a lookahead copy has a local dependence")
            if engine == "efa" and k in self.gather_batches:
                # Next-window gathers have private receivers. The next window
                # joins fetch before any of its consumers can read these tiles.
                super()._submit([(engine, k)], {engine: self.fetch_stream}, nvtx)
                continue
            if engine == "copy" and self.frontier is not None:
                self.signal_stream.wait_event(self.frontier)
                self.frontier = None
            super()._submit([(engine, k)], future, nvtx)

    def _gather_weights(self, group):
        """Gather rank-major, then deliver only the remote slices to the existing layer tiles."""
        nodes, tasks, rank = self.s1["nodes"], self.plan.tasks, self.rank
        members = tuple(sorted(d for _, d in nodes[group[0]]["res"]))
        sources = []
        for k in group:
            j = next(i for i in nodes[k]["tasks"] if tasks[i].src == rank)
            t, box = tasks[j].tensor, self.rp.reads[j][0][1]
            sources.append(self.read(self.static.tile(rank, t, box), rank, box))
        lengths = [v.numel() for v in sources]
        send = sources[0].new_empty((sum(lengths),))
        for dst, src in zip(send.split(lengths), sources, strict=True):
            dst.view_as(src).copy_(src)
        received = send.new_empty((len(members) * send.numel(),))
        dist.all_gather_into_tensor(received, send, group=self.pgs[members])
        blocks = received.view(len(members), -1).split(lengths, dim=1)
        for k, block in zip(group, blocks, strict=True):
            for row, count, dst in self._gather_destinations(k, members):
                if isinstance(dst, torch.Tensor):
                    dst.copy_(block.narrow(0, row, count).view_as(dst))
                else:
                    tile, t, box, part = dst
                    value = block[row].view(self.dense_shape(t, box))
                    self.write(tile, part, self.restrict(t, value, box, part))

    def _gather_destinations(self, k, members):
        targets = defaultdict(list)
        for j in self.s1["nodes"][k]["tasks"]:
            mv = self.plan.tasks[j]
            if mv.dst != self.rank or (part := self.parts[0].get(j)) is None:
                continue
            t, box = mv.tensor, self.rp.reads[j][0][1]
            row = members.index(mv.src)
            tile = self.L.tile(self.rank, t, part)
            if part == box and (dst := self.view(tile, self.rank, part)) is not None:
                targets[id(tile)].append((row, dst))
            else:
                yield row, 1, (tile, t, box, part)
        for rows in targets.values():
            yield from _shard_runs(rows)

    def _products(self, js):
        packed = {}
        views = [self._matrix(j, packed) for j in js]
        if any(v is None for v in views):
            raise ValueError("incompatible matrix views")
        a, b, out = zip(*views, strict=True)
        inputs = [self.g.op_by_name(self.plan.tasks[j].op).inputs for j in js]

        def common(axis, operands):
            if len({x[axis] for x in inputs}) != 1:
                return False
            if len({(t.data_ptr(), t.shape, t.stride()) for t in operands}) != 1:
                raise ValueError("inconsistent shared matrix operand")
            return True

        # Keep the row stride of a packed GEMM aligned to 16 bytes. Joined
        # widths can be unaligned even when the individual inputs are dense.
        align = 16 // a[0].element_size()
        if common(0, a):
            rows = [x.T for x in b]
            n = sum(x.size(0) for x in rows)
            if pad := -n % align:
                rows.append(rows[0].new_zeros((pad, rows[0].size(1))))
            value = torch.mm(a[0], torch.cat(rows).T)[:, :n]
            axis = 1
        elif common(1, b):
            value = torch.mm(torch.cat(a), b[0])
            axis = 0
        else:
            # This contraction is the sum of the private input-gradient products.
            widths = tuple(x.size(1) for x in a)
            _, joined = self.blocks._adjoint_products(*out[0].shape, widths)
            if not joined:
                torch.mm(a[0], b[0], out=out[0])
                for lhs, rhs in zip(a[1:], b[1:], strict=True):
                    out[0].addmm_(lhs, rhs)
                return
            if pad := -sum(widths) % align:
                a = (*a, a[0].new_zeros((a[0].size(0), pad)))
                b = (*b, b[0].new_zeros((pad, b[0].size(1))))
            torch.mm(torch.cat(a, 1), torch.cat(b), out=out[0])
            return
        for dst, part in zip(out, value.split([x.size(axis) for x in out], axis), strict=True):
            dst.copy_(part)

    def _exchange(self, members, pg, js, reduce):
        rank, tasks = self.rank, self.plan.tasks
        send = [j for j in js if tasks[j].src == rank]
        recv = [j for j in js if tasks[j].dst == rank]
        if len(members) != 2 and (self.rma is None or self._node not in self.rma.slots or len(send) != 1):
            raise ValueError("expected a balanced remote permutation")
        if [tasks[j].tensor for j in send] != [tasks[j].tensor for j in recv]:
            raise ValueError("inconsistent peer order")
        chunks = []
        for j in send:
            mv = tasks[j]
            if mv.coverage is None:
                x = self.read(self.static.tile(rank, mv.tensor, mv.box), rank, mv.box)
            else:
                (source, box), = self.rp.reads[j]
                x = self.view(source.buf[0], rank, box)
                if x is None:
                    raise ValueError("non-affine partial")
            chunks.append(x)
        lengths = [x.numel() for x in chunks]
        if self.rma is not None and self._node in self.rma.slots:
            result = self.rma.exchange(self._node, self.active_layer, chunks)
            if reduce:
                for part, dst, j in zip(result.split(lengths), chunks, recv, strict=True):
                    dst.add_(part.view_as(dst))
                    self.reduced_away.add(id(self.rp.writes[j][0]))
                return
            if self._node in self.exchanges:
                return
        elif self._node in self.exchanges:
            result, direct = self.exchanges[self._node]
            if direct:
                data = chunks[0].view(-1)
            else:
                data = torch.empty_like(result)
                for dst, x in zip(data.split(lengths), chunks, strict=True):
                    dst.view_as(x).copy_(x)
            splits = [0 if d == rank else data.numel() for d in members]
            dist.all_to_all_single(result, data, splits, splits, group=pg)
            return
        else:
            data = torch.cat([x.reshape(-1) for x in chunks])
            if reduce:
                dist.all_reduce(data, group=pg)
                for part, dst, j in zip(data.split(lengths), chunks, recv, strict=True):
                    dst.copy_(part.view_as(dst))
                    self.reduced_away.add(id(self.rp.writes[j][0]))
                return
            result = torch.empty_like(data)
            splits = [0 if d == rank else data.numel() for d in members]
            dist.all_to_all_single(result, data, splits, splits, group=pg)
        for j, part in zip(recv, result.split(lengths), strict=True):
            mv = tasks[j]
            if mv.coverage is not None:
                dst, = self.rp.writes[j]
                self.write(dst.buf[0], dst.box, part.view(self.dense_shape(dst.tensor, dst.box)))
            else:
                box = self._received(j)
                if box is not None:
                    t = mv.tensor
                    value = self.restrict(t, part.view(self.dense_shape(t, mv.box)), mv.box, box)
                    self.write(self.L.tile(rank, t, box), box, value)

    def _execute(self, k):
        if not remote(range(self.world)):
            return super().run_node(k)
        js = self.s1["nodes"][k]["tasks"]
        if k in self.direct_gathers:
            t = self.direct_gathers[k]
            box = self._edge(t, self.plan.inputs)
            src = self.read(self.static.tile(self.rank, t, box), self.rank, box)
            dst = self.tensor(self.L.tile(self.rank, t, Box()), self.rank)
            dist.all_gather_into_tensor(dst.view(-1), src.view(-1), group=self.pgs[tuple(range(self.world))])
            return
        if k in self.gather_batches:
            return self._gather_weights(self.gather_batches[k])
        if k in self.exchange_batches:
            # Cold-start fetch order may differ from steady-state lookahead.
            k, js = self.exchange_batches[k]
            key = self.active_layer, k
            if key in self.batch_issued:
                return
            self.batch_issued.add(key)
        self._node = k
        nd, tasks = self.s1["nodes"][k], self.plan.tasks
        if nd["kind"] == "compute" and len(js) > 1 and k not in self.fused:
            return self._products(js)
        if nd["kind"] == "merge" and isinstance(tasks[js[-1]], Compute):
            # Only the rank-local summands lie outside the private reduced sum.
            src = self.rp.base(js[0])
            dst, = self.rp.writes[js[-1]]
            value = self.view(src.buf[0], self.rank, dst.box)
            for j in js:
                if isinstance(tasks[j], Compute):
                    for piece, box in self.rp.reads[j]:
                        if piece.maker not in js:
                            value.add_(self.read(self.L.tile(self.rank, piece.tensor, box), self.rank, box))
            return self.write(self.L.tile(self.rank, dst.tensor, dst.box), dst.box, value)
        if self.rma is not None and k in self.rma.slots:
            members = sorted(d for _, d in nd["res"])
            op = nd["name"].split()[0]
            if len(members) > 2:
                # The input is immutable and already visible at the host barrier.
                cross = [j for j in js if remote((tasks[j].src, tasks[j].dst))]
                local = [j for j in js if j not in cross and tasks[j].dst == self.rank]
                if local:
                    with torch.cuda.stream(self.copy_stream):
                        for j in local:
                            self.ce(j)
                self._exchange(members, None, cross, False)
                if local:
                    torch.cuda.current_stream().wait_stream(self.copy_stream)
                return
            if op == "nccl:reduce-scatter":
                first = [(j, tasks[j]) for j in js if tasks[j].tensor == tasks[js[0]].tensor]
                mine = [j for j, mv in first if mv.dst == self.rank]
                data = self._scatter_input(first, members, mine)
                if data is None:
                    if len(first) != len(js):
                        raise ValueError("contracted scatter needs a private rank-ordered partial")
                    # Leave the remote contribution for the existing Merge.
                    return self._exchange(members, None, js, False)
                pieces = data.chunk(2)
                rank = members.index(self.rank)
                own, peer = pieces[rank], pieces[1 - rank]
                own.add_(self.rma.exchange(k, self.active_layer, [peer]))
                self.reduced_away.update(id(self.rp.writes[j][0]) for j in mine)
                return
            return self._exchange(members, None, js, op == "nccl:all-reduce")
        if nd["kind"] == "nccl" and (k in self.exchanges or len({tasks[j].tensor for j in js}) > 1):
            members = sorted(d for _, d in nd["res"])
            pg = self.pgs[tuple(members)]
            op = nd["name"].split()[0]
            if op == "nccl:reduce-scatter":
                first = [(j, tasks[j]) for j in js if tasks[j].tensor == tasks[js[0]].tensor]
                mine = [j for j, mv in first if mv.dst == self.rank]
                data = self._scatter_input(first, members, mine)
                if data is None:
                    raise ValueError("expected private rank-ordered partials")
                size = data.numel() // len(members)
                target = data.narrow(0, members.index(self.rank) * size, size)
                dist.reduce_scatter_tensor(target, data, group=pg)
                return
            if op not in ("nccl:all-reduce", "nccl:rotation"):
                raise ValueError(op)
            return self._exchange(members, pg, js, op == "nccl:all-reduce")
        return super().run_node(k)

    def run_node(self, k):
        if self.moving and k in self.remote_inputs:
            peers = self.remote_inputs[k]-self.received
            if peers:
                mem_ops([(WAIT_VALUE_32,self.link_flags.data_ptr()+4*(self.idx*self.world+p),1) for p in sorted(peers)])
                self.received.update(peers)
        if k in self.pending:
            self.pending.remove(k)
            self._execute(k)
            self.available[k].record()
            return
        if k in self.fetches:
            self._activate(self.idx + 1)
            self._execute(k)
            self._activate(self.idx)
            return
        if self.idx == 0:
            for consumer, event in self.local_ready.values():
                if consumer == k:
                    torch.cuda.current_stream().wait_event(event)
            for p in self.acquire[k]:
                if self.local(p):
                    torch.cuda.current_stream().wait_event(self.available[p])
        self._execute(k)
        if self.mark:
            for j in self.s1["nodes"][k]["tasks"]:
                for p in self.rp.writes[j]:
                    if p.tensor in self.plan.outputs:
                        side = "F" if p.tensor == "X1" else "B"
                        self.mark(f"{side} {self.layer} {p.tensor}")

    def check_inputs(self, sample, values):
        # Untimed. Supply each layer with the actual two inputs observed by the paired implementation.
        for i, layer in enumerate(values):
            self.bind(*self.arenas[i], self.symm)
            for name in ("X0", "dX1"):
                x = sample[name].cuda() if i == self.rank else torch.empty_like(layer[name], device="cuda")
                dist.broadcast(x, i)
                self.place_input(name, x)
        torch.cuda.synchronize()
        dist.barrier()
        self.stack(link=False)

    def stack(self, mark=None, *, link=True):
        self.pending = set(self.loads[0])
        self.batch_issued = set()
        self.mark = mark
        self.moving = False
        issued = set()
        comp = torch.cuda.current_stream()
        streams = self._streams(comp)
        if self.efa_stream is not None:
            streams["efa"] = self.efa_stream
        fetch = self.fetch_stream
        fetch.wait_stream(comp)
        for idx, (i, side) in enumerate(self.steps):
            if idx == 0:
                with torch.cuda.stream(fetch):
                    self._prefetch(idx)
            else:
                comp.wait_stream(fetch)
            last = idx + 1 == len(self.steps)
            if not last:
                following = self.steps[idx + 1][1]
                fetch.wait_stream(comp)
                with torch.cuda.stream(fetch):
                    self._prefetch(idx + 1)
            self._activate(idx)
            self.flags, self.peer_flags = self.channels[idx]
            if self.nccl_stream is not None:
                self.nccl_stream.wait_stream(comp)
            if self.efa_stream is not None:
                self.efa_stream.wait_stream(comp)
            self.copy_stream.wait_stream(comp)
            self.signal_stream.wait_stream(comp)
            self.layer, self.idx = i, idx
            if self.grad_queue and side:
                self.grad_stream.wait_stream(comp)
            self.frontier = None
            order = self.orders[side] if last else self.lookahead[side, following]
            if idx == 0:
                order = self.initial
            if issued:
                order = [(q, k) for q, k in order if k not in issued]
                issued.clear()
            within = not last and following == side
            advance = within and (self.readers[side] or any(k in self.remote_inputs for _, k in self.orders[side]))
            if advance:
                # Once the boundary value is complete, publish it while independent work finishes.
                cut = max(j + 1 for j, (_, k) in enumerate(order) if k in self.producers[side])
                self._submit(order[:cut], streams, bool(mark))
                pending_queues = set(streams) - {"compute"}
                for queue, k in reversed(order[:cut]):
                    if queue in pending_queues and k in self.producers[side]:
                        comp.wait_event(self.events[k])
                        pending_queues.remove(queue)
                if link:
                    self._link(idx, side)
                self._publish(side, idx + 1)
                order = order[cut:]
            self._submit(order, streams, bool(mark))
            if self.pending:
                raise ValueError("missing initial fetch")
            if advance:
                self._activate(idx + 1)
                self.layer, self.idx = self.steps[idx + 1][0], idx + 1
                self.flags, self.peer_flags = self.channels[idx + 1]
                self.moving, self.received = True, set()
                copies = [(q, k) for q, k in self.orders[side] if k in self.remote_inputs]
                self._submit(copies, streams, bool(mark))
                issued = {k for _, k in copies}
                self.moving = False
            if self.grad_queue and side:
                if self.rma is not None:
                    self.rma.lib.quiet(self.grad_stream.cuda_stream)
                comp.wait_stream(self.grad_stream)
            if self.nccl_stream is not None:
                comp.wait_stream(self.nccl_stream)
            if self.efa_stream is not None:
                if self.rma is not None:
                    # Complete all NBI reads before the next window can reuse send slots.
                    self.rma.lib.quiet(self.efa_stream.cuda_stream)
                comp.wait_stream(self.efa_stream)
            comp.wait_stream(self.copy_stream)
            comp.wait_stream(self.signal_stream)
            if link and within and not advance:
                self._link(idx, side)
            if last:
                for flags, _ in self.channels:
                    flags.zero_()
                self.link_flags.zero_()
            self.symm.barrier()
            if not last and not within and self.head is not None:
                self.active = None
                self.L = self.static
                self.head()
                self.symm.barrier()
        self.active = None
        self.L = self.static

    def layer_outputs(self, i):
        self.bind(*self.arenas[i], self.symm)
        result = {}
        for t in ("X0", "dX1", "X1", "dX0", *self.case.paired):
            placements = self.plan.outputs if t in self.plan.outputs else self.plan.inputs
            aliases = self.case.paired.get(t)
            if aliases is not None and sorted(placements[t]) != sorted(self.plan.inputs[aliases]):
                raise ValueError(("unmatched weight gradient", t))
            x = self.output(t, self._edge(t, placements)).contiguous()
            blocks = x.new_empty((self.world * x.shape[0], *x.shape[1:]))
            dist.all_gather_into_tensor(blocks, x)
            if aliases is not None and x.numel() == math.prod(self.g.axes[a].size for a in leaves(self.g, t)) and len(self.g.tensors[aliases].axes) != 1:
                raise ValueError(("matrix replica", aliases))
            result[aliases or t] = _assemble(self, t, placements[t], blocks)
        return result


    def _matrix_axes(self, i):
        from autokernel.runtime.lib import _op_axes

        g, task = self.g, self.plan.tasks[i]
        op = g.op_by_name(task.op)
        if op.kind != "einsum" or len(op.inputs) != 2 or len(op.outputs) != 1 or op.spec.get("fn"):
            return None
        a, b, y = (_op_axes(g, op, t) for t in (*op.inputs, *op.outputs))
        k = [x for x in a if x in b]
        m, n = [x for x in a if x not in k], [x for x in b if x not in k]
        if not k or not m or not n or set(y) != set(m + n):
            return None
        return op, a, b, y, m, k, n

    def _matrix(self, i, packed=None):
        axes = self._matrix_axes(i)
        if axes is None:
            return None
        op, a, b, y, m, k, n = axes
        g, task = self.g, self.plan.tasks[i]
        p, = self.rp.writes[i]
        if p.cov is None:
            dst = self.view(self.L.tile(self.rank, p.tensor, p.box), self.rank, p.box)
        else:
            fields = self.fields(p)
            if len(fields) != 1:
                return None
            dst = self.tensor(fields[0], self.rank)
        out = _matrix_view(dst, y, m, n)
        if out is None:
            return None
        inputs = []
        for t, axes, r, c in zip(op.inputs, (a, b), (m, k), (k, n)):
            box = project(g, op, task.region, t)
            x = self.view(self.L.tile(self.rank, t, box), self.rank, box)
            v = _matrix_view(x, axes, r, c)
            if v is None and packed is not None and x is not None and len(set(axes)) == len(axes) == x.ndim:
                # Only a joined product can amortize this copy. Reuse shared inputs.
                key = t, box, tuple(r), tuple(c)
                if key not in packed:
                    order = r + c
                    dense = x.permute([axes.index(a) for a in order]).contiguous()
                    packed[key] = _matrix_view(dense, order, r, c)
                v = packed[key]
            if v is None or v.dtype != out.dtype:
                return None
            inputs.append(v)
        lhs, rhs = inputs
        if lhs.size(1) != rhs.size(0) or out.shape != (lhs.size(0), rhs.size(1)):
            raise ValueError("inconsistent GEMM views")
        return lhs, rhs, out

    def _packing(self, i):
        """Count inputs that are affine tensor views but require a copy to be matrix operands."""
        axes = self._matrix_axes(i)
        if axes is None:
            return
        op, a, b, y, m, k, n = axes
        g, task = self.g, self.plan.tasks[i]
        for t, axes, rows, cols in zip(op.inputs, (a, b), (m, k), (k, n), strict=True):
            box = project(g, op, task.region, t)
            x = self.view(self.L.tile(self.rank, t, box), self.rank, box)
            if x is not None and _matrix_view(x, axes, rows, cols) is None:
                yield (t, box, tuple(rows), tuple(cols)), x.numel() * x.element_size()

    def _traffic(self, phases, loads, layers):
        """Recreate receiver slices and contraction strides without launching kernels or opening process groups."""
        self.phase = {k: side for side, active in enumerate(phases) for k in active}
        self.fetch_phase = loads
        self.active = None
        layout = self.static = self.L
        orders = self._matrix_orders()
        self.retained, self.fixed = _reuse(self, layers)
        self.direct_gathers = _direct_gathers(self, self.retained)
        nodes = self.s1["nodes"]
        self.gather_batches = _gather_batches(self) if self.retained else {}
        deliveries = defaultdict(list)
        sizes, packs = {}, defaultdict(dict)
        for rank in range(self.world):
            self.rank, self.L = rank, layout
            self.matrix_orders = orders.copy()
            self.bind(torch.empty(layout.size[rank], device="meta", dtype=torch.uint8), None, None)
            self._receiver_geometry()
            for side, parts in enumerate(self.parts):
                for j, part in parts.items():
                    sizes[side, j] = nbytes(self.g, self.plan.tasks[j].tensor, part)
            self.L = self.layouts[0]
            for k, group in self.gather_batches.items():
                members = tuple(sorted(d for _, d in nodes[k]["res"]))
                if rank in members:
                    for _, _, dst in self._gather_destinations(k, members):
                        size = dst.nbytes if isinstance(dst, torch.Tensor) else nbytes(self.g, dst[1], dst[3])
                        deliveries[group[0], rank].append(size)
            for j, task in enumerate(self.plan.tasks):
                if not isinstance(task, Compute) or task.dev != rank:
                    continue
                k = self.node_of[j]
                if k in self.fused:
                    continue
                self.L = self.layouts[self.phase[k]]
                for key, size in self._packing(j):
                    packs[k][key] = size
        self.L = layout
        return sizes, {k: list(inputs.values()) for k, inputs in packs.items() if inputs}, deliveries

    def compute(self, i):
        matrices = self._matrix(i)
        if matrices is None:
            return super().compute(i)
        a, b, out = matrices
        torch.matmul(a, b, out=out)
