"""Replay a training Plan on consecutive layers. Only the current and incoming nonlocal parameters are live."""
import copy
import math
from bisect import insort
from dataclasses import replace
from collections import Counter, defaultdict

import torch
import torch.distributed as dist

from proto.ir_study.common.cases import leaves
from proto.ir_study.common.cost import Node, nbytes, schedule
from proto.ir_study.common.plan import Compute, Move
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

    def storage_pool(self, symm, count):
        self._cut()
        required = set(self.plan.inputs) | set(self.plan.outputs)
        for i in range(len(self.plan.tasks)):
            if not self.phase.get(self.node_of[i]):
                continue
            for p, _ in self.rp.reads[i]:
                if p.maker is not None and self.phase.get(self.node_of[p.maker]) is False:
                    if p.cov is not None:
                        raise ValueError("partial across phases")
                    required.add(p.tensor)
        # Every rank uses the same local offsets as all its peers. Partial state
        # and nonescaping tiles can remain in the phase-local original arena.
        self.saved = {}
        cursor = Counter()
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
        if dev == self.rank and self.active is not None and id(tl) in self.scratch:
            x = self.scratch[id(tl)][self.active]
        elif id(tl) in self.saved:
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

    def _receivers(self):
        self._receiver_geometry()
        r = self.rank
        for t in self.case.params:
            for src, *targets in zip(self.L.tiles[r,t], *(v.tiles[r,t] for v in self.layouts), strict=True):
                live = [tl for tl in targets if tl is not src]
                if not live:
                    continue
                n = max(math.prod(tl.shape) for tl in live)
                slots = [torch.empty(n, dtype=src.dtype, device="cuda") for _ in range(2)]
                for tl in live:
                    self.scratch[id(tl)] = [x[:math.prod(tl.shape)].view(tl.shape) for x in slots]

    def _activate(self, idx):
        i, side = self.steps[idx]
        self.bind(*self.arenas[i], self.symm)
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
        self.build(symm)
        self.arenas = arenas
        nodes = self._placement_nodes()
        self.active = None
        self.bind(*arenas[0], symm)
        self.fetch_stream = torch.cuda.Stream()
        self._receivers()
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
            if k not in self.fetches or k in self.pending:
                super()._submit([(engine, k)], streams, nvtx)
                if engine == "copy":
                    self.frontier = self.events[k]
                continue
            if self.deps[k] or self.consumers.get(k):
                raise ValueError("a lookahead copy has a local dependence")
            if engine == "copy" and self.frontier is not None:
                self.signal_stream.wait_event(self.frontier)
                self.frontier = None
            super()._submit([(engine, k)], future, nvtx)

    def run_node(self, k):
        if self.moving and k in self.remote_inputs:
            peers = self.remote_inputs[k]-self.received
            if peers:
                mem_ops([(WAIT_VALUE_32,self.link_flags.data_ptr()+4*(self.idx*self.world+p),1) for p in sorted(peers)])
                self.received.update(peers)
        if k in self.pending:
            self.pending.remove(k)
            super().run_node(k)
            self.available[k].record()
            return
        if k in self.fetches:
            self._activate(self.idx + 1)
            super().run_node(k)
            self._activate(self.idx)
            return
        if self.idx == 0:
            for consumer, event in self.local_ready.values():
                if consumer == k:
                    torch.cuda.current_stream().wait_event(event)
            for p in self.acquire[k]:
                if self.local(p):
                    torch.cuda.current_stream().wait_event(self.available[p])
        super().run_node(k)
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
        self.mark = mark
        self.moving = False
        issued = set()
        comp = torch.cuda.current_stream()
        streams = self._streams(comp)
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
            self.copy_stream.wait_stream(comp)
            self.signal_stream.wait_stream(comp)
            self.layer, self.idx = i, idx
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
            if self.nccl_stream is not None:
                comp.wait_stream(self.nccl_stream)
            comp.wait_stream(self.copy_stream)
            comp.wait_stream(self.signal_stream)
            if link and within and not advance:
                self._link(idx, side)
            if last:
                for flags, _ in self.channels:
                    flags.zero_()
                self.link_flags.zero_()
            self.symm.barrier()
            if not last and not within:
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

    def _matrix(self, i):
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
                yield x.numel() * x.element_size()

    def _traffic(self, phases, loads):
        """Recreate receiver slices and contraction strides without launching kernels or opening process groups."""
        self.phase = {k: side for side, active in enumerate(phases) for k in active}
        self.fetch_phase = loads
        self.active = None
        layout = self.L
        orders = self._matrix_orders()
        sizes, packs = {}, defaultdict(list)
        for rank in range(self.world):
            self.rank, self.L = rank, layout
            self.matrix_orders = orders.copy()
            self.bind(torch.empty(layout.size[rank], device="meta", dtype=torch.uint8), None, None)
            self._receiver_geometry()
            for side, parts in enumerate(self.parts):
                for j, part in parts.items():
                    sizes[side, j] = nbytes(self.g, self.plan.tasks[j].tensor, part)
            for j, task in enumerate(self.plan.tasks):
                if not isinstance(task, Compute) or task.dev != rank:
                    continue
                k = self.node_of[j]
                if k in self.fused:
                    continue
                self.L = self.layouts[self.phase[k]]
                for size in self._packing(j):
                    packs[k].append(size)
        self.L = layout
        return sizes, packs

    def compute(self, i):
        matrices = self._matrix(i)
        if matrices is None:
            return super().compute(i)
        a, b, out = matrices
        torch.matmul(a, b, out=out)
