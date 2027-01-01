"""Repeated-region physical planning for both compiler replay and runtime binding."""
import copy
import math
from collections import Counter, defaultdict
from dataclasses import replace

import torch

from autokernel.compiler.cost import nbytes
from autokernel.compiler.ir.geometry import intersect, ivs, make_box, merge_ivs, project
from autokernel.compiler.ir.tasks import Compute, Move
from autokernel.compiler.physical.exchange import _exchange_batches, _input_permutations, layout
from autokernel.compiler.physical.plan import PhysicalPlan
from autokernel.compiler.physical.transfers import (
    _cross_phase, _direct_exchanges, _direct_gathers, _gather_batches, _gradient_nodes, _reuse,
)
from autokernel.compiler.physical.views import TileViews, _matrix_view
from autokernel.compiler.schedule.prefetch import _fill_gaps, _first_use, _frontier
from autokernel.compiler.topology import remote


class RepeatedPlan(PhysicalPlan, TileViews):
    """Phase-specific layouts, buffer lifetimes and launches for a repeated region."""

    def storage_stride(self):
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
        return max(cursor.values())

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

    def _receiver_geometry(self):
        # Rank-local writes can be packed independently of the permanent peer-visible shards.
        self.static = self.L
        self.layouts = [copy.copy(self.L) for _ in self.fetch_phase]
        self.own = [[] for _ in self.layouts]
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

    def _receiver_slots(self, layers):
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
                    count = layers
                yield src.dtype, n, count, live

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

    def schedule_stack(self, layers, local_world, *, pooled):
        """Finalize the per-rank queues after the layer count and storage lifetime are known."""
        self.matrix_orders = self._matrix_orders()
        if not pooled:
            self._cut()
            self.owned = []
        self.retained, self.fixed = _reuse(self, layers)
        for k in self.fixed:
            self.phase.pop(k)
        for parents in self.deps.values():
            parents.difference_update(self.fixed)
        self.schedule(local_world)
        nodes = list(self.s1["nodes"]) if remote(range(self.world)) else self._placement_nodes()
        for k, node in enumerate(nodes):
            if node["kind"] != "nccl" or node["res"][0][0] != "nccl":
                continue
            if remote(tuple(d for _, d in node["res"])):
                nodes[k] = dict(node, res=[("efa", d) for _, d in node["res"]])
                if self.local(k):
                    self.engine[k] = "efa"
        if "efa" in self.engine.values():
            self.order = [(self.engine[k], k) for _, k in self.order]
        # Ownership stays sharded. Each forward refreshes its own slot before any backward reads.
        backward = {k for k in self.fetch_phase[1]
                    if self.plan.tasks[nodes[k]["tasks"][0]].tensor not in self.retained}
        self.rma = None
        self.exchange_batches = {}
        if remote(range(self.world)):
            self.exchange_batches = _exchange_batches(self, nodes) if layers >= 2 else {}
            transfers = nodes.copy()
            skip = set()
            for k, (leader, js) in self.exchange_batches.items():
                if k == leader:
                    transfers[k] = dict(nodes[k], tasks=js)
                else:
                    skip.add(k)
            slots, size = layout(self.g, self.plan.tasks, transfers, self.world, layers,
                                 (self.fetch_phase[0] & backward) | self.fixed | skip)
            permutations, size = _input_permutations(self, layers, size)
            if size:
                self.rma = slots, size, permutations
        exchanges = dict(_direct_exchanges(self)) if remote(range(self.world)) else {}
        self.exchanges = exchanges
        self._receiver_geometry()
        self.receiver_slots = list(self._receiver_slots(layers))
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
        self.fetch_phase[1] = backward
        self.own[1] = [item for item in self.own[1] if item[0].tensor not in self.retained]
        # Consumers now reference their phase-specific tiles. Narrow only permanent sources.
        for source, atoms in self.owned:
            source.atoms = atoms
        self._prefetch_order(nodes, layers)
        self._routes()

    def _prefetch_order(self, nodes, layers):
        self.orders = [[(e,k) for e,k in self.order if self.phase.get(k) == side] for side in (False, True)]
        self.loads = [[k for _,k in self.order if k in f] for f in self.fetch_phase]
        self.steps = [(i, False) for i in range(layers)] + [(i, True) for i in reversed(range(layers))]
        self.lookahead = {}
        for (_, side), (_, following) in zip(self.steps, self.steps[1:]):
            if (side, following) in self.lookahead:
                continue
            work = {k for k, stage in self.phase.items() if stage == side}
            starts, _ = _fill_gaps(nodes, self.deps, work, self.fetch_phase[following])
            order = self.orders[side] + [(self.engine[k], k) for k in self.loads[following]]
            self.lookahead[side, following] = sorted(order, key=lambda item: (starts[item[1]], self.s1["nodes"][item[1]]["order"]))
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
                self.local_ready[name] = k
            wanted -= names
        if wanted:
            raise ValueError(("unconsumed initial local slices", wanted))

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

    def meta_receivers(self):
        """Project the same receivers on each rank to price affine views without allocating storage."""
        base, orders = self.L, self._matrix_orders()
        for rank in range(self.world):
            self.rank, self.L, self.matrix_orders = rank, base, orders.copy()
            self.arena = torch.empty(base.size[rank], device="meta", dtype=torch.uint8)
            self._receiver_geometry()
            yield rank
        self.L = base

    def tensor(self, tl, dev):
        x = self.arena.narrow(0, tl.offset, tl.nbytes).view(tl.dtype).view(tl.shape)
        return self._ordered(tl, x)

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
        self.retained, self.fixed = _reuse(self, layers)
        self.direct_gathers = _direct_gathers(self, self.retained)
        nodes = self.s1["nodes"]
        self.gather_batches = _gather_batches(self) if self.retained else {}
        deliveries = defaultdict(list)
        sizes, packs = {}, defaultdict(dict)
        for rank in self.meta_receivers():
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
        return sizes, {k: list(inputs.values()) for k, inputs in packs.items() if inputs}, deliveries
