"""Bind a repeated physical plan and submit the forward/backward chain."""
import math

import torch
import torch.distributed as dist

from autokernel.compiler.ir.geometry import ivs, make_box
from autokernel.compiler.ir.tasks import Box, Compute, leaves
from autokernel.compiler.physical.repeated import RepeatedPlan
from autokernel.compiler.topology import remote
from autokernel.runtime.executor import WAIT_VALUE_32, WRITE_VALUE_32, Executor, mem_ops


def _assemble(owner, tensor, placements, blocks):
    """Untimed readback. Equal boxes must contain identical data before de-duplication."""
    from autokernel.compiler.ir.geometry import covers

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

    plan_type = RepeatedPlan
    temporary = None
    head = None

    def storage_pool(self, symm, count):
        stride = self.physical.storage_stride()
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

    def tensor(self, tl, dev):
        if dev == self.rank and self.active is not None and id(tl) in self.partials:
            value = self.partials[id(tl)]
            if isinstance(value, tuple):
                return value[self.rma.slot_index(self.active_layer)]
            return value
        if dev == self.rank and self.active is not None and id(tl) in self.scratch:
            slot = self.active_layer if tl.tensor in self.physical.retained else self.active
            x = self.scratch[id(tl)][slot]
        elif self.temporary is not None and id(tl) in self.physical.saved:
            local, peers = self.permanent
            base = local if dev == self.rank else peers[dev]
            x = base.narrow(0, self.physical.saved[id(tl)], tl.nbytes).view(tl.dtype).view(tl.shape)
        else:
            x = super().tensor(tl, dev)
        return self._ordered(tl, x)

    def _receivers(self):
        r = self.rank
        self.scratch = {}
        for dtype, n, count, live in self.physical.receiver_slots:
            slots = [torch.empty(n, dtype=dtype, device="cuda") for _ in range(count)]
            for tl in live:
                self.scratch[id(tl)] = [x[:math.prod(tl.shape)].view(tl.shape) for x in slots]

        self.partials, self.exchanges = {}, {}
        if not remote(range(self.world)):
            return
        for k, direct in self.physical.exchanges.items():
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
        self.L = self.physical.layouts[side]
        self.side = side

    def ce(self, i):
        super().ce(i, self.parts[self.side].get(i))

    def _received(self, i):
        if self.node_of[i] in self.physical.fetches:
            return self.parts[self.side].get(i)
        return super()._received(i)

    signal_on_source = True

    def build_stack(self, values, symm, arenas):
        p = self.physical
        p.schedule_stack(len(values), symm.world, pooled=self.temporary is not None)
        self._bind_queues(symm)
        self.matrix_orders, self.fetch_phase = p.matrix_orders, p.fetch_phase
        self.parts, self.steps = p.parts, p.steps
        self.arenas = arenas
        self.efa_stream = torch.cuda.Stream() if "efa" in self.engine.values() else None
        self.active = None
        self.bind(*arenas[0], symm)
        self.fetch_stream = torch.cuda.Stream()
        self.rma = None
        if p.rma is not None:
            from autokernel.runtime.efa_rma import Exchanges
            self.rma = Exchanges(self.rank, self.world, len(arenas), *p.rma)
        self._receivers()
        self.grad_queue = p.grad_queue
        if self.grad_queue:
            self.grad_stream = torch.cuda.Stream()
        if self.rank == 0 and self.exchanges:
            print("AK deferred gradient groups", len(self.grad_queue & self.exchanges.keys()), flush=True)
        if self.rank == 0 and self.efa_stream is not None:
            print("AK step reuse", sorted(p.retained), "fixed collectives", len(p.fixed), flush=True)
        self.available = {k: torch.cuda.Event() for k in p.loads[0]}
        self.local_ready = {name: (k, torch.cuda.Event()) for name, k in p.local_ready.items()}
        self.channels = [(self.flags, self.peer_flags)] + [symm.flags(self.nflags) for _ in self.steps[1:]]
        self.link_flags, self.peer_link_flags = symm.flags(len(self.steps) * self.world)
        self.reset_stack(values)
        if self.temporary is None:
            self.warm_fused()
            return
        # Warm against the very layouts used in each execution phase.
        for _, k in self.order:
            if k in self.fused:
                self._activate(len(values) if self.physical.phase[k] else 0)
                self.fused_compute(k)
                self.fused_compute(k)
        self.active = None
        self.L = self.static
        torch.cuda.synchronize()

    def _publish(self, side, idx):
        pos = idx*self.world+self.rank
        if self.physical.readers[side]:
            mem_ops([(WRITE_VALUE_32,self.peer_link_flags[d].data_ptr()+4*pos,1)
                     for d in sorted(self.physical.readers[side])])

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
        if self.physical.fixed:
            # Inputs shared by identity are immutable across the stack. Complete their
            # remote gathers once at initialization and populate the layer-local views.
            self.bind(*self.arenas[0], self.symm)
            shared = set()
            for k in sorted(self.physical.fixed):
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
            for src, dst, part in self.physical.own[side]:
                self.write(dst, part, self.read(src, self.rank, part))
            return
        for name, (_, event) in self.local_ready.items():
            for src, dst, part in self.physical.own[side]:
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
            if k not in self.physical.fetches or k in self.pending:
                super()._submit([(engine, k)], streams, nvtx)
                if engine == "copy":
                    self.frontier = self.events[k]
                continue
            if self.deps[k] or self.consumers.get(k):
                raise ValueError("a lookahead copy has a local dependence")
            if engine == "efa" and k in self.physical.gather_batches:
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
        if k in self.physical.direct_gathers:
            t = self.physical.direct_gathers[k]
            box = self._edge(t, self.plan.inputs)
            src = self.read(self.static.tile(self.rank, t, box), self.rank, box)
            dst = self.tensor(self.L.tile(self.rank, t, Box()), self.rank)
            dist.all_gather_into_tensor(dst.view(-1), src.view(-1), group=self.pgs[tuple(range(self.world))])
            return
        if k in self.physical.gather_batches:
            return self._gather_weights(self.physical.gather_batches[k])
        if k in self.physical.exchange_batches:
            # Cold-start fetch order may differ from steady-state lookahead.
            k, js = self.physical.exchange_batches[k]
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
        if self.moving and k in self.physical.remote_inputs:
            peers = self.physical.remote_inputs[k]-self.received
            if peers:
                mem_ops([(WAIT_VALUE_32,self.link_flags.data_ptr()+4*(self.idx*self.world+p),1) for p in sorted(peers)])
                self.received.update(peers)
        if k in self.pending:
            self.pending.remove(k)
            self._execute(k)
            self.available[k].record()
            return
        if k in self.physical.fetches:
            self._activate(self.idx + 1)
            self._execute(k)
            self._activate(self.idx)
            return
        if self.idx == 0:
            for consumer, event in self.local_ready.values():
                if consumer == k:
                    torch.cuda.current_stream().wait_event(event)
            for p in self.physical.acquire[k]:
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
        self.pending = set(self.physical.loads[0])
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
            order = self.physical.orders[side] if last else self.physical.lookahead[side, following]
            if idx == 0:
                order = self.physical.initial
            if issued:
                order = [(q, k) for q, k in order if k not in issued]
                issued.clear()
            within = not last and following == side
            advance = within and (self.physical.readers[side] or any(k in self.physical.remote_inputs for _, k in self.physical.orders[side]))
            if advance:
                # Once the boundary value is complete, publish it while independent work finishes.
                cut = max(j + 1 for j, (_, k) in enumerate(order) if k in self.physical.producers[side])
                self._submit(order[:cut], streams, bool(mark))
                pending_queues = set(streams) - {"compute"}
                for queue, k in reversed(order[:cut]):
                    if queue in pending_queues and k in self.physical.producers[side]:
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
                copies = [(q, k) for q, k in self.physical.orders[side] if k in self.physical.remote_inputs]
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


    def compute(self, i):
        matrices = self._matrix(i)
        if matrices is None:
            return super().compute(i)
        a, b, out = matrices
        torch.matmul(a, b, out=out)
