"""Execute constructed transfer and work programs on inbound, compute and outbound streams."""
from __future__ import annotations

import torch

from autokernel.mesh.frag import frag_from_json
from autokernel.mesh.steps import _serial_delivery_slots
from autokernel.runtime import lib
from autokernel.runtime.sync import wait_value, write_flag, write_value


def _rows(region):
    _, ranges = region[0]
    if len(ranges) != 1:
        raise ValueError("row library work requires one contiguous row interval")
    return ranges[0]


class StepExec:
    def __init__(self, it, task):
        self.it, self.t = it, task
        a = task.args
        selected = it.op_frags.get(task.id)
        if selected is not None and selected.steps is not None and selected.steps.source == "serial":
            self._bind_serial(it.serials[task.id])
            return
        self.serial = None
        self.edge_kind = None
        self.exchange = "edge" not in a
        if self.exchange:
            frag = frag_from_json(a["frag"])
            if frag.body.impl == "edge":
                self.exchange, self.edge_kind = False, a["program"]
                if self.edge_kind == "gather":
                    self._bind_gather(frag)
                elif self.edge_kind == "fold":
                    self._bind_fold(frag)
                else:
                    self._bind_push(frag)
            else:
                self._bind_exchange(frag)
            return
        edge = frag_from_json(a["edge"])
        program = selected.steps if selected is not None else None
        if program is None or program.source not in ("gather", "scatter"):
            raise ValueError("row task requires a constructed gather or scatter program")
        if (edge.steps is None or program.source != edge.steps.source or program.source != a["program"]
                or program.chunks != edge.steps.chunks or program.chunks != a["chunks"]):
            raise ValueError("row task differs from its constructed program")
        self.steps, self.br = program.steps[it.rank], a["block_rows"]
        self.scatter = program.source == "scatter"
        from autokernel.runtime.dispatch import _saved_library_op
        op = it.g.op_by_name(a["op"])
        self.row_members = {}
        for leaf in dict(selected.body.args)["members"]:
            if leaf.kind != "op" or leaf.key != (op.name,) or leaf.steps is not None:
                raise ValueError("row work requires a leaf of its selected operation")
            bound = _saved_library_op(it.g, op, leaf)
            if (not bound.inputs or bound.inputs != tuple(p.tensor for p in leaf.ins) or set(bound.inputs) != set(a["ins"])
                    or bound.outputs != tuple(p.tensor for p in leaf.outs) or set(bound.outputs) != set(a["outs"])
                    or (not self.scatter and bound.inputs[0] != program.tensor)):
                raise ValueError("row work binding differs from its constructed ports")
            self.row_members[leaf.digest] = (leaf, bound)
        self._streams(it.device)
        self.barrier = it._barrier(a.get("barrier_workspace", {})) if not self.scatter and not a.get("static") else None
        self.merges = {}
        for st in self.steps:
            if st.work is None or st.work.frag not in self.row_members:
                raise ValueError("row work does not reference its selected computation fragment")
            r0, r1 = _rows(st.work.region)
            if r1 - r0 != st.rows or len(st.fetch) + len(st.deliver) > 1:
                raise ValueError("row leaf requires one boundary piece per work region")
            if any(p.dst != it.rank or len(p.src) != 1 or p.mover != "ce" or not p.event or p.event[0] != "copy"
                   for p in st.fetch):
                raise ValueError("row input copy has incompatible ownership or event")
            if any(p.src != (it.rank,) or p.merge != "sum" or p.mover != "ce" or p.slot is None
                   or not p.event or p.event[0] != "flags" for p in st.deliver):
                raise ValueError("row output copy requires a local sum partial and a destination event")
            if st.work.state:
                if st.work.state != op.outputs or len(st.work.state) != 1:
                    raise ValueError("row library work requires a single sum state")
                incoming = [p for row in program.steps.values() for step in row for p in step.deliver
                            if p.dst == it.rank and _rows(p.region) == (r0, r1)]
                if sorted(p.slot for p in incoming) != list(range(it.world - 1)):
                    raise ValueError("row sum state is missing a peer contribution")
                self.merges[st.s] = tuple(sorted(incoming, key=lambda p: p.slot))

    def _streams(self, device):
        self.inbound = torch.cuda.Stream(device=device)
        self.outbound = torch.cuda.Stream(device=device)
        self.arrived = {st.s: torch.cuda.Event() for st in self.steps}
        self.finished = {st.s: torch.cuda.Event() for st in self.steps}
        self.released = {st.s: torch.cuda.Event() for st in self.steps}

    @classmethod
    def _for_serial(cls, serial):
        executor = cls.__new__(cls)
        executor._bind_serial(serial)
        return executor

    def _bind_serial(self, serial):
        self.serial, self.exchange = serial, False
        self.steps = serial.steps
        self.delivery_slots = _serial_delivery_slots(serial.sp, serial.real)
        mover = "ce" if serial.ce else "nccl"
        partials = set(serial.partials)
        library_state = set(serial.accs)
        if serial.site in ("owner_acc", "carry"):
            library_state.update(partials)
        library_merge = "lse" if serial.merge_contract is not None else "sum"
        for index, st in enumerate(self.steps):
            if st.s != index:
                raise ValueError("serial steps must be in execution order")
            leaf = serial.members.get(st.work.frag) if st.work is not None else None
            if leaf is None or leaf.key != (serial.op.name,) or leaf.body.impl not in (serial.impl, "gen"):
                raise ValueError("serial work does not reference its selected computation fragment")
            if st.work.region != ((serial.x, serial.xr(st.s)),):
                raise ValueError("serial work differs from its constructed input and output regions")
            if leaf.body.impl != "gen":
                if set(st.work.state) != library_state:
                    raise ValueError("serial library work state differs from its constructed buffers")
                if st.deliver and ({p.tensor for p in st.deliver} != partials
                                   or any(p.merge != library_merge for p in st.deliver)):
                    raise ValueError("serial library delivery differs from its merge contract")
            for p in st.fetch:
                if p.mover != mover or p.dst != serial.rank or len(p.src) != 1 or p.src[0] not in serial.grp \
                        or p.region != serial.in_region(p.tensor, st.s) \
                        or st.s < serial.c or p.event != ("fetch", serial.rank, st.s) or p.slot != st.s % serial.B:
                    raise ValueError("serial input piece differs from its constructed staging binding")
            for p in st.deliver:
                if not self.delivery_slots or p.slot != st.s % self.delivery_slots:
                    raise ValueError("serial output piece differs from its constructed staging binding")
        self._streams(serial.device)
        self.barrier = serial.barrier if serial.ce or serial.ce_push else None

    def _bind_exchange(self, frag):
        from autokernel.mesh.frag import LAMPORT_IMPLS
        from autokernel.runtime.xfer import RegionCopy, XferExec, _LamportExchange
        it, a = self.it, self.t.args
        program = frag.steps
        impl = frag.body.impl
        lamport = impl in LAMPORT_IMPLS.values()
        if frag.kind != "xfer" or (impl not in ("xfer", "routed") and not lamport) or program is None \
                or program.source != "exchange":
            raise ValueError("ordinary transfer requires a constructed exchange program")
        row = program.steps[it.rank]
        legacy_lamport = impl == "lam_ag" and not program.group
        if (len(row) != (it.world if legacy_lamport else 1)
                or any(st.work is not None or st.deliver or st.skip for st in row)):
            raise ValueError("collective mover requires one step without computation")
        env = dict(frag.env)
        if env["mesh"] != it.g.mesh.dims or env["dtype"] != it.g.tensors[a["tensor"]].dtype:
            raise ValueError("transfer execution differs from its constructed mesh or dtype")
        call = dict(frag.body.args)
        transfer = call["transfer"]
        if not legacy_lamport and program.group != transfer.group and (not transfer.identity or program.group):
            raise ValueError("exchange group differs from its constructed transfer")
        expected = "nccl" if program.group else "ce"
        if lamport:
            expected = "" if legacy_lamport else "kernel_store"
        fetch = tuple(p for st in row for p in st.fetch)
        if any(p.mover != expected for p in fetch):
            raise ValueError("collective batch contains a different mover")
        self.view, self.mover = None, None
        self.routing, self.lamport = None, None
        if lamport:
            peers = {(r,) for r in range(it.world) if r != it.rank}
            value = tuple(p for p in fetch if p.tensor == a["tensor"])
            piece = 2 * (call["outer"] * call["inner"] if impl == "lam_ag" else call["n"])
            merge = "lse" if impl == "lam_merge" else ""
            if (len(value) != len(peers) or {p.src for p in value} != peers
                    or any(p.dst != it.rank or p.merge != merge or p.nbytes != piece for p in value)):
                raise ValueError("Lamport exchange requires one piece from every peer")
            stats = tuple(p for p in fetch if p.tensor != a["tensor"])
            if impl == "lam_merge" and (len(stats) != len(peers) or {p.src for p in stats} != peers):
                raise ValueError("Lamport merge requires one statistic piece from every peer")
            if impl != "lam_merge" and stats:
                raise ValueError("Lamport exchange carries one tensor")
            if not legacy_lamport:
                regions = {mv.src: mv.region for mv in transfer.moves if mv.dst == it.rank}
                if program.group != transfer.group or {p.src[0]: p.region for p in value} != regions:
                    raise ValueError("Lamport exchange regions differ from its transfer binding")
            self.lamport = _LamportExchange(it, self.t, call, impl)
            return
        if impl == "routed":
            from dataclasses import replace
            self.routing = dict(call["routing"], prim=transfer.pattern)
            self.index, self.index_work = a["idx"], None
            if "index_work" in call:
                work = call["index_work"]
                self.index = a["workspace"]["index:dst"]
                workspace = {n.removeprefix("index:"): b for n, b in a["workspace"].items()
                             if n.startswith("index:") and n != "index:dst"}
                subtask = replace(self.t, id=f"{self.t.id}:index",
                                  args=dict(src=a["idx"], dst=self.index, tensor=work["key"][0], frag=work, workspace=workspace))
                self.index_work = StepExec(it, subtask)
            return
        if "views" in call:
            view = call["views"][it.rank]
            self.view = (RegionCopy(spec=view["region"]) if view["region"] else None, view["zero"])
        elif "execution" in call:
            from autokernel.mesh.frag import _contract_from_json
            workspace = {name: it.buf[bid] for name, bid in a["workspace"].items()}
            self.mover = XferExec(it.g, transfer, it.rank, spec=call["execution"][it.rank], workspace=workspace,
                                  contract=_contract_from_json(call.get("merge_contract")))
        elif not transfer.identity:
            raise ValueError("transfer has no constructed mover binding")

    def _exchange(self):
        it, a = self.it, self.t.args
        src, dst = it._input(a["src"], a.get("src_view", {})), it.buf[a["dst"]]
        if self.lamport is not None:
            return self.lamport.run(src, dst, it.buf[a["lse_src"]] if a.get("lse_src") else None)
        if self.routing is not None:
            if self.index_work is not None:
                self.index_work.run()
            workspace = {n: it.buf[bid] for n, bid in a["workspace"].items() if n.startswith("route:")}
            return it.run_route(self.t, routing=self.routing, src=src, idx=it.buf[self.index], workspace=workspace)
        if self.mover is not None:
            self.mover.run(src, dst, it.buf[a["lse_src"]] if a.get("lse_src") else None)
        elif self.view is None:
            dst.copy_(src)
        else:
            region, zero = self.view
            if zero:
                dst.zero_()
            elif region is None:
                dst.copy_(src)
            else:
                region.take(src, out=dst)

    def _ins(self, op, r0, r1):
        it, a = self.it, self.t.args
        out = {}
        for tn, bid in a["ins"].items():
            x = it._input(bid, a.get("views", {}).get(tn, {}))
            out[tn] = x[r0:r1] if tn == op.inputs[0] else x
        return out

    def _fetch(self, piece):
        it, a = self.it, self.t.args
        peer, = piece.src
        r0, r1 = _rows(piece.region)
        if "src" in a:
            source = it.buf[a["src"]] if peer == it.rank else it.peer_buf[a["src"]][peer]
            offset = peer * source.shape[0]
            src = source[r0 - offset:r1 - offset]
        else:
            src = it.peer_buf[a["G"]][peer][r0:r1]
        it.buf[a["G"]][r0:r1].copy_(src)
        if piece.event[0] == "flags":
            _, index, value = piece.event
            write_flag(it.buf[a["flags"]], index, value)

    def _bind_gather(self, edge):
        it, a = self.it, self.t.args
        program = edge.steps
        hook = dict(edge.body.contract).get("hook")
        if program is None or program.source != "gather" or hook not in ("staged", "rows"):
            raise ValueError("row copy requires a constructed gather program")
        piece, = program.steps[it.rank][a["peer_slot"]].fetch
        local = piece.src == (it.rank,)
        event = "flags" if hook == "staged" and not local else "copy"
        if (piece.dst != it.rank or len(piece.src) != 1 or piece.mover != "ce"
                or not piece.event or piece.event[0] != event or (local and "src" not in a)):
            raise ValueError("gather copy differs from its constructed mover or event")
        self.piece = piece

    def _send(self, piece):
        it, a = self.it, self.t.args
        peer = piece.dst
        r0, r1 = _rows(piece.region)
        if "prog" in a:
            wait_value(it.buf[a["prog"]], r0 // self.br, self.tiles_per_block)
        q0 = piece.slot * self.br + r0 % self.br
        it.peer_buf[a["recv"]][peer][q0:q0 + r1 - r0].copy_(it.buf[a["src"]][r0:r1])
        self._signal(piece)

    def _signal(self, piece):
        _, index, value = piece.event
        write_value(self.it.peer_flags[self.t.args["flags"]][piece.dst], index, value)

    def _bind_fold(self, edge):
        it, program = self.it, edge.steps
        if program is None or program.source != "fold" or dict(edge.body.args).get("sync") != "memop":
            raise ValueError("peer signal requires a fold program with stream synchronization")
        pieces = tuple(p for r in sorted(program.steps) for step in program.steps[r] for p in step.fetch
                       if p.src == (it.rank,))
        if (len(pieces) != it.world - 1 or {p.dst for p in pieces} != set(range(it.world)) - {it.rank}
                or any(p.mover != "kernel_load" or not p.event or p.event[0] != "flags" for p in pieces)):
            raise ValueError("peer signal requires one completion event per remote reader")
        self.pieces = pieces

    def _bind_push(self, edge):
        it, a = self.it, self.t.args
        program = edge.steps
        contract = dict(edge.body.contract)
        if (a.get("program") != "scatter" or edge.body.impl != "edge" or program is None
                or program.source != "scatter" or contract.get("hook") not in ("rows", "progress")
                or ("prog" in a and contract["hook"] != "progress")
                or ("out" in a and program.chunks != 1)):
            raise ValueError("push task does not match its constructed scatter program")
        call = dict(edge.body.args)
        self.br, self.tiles_per_block = call["block_rows"], call["tiles_per_block"]
        if "peer_slot" in a:
            pieces = program.steps[it.rank][a["peer_slot"]].deliver
            expected = 1
        else:
            chunk = a.get("ci")
            pieces = tuple(p for row in program.steps.values() for st in row for p in st.deliver
                           if p.dst == it.rank and (chunk is None or st.s % program.chunks == chunk))
            expected = it.world - 1
        if (not pieces or len(pieces) != expected or
                any(p.mover != "ce" or p.merge != "sum" or p.slot is None or not p.event or p.event[0] != "flags"
                    for p in pieces)):
            raise ValueError("push requires one flagged sum contribution per peer")
        if "prog" in a and contract["impl"] == "gen":
            from autokernel.codegen.general import tiles_per_block

            piece, = pieces
            block = _rows(piece.region)[0] // self.br
            storage = contract["storage"]
            sizes = dict(zip(storage, contract["shape"]))
            spec = dict(tiles=contract["tiles"], storage={piece.tensor: storage})
            self.tiles_per_block = tiles_per_block(spec, piece.tensor, call["progress_rows"], sizes, block=block)
        self.pieces = tuple(sorted(pieces, key=lambda p: p.slot))

    def _push(self):
        it, a = self.it, self.t.args
        if "peer_slot" in a:
            self._send(self.pieces[0])
        elif "out" in a:
            from autokernel.runtime.merge import sum_row_partials
            r0, r1 = _rows(self.pieces[0].region)
            sum_row_partials(it.buf[a["src"]][r0:r1], it.buf[a["recv"]], it.buf[a["out"]])
        else:
            for piece in self.pieces:
                _, index, value = piece.event
                wait_value(it.buf[a["flags"]], index, value)

    def _work(self, st):
        if self.serial is not None:
            if self.serial.delay:
                self.serial.delay()
            return self.serial.compute(st, self.ins)
        it, a = self.it, self.t.args
        r0, r1 = _rows(st.work.region)
        accumulate = bool(st.work.state)
        if accumulate:
            recv = it.buf[a["recv"]]
            for piece in self.merges[st.s]:
                _, index, value = piece.event
                wait_value(it.buf[a["flags"]], index, value)
            q0 = r0 % self.br
            dst = recv[q0:q0 + st.rows]
            if len(self.merges[st.s]) > 1:
                dst.copy_(recv.view(it.world - 1, self.br, *recv.shape[1:])[:, q0:q0 + st.rows].sum(0))
            output, = st.work.state
            outs = {output: dst}
        else:
            outs = {o: it.buf[bid][r0:r1] for o, bid in a["outs"].items()}
        leaf, op = self.row_members[st.work.frag]
        meta = dict(impl=leaf.body.impl)
        result = lib._run_bound_op(it.g, op, self._ins(op, r0, r1), outs, meta=meta, acc=accumulate)
        for name, dst in outs.items():
            if result[name].data_ptr() != dst.data_ptr():
                dst.copy_(result[name])

    def _fetch_step(self, st):
        if self.serial is not None:
            if st.s >= self.serial.c:
                if self.serial.delay:
                    self.serial.delay()
                self.serial.fetch(st.s, self.ins)
        elif not st.skip:
            for piece in st.fetch:
                self._fetch(piece)
        self.arrived[st.s].record(self.inbound)

    def _deliver_step(self, st):
        serial = self.serial
        if serial is not None:
            if serial.delay:
                serial.delay()
            if serial.site == "owner_acc":
                serial.deliver(st.s)
            else:
                serial.carry_in(st.s)
        else:
            for piece in st.deliver:
                self._send(piece)
        self.released[st.s].record(self.outbound)
        if serial is not None and serial.trace is not None:
            serial.trace.append((f"{serial.op.name} deliver {st.s}", self.released[st.s]))

    def run(self, ins=None, outs=None):
        if self.exchange:
            return self._exchange()
        serial = self.serial
        if serial is None:
            if self.edge_kind == "gather":
                return self._fetch(self.piece)
            if self.edge_kind == "scatter":
                return self._push()
            if self.edge_kind == "fold":
                for piece in self.pieces:
                    self._signal(piece)
                return
        if serial is not None:
            if ins is None:
                it, a = self.it, self.t.args
                ins = {t: it._input(bid, a.get("views", {}).get(t, {})) for t, bid in a["ins"].items()}
                outs = {o: it.buf[bid] for o, bid in a["outs"].items()}
            self.ins = ins
            serial.begin(outs)
        main = torch.cuda.current_stream()
        self.inbound.wait_stream(main)
        self.outbound.wait_stream(main)
        with torch.cuda.stream(self.inbound):
            if self.barrier is not None:
                self.barrier()
            self._fetch_step(self.steps[0])
        self.outbound.wait_event(self.arrived[self.steps[0].s])
        for i, st in enumerate(self.steps):
            if i + 1 < len(self.steps):
                nxt = self.steps[i + 1]
                with torch.cuda.stream(self.inbound):
                    if serial is not None and nxt.s >= serial.B:
                        self.inbound.wait_event(self.finished[nxt.s - serial.B])
                    self._fetch_step(nxt)
            main.wait_event(self.arrived[st.s])
            if serial is not None and self.delivery_slots and st.s >= self.delivery_slots:
                main.wait_event(self.released[st.s - self.delivery_slots])
            if not st.skip and st.work is not None:
                self._work(st)
            self.finished[st.s].record(main)
            if serial is not None and serial.trace is not None:
                serial.trace.append((f"{serial.op.name} compute {st.s}", self.finished[st.s]))
            if st.deliver or (serial is not None and serial.site == "owner_acc"):
                with torch.cuda.stream(self.outbound):
                    self.outbound.wait_event(self.finished[st.s])
                    self._deliver_step(st)
        if serial is not None:
            if serial.ce:
                with torch.cuda.stream(self.inbound):
                    serial.barrier()
            if serial.ce_push:
                with torch.cuda.stream(self.outbound):
                    serial.fl_mine.zero_()
        main.wait_stream(self.inbound)
        main.wait_stream(self.outbound)
        if serial is not None:
            serial.finish(ins)
        elif self.scatter:
            self.it.buf[self.t.args["flags"]].zero_()
