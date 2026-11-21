"""Execute constructed transfer and work programs on inbound, compute and outbound streams."""
from __future__ import annotations

import torch

from autokernel.mesh.frag import frag_from_json
from autokernel.runtime import lib
from autokernel.runtime.sync import wait_value, write_value


def _rows(region):
    _, ranges = region[0]
    if len(ranges) != 1:
        raise ValueError("row library work requires one contiguous row interval")
    return ranges[0]


class StepExec:
    def __init__(self, it, task):
        self.it, self.t = it, task
        a = task.args
        self.exchange = "edge" not in a
        if self.exchange:
            self._bind_exchange(frag_from_json(a["frag"]))
            return
        edge = frag_from_json(a["edge"])
        selected = it.op_frags[task.id]
        program = selected.steps
        if program is None or program.source not in ("gather", "scatter"):
            raise ValueError("row task requires a constructed gather or scatter program")
        if program.source != edge.steps.source or program.source != a["program"] or program.chunks != a["chunks"]:
            raise ValueError("row task differs from its constructed program")
        self.steps, self.br = program.steps[it.rank], a["block_rows"]
        self.scatter = program.source == "scatter"
        self.members = {f.digest: f for f in dict(selected.body.args)["members"]}
        self.op = it.g.op_by_name(a["op"])
        self.inbound = torch.cuda.Stream(device=it.device)
        self.outbound = torch.cuda.Stream(device=it.device)
        self.arrived = {p.event: torch.cuda.Event() for st in self.steps for p in st.fetch}
        self.finished = {st.s: torch.cuda.Event() for st in self.steps if st.deliver}
        self.barrier = it._barrier(a.get("barrier_workspace", {})) if not self.scatter and not a.get("static") else None
        self.merges = {}
        for st in self.steps:
            if st.work is None or st.work.frag not in self.members or self.members[st.work.frag].key != (self.op.name,):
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
                if st.work.state != tuple(self.op.outputs) or len(st.work.state) != 1:
                    raise ValueError("row library work requires a single sum state")
                incoming = [p for row in program.steps.values() for step in row for p in step.deliver
                            if p.dst == it.rank and _rows(p.region) == (r0, r1)]
                if sorted(p.slot for p in incoming) != list(range(it.world - 1)):
                    raise ValueError("row sum state is missing a peer contribution")
                self.merges[st.s] = tuple(sorted(incoming, key=lambda p: p.slot))

    def _bind_exchange(self, frag):
        from autokernel.runtime.xfer import RegionCopy, XferExec
        it, a = self.it, self.t.args
        program = frag.steps
        if frag.kind != "xfer" or frag.body.impl != "xfer" or program is None or program.source != "exchange":
            raise ValueError("ordinary transfer requires a constructed exchange program")
        row = program.steps[it.rank]
        if len(row) != 1 or row[0].work is not None or row[0].deliver or row[0].skip:
            raise ValueError("collective mover requires one step without computation")
        env = dict(frag.env)
        if env["mesh"] != it.g.mesh.dims or env["dtype"] != it.g.tensors[a["tensor"]].dtype:
            raise ValueError("transfer execution differs from its constructed mesh or dtype")
        call = dict(frag.body.args)
        expected = "nccl" if call["transfer"].group else "ce"
        if any(p.mover != expected for p in row[0].fetch):
            raise ValueError("collective batch contains a different mover")
        self.view, self.mover = None, None
        if "views" in call:
            view = call["views"][it.rank]
            self.view = (RegionCopy(spec=view["region"]) if view["region"] else None, view["zero"])
        elif "execution" in call:
            from autokernel.mesh.frag import _contract_from_json
            workspace = {name: it.buf[bid] for name, bid in a["workspace"].items()}
            self.mover = XferExec(it.g, call["transfer"], it.rank, spec=call["execution"][it.rank], workspace=workspace,
                                  contract=_contract_from_json(call.get("merge_contract")))
        elif not call["transfer"].identity:
            raise ValueError("transfer has no constructed mover binding")

    def _exchange(self):
        it, a = self.it, self.t.args
        src, dst = it._input(a["src"], a.get("src_view", {})), it.buf[a["dst"]]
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

    def _ins(self, r0, r1):
        it, a, op = self.it, self.t.args, self.op
        out = {}
        for tn, bid in a["ins"].items():
            x = it._input(bid, a.get("views", {}).get(tn, {}))
            out[tn] = x[r0:r1] if tn == op.inputs[0] else x
        return out

    def _fetch(self, piece):
        it, a = self.it, self.t.args
        peer, = piece.src
        r0, r1 = _rows(piece.region)
        it.buf[a["G"]][r0:r1].copy_(it.peer_buf[a["G"]][peer][r0:r1])

    def _send(self, piece):
        it, a = self.it, self.t.args
        peer = piece.dst
        r0, r1 = _rows(piece.region)
        q0 = piece.slot * self.br + r0 % self.br
        it.peer_buf[a["recv"]][peer][q0:q0 + r1 - r0].copy_(it.buf[a["src"]][r0:r1])
        _, index, value = piece.event
        write_value(it.peer_flags[a["flags"]][peer], index, value)

    def _work(self, st):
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
        leaf = self.members[st.work.frag]
        result = lib.run_op(it.g, self.op, self._ins(r0, r1), outs, meta={"impl": leaf.body.impl}, acc=accumulate)
        for name, dst in outs.items():
            if result[name].data_ptr() != dst.data_ptr():
                dst.copy_(result[name])

    def run(self):
        if self.exchange:
            return self._exchange()
        main = torch.cuda.current_stream()
        self.inbound.wait_stream(main)
        self.outbound.wait_stream(main)
        with torch.cuda.stream(self.inbound):
            if self.barrier is not None:
                self.barrier()
            for st in self.steps:
                if st.skip:
                    continue
                for piece in st.fetch:
                    self._fetch(piece)
                    self.arrived[piece.event].record(self.inbound)
        for st in self.steps:
            if st.skip:
                continue
            for piece in st.fetch:
                main.wait_event(self.arrived[piece.event])
            self._work(st)
            if st.deliver:
                self.finished[st.s].record(main)
                with torch.cuda.stream(self.outbound):
                    self.outbound.wait_event(self.finished[st.s])
                    for piece in st.deliver:
                        self._send(piece)
        main.wait_stream(self.inbound)
        main.wait_stream(self.outbound)
        if self.scatter:
            self.it.buf[self.t.args["flags"]].zero_()
