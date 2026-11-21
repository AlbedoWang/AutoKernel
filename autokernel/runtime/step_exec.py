"""Execute constructed row-chunk programs on inbound, compute and outbound streams.

The selected edge's StepProgram fixes the work order and the sources/destinations of every copy. Input copies
land before their work; output copies start after their work. Full staging buffers let inbound copies run ahead.
"""
from __future__ import annotations

import torch

from autokernel.mesh.frag import frag_from_json
from autokernel.runtime import lib
from autokernel.runtime.sync import wait_value, write_value


class StepExec:
    def __init__(self, it, task):
        self.it, self.t = it, task
        a = task.args
        edge = frag_from_json(a["edge"])
        program = edge.steps
        if program is None or program.source not in ("gather", "scatter"):
            raise ValueError("row-chunk task requires a constructed gather or scatter program")
        if program.source != a["program"] or program.chunks != a["chunks"]:
            raise ValueError("row-chunk task differs from its constructed program")
        self.steps, self.chunks, self.br = program.steps[it.rank], program.chunks, a["block_rows"]
        self.scatter = program.source == "scatter"
        self.op = it.g.op_by_name(a["op"])
        selected = it.op_frags.get(task.id)
        self.meta = {"impl": selected.body.impl} if selected is not None else None
        self.inbound = torch.cuda.Stream(device=it.device)
        self.outbound = torch.cuda.Stream(device=it.device)
        self.arrived = {st.s: torch.cuda.Event() for st in self.steps if st.fetch}
        self.finished = {st.s: torch.cuda.Event() for st in self.steps if st.deliver}
        self.barrier = it._barrier(a.get("barrier_workspace", {})) if not self.scatter and not a.get("static") else None
        for st in self.steps:
            if st.rows != self.br // self.chunks or len(st.fetch) + len(st.deliver) > 1:
                raise ValueError("row-chunk leaf requires one boundary piece per work region")
            if any(p.dst != it.rank or len(p.src) != 1 for p in st.fetch):
                raise ValueError("row-chunk input copy has incompatible ownership")
            if any(p.src != (it.rank,) or p.merge != "sum" for p in st.deliver):
                raise ValueError("row-chunk output copy requires a local sum partial")

    def _ins(self, r0, r1):
        it, a, op = self.it, self.t.args, self.op
        out = {}
        for tn, bid in a["ins"].items():
            x = it._input(bid, a.get("views", {}).get(tn, {}))
            out[tn] = x[r0:r1] if tn == op.inputs[0] else x
        return out

    def _fetch(self, piece, st):
        it, a = self.it, self.t.args
        peer, = piece.src
        r0 = peer * self.br + st.s % self.chunks * st.rows
        it.buf[a["G"]][r0:r0 + st.rows].copy_(it.peer_buf[a["G"]][peer][r0:r0 + st.rows])

    def _send(self, piece, st):
        it, a = self.it, self.t.args
        peer = piece.dst
        ci = st.s % self.chunks
        slot = it.peer_index(it.rank, of=peer)
        r0 = peer * self.br + ci * st.rows
        q0 = slot * self.br + ci * st.rows
        it.peer_buf[a["recv"]][peer][q0:q0 + st.rows].copy_(it.buf[a["src"]][r0:r0 + st.rows])
        write_value(it.peer_flags[a["flags"]][peer], slot * self.chunks + ci, 1)

    def _work(self, st):
        it, a = self.it, self.t.args
        block = st.fetch[0].src[0] if st.fetch else st.deliver[0].dst if st.deliver else it.rank
        ci = st.s % self.chunks
        r0 = block * self.br + ci * st.rows
        accumulate = self.scatter and not st.deliver
        if accumulate:
            recv = it.buf[a["recv"]]
            for slot in range(it.world - 1):
                wait_value(it.buf[a["flags"]], slot * self.chunks + ci, 1)
            q0 = ci * st.rows
            dst = recv[q0:q0 + st.rows]
            if it.world > 2:
                dst.copy_(recv.view(it.world - 1, self.br, *recv.shape[1:])[:, q0:q0 + st.rows].sum(0))
            output, = a["outs"]
            outs = {output: dst}
        else:
            outs = {o: it.buf[bid][r0:r0 + st.rows] for o, bid in a["outs"].items()}
        result = lib.run_op(it.g, self.op, self._ins(r0, r0 + st.rows), outs, meta=self.meta, acc=accumulate)
        for name, dst in outs.items():
            if result[name].data_ptr() != dst.data_ptr():
                dst.copy_(result[name])

    def run(self):
        main = torch.cuda.current_stream()
        self.inbound.wait_stream(main)
        self.outbound.wait_stream(main)
        with torch.cuda.stream(self.inbound):
            if self.barrier is not None:
                self.barrier()
            for st in self.steps:
                if st.skip or not st.fetch:
                    continue
                for piece in st.fetch:
                    self._fetch(piece, st)
                self.arrived[st.s].record(self.inbound)
        for st in self.steps:
            if st.skip:
                continue
            if st.fetch:
                main.wait_event(self.arrived[st.s])
            self._work(st)
            if st.deliver:
                self.finished[st.s].record(main)
                with torch.cuda.stream(self.outbound):
                    self.outbound.wait_event(self.finished[st.s])
                    for piece in st.deliver:
                        self._send(piece, st)
        main.wait_stream(self.inbound)
        main.wait_stream(self.outbound)
        if self.scatter:
            self.it.buf[self.t.args["flags"]].zero_()
