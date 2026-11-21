"""One executor for the host-engine step programs of a chunked library kernel (PLAN_next M3): the gather absorbed into
a library GEMM consumer (stream_lib: own rows first, then each peer's block in chunks as its copy lands) and the
reduce-scatter absorbed into a library GEMM producer (push_lib: the peers' blocks first, each chunk pushed to its
owner as soon as its GEMM is done, then the own block accumulated onto what arrived).

The program's pieces are mesh/steps.gather_program / scatter_program's; the copies run on a side stream (copy engine,
cudaMemcpyPeerAsync through the peers' symmetric views), the steps' library calls on the compute stream, events order
them -- the same structure as runtime/serial_exec.SerialExec for the serial loops.  One task per program
(Lowering.run, AK_STEP_EXEC=1) instead of one interpreter task per chunk; the per-chunk lowering stays until
both have run side by side on the GPU machine (G5 and timing), then it goes.

Schedule order of the peers: (rank + 1 + slot) mod W, so at every step each rank is read by / pushes into exactly one
peer (interp.sched_peer); flags and receive slots are addressed by the sorted slot (interp.peer_index)."""
from __future__ import annotations

import torch

from autokernel.runtime import lib
from autokernel.runtime.sync import wait_value, write_value


class StepExec:
    def __init__(self, it, task):
        """it: the interpreter (buffers, peer views, flags, scheduling); task: the lowered `steps` task"""
        self.it, self.t = it, task
        a = task.args
        self.kind, self.chunks, self.br = a["program"], a["chunks"], a["block_rows"]
        self.rows = self.br // self.chunks
        self.op = it.g.op_by_name(a["op"])
        self.side = torch.cuda.Stream(device=it.device)
        W = it.world
        self.n_pieces = (W - 1) * self.chunks
        self.ev = [torch.cuda.Event() for _ in range(self.n_pieces)]
        self.barrier = it._barrier(a.get("barrier_workspace", {})) if (self.kind == "gather" and not a.get("static")) else None

    def _ins(self, r0, r1):
        it, a, op = self.it, self.t.args, self.op
        out = {}
        for tn, bid in a["ins"].items():
            x = it._input(bid, a.get("views", {}).get(tn, {}))
            out[tn] = x[r0:r1] if tn == op.inputs[0] else x
        return out

    def run(self):
        if self.kind == "gather":
            return self._gather()
        return self._scatter()

    # ---- the gather absorbed into the consumer
    def _gather(self):
        it, a = self.it, self.t.args
        main, side = torch.cuda.current_stream(), self.side
        G = it.buf[a["G"]]
        side.wait_stream(main)
        with torch.cuda.stream(side):
            if self.barrier is not None:
                self.barrier()                              # every peer's own block (its slot of G) is complete
            j = 0
            for slot in range(it.world - 1):
                peer = it.sched_peer(slot)
                for ci in range(self.chunks):
                    r0 = peer * self.br + ci * self.rows
                    G[r0:r0 + self.rows].copy_(it.peer_buf[a["G"]][peer][r0:r0 + self.rows])
                    self.ev[j].record(side)
                    j += 1
        outs = {o: it.buf[bid] for o, bid in a["outs"].items()}

        def chunk(blk, ci):
            r0 = blk * self.br + ci * self.rows
            res = lib.run_op(it.g, self.op, self._ins(r0, r0 + self.rows), {o: x[r0:r0 + self.rows] for o, x in outs.items()})
            for o, x in outs.items():
                if o in res and res[o].data_ptr() != x[r0:r0 + self.rows].data_ptr():
                    x[r0:r0 + self.rows].copy_(res[o])
        for ci in range(self.chunks):                       # own rows: nothing to wait for
            chunk(it.rank, ci)
        j = 0
        for slot in range(it.world - 1):
            peer = it.sched_peer(slot)
            for ci in range(self.chunks):
                main.wait_event(self.ev[j])
                chunk(peer, ci)
                j += 1
        main.wait_stream(side)

    # ---- the reduce-scatter absorbed into the producer
    def _scatter(self):
        it, a = self.it, self.t.args
        main, side = torch.cuda.current_stream(), self.side
        src, recv, fl = it.buf[a["src"]], it.buf[a["recv"]], it.buf[a["flags"]]
        (o, sb), = a["outs"].items()
        W, br, c, rows = it.world, self.br, self.chunks, self.rows
        side.wait_stream(main)
        j = 0
        for slot in range(W - 1):                           # the peers' blocks: GEMM a chunk, push it to its owner
            peer = it.sched_peer(slot)
            for ci in range(c):
                r0 = peer * br + ci * rows
                res = lib.run_op(it.g, self.op, self._ins(r0, r0 + rows), {o: src[r0:r0 + rows]})
                if res[o].data_ptr() != src[r0:r0 + rows].data_ptr():
                    src[r0:r0 + rows].copy_(res[o])
                self.ev[j].record(main)
                with torch.cuda.stream(side):
                    side.wait_event(self.ev[j])
                    me = it.peer_index(it.rank, of=peer)
                    it.peer_buf[a["recv"]][peer][me * br + ci * rows: me * br + (ci + 1) * rows].copy_(src[r0:r0 + rows])
                    write_value(it.peer_flags[a["flags"]][peer], me * c + ci, 1)
                j += 1
        for ci in range(c):                                 # the own block onto what arrived (cuBLAS beta = 1)
            for s in range(W - 1):
                wait_value(fl, s * c + ci, 1)
            q0 = ci * rows
            r0 = it.rank * br + q0
            dst = recv[q0:q0 + rows]
            if W > 2:                                       # one pass over the W - 1 received slots first
                dst.copy_(recv.view(W - 1, br, *recv.shape[1:])[:, q0:q0 + rows].sum(0).reshape(dst.shape))
            lib.run_op(it.g, self.op, self._ins(r0, r0 + rows), {o: dst}, acc=True)
        main.wait_stream(side)
        fl.zero_()                                          # every flag of this run was consumed (the step-end barrier
                                                            # keeps the next step's pushes out until then)
