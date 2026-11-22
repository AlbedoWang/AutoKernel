"""Graph + Assignment (+ chosen kernels) -> Plan: the task list the interpreter executes.

Every op becomes one `op` task on the compute stream reading buffers that hold its inputs in the required layouts.  Every
non-identity transfer becomes one `xfer` task (blocking: compute stream in the first consumer's segment; async: comm
stream issued `depth` segments earlier / later) whose destination buffer lives from issue to the last consumer, or the
tasks of its fused realization (chunked streams, pushes, remote reads).  Free prims (slice, embed) become views / zero
constants.  Buffers carry live ranges; the allocator and the solver's memory rows use the same intervals.

Generated kernels: a fusion window runs at its exported anchor segment as one `kernel` task that reads the
window's boundary inputs (in the layouts the window candidate requires) and writes only the tensors its kernel exports;
internal tensors get no buffer and no transfer.  The per-op walk runs with every window member folded (skipped); a
window's kernel task is emitted as soon as the walk reaches (or a holder lookup asks for) a segment at or after the
window's anchor, so its inputs' holders exist and its outputs' holders exist before any later consumer looks them up.
Persistent programs: member windows run as one task at the first member's segment.
"""
from __future__ import annotations

import math

from autokernel.runtime.dispatch import attention_leaf, calib_key
from autokernel.runtime.plan import Buffer, Plan, Task
from autokernel.runtime.shapes import axis_dim, local_shape
from autokernel.mesh.ir import Graph, Illegal, layout_of
from autokernel.mesh.placement import xfer_place
from autokernel.mesh.schedule import Assignment, Transfer, _output_phase, bind_transfers, derive_transfers, effective_tiling, order, produced_layout, split_phases
from autokernel.search.export import layout_from_json

DT = {"bf16": "bf16", "fp32": "fp32", "fp16": "fp16", "int32": "int32", "int64": "int64"}


def _lead_axis_of(g, t):
    a = g.tensors[t].axes[0]
    return a


class Lowering:
    def _init_base(self, g: Graph, asg: Assignment, require_fragments=False):
        from autokernel.mesh.recompute import for_assignment
        g = for_assignment(g, asg)
        self.g, self.asg = g, asg
        self.require_fragments = require_fragments
        self.seq = order(g)
        self.S = len(self.seq)
        if asg.segments and list(asg.segments) != [dict(idx=i, op=n, phase=g.op_by_name(n).phase) for i, n in enumerate(self.seq)]:
            raise ValueError("exported segment map differs from the execution graph")
        self.trs = bind_transfers(g, asg)
        self.constructed = self.trs is not None
        if not self.constructed:
            if require_fragments:
                raise Illegal("assembly requires complete saved operation and transfer fragments")
            self.trs = split_phases(g, derive_transfers(g, asg), asg)
        self.op_frags = {f.key[0]: f for f in asg.frags if f.kind == "op"}
        from autokernel.mesh.frag import _serial_work
        for name, frag in self.op_frags.items():
            if frag.steps is not None and frag.steps.source == "serial" and not dict(frag.body.args).get("members"):
                self.op_frags[name] = _serial_work(g, frag)
        self.bufs: dict[str, Buffer] = {}
        self.tasks: list[Task] = []
        self.holders: dict = {}       # (tensor, Layout, mode) -> (buffer, producing task, available segment, phase)
        self.sources: dict = {}       # producer and resident holders, before transfer destinations are bound
        self.bound_transfers: dict = {}  # fragment digest -> the selected materialization's holder
        self.streamed: dict = {}      # (tensor, layout, mode, buffer) -> fused stream descriptor
        self.peer_rows: dict = {}     # port -> physical rows per owner
        self.rread: dict = {}         # port -> fused remote-read descriptor (own partial buffer)
        self.mcast: dict = {}         # port -> multicast reduce-load descriptor (partial buffer, flags)
        self.uses_symm = False
        self.symm_written = False          # some symmetric buffer is rewritten inside the step (WAR across steps)
        self.runtime_workspace = {}
        for frag in (*asg.frags, *(tr.frag for tr in self.trs if tr.frag is not None)):
            names = {b.name for b in frag.buffers if b.name.startswith("context:")}
            if names:
                self.runtime_workspace.update(self.workspaces(frag, "runtime", names))
        self.out_buffers: dict = {}
        self.tr_by_dst: dict = {}
        for tr in self.trs:
            if tr.real.kind.startswith("fused_producer:push"):
                continue                             # producer_edges owns delivery; consumers read its materialized holder
            if tr.frag is not None or tr.mode or not tr.identity or any(p.kind in ("slice", "embed") for p in tr.rs.steps):
                self.tr_by_dst.setdefault(tr.port, []).append(tr)
        self.pending_pushes = [tr for tr in self.trs if tr.real.kind in ("fused_producer:push", "fused_producer:push_lib")]

    def buf(self, bid, t, lay, first, last, role="act", init=""):
        tt = self.g.tensors[t]
        b = Buffer(bid, local_shape(self.g, t, lay), DT[tt.dtype], (first, last), role, "local", init, str(lay), t)
        self.bufs[bid] = b
        return b

    def touch(self, bid, seg):
        b = self.bufs[bid]
        b.live = (min(b.live[0], seg), max(b.live[1], seg))
        if b.alias:                                  # a view into another buffer: keep the parent alive too
            self.touch(b.alias[0], seg)

    # ---- transfers
    def _transfer_base(self, tr: Transfer):
        """Bind the selected transfer, constructing a fragment for legacy assignments."""
        from autokernel.mesh.reshard import Prim
        g = self.g
        T = tr.rs
        c0 = min(tr.c_segs)
        r = tr.real
        fused = (r.kind.startswith("fused") and r.kind != "fused_consumer:pull") or r.kind == "lamport_ag"
        p = None
        if fused:
            if set(T.group) != set(g.mesh.names):
                raise NotImplementedError(f"{tr.tensor}: {r.kind} over a subgroup {T.group} (not implemented: fused realizations over a mesh sub-group)")
            shard = next((st for lay in (tr.src, tr.dst) for _, st in lay.per_unit if st.kind == "S"), None)
            p = Prim(T.pattern, "*", shard.axis if shard else "", dist=shard.dist.kind if shard else "block")
        if r.kind == "fused_consumer:remote_read" and tr.producer in self.asg.folded:
            return self.fused_rread(tr, p, None, None)
        src_key = (tr.src.tensor, tr.src, "")
        source_view = {}
        frag = tr.frag
        call = dict(frag.body.args) if frag is not None else {}
        if call.get("via_need"):
            s_issue = frag.place._first_issue if call.get("stream") == "comm" else frag.place.seg
            sb, stask, source_view = self.holder_for(tr.src.tensor, tr.src, s_issue, tr.phase)
        else:
            holders = self.sources if tr.frag is not None else self.holders
            if src_key not in holders or not self._valid(holders[src_key], tr.phase):
                raise RuntimeError(f"source {tr.tensor}@{tr.src} missing for {T.describe()} ({tr.phase})")
            sb, stask, s_issue, _ = holders[src_key]
        if r.kind.startswith("fused_consumer:stream"):
            return self.fused_stream(tr, p, sb, stask, lib=r.kind.endswith("stream_lib"))
        if r.kind == "fused_consumer:pull":
            return self.fused_peer(tr, sb, stask)
        if r.kind == "fused_consumer:remote_read":
            return self.fused_rread(tr, p, sb, stask)
        if r.kind == "fused_consumer:mc":
            return self.fused_mc(tr, sb, stask)
        if r.kind in ("fused_producer:push", "fused_producer:push_lib"):
            return self.fused_push(tr, p, sb, stask, lib=r.kind.endswith("push_lib"))
        if frag is None:
            from autokernel.mesh.frag import routing_binding, xfer_frag
            routing, index_source = None, None
            if T.pattern in ("dispatch", "combine"):
                routing = routing_binding(g, T)
                index_source, index_issue = self.legacy_route_index(tr, routing[0], c0)
                s_issue = max(s_issue, index_issue)
            frag = xfer_frag(g, tr.tensor, tr.src, tr.dst, r, tr.p_seg, tr.c_segs,
                             [g.op_by_name(n).phase for n in self.seq], phase=tr.phase,
                             routing=routing, index_source=index_source)
        return self.block_transfer(tr, frag, sb, stask, s_issue, source_view)

    def block_transfer(self, tr, frag, sb, stask, source_issue, source_view=None, parent=None):
        """Bind a constructed block-transfer fragment to its holders and arena destination."""
        from autokernel.mesh.ledger import live_segments
        from autokernel.mesh.frag import frag_to_json
        call = dict(frag.body.args)
        T, stream = call["transfer"], call["stream"]
        if self.require_fragments:
            if frag.steps is None or frag.steps.source != "exchange":
                raise Illegal(f"{tr.tensor}: selected transfer is missing its exchange program")
            if frag.body.impl == "xfer" and not T.identity and "execution" not in call:
                raise Illegal(f"{tr.tensor}: selected transfer is missing its mover binding")
        c0 = frag.place.seg
        issue = frag.place._first_issue if stream == "comm" else c0
        if source_issue > issue:
            if self.require_fragments:
                raise Illegal(f"{tr.tensor}: source is available at segment {source_issue}, after transfer issue at {issue}")
            if stream == "comm":
                issue = source_issue
        read_end = frag.place._copy_read_end
        stage = next(b for b in frag.buffers if b.name == "dst")
        live = live_segments(stage, frag.place, self.S)
        out, = frag.outs
        bid = f"X:{out.tensor}@{out.layout}#{c0}" if parent is None else f"{parent}:member:{out.tensor}"
        dest = next((a for a in call.get("allocations", ()) if a[0] == "dst"), None)
        if frag.body.impl == "lam_ag":
            self.edge_buffer(frag, "dst", bid, (issue, max(live)), "staging")
        else:
            if dest is not None:
                _, shape, dtype, space = dest
                b = self.bufs[bid] = Buffer(bid, shape, dtype, (issue, max(live)), "staging",
                                           space, layout=str(out.layout), tensor=out.tensor)
            else:
                b = self.buf(bid, out.tensor, out.layout, issue, max(live), "staging")
                b.space = stage.space
            if b.nbytes != stage.bytes or b.space != stage.space:
                raise RuntimeError(f"{bid}: arena size {b.nbytes} differs from fragment declaration {stage.bytes}")
        self.touch(sb, read_end)
        args = dict(src=sb, dst=bid, tensor=out.tensor, frag=frag_to_json(frag), desc=T.describe())
        if source_view:
            args["src_view"] = source_view
        if frag.body.impl == "lam_ag":
            if self.bufs[sb].shape != call["source_shape"] or self.bufs[sb].dtype != "bf16":
                raise ValueError(f"{sb}: Lamport source differs from its fragment")
            args.update(prim="all_gather", dim=call["dim"], dist="block", workspace={})
            for buf in frag.buffers:
                if buf.name == "dst" or buf.name.startswith(("context:", "member:")):
                    continue
                name = f"{bid}:{buf.name}"
                lifetime = live_segments(buf, frag.place, self.S)
                self.edge_buffer(frag, buf.name, name, (min(lifetime), max(lifetime)), "state")
                args["workspace"][buf.name] = name
            self.uses_symm = True
        elif "execution" in call or frag.body.impl == "routed":
            args["workspace"] = {}
            for buf in frag.buffers:
                if buf.name == "dst" or buf.name.startswith(("context:", "member:")):
                    continue
                name = f"{bid}:{buf.name}"
                lifetime = live_segments(buf, frag.place, self.S)
                self.edge_buffer(frag, buf.name, name, (min(lifetime), max(lifetime)), "staging")
                args["workspace"][buf.name] = name
        deps = [stask] if stask else []
        holders = self.sources if tr.frag is not None else self.holders
        if frag.body.impl == "routed":
            args.update(prim=T.pattern, idx=sb)
            if len(frag.ins) > 1:
                port = frag.ins[1]
                held = holders.get((port.tensor, port.layout, ""))
                if held is None or held[2] > issue or not self._valid(held, tr.phase):
                    raise Illegal(f"{tr.tensor}: missing selected routing index {port.tensor}@{port.layout}")
                idx, task, _, _ = held
                args["idx"] = idx
                self.touch(idx, read_end)
                if task is not None:
                    deps.append(task)
        elif "lse_pos" in call:
            stat = frag.ins[1]
            key = (stat.tensor, stat.layout, "")
            if key not in holders or not self._valid(holders[key], tr.phase):
                raise RuntimeError(f"{tr.tensor}: coupled lse merge needs {stat.tensor}@{stat.layout} (not held)")
            lb, lt, _, _ = holders[key]
            self.touch(lb, read_end)
            args["lse_src"], args["lse_pos"] = lb, list(call["lse_pos"])
            if lt:
                deps.append(lt)
        tid = f"T:{bid}"
        kind = "steps" if frag.steps is not None else frag.body.impl
        self.tasks.append(Task(tid, kind, c0, issue, stream, sorted(set(deps)), args,
                               calib_key=f"xfer:{T.describe()}:{tr.tensor}:{tr.real.kind}{tr.real.depth}"))
        for member in call.get("members", ()):
            from dataclasses import replace
            from autokernel.mesh.schedule import Realization

            transfer = dict(member.body.args)["transfer"]
            port = member.ins[0]
            held = holders.get((port.tensor, port.layout, ""))
            if held is None or held[2] > issue or not self._valid(held, tr.phase):
                raise Illegal(f"{tr.tensor}: missing companion source {port.tensor}@{port.layout}")
            binding = replace(tr, tensor=transfer.tensor, src=transfer.src, dst=transfer.dst, rs=transfer,
                              real=Realization(*member.key[4]), keep=False, mode="", frag=member)
            self.block_transfer(binding, member, *held[:3], parent=bid)
        kept = (tr.producer, tr.tensor, str(tr.dst)) in self.asg.keep
        result = (bid, tid, issue, "all" if kept else tr.phase)
        if parent is None:
            self.holders[tr.port] = result
        return result

    def legacy_route_index(self, tr, index, landing):
        """Find the materialized index source when an older assignment has no saved routing fragment."""
        if index == tr.src:
            return (tr.src, tr.p_seg), tr.p_seg
        tensor = index.tensor
        producer = self.g.producer(tensor)
        native = self.asg.input_layouts.get(tensor, self.asg.resident.get(tensor))
        if producer is not None:
            native = produced_layout(self.g, self.asg, producer, tensor)
        for layout in (index, native):
            held = self.holders.get((tensor, layout, ""))
            if held is not None and held[2] <= landing and self._valid(held, tr.phase):
                _, task, available, _ = held
                return (layout, available if task is not None else -1), available
        raise Illegal(f"{tr.tensor}: missing token-order routing index {tensor} by segment {landing}")

    def fused_stream(self, tr: Transfer, p, sb, stask, lib=False):
        """Bind a row gather whose destination G lives in symmetric memory.

        The first gather can own the producer's block. A gather with a separate source holder copies its own block
        before launching the consumer, then uses the same source holder on each peer for the chunked fetches.
        """
        g = self.g
        if p.kind != "all_gather" or axis_dim(g, tr.tensor, p.axis) != 0 or p.dist != "block":
            raise RuntimeError(f"fused stream realization needs a leading-axis block all-gather: {tr.rs.describe()}")
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        src = self.bufs[sb]
        from dataclasses import replace
        from autokernel.mesh.frag import KernelContract, _with_gather_source_copy, edge_program, frag_to_json
        edge = tr.frag or edge_program(g, tr.tensor, tr.src, tr.dst, tr.real, tr.real.chunks,
                                       KernelContract("lib" if lib else "tmpl", g.tensors[tr.tensor].axes,
                                                      "rows" if lib else "staged"))
        if tr.frag is None:
            edge = replace(edge, key=(tr.tensor, tr.phase, *edge.key[2:5], tr.p_seg, c0, c1),
                           place=xfer_place(tr.p_seg, c0, c1, tr.real, [g.op_by_name(n).phase for n in self.seq]))
        desc = dict(edge.body.args)
        if dict(edge.env)["mesh"] != g.mesh.dims or dict(edge.env)["dtype"] != g.tensors[tr.tensor].dtype:
            raise ValueError(f"{tr.tensor}: gather fragment mesh or dtype differs from assembly")
        if tuple(src.shape) != desc["source_shape"]:
            raise ValueError(f"{tr.tensor}: gather source shape differs from its constructed port")
        chunks, block_rows = desc["chunks"], desc["block_rows"]
        program = edge.steps
        event_type = "copy" if lib else "flags"
        if (program is None or program.source != "gather" or program.chunks != chunks
                or len(program.steps) != g.mesh.world
                or any(len(row) != g.mesh.world * chunks
                       or any(len(step.fetch) != 1 or any(not p.region or p.mover != "ce" or not p.event
                                                         or p.event[0] != event_type for p in step.fetch)
                              for step in row[chunks:])
                       for row in program.steps.values())):
            if self.require_fragments:
                raise Illegal(f"{tr.tensor}: selected gather has no complete copy program")
            from autokernel.mesh.steps import gather_program
            edge = replace(edge, steps=gather_program(g, desc["transfer"], chunks, block_rows, signal=not lib))
        if src.alias and tr.frag is None:
            edge = _with_gather_source_copy(g, edge)
        source_copy = bool(edge.steps.steps[0][0].fetch)
        saved_edge = frag_to_json(edge)
        stg = f"X:{tr.tensor}@{tr.dst}#{c0}:G"
        first = c0 if source_copy else min(src.live[0], c0)
        self.edge_buffer(edge, "staging", stg, (first, c1), "staging")
        if not source_copy:
            if src.alias:
                raise Illegal(f"{sb}: multiple gather fragments claim the source's rank-block alias")
            src.alias = (stg, "rank_block", block_rows)
            src.space = "symm"
            self.touch(sb, src.live[1])            # G lives as long as the aliased source is read
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        self.edge_buffer(edge, "flags", fl, (c0, c1), "flags")
        self.touch(sb, c1)
        deps = [stask] if stask else []
        binding = dict(program="gather", frag=saved_edge, G=stg, flags=fl)
        own = None
        if source_copy:
            own = f"T:{stg}:own"
            binding["src"] = sb
            self.tasks.append(Task(own, "steps", c0, c0, "sm", deps, dict(binding, peer_slot=0),
                                   calib_key=f"copy:local:{tr.tensor}"))
            deps = [own]
        # a graph input is never rewritten: the peer's block is always complete and never overwritten, so no
        # cross-rank barrier before the pulls and no step-end barrier for it
        static_src = src.init.startswith("input:")
        bar, workspace = None, {}
        if not static_src:
            bar = f"T:{stg}:bar"
            workspace = self.workspaces(edge, bar, {b.name for b in edge.buffers if b.name.startswith("barrier:")})
        cons_ops = [c for c in tr.consumers if not c.startswith("out:")]
        if desc["step_exec"] and cons_ops:
            # The first consumer runs the barrier and copies alongside its row-chunk GEMMs.
            pos = {n: i for i, n in enumerate(self.seq)}
            cons = min(cons_ops, key=lambda c: pos.get(c, 1 << 30))
            self.holders[tr.port] = (stg, f"O:{cons}", c0, tr.phase)
            self.streamed[(*tr.port, stg)] = dict(stg=stg, flags=fl, chunks=chunks, block_rows=block_rows, first_task=None,
                                                       last_task=None, c_last=c1, lib=True, chunk_tasks=[], static=static_src,
                                                       steps=True, deps=deps, owner=cons, edge=saved_edge,
                                                       barrier_workspace=workspace, source=sb if source_copy else None)
            self.uses_symm = True
            if not static_src:
                self.symm_written = True
            return self.holders[tr.port]
        if bar:
            self.tasks.append(Task(bar, "barrier", c0, c0, "comm", deps, dict(kind="kernel", workspace=workspace),
                                   calib_key="barrier:kernel"))
        first_task = bar or own
        last, chunk_tasks = first_task, []
        for step in edge.steps.steps[0][chunks:]:
            if not step.fetch:
                continue
            slot, ci = divmod(step.s - chunks, chunks)
            tid = f"T:{stg}:cp{slot}_{ci}"
            self.tasks.append(Task(tid, "steps", c0, c0, "comm", [last] if last else list(deps),
                                   dict(binding, peer_slot=step.s),
                                   calib_key=f"copy:ce:{tr.tensor}:c{chunks}"))
            chunk_tasks.append(tid)
            last = tid
        self.holders[tr.port] = (stg, last, c0, tr.phase)
        self.streamed[(*tr.port, stg)] = dict(stg=stg, flags=fl, chunks=chunks, block_rows=block_rows,
                                                   first_task=first_task, last_task=last, c_last=c1, lib=lib,
                                                   chunk_tasks=chunk_tasks, static=static_src, edge=saved_edge)
        self.uses_symm = True
        if not static_src:
            self.symm_written = True
        if not lib:                                   # the library consumer waits on events, not on flags
            self.tasks.append(Task(f"T:{stg}:reset", "flag_reset", c1, c1, "sm", [], dict(flags=fl), calib_key="flag_reset"))
        return self.holders[tr.port]

    def fused_peer(self, tr: Transfer, sb, stask):
        """Bind the owner shards to the consumer and order their producer before its loads."""
        edge = tr.frag
        if edge is None:
            raise ValueError(f"{tr.tensor}: owner reads require a constructed edge")
        first, last = min(tr.c_segs), max(tr.c_segs)
        self.peer_source(edge, sb, last)
        ready = stask
        if stask is not None:
            ready = f"T:peer:{tr.tensor}@{tr.dst}#{first}"
            names = {b.name for b in edge.buffers if b.name.startswith("barrier:")}
            if not names:
                raise ValueError(f"{tr.tensor}: owner-read edge did not declare producer synchronization")
            workspace = self.workspaces(edge, ready, names)
            self.tasks.append(Task(ready, "barrier", first, first, "comm", [stask],
                                   dict(kind="kernel", workspace=workspace), calib_key="barrier:kernel"))
            self.symm_written = True
        self.uses_symm = True
        self.peer_rows[tr.port] = dict(edge.body.args)["block_rows"]
        self.holders[tr.port] = (sb, ready, first, tr.phase)
        return self.holders[tr.port]

    def fused_rread(self, tr: Transfer, p, sb, stask):
        """all-reduce fused into the consumer: the consumer kernel reads its own partial and the peers' partials
        in place (symmetric memory).  Readiness: each rank signals the peers' flags with a stream mem-op after
        its partial is produced; the consumer kernel spins on its own flags (no barrier kernel, no SM slot).
        If the partial's producer is a folded add (cluster), the kernel reads the add's partial input directly
        and the owner adds the residual itself."""
        g = self.g
        W = g.mesh.world
        if p.kind not in ("all_reduce", "local_merge"):
            raise RuntimeError(f"remote_read realization needs an all-reduce (a sum or an lse merge): {tr.rs.describe()}")
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        extra = []
        pseg = tr.p_seg if tr.p_seg >= 0 else 0
        if tr.producer in self.asg.folded:
            add = g.op_by_name(tr.producer)
            pin = [i for i in add.inputs if i in self.asg.input_layouts and any(st.kind == "P" for _, st in self.asg.input_layouts[i].per_unit)]
            if len(pin) != 1:
                raise RuntimeError(f"folded add {add.name}: expected one partial graph input, got {pin}")
            sb = self.holders[(pin[0], self.asg.input_layouts[pin[0]], "")][0]
            stask = None
            extra = [self.holders[(i, self.asg.input_layouts[i], "")][0] for i in add.inputs if i != pin[0]]
        edge = tr.frag
        if edge is not None and (tr.mode == "lamport" or tr.mode.startswith("rfold:")):
            return self.fused_fold(tr, sb, stask)
        if edge is None and tr.mode == "rread" and not extra:
            from autokernel.mesh.frag import KernelContract, edge_program
            edge = edge_program(g, tr.tensor, tr.src, tr.dst, tr.real, 1,
                                KernelContract("tmpl", g.tensors[tr.tensor].axes, "peer_sum"))
        if edge is not None:
            self.peer_source(edge, sb, c1)
        else:
            self.bufs[sb].space = "symm"
            self.touch(sb, c1)
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        sync = dict(edge.body.args)["sync"] if edge is not None else tr.real.sync or "kernel"
        if sync == "kernel":
            # the consumer kernel runs its own epoch barrier: flags = [W-1 peer slots | epoch | done counter],
            # live for the whole step (the epoch persists across steps); no stream mem-op, no reset node
            if edge is not None:
                self.edge_buffer(edge, "flags", fl, (0, self.S - 1), "flags")
            else:
                self.bufs[fl] = Buffer(fl, (W + 1,), "int32", (0, self.S - 1), "flags", "flags", "zeros", "", tr.tensor)
            self.holders[tr.port] = (sb, stask, c0, tr.phase)
            self.rread[tr.port] = dict(own=sb, first_task=stask, c_last=c1, extra=extra, flags=fl, sync="kernel")
            self.uses_symm = True
            if stask is not None:
                self.symm_written = True
            return self.holders[tr.port]
        sig = f"T:{tr.tensor}@{tr.dst}#{c0}:signal"
        deps = [stask] if stask else []
        if edge is not None:
            from autokernel.mesh.frag import frag_to_json

            if edge.steps is None or any(not p.event for step in edge.steps.steps[0] for p in step.fetch):
                if self.require_fragments:
                    raise Illegal(f"{tr.tensor}: selected peer reduction is missing its signal events")
                from dataclasses import replace
                from autokernel.mesh.steps import fold_program

                program = fold_program(g, dict(edge.body.args)["transfer"], "kernel_load", signal=True)
                edge = replace(edge, steps=program)
            self.edge_buffer(edge, "flags", fl, (pseg, c1), "flags")
            self.tasks.append(Task(sig, "steps", pseg, pseg, "sm", deps,
                                   dict(program="fold", frag=frag_to_json(edge), flags=fl, src=sb), calib_key="signal"))
        else:
            self.bufs[fl] = Buffer(fl, ((W - 1),), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            self.tasks.append(Task(sig, "signal_peers", pseg, pseg, "sm", deps, dict(flags=fl, src=sb), calib_key="signal"))
        self.holders[tr.port] = (sb, sig, c0, tr.phase)
        self.rread[tr.port] = dict(own=sb, first_task=sig, c_last=c1, extra=extra, flags=fl, sync="memop")
        if stask is not None:
            self.symm_written = True
        self.tasks.append(Task(f"T:{fl}:reset", "flag_reset", c1, c1, "sm", [], dict(flags=fl), calib_key="flag_reset"))
        self.uses_symm = True
        return self.holders[tr.port]

    def fused_fold(self, tr: Transfer, sb, stask):
        """Bind the selected local partial and any paired symmetric statistic."""
        first, last = min(tr.c_segs), max(tr.c_segs)
        self.touch(sb, last)
        desc = dict(own=sb)
        if tr.mode.startswith("rfold:"):
            edge = tr.frag
            self.peer_source(edge, sb, last)
            port = edge.ins[1]
            held = self.holders.get((port.tensor, port.layout, ""))
            if held is None or held[2] > first or not self._valid(held, tr.phase):
                raise Illegal(f"{tr.tensor}: missing selected statistic {port.tensor}@{port.layout}")
            stat, task, _, _ = held
            self.peer_source(edge, stat, last, name="stat")
            desc["stat"] = stat, task
        self.rread[tr.port] = desc
        self.uses_symm = True
        self.symm_written |= stask is not None
        self.holders[tr.port] = (sb, stask, first, tr.phase)
        return self.holders[tr.port]

    def fused_mc(self, tr: Transfer, sb, stask):
        """an all-reduce (or its reduce-scatter half) absorbed into the consumer kernel by NVLink multicast reduce-loads:
        the partial lives in symmetric memory, whose multicast address covers every rank's copy; the consumer kernel
        runs the in-kernel epoch barrier (every rank's partial of this step is written) before its first load and reads
        all rows (all-reduce) or its own row block (reduce-scatter: the destination layout is row-sharded)"""
        g = self.g
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        from autokernel.mesh.frag import KernelContract, edge_program
        edge = tr.frag or edge_program(g, tr.tensor, tr.src, tr.dst, tr.real, 1,
                                       KernelContract("gen", g.tensors[tr.tensor].axes, "mc_reduce"))
        self.peer_source(edge, sb, c1)
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        self.edge_buffer(edge, "flags", fl, (0, self.S - 1), "flags")
        rows = dict(edge.body.args)["block_rows"]
        self.mcast[tr.port] = dict(own=sb, flags=fl, block_rows=rows, first_task=stask)
        self.holders[tr.port] = (sb, stask, c0, tr.phase)
        self.uses_symm = True
        if stask is not None:
            self.symm_written = True
        return self.holders[tr.port]

    def peer_source(self, edge, bid, last, name="source"):
        """Promote the existing source allocation without creating a second owner."""
        from autokernel.runtime.alloc import _ceil
        _, shape, dtype, space = next(a for a in dict(edge.body.args)["allocations"] if a[0] == name)
        declared = next(b for b in edge.buffers if b.name == name)
        b = self.bufs[bid]
        if b.shape != shape or b.dtype != dtype or _ceil(b.nbytes) != declared.bytes or space != declared.space:
            raise ValueError(f"{bid}: peer source differs from its edge declaration")
        b.space = space
        self.touch(bid, last)

    def edge_buffer(self, edge, name, bid, live, role, alias=()):
        """Bind a declared allocation; an alias consumes no additional arena storage."""
        from autokernel.runtime.alloc import _ceil
        _, shape, dtype, space = next(a for a in dict(edge.body.args)["allocations"] if a[0] == name)
        spec = next(b for b in edge.buffers if b.name == name)
        port = edge.outs[0] if edge.kind != "op" and not name.startswith(("context:", "barrier:")) else None
        b = Buffer(bid, shape, dtype, live, role, space, "zeros" if space == "flags" else "",
                   str(port.layout) if port is not None and space != "flags" else "", port.tensor if port else "", alias)
        if (0 if alias else _ceil(b.nbytes)) != spec.bytes or space != spec.space:
            raise ValueError(f"{bid}: {name} differs from its allocation declaration")
        self.bufs[bid] = b
        return b

    def workspaces(self, frag, task_id, names=None):
        """Bind persistent declarations for library and generated calls, preserving shared owners."""
        import hashlib
        import json
        from autokernel.mesh.ledger import live_segments, workspace_key
        bound = {}
        for name, _, _, space in dict(frag.body.args).get("allocations", ()):
            if names is not None and name not in names:
                continue
            shared = workspace_key(frag, name)
            bid = f"{task_id}:{name}"
            if shared is not None:
                bid = "WS:" + hashlib.sha256(json.dumps(shared, separators=(",", ":")).encode()).hexdigest()
                if name.startswith("state:") and shared[1][0] == "adam":
                    bid = f"S:{shared[1][1]}:{name[6:]}"
                elif name.startswith("context:") and shared[1] == ("runtime",):
                    bid = f"CTX:{name}"
            declared = next(b for b in frag.buffers if b.name == name)
            live = live_segments(declared, frag.place, self.S)
            previous = self.bufs.get(bid)
            b = self.edge_buffer(frag, name, bid, (min(live), max(live)), "state")
            b.init = "zeros"
            if previous is not None and name.startswith("state:"):
                b.layout, b.tensor = previous.layout, previous.tensor
            if previous is not None and previous != b:
                raise ValueError(f"{bid}: shared workspace bindings disagree")
            bound[name] = bid
            if name.startswith("context:"):
                self.runtime_workspace[name] = bid
            self.uses_symm |= space == "symm"
        return bound

    def fused_push(self, tr: Transfer, p, sb, stask, lib=False):
        """reduce-scatter absorbed into the producer GEMM: the producer's task becomes a template GEMM with
        per-row-block progress counters (peers' blocks first); on the comm stream each foreign block waits for
        its counter, is CE-copied into the owner's receive buffer and signals the owner's flag; the owner
        adds its own block and the received ones once its flags are set."""
        g = self.g
        W = g.mesh.world
        if p.kind != "reduce_scatter" or axis_dim(g, tr.tensor, p.axis) != 0 or p.dist != "block":
            raise RuntimeError(f"push realization needs a leading-axis block reduce-scatter: {tr.rs.describe()}")
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        ptask = next((t for t in self.tasks if t.id == stask), None)
        gen_prod = ptask is not None and ptask.kind == "kernel" and ptask.args.get("spec", {}).get("kind") == "general" and \
            ptask.args["spec"].get("dst_modes", {}).get(tr.tensor) == "progress"
        if not gen_prod:
            if ptask is None or ptask.kind != "op":
                raise RuntimeError(f"push realization needs a plain GEMM producer task ({stask})")
            op = g.op_by_name(ptask.args["op"])
            leaf = self.op_frags.get(op.name)
            selected_push = leaf is not None and (
                leaf.steps is not None and leaf.steps.source == "scatter" if lib else leaf.body.impl == "tgemm_push")
            if not selected_push:
                from autokernel.runtime.dispatch import _saved_library_op
                from autokernel.search.caps import gemm_natural
                op = _saved_library_op(g, op, leaf)
                if not gemm_natural(g, op):
                    raise RuntimeError(f"{op.name}: push realization needs a GEMM producer in natural [M, K] x [K, N] form")
        src = self.bufs[sb]
        pseg = ptask.seg
        from dataclasses import replace
        from autokernel.mesh.frag import KernelContract, _template_gemm, edge_program, frag_to_json, op_frag
        kernel = None
        if gen_prod:
            from autokernel.codegen.general import progress_contract
            generated_contract = progress_contract(ptask.args["spec"], tr.tensor)
        elif not lib:
            kernel = self.op_frags.get(op.name)
            if kernel is None:
                from autokernel.price.machine import load
                machine, _ = load()
                til = effective_tiling(g, self.asg, op)
                kernel = op_frag(g, (op.name,), {op.name: til}, {tr.tensor: "push"},
                                 _template_gemm(g, op, til, machine, push=True))
            if kernel.body.impl != "tgemm_push" or kernel.outs[0].layout != tr.src:
                raise ValueError(f"{op.name}: counting template differs from the selected producer edge")
        edge = tr.frag
        if edge is None:
            if gen_prod:
                contract = generated_contract
            elif kernel is not None:
                contract = KernelContract(**dict(kernel.body.contract))
            else:
                contract = KernelContract("lib" if lib else "tmpl", g.tensors[tr.tensor].axes,
                                          "rows" if lib else "progress", 1 if lib else 128, 1 if lib else 256)
            edge = edge_program(g, tr.tensor, tr.src, tr.dst, tr.real, tr.real.chunks, contract)
            edge = replace(edge, key=(tr.tensor, tr.phase, *edge.key[2:5], pseg, c0, c1),
                           place=xfer_place(pseg, c0, c1, tr.real, [g.op_by_name(n).phase for n in self.seq]))
        desc = dict(edge.body.args)
        if tuple(src.shape) != desc["source_shape"] or src.dtype != dict(edge.env)["dtype"] or src.alias:
            raise ValueError(f"{tr.tensor}: push source differs from its constructed port")
        if gen_prod and desc["progress_rows"] * W != generated_contract.shape[0]:
            raise ValueError(f"{tr.tensor}: push row blocks differ from the generated progress hook")
        block_rows = desc["block_rows"]
        chunks = desc["chunks"]
        program = edge.steps
        if (program is None or program.source != "scatter" or program.chunks != chunks or len(program.steps) != W
                or any(len(row) != W * chunks
                       or any(len(step.deliver) != 1 or any(not p.region or p.mover != "ce" or not p.event
                                                           or p.event[0] != "flags" or p.slot is None for p in step.deliver)
                              for step in row[:(W - 1) * chunks])
                       for row in program.steps.values())):
            if self.require_fragments:
                raise Illegal(f"{tr.tensor}: selected producer delivery has no complete copy program")
            from autokernel.mesh.steps import scatter_program
            edge = replace(edge, steps=scatter_program(g, desc["transfer"], chunks, block_rows))
        saved_edge = frag_to_json(edge)
        binding = dict(program="scatter", frag=saved_edge)
        prog = f"P:{tr.tensor}@{tr.dst}#{c0}:prog"
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        recv = f"R:{tr.tensor}@{tr.dst}#{c0}"
        self.edge_buffer(edge, "recv", recv, (pseg, c1), "staging")
        if not lib:
            self.edge_buffer(edge, "progress", prog, (pseg, c1), "flags")
        self.edge_buffer(edge, "flags", fl, (pseg, c1), "flags")
        self.touch(sb, c1)
        last = None
        if gen_prod:
            ptask.args.setdefault("progress", {})[tr.tensor] = prog
        elif lib and desc["step_exec"]:
            # the program as one task (runtime/step_exec.py): the producer runs the peers' row-chunk GEMMs, pushes each
            # chunk from its side stream, then accumulates its own block onto what arrived
            c = desc["chunks"]
            out = f"X:{tr.tensor}@{tr.dst}#{c0}"             # the reduced block = slot 0 of the receive buffer
            self.edge_buffer(edge, "output", out, (c0, c1), "staging", alias=(recv, *desc["output_alias"][1:]))
            base = ptask.calib_key.split(":", 1)[1]
            from autokernel.mesh.frag import _step_work
            work = self.op_frags.get(op.name)
            if work is None or work.steps is None:
                if self.require_fragments:
                    raise Illegal(f"{op.name}: selected producer delivery is missing its work program")
                til = effective_tiling(g, self.asg, op)
                work = _step_work(g, work or op_frag(g, (op.name,), {op.name: til}, {}), edge)
            ptask.kind = "steps"
            ptask.args = dict(ptask.args, program="scatter", src=sb, recv=recv, flags=fl, chunks=c, block_rows=block_rows,
                             edge=saved_edge, frag=frag_to_json(work))
            ptask.calib_key = f"steps:scatter:{base}"
            self.holders[tr.port] = (out, ptask.id, c0, tr.phase)
            self.symm_written = True
            self.uses_symm = True
            return self.holders[tr.port]
        elif lib and desc["chunks"] > 1:
            # stream-level variant, chunked: the producer runs as W*c library GEMM calls on row chunks, peers'
            # blocks first; each foreign chunk's completion event releases its CE push + flag; the own block's
            # chunks accumulate onto the received block (cuBLAS beta=1 epilogue) once their flags are set, so
            # the reduction costs no extra pass and the pushes overlap the own-block GEMMs.  (One chunk would
            # serialise push and own GEMM: that case keeps the overlapped own GEMM + add pass below.)
            c = desc["chunks"]
            rows_c = desc["rows_per_chunk"]
            n_ = ptask.args["op"]
            base = ptask.calib_key.split(":", 1)[1]
            foreign = []
            for step in edge.steps.steps[0][:(W - 1) * c]:
                slot, ci = divmod(step.s, c)
                a2 = dict(ptask.args)
                a2["row_chunk"] = dict(who="peer", slot=slot, ci=ci, rows=step.rows, block_rows=block_rows)
                fid = f"O:{n_}#p{slot}_{ci}"
                self.tasks.append(Task(fid, "op_chunk", pseg, pseg, "sm", list(ptask.deps), a2, calib_key=f"plib:{base}"))
                foreign.append(fid)
                tid = f"T:{recv}:push{slot}_{ci}"
                self.tasks.append(Task(tid, "steps", pseg, pseg, "comm", [fid] + ([last] if last else []),
                                       dict(binding, src=sb, peer_slot=step.s, recv=recv, flags=fl),
                                       calib_key=f"push:ce:{tr.tensor}"))
                last = tid
            out = f"X:{tr.tensor}@{tr.dst}#{c0}"             # the reduced block = slot 0 of the receive buffer
            self.edge_buffer(edge, "output", out, (c0, c1), "staging", alias=(recv, *desc["output_alias"][1:]))
            own_last = None
            for ci in range(c):
                wid = f"T:{out}:wait{ci}"
                self.tasks.append(Task(wid, "steps", pseg, pseg, "sm", [], dict(binding, flags=fl, ci=ci),
                                       calib_key="wait_flags", after=list(foreign)))
                if ci == 0:
                    t_own = ptask                               # the own block's first chunk keeps the producer's id
                    t_own.kind = "op_chunk"
                else:
                    t_own = Task(f"O:{n_}#o{ci}", "op_chunk", pseg, pseg, "sm", list(ptask.deps), dict(ptask.args))
                    self.tasks.append(t_own)
                t_own.args = dict(t_own.args)
                t_own.args["row_chunk"] = dict(who="own", slot=0, ci=ci, rows=rows_c, block_rows=block_rows)
                t_own.args["acc"] = dict(recv=recv, block_rows=block_rows)
                t_own.deps = sorted(set(list(t_own.deps) + [wid]))
                if ci == c - 1:
                    t_own.deps.append(last)
                t_own.after = list(t_own.after) + foreign
                t_own.calib_key = f"plib:{base}"
                own_last = t_own.id
            # the outgoing pushes (comm stream) read the source: it may be reused only after the last one completed
            self.tasks.append(Task(f"T:{out}:reset", "flag_reset", c1, c1, "sm", sorted({own_last, last}), dict(flags=fl),
                                   calib_key="flag_reset"))
            self.holders[tr.port] = (out, own_last, c0, tr.phase)
            ptask.args["edge"] = saved_edge
            self.symm_written = True
            self.uses_symm = True
            return self.holders[tr.port]
        elif lib:
            # one chunk per block: peers' blocks first (library GEMM), CE push + flag per block, the own block's
            # GEMM overlaps the pushes, then the owner adds the received block(s)
            n_ = ptask.args["op"]
            base = ptask.calib_key.split(":", 1)[1]
            foreign = []
            for slot in range(W - 1):
                a2 = dict(ptask.args)
                a2["row_chunk"] = dict(who="peer", slot=slot, ci=0, rows=block_rows, block_rows=block_rows)
                fid = f"O:{n_}#p{slot}"
                self.tasks.append(Task(fid, "op_chunk", pseg, pseg, "sm", list(ptask.deps), a2, calib_key=f"plib:{base}"))
                foreign.append(fid)
                tid = f"T:{recv}:push{slot}"
                self.tasks.append(Task(tid, "steps", pseg, pseg, "comm", [fid] + ([last] if last else []),
                                       dict(binding, src=sb, peer_slot=slot, recv=recv, flags=fl),
                                       calib_key=f"push:ce:{tr.tensor}"))
                last = tid
            ptask.kind = "op_chunk"                                     # the own block keeps the producer's id
            ptask.args["row_chunk"] = dict(who="own", slot=0, ci=0, rows=block_rows, block_rows=block_rows)
            ptask.after = list(ptask.after) + foreign
            ptask.calib_key = f"plib:{base}"
        else:
            # the producer becomes a counting template GEMM, peers' row-blocks first
            call = dict(kernel.body.args)
            if desc["tiles_per_block"] != call["t_per_block"] * -(-call["N"] // call["cfg"][1]):
                raise ValueError(f"{op.name}: edge progress counter differs from the constructed template")
            ptask.kind = "tgemm_push"
            ptask.args["frag"] = frag_to_json(kernel)
            ptask.args["tgemm_push"] = dict(prog=prog, block_rows=block_rows, out=sb)
            ptask.calib_key = f"tgemm_push:{ptask.calib_key.split(':', 1)[1]}"
        out = f"X:{tr.tensor}@{tr.dst}#{c0}"
        self.edge_buffer(edge, "output", out, (c0, c1), "staging")
        ptask.args["edge"] = saved_edge
        wid = f"T:{out}:wait"
        aid = f"T:{out}:add"
        # The delivered shard completes the producer edge, including its outgoing sends. A following peer-wait
        # kernel can occupy every SM and otherwise starve the sends needed for peers to reach that kernel.
        if not lib:
            for step in edge.steps.steps[0]:
                if not step.deliver:
                    continue
                tid = f"T:{recv}:push{step.s}"
                self.tasks.append(Task(tid, "steps", pseg, pseg, "comm", [last] if last else [],
                                       dict(binding, src=sb, prog=prog, recv=recv, flags=fl, peer_slot=step.s),
                                       calib_key=f"push:ce:{tr.tensor}", after=[stask]))
                last = tid
        self.tasks.append(Task(wid, "steps", c0, c0, "sm", [stask], dict(binding, flags=fl), calib_key="wait_flags"))
        self.tasks.append(Task(aid, "steps", c0, c0, "sm", [wid, last], dict(binding, src=sb, recv=recv, out=out),
                               calib_key=f"rs_add:{tr.tensor}"))
        # the outgoing pushes (comm stream) read the source block, whose memory the allocator may hand to a later
        # buffer after its last segment c1: the sm stream passes c1 only once the last push has completed
        self.tasks.append(Task(f"T:{out}:reset", "flag_reset", c1, c1, "sm", sorted({aid, last} - {None}),
                               (dict(flags=fl) if (lib and not gen_prod) else dict(flags=fl, prog=prog)), calib_key="flag_reset"))
        self.holders[tr.port] = (out, aid, c0, tr.phase)
        self.symm_written = True
        self.uses_symm = True
        return self.holders[tr.port]

    def _valid(self, h, phase):
        # a holder of a transfer serving both phases (not split: e.g. absorbed into its producer) serves either
        return h[3] in ("all", "mixed") or h[3] == phase

    def producer_edges(self):
        """Finish each emitted producer's selected output edge before exposing its result to consumers."""
        for tr in list(self.pending_pushes):
            native = (tr.tensor, tr.src, "")
            if native not in self.sources:
                continue
            bid, tid, issue, _ = self.transfer(tr)
            self.sources[tr.port] = self.holders[tr.port] = (bid, tid, issue, "all")
            del self.sources[native]
            del self.holders[native]
            self.pending_pushes.remove(tr)
            if tr.tensor in self.g.outputs:
                self.out_buffers[tr.tensor] = bid

    def _saved_inputs(self, key, phase):
        saved = [tr for tr in self.tr_by_dst.get(key, ()) if tr.frag is not None]
        exact = [tr for tr in saved if tr.phase == phase]
        shared = [tr for tr in saved if tr.phase == "mixed"]
        return exact or shared or [tr for tr in saved if phase == "bwd" and tr.phase == "fwd" and tr.keep]

    def _absorbed_edge(self, port, phase):
        if port[2]:
            saved = self._saved_inputs(port, phase)
            if saved:
                from autokernel.mesh.frag import frag_to_json
                return frag_to_json(saved[0].frag)
        return None

    def _holder_for_base(self, t, lay, seg, phase, mode=""):
        """(buffer id, task id, view spec) giving tensor t in layout lay at segment seg of an op in `phase`"""
        key = (t, lay, mode)
        frozen = self._saved_inputs(key, phase)
        if frozen and not frozen[0].identity:
            place = frozen[0].frag.place
            if seg < place.seg:
                raise Illegal(f"selected transfer {t}@{lay} lands at segment {place.seg}, after its read at {seg} ({phase})")
            if seg not in place.live:
                raise RuntimeError(f"selected transfer {t}@{lay} does not cover segment {seg} ({phase})")
        if frozen and frozen[0].frag.digest in self.bound_transfers:
            bid, tid, _, _ = self.bound_transfers[frozen[0].frag.digest]
            return bid, tid, {}
        if frozen:
            tr, = frozen
            if not tr.identity:
                bid, tid, _, _ = self.transfer(tr)
                return bid, tid, {}
            source = (tr.src.tensor, tr.src, "")
            # a view of another need's materialization; onto its own layout (a linked part's view of a pushed
            # delivery) that materialization is the registered source, not this need again
            if dict(tr.frag.body.args).get("via_need") and source != key:
                bid, tid, view = self.holder_for(tr.src.tensor, tr.src, seg, tr.phase)
            else:
                held = self.sources.get(source)
                if held is None or held[2] > seg or not self._valid(held, phase):
                    raise Illegal(f"selected source {tr.src.tensor}@{tr.src} missing at segment {seg} ({phase})")
                bid, tid, _, _ = held
                view = {}
            for stat in tr.frag.ins[1:]:
                held = self.sources.get((stat.tensor, stat.layout, ""))
                if held is None or held[2] > seg or not self._valid(held, phase):
                    raise Illegal(f"{t}: selected output statistic {stat.tensor}@{stat.layout} is unavailable")
                self.touch(held[0], seg)
            if tr.src != lay:
                from autokernel.search.export import layout_to_json
                if "views" in dict(tr.frag.body.args):
                    from autokernel.mesh.frag import frag_to_json
                    return bid, tid, dict(source=view, frag=frag_to_json(tr.frag),
                                          workspace=self.workspaces(tr.frag, f"V:{tr.tensor}@{tr.dst}#{tr.frag.place.seg}"))
                if self.require_fragments and (tr.rs.pattern == "slice" or tr.rs.embed):
                    raise Illegal(f"{t}: selected view is missing its region binding")
                view = dict(view)
                if tr.rs.pattern == "slice":
                    origin = view["region"][0] if "region" in view else layout_to_json(tr.src)
                    view["region"] = [origin, layout_to_json(tr.dst)]
                if tr.rs.embed:
                    view["embed_dims"] = list(dict.fromkeys((*view.get("embed_dims", ()), *tr.rs.embed)))
            return bid, tid, view
        if key in self.holders and self.holders[key][2] <= seg and self._valid(self.holders[key], phase):
            bid, tid, _, _ = self.holders[key]
            return bid, tid, {}
        if self.constructed:
            raise Illegal(f"{t}@{lay}: no saved binding for segment {seg} ({phase})")
        # free views of an existing holder
        for (tt, hl, hm), (bid, tid, avail, ph) in list(self.holders.items()):
            if mode or hm or tt != t or avail > seg or not (ph == "all" or ph == phase):
                continue
            from autokernel.mesh.transfer import derive_transfer
            from autokernel.search.export import layout_to_json
            try:
                T = derive_transfer(self.g, t, hl, lay)
            except Illegal:
                continue
            if T.pattern == "identity" and not T.embed:
                return bid, tid, {}
            if T.identity:
                view = {}
                if T.pattern == "slice":
                    view["region"] = [layout_to_json(hl), layout_to_json(lay)]
                if T.embed:
                    view["embed_dims"] = list(T.embed)
                return bid, tid, view
        cands = [tr for tr in self.tr_by_dst.get(key, []) if min(tr.c_segs) <= seg <= max(tr.c_segs)
                 and tr.phase in (phase, "mixed")]
        if not cands:
            raise RuntimeError(f"no transfer makes {t} available as {lay} at segment {seg} ({phase})")
        tr = cands[0]
        if tr.identity and not tr.mode:
            # a free view of another transfer's result (hop): make that transfer first
            if (t, tr.src, "") not in self.holders or not self._valid(self.holders[(t, tr.src, "")], phase):
                hop = [x for x in self.tr_by_dst.get((t, tr.src, ""), []) if x.phase in (phase, "mixed")]
                if not hop:
                    raise RuntimeError(f"hop source {t}@{tr.src} has no transfer")
                self.transfer(hop[0])
            return self.holder_for(t, lay, seg, phase, mode)
        bid, tid, _, _ = self.transfer(tr)
        return bid, tid, {}

    def _walk(self):
        """the per-op walk in segment order: op tasks, transfers, buffers, checks"""
        from autokernel.runtime.dispatch import _saved_library_op

        g, asg = self.g, self.asg
        updated = {o.inputs[0] for o in g.ops if o.phase == "opt"}
        rank = {w: i for i, w in enumerate(g.params)}         # graph order: a saved plan's key order does not matter
        for w, lay in sorted(asg.resident.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0])):
            self.buf(f"P:{w}", w, lay, 0, self.S - 1, "param", f"param:{w}")
            self.sources[(w, lay, "")] = self.holders[(w, lay, "")] = (f"P:{w}", None, 0, "all")
            if w not in updated:
                continue                       # not updated by this step (inference weights, KV caches): no optimizer state
            # optimizer state in the resident layout: fp32 master + Adam m, v (schedule.MEM_MODEL master/opt)
            optimizer = next(o for o in g.ops if o.phase == "opt" and o.inputs[0] == w)
            frag = self.op_frags.get(optimizer.name)
            for st in ("master", "m", "v"):
                name, bid = f"state:{st}", f"S:{w}:{st}"
                if frag is not None and any(b.name == name for b in frag.buffers):
                    b = self.edge_buffer(frag, name, bid, (0, self.S - 1), "state")
                    b.init = "zeros"
                else:
                    b = self.buf(bid, w, lay, 0, self.S - 1, "state", "zeros")
                    b.dtype = "fp32"
        for t in g.inputs:
            lay = asg.input_layouts[t]
            self.buf(f"I:{t}", t, lay, 0, self.S - 1, "input", f"input:{t}")
            self.sources[(t, lay, "")] = self.holders[(t, lay, "")] = (f"I:{t}", None, 0, "all")
        for s, n in enumerate(self.seq):
            self.producer_edges()
            op = g.op_by_name(n)
            if n in asg.folded:
                continue                                   # absorbed into its consumer's kernel
            til = self._walk_tiling(g, asg, op)
            modes = (asg.modes or {}).get(n, {})
            frag = self.op_frags.get(n)
            if frag is not None:
                modes = {p.tensor: p.mode for p in frag.ins if p.mode != "mat"}
            elif self.constructed:
                raise Illegal(f"{n}: missing saved operation fragment")
            pushed = any(tr.producer == n for tr in self.pending_pushes)
            if frag is not None and pushed and frag.body.impl != "tgemm_push" \
                    and not (frag.steps is not None and frag.steps.source == "scatter"):
                raise ValueError(f"{n}: an ordinary library fragment cannot also own a pushed edge")
            if frag is None and not til.mesh_serial and not modes and not pushed:
                from autokernel.mesh.frag import op_frag
                frag = op_frag(g, (n,), {n: til}, {})
            if frag is None and til.mesh_serial:
                from autokernel.mesh.frag import serial_frag
                from autokernel.mesh.steps import StepReal
                sr = asg.step_real.get(n)
                frag = serial_frag(g, op, til, StepReal(sr.route, sr.merge_site) if sr else StepReal(),
                                   getattr(sr, "mover", "nccl") if sr else "nccl")
            if frag is not None and frag.place.seg != s:
                raise ValueError(f"{n}: constructed library fragment has a different segment")
            op = _saved_library_op(g, op, frag)
            inputs = ({p.tensor: p.layout for p in frag.ins} if frag is not None else
                      {t: layout_of(g, t, til, "in") for t in op.inputs})
            outputs = {p.tensor: p.layout for p in frag.outs} if frag is not None else {}
            shapes = {t: (shp, dt) for t, shp, dt in dict(frag.body.args)["outputs"]} if frag is not None else {}
            ins, views, deps, input_edges = {}, {}, [], {}
            for t, lay in inputs.items():
                mode = modes.get(t, "")
                bid, tid, view = self.holder_for(t, lay, s, op.phase, mode)
                edge = self._absorbed_edge((t, lay, mode), op.phase)
                if edge is not None:
                    input_edges[t] = edge
                ins[t] = bid
                if view:
                    views[t] = view
                if tid:
                    deps.append(tid)
                self.touch(bid, s)
            outs = {}
            for o in op.outputs:
                lay = outputs[o] if frag is not None else produced_layout(g, asg, op, o)
                if op.phase == "opt":
                    outs[o] = f"P:{op.inputs[0]}"                  # in-place parameter update
                    continue
                bid = f"B:{o}"
                role = "grad" if g.tensors[o].role == "grad" else "act"
                if frag is None:
                    self.buf(bid, o, lay, s, s, role)
                else:
                    shp, dt = shapes[o]
                    self.bufs[bid] = Buffer(bid, shp, DT[dt], (s, s), role, layout=str(lay), tensor=o)
                outs[o] = bid
                self.sources[(o, lay, "")] = self.holders[(o, lay, "")] = (bid, f"O:{n}", s, "all")
            args = dict(op=n, ins=ins, outs=outs, views=views)
            if input_edges:
                args["input_edges"] = input_edges
            if frag is not None:
                from autokernel.mesh.frag import frag_to_json
                args["frag"] = frag_to_json(frag)
            if frag is not None and dict(frag.body.args).get("allocations"):
                args["workspace"] = self.workspaces(frag, f"O:{n}")
            if attention_leaf(op) and (frag is None or
                    not {"cp_ranges", "regions"}.intersection(dict(frag.body.args))):
                # Older attention fragments use operand layouts to recover context-parallel rows.
                from autokernel.search.export import layout_to_json
                args["lays"] = {t: str(lay) for t, lay in inputs.items()}
                args["lays_json"] = {t: layout_to_json(lay) for t, lay in inputs.items()}
            if op.phase == "opt":
                w = op.inputs[0]
                args["states"] = {st: f"S:{w}:{st}" for st in ("master", "m", "v")}
            if til.mesh_serial:
                # The selected serial program shares the host scheduler with row and ordinary transfer programs.
                from autokernel.search.export import tiling_to_json
                from autokernel.mesh.frag import frag_to_json
                from autokernel.mesh.ledger import serial_scratch
                desc = dict(frag.body.args)
                sr = desc["step_real"]
                args.update(tiling=tiling_to_json(til),
                            step_real=dict(route=sr.route, merge_site=sr.merge_site, mover=desc["mover"]),
                            frag=frag_to_json(frag))
                for space, size in serial_scratch(frag).items():
                    if not size:
                        continue
                    name = f"serial:{space}"
                    bid = f"WS:{name}"
                    if bid not in self.bufs or self.bufs[bid].nbytes < size:
                        self.bufs[bid] = Buffer(bid, (size // 4,), "int32", (0, self.S - 1), "state", space)
                    args.setdefault("workspace", {})[name] = bid
                sp_ = frag.steps.plan
                if desc["ce"] or desc["ce_push"]:
                    # Selected CE pulls require materialized peer tiles; owner_acc partials use declared symmetric
                    # scratch. Incompatible input bindings must have been excluded by the solver.
                    arrive = sp_.arrive if desc["ce"] else ()
                    if arrive:
                        if any(t in views or self.bufs[ins[t]].alias for t in arrive):
                            raise ValueError(f"{n}: selected CE fetch requires materialized, unaliased peer inputs")
                        for t in arrive:
                            self.bufs[ins[t]].space = "symm"
                        args["ce"] = True
                    if desc["ce_push"]:
                        args["ce_push"] = True
                    if args.get("ce") or args.get("ce_push"):
                        self.uses_symm = self.symm_written = True
                self.tasks.append(Task(f"O:{n}", "steps", s, s, "sm", sorted(set(deps)), args,
                                       calib_key=f"serial:{op.kind}:{til.describe()}:{args['step_real']['route']}"
                                                 f"/{args['step_real']['merge_site']}" + (":ce" if args.get("ce") else ":nccl") + (":push" if args.get("ce_push") else "")))
                continue
            rread_in = [t for t, lay in inputs.items() if ins[t] == self.rread.get((t, lay, modes.get(t, "")), {}).get("own")]
            rowwise = dict(frag.body.args) if frag is not None and frag.body.impl == "trowwise" else None
            if rowwise is not None and rread_in != [rowwise["partial"]]:
                raise Illegal(f"{n}: selected rowwise template is missing its partial edge")
            if rread_in:
                t0 = rread_in[0]
                rd = self.rread[(t0, inputs[t0], modes.get(t0, ""))]
                sync = rd.get("sync", "memop")
                if rowwise is not None:
                    if rowwise["sync"] != sync:
                        raise Illegal(f"{n}: selected peer synchronization differs from the rowwise template")
                elif self.constructed or op.kind != "rowwise" or op.spec.get("fn") != "rmsnorm" or op.inputs[0] != t0:
                    raise Illegal(f"{n}: remote-read partial requires an RMSNorm template")
                extra = rd.get("extra", [])
                args["trowwise"] = dict(own=rd["own"], extra=extra, flags=rd["flags"], sync=sync)
                for e in extra:
                    self.touch(e, s)
                self.tasks.append(Task(f"O:{n}", "trowwise", s, s, "sm", sorted(set(deps)), args,
                                       calib_key=f"trowwise:{til.describe()}:rread:{sync}"))
                continue
            streamed_in = []
            for t in op.inputs:
                key = (t, inputs[t], modes.get(t, ""), ins[t])
                if key in self.streamed:
                    streamed_in.append((t, self.streamed[key]))
            if streamed_in:
                t0, sd = streamed_in[0]
                selected_gather = frag is not None and (frag.body.impl == "tgemm" or
                                                        (frag.steps is not None and frag.steps.source == "gather"))
                bound_rows = op.inputs[0] == t0 and not views.get(t0) and len(streamed_in) == 1
                if selected_gather and not bound_rows:
                    raise Illegal(f"{n}: gathered rows differ from the selected computation binding")
                can_fuse = selected_gather
                if not selected_gather:
                    from autokernel.search.caps import gemm_natural
                    can_fuse = bound_rows and gemm_natural(g, op)
                if sd.get("steps") and not can_fuse:
                    raise RuntimeError(f"{n}: the gathered {t0} is lowered as a steps program but its consumer cannot run it")
                later = bool(sd.get("steps")) and sd["owner"] != n
                if later:
                    deps.append(f"O:{sd['owner']}")          # serialize use of the shared staging allocation
                if can_fuse and sd.get("steps"):
                    # the program as one task (runtime/step_exec.py): copies on its side stream, row-chunk GEMMs here
                    args.update(program="gather", G=sd["stg"], chunks=sd["chunks"], block_rows=sd["block_rows"],
                                static=sd["static"], edge=sd["edge"], barrier_workspace=sd["barrier_workspace"])
                    if sd["source"] is not None:
                        args["src"] = sd["source"]
                    if frag is None or frag.steps is None:
                        if self.constructed:
                            raise Illegal(f"{n}: saved gather is missing its work program")
                        from autokernel.mesh.frag import _step_work, frag_from_json, frag_to_json, op_frag
                        frag = _step_work(g, frag or op_frag(g, (n,), {n: til}, {}), frag_from_json(sd["edge"]))
                        args["frag"] = frag_to_json(frag)
                    # (the gathered input's holder names this very task: no self-dependency)
                    sdeps = sorted(set(d for d in deps + list(sd["deps"]) if d != f"O:{n}"))
                    self.tasks.append(Task(f"O:{n}", "steps", s, s, "sm", sdeps, args,
                                           calib_key=f"steps:gather:{til.describe()}:c{sd['chunks']}"))
                    continue
                if can_fuse and sd.get("lib") and not later:
                    # stream-level fusion with the library GEMM: one call per row chunk, own block first
                    # (no wait), each foreign chunk after its copy's event
                    W = g.mesh.world
                    br, ch = sd["block_rows"], sd["chunks"]
                    rows = br // ch
                    base_deps = [d for d in deps if d != sd["last_task"]] + ([sd["first_task"]] if sd["first_task"] else [])
                    order = [("own", 0, ci) for ci in range(ch)]
                    for slot in range(W - 1):
                        for ci in range(ch):
                            order.append(("peer", slot, ci))
                    for i, (who, slot, ci) in enumerate(order):
                        a2 = dict(args)
                        a2["row_chunk"] = dict(G=sd["stg"], who=who, slot=slot, ci=ci, rows=rows, block_rows=br)
                        dps = list(base_deps)
                        if who == "peer":
                            dps.append(sd["chunk_tasks"][slot * ch + ci])
                        self.tasks.append(Task(f"O:{n}#{i}", "op_chunk", s, s, "sm", sorted(set(dps)), a2,
                                               calib_key=f"slib:{til.describe()}:c{ch}"))
                    continue
                if can_fuse and not later:
                    # depends on the barrier only; the kernel spins on the chunk flags itself
                    deps = [d for d in deps if d != sd["last_task"]] + ([sd["first_task"]] if sd["first_task"] else [])
                    from autokernel.mesh.frag import _template_gemm, frag_to_json, op_frag
                    if frag is None or frag.body.impl != "tgemm":
                        if self.constructed:
                            raise Illegal(f"{n}: saved staged input is missing its template")
                        from autokernel.price.machine import load
                        machine, _ = load()
                        frag = op_frag(g, (n,), {n: til}, {t0: f"stream:{sd['chunks']}"}, _template_gemm(g, op, til, machine))
                    args.update(frag=frag_to_json(frag),
                                tgemm=dict(G=sd["stg"], flags=sd["flags"], chunks=sd["chunks"], block_rows=sd["block_rows"],
                                           cfg=dict(frag.body.args)["cfg"]))
                    self.tasks.append(Task(f"O:{n}", "tgemm", s, s, "sm", sorted(set(deps)), args,
                                           calib_key=f"tgemm:{til.describe()}:c{sd['chunks']}"))
                    continue
                # any other consumer reads the gathered buffer once every chunk has landed (event dependency)
            self.tasks.append(Task(f"O:{n}", "op", s, s, "sm", sorted(set(deps)), args,
                                   calib_key=calib_key(op, til)))
        self.emit_until(self.S)
        self.producer_edges()
        for b in list(self.bufs.values()):
            if b.alias:
                self.touch(b.alias[0], b.live[1])
                self.touch(b.alias[0], b.live[0])
        # graph outputs in their required layouts (a transfer when the producer's layout differs)
        for t, lay in asg.output_layouts.items():
            phase = _output_phase(g, t)
            if phase is None:
                continue
            bid, tid, view = self.holder_for(t, lay, self.S - 1, phase)
            if view:
                raise RuntimeError(f"output {t}: required layout is a view ({view}); materialize it instead")
            self.out_buffers[t] = bid
            self.touch(bid, self.S - 1)
        if self.uses_symm and self.symm_written:
            # steps are separated by a cross-rank barrier: a peer may not overwrite / re-signal buffers of
            # step s+1 before this rank finished reading and resetting them in step s
            self.tasks.append(Task("T:step_end", "barrier", self.S - 1, self.S - 1, "sm", [],
                                   dict(kind="kernel", workspace=self.runtime_workspace, prefix="context:barrier"),
                                   calib_key="barrier:kernel"))
        segs = [dict(idx=i, op=n, phase=g.op_by_name(n).phase) for i, n in enumerate(self.seq)]
        checks = [dict(buffer=self.out_buffers.get(t, f"B:{t}"), tensor=t) for t in g.outputs
                  if self.out_buffers.get(t, f"B:{t}") in self.bufs]
        for w in g.params:
            gt = next((o.inputs[1] for o in g.ops if o.name == f"opt_{w}"), None)
            if gt and f"B:{gt}" in self.bufs:
                checks.append(dict(buffer=f"B:{gt}", tensor=gt))
            if f"{w}_next" in g.tensors and f"P:{w}" in self.bufs:      # the in-place Adam update itself
                checks.append(dict(buffer=f"P:{w}", tensor=f"{w}_next"))
        for c in checks:                           # checked buffers (graph outputs) survive to the end of the step
            self.touch(c["buffer"], self.S - 1)
        from autokernel.mesh.schedule import _checked_statistics, checked_tensors
        produced = {t: lay for (t, lay, mode) in self.sources if not mode}
        for statistic in _checked_statistics(g, checked_tensors(g), asg.output_layouts, produced):
            self.touch(f"B:{statistic}", self.S - 1)
        return Plan(g.key(), g.mesh.world, segs, list(self.bufs.values()), self.tasks, checks)

    # ---- generated kernels and persistent programs
    def __init__(self, g, asg, require_fragments=False):
        self._init_base(g, asg, require_fragments=require_fragments)
        self.kern = {}
        # Legacy records did not export Cand.seg and recorded every window at its first member.
        # Adapt them without changing the caller's assignment; new records preserve the solver's placement.
        from autokernel.search.windows import window_anchor
        remap = {}
        from autokernel.search.export import layout_to_json
        self.program_frags = {dict(f.body.args)["anchor"]: f for f in asg.frags if f.kind == "op" and f.body.impl == "program"}
        constructed = [f for f in asg.frags if f.kind == "op" and f.body.impl == "gen"]
        constructed += [m for f in self.program_frags.values() for m in dict(f.body.args)["members"]]
        members = {n for f in constructed for n in f.key}
        records = [k for k in (getattr(asg, "kernels", []) or []) if not members.intersection(k["ops"])]
        for f in constructed:
            args = dict(f.body.args)
            records.append(dict(ops=list(f.key), anchor=args["anchor"], seg=f.place.seg,
                                ins={p.tensor: layout_to_json(p.layout) for p in f.ins},
                                outs={p.tensor: layout_to_json(p.layout) for p in f.outs},
                                modes={p.tensor: p.mode for p in (*f.ins, *f.outs) if p.mode != "mat"},
                                spec=args["spec"], frag=f))
        for k in records:
            k = dict(k)
            a = self.seq[k["seg"]] if "seg" in k else window_anchor(g, k["ops"], self.seq)
            if "seg" in k and (a != k["anchor"] or a not in k["ops"]):
                raise ValueError(f"kernel {k['ops']}: inconsistent exported segment {k['seg']} and anchor {k['anchor']}")
            if a != k["anchor"]:
                remap[k["anchor"]] = a
                k["anchor"] = a
            for o in k["ops"]:
                self.kern[o] = k
        self.pos = {n: i for i, n in enumerate(self.seq)}
        # persistent programs: member windows run as one task at the first member's segment
        by_anchor = {k["anchor"]: k for k in self.kern.values()}
        self.progs = {}
        self.at = {a: a for a in by_anchor}               # window anchor -> the anchor its task runs at
        groups = [list(dict(m.body.args)["anchor"] for m in dict(f.body.args)["members"]) for f in self.program_frags.values()]
        selected = {a for members in groups for a in members}
        groups += [members for members in (getattr(asg, "programs", None) or []) if not selected.intersection(members)]
        for members in groups:
            members = [remap.get(a, a) for a in members]
            members = sorted(members, key=lambda a: self.pos[a])
            if any(a not in by_anchor for a in members):
                raise RuntimeError(f"program {members}: a member is not a generated kernel window")
            self.progs[members[0]] = members
            for a in members:
                self.at[a] = members[0]
        for tr in self.trs:                     # consumers inside a window consume at the window's (program's) segment
            if tr.frag is not None:
                continue
            tr.c_segs = [self.pos[self.at[self.kern[c]["anchor"]]] if c in self.kern else s for c, s in zip(tr.consumers, tr.c_segs)]
        self.anchors = sorted(((a, k) for a, k in by_anchor.items() if self.at[a] == a), key=lambda kv: self.pos[kv[0]])
        self.emitted = set()

    def emit_until(self, seg):
        for a, k in self.anchors:
            if a not in self.emitted and self.pos[a] <= seg:
                self.emitted.add(a)
                if a in self.progs:
                    self.program_task(a, self.pos[a])
                else:
                    self.kernel_task(k, self.pos[a])

    def holder_for(self, t, lay, seg, phase, mode=""):
        self.emit_until(seg)
        return self._holder_for_base(t, lay, seg, phase, mode)

    def program_task(self, a0, s):
        """the member windows' kernel tasks, emitted at the program's segment in order (a later member finds an earlier
        member's output holder), merged into one `kernel` task with args.program = the members' args"""
        members = self.progs[a0]
        tid = f"P:{a0}"
        n0 = len(self.tasks)
        by_anchor = {k["anchor"]: k for k in self.kern.values()}
        for a in members:
            self.kernel_task(by_anchor[a], s, task_id=tid)
        ids = {f"K:{a}" for a in members}
        mt = [t for t in self.tasks[n0:] if t.id in ids]
        other = [t for t in self.tasks[n0:] if t.id not in ids]     # tasks a member's input lookup emitted (e.g. a
        del self.tasks[n0:]                                         # transfer of an outside tensor): before the program
        for t in other:
            if tid in t.deps:
                raise RuntimeError(f"program {members}: {t.id} needs a member's output inside the program")
            self.tasks.append(t)
        for t in mt:
            if t.args["modes"] or t.args["staged"] or t.args["rread"] or t.args.get("states") or t.args["spec"].get("kind") != "general":
                raise RuntimeError(f"program {members}: member {t.id} is not a local general-engine kernel")
        produced = {}
        for i, t in enumerate(mt):
            for n, b in t.args["ins"].items():
                if n in produced and (produced[n] != b or n in t.args["views"]):
                    raise RuntimeError(f"program {members}: {n} is read in another layout than its member producer wrote")
            for n, b in t.args["outs"].items():
                produced[n] = b
        deps = sorted({d for t in mt for d in t.deps if d != tid})
        args = dict(program=[t.args for t in mt], members=list(members), ops=[o for t in mt for o in t.args["ops"]])
        frag = self.program_frags.get(a0)
        if frag is not None:
            from autokernel.mesh.frag import frag_to_json
            args["frag"] = frag_to_json(frag)
            args["workspace"] = self.workspaces(frag, tid)
        self.tasks.append(Task(tid, "kernel", s, s, "sm", deps, args, calib_key="gen:program:" + "+".join(members)))

    def kernel_task(self, k, s, task_id=None):
        g = self.g
        frag = k.get("frag")
        spec = k["spec"]
        phase = g.op_by_name(k["anchor"]).phase
        ins, deps, rread, views, staged = {}, [], {}, {}, None
        mc_in, mc_out, peer_folded, peer_rows, input_edges = {}, {}, {}, {}, {}
        staged_flags = {}
        for t, lj in k["ins"].items():
            lay = layout_from_json(t, lj)
            mode = k.get("modes", {}).get(t, "") if frag is not None else (self.asg.modes or {}).get(k["anchor"], {}).get(t, "")
            port = (t, lay, mode)
            bid, tid, view = self._holder_for_base(t, lay, s, phase, mode)
            edge = self._absorbed_edge(port, phase)
            if edge is not None:
                input_edges[t] = edge
            if mode == "peer":
                peer_rows[t] = self.peer_rows[port]
            if str(k.get("modes", {}).get(t, "")).startswith("stream:"):
                sd = self.streamed.get((*port, bid))
                if sd is None or sd.get("lib"):
                    raise RuntimeError(f"kernel {k['anchor']}: staged input {t} has no fused-stream descriptor")
                desc = dict(frag.body.args).get("staged", {}).get(t) if frag is not None else None
                if self.require_fragments and (desc is None or (
                        spec.get("kind") != "general" and not {"t_per_block", "ch_t"}.issubset(desc))):
                    raise Illegal(f"{t}: selected staged consumer is missing its row binding")
                if desc is not None:
                    if (desc["chunks"], desc["block_rows"]) != (sd["chunks"], sd["block_rows"]):
                        raise ValueError(f"{t}: gathered chunks differ from the constructed consumer")
                if spec.get("kind") == "general":
                    input_edges[t] = sd["edge"]
                    staged_flags[f"staged:{spec['inputs'].index(t)}:flags"] = sd["flags"]
                else:
                    staged = dict(t=t, G=sd["stg"], flags=sd["flags"], chunks=sd["chunks"], block_rows=sd["block_rows"])
                    staged.update(desc or {})
                bm = spec.get("BM")
                if desc is None and bm:   # legacy plans construct their row-tile compatibility at assembly
                    G = self.bufs[sd["stg"]]
                    rows = sd["block_rows"] * math.prod(G.shape[1:-1])
                    if rows % (bm * max(1, sd["chunks"])):
                        raise RuntimeError(f"kernel {k['anchor']}: staged input {t}: {rows} rows per owner block are not "
                                           f"whole {bm}-row tiles per chunk ({sd['chunks']} chunks)")
                # the kernel spins on the chunk flags itself: depend on the pre-copy barrier, not on the last copy
                deps = [d for d in deps if d != sd["last_task"]]
                tid = sd["first_task"]
                self.touch(sd["flags"], s)
            if k.get("modes", {}).get(t) == "lamport":
                # the all-reduce is the kernel's own Lamport exchange: it reads its own partial (the transfer's
                # remote-read descriptor only supplies the buffer holding it); slot buffers come from the interpreter
                if self.rread.get(port) is None:
                    raise RuntimeError(f"kernel {k['anchor']}: Lamport input {t} has no absorbed all-reduce")
            if k.get("modes", {}).get(t) in ("mc", "mcrs"):
                md = self.mcast.get(port)
                if md is None:
                    raise RuntimeError(f"kernel {k['anchor']}: multicast input {t} has no absorbed reduction")
                mc_in[t] = dict(flags=md["flags"], block_rows=md["block_rows"])
                self.touch(md["flags"], s)
            if str(k.get("modes", {}).get(t, "")).startswith("rfold:"):
                # an lse-coupled partial merged in this kernel through the peer axis: its buffer and its statistic's are
                # read by every rank (symmetric memory; a barrier before the launch, interp.run_general)
                reduction = self.rread.get(port)
                if reduction is None:
                    raise RuntimeError(f"kernel {k['anchor']}: peer-folded input {t} has no absorbed merge")
                peer_folded[k["modes"][t].split(":", 1)[1]] = reduction.get("stat")
            if k.get("modes", {}).get(t) == "rread":
                rd = self.rread.get(port)
                if rd is None or rd.get("sync") != "kernel":
                    raise RuntimeError(f"kernel {k['anchor']}: remote-read input {t} has no in-kernel-barrier descriptor")
                rread[t] = rd["flags"]
                self.touch(rd["flags"], s)
            if view:
                views[t] = view
            ins[t] = bid
            if tid:
                deps.append(tid)
            self.touch(bid, s)
        for L, binding in peer_folded.items():
            if binding is None:
                self.bufs[ins[L]].space = "symm"
                self.uses_symm = True
            else:
                ins[L], task = binding
                views.pop(L, None)
                if task is not None:
                    deps.append(task)
        outs = {}
        op0 = g.op_by_name(k["anchor"])
        opt_w = op0.inputs[0] if op0.phase == "opt" else None
        for o, lj in k["outs"].items():
            if opt_w is not None:
                outs[o] = f"P:{opt_w}"                 # the optimizer updates the parameter in place (as an `op` task)
                continue
            lay = layout_from_json(o, lj)
            if frag is None and k.get("modes", {}).get(o) == "push":
                # pushed to the row owners by the kernel's progress protocol: the kernel writes the whole partial
                # (the producer's own layout); the reduce-scatter to the entry's row-sharded layout is the fused push
                # transfer (fused_push: progress counters, CE pushes, owner add)
                from autokernel.mesh.schedule import produced_layout
                lay = produced_layout(g, self.asg, g.producer(o), o)
            bid = f"B:{o}"
            role = "grad" if g.tensors[o].role == "grad" else "act"
            if frag is not None:
                _, shape, dtype = next(v for v in dict(frag.body.args)["outputs"] if v[0] == o)
                declared = next(b for b in frag.buffers if b.name == o)
                b = Buffer(bid, shape, DT[dtype], (s, s), role, declared.space, layout=str(lay), tensor=o)
                if b.nbytes != declared.bytes:
                    raise ValueError(f"{o}: generated output differs from its fragment declaration")
                self.bufs[bid] = b
            else:
                b = self.buf(bid, o, lay, s, s, role)
            outs[o] = bid
            self.holders[(o, lay, "")] = (bid, task_id or f"K:{k['anchor']}", s, "all")
            if k.get("modes", {}).get(o) == "mcst":
                # the kernel stores its row block into every rank's copy (multicast); the consumers read the copy after
                # a cross-rank barrier (every rank's block has landed)
                b.space = "symm"
                mc_out[o] = dict(block_rows=b.shape[0] // g.mesh.world)
                self.holders[(o, lay, "")] = (bid, f"T:{bid}:mcbar", s, "all")
            self.sources[(o, lay, "")] = self.holders[(o, lay, "")]
        args = dict(ops=list(k["ops"]), ins=ins, outs=outs, spec=spec, modes=k.get("modes", {}), rread=rread, views=views,
                    staged=staged)
        if peer_rows:
            args["peer_rows"] = peer_rows
        if input_edges:
            args["input_edges"] = input_edges
        if frag is not None:
            from autokernel.mesh.frag import frag_to_json
            args["frag"] = frag_to_json(frag)
            if dict(frag.body.args).get("allocations"):
                args["workspace"] = self.workspaces(frag, f"K:{k['anchor']}")
        if staged_flags:
            args.setdefault("workspace", {}).update(staged_flags)
        if mc_in or mc_out:
            args.update(mc=mc_in, mcst=mc_out)
            self.uses_symm = self.symm_written = True
        if opt_w is not None:
            # optimizer-state pseudo tensors of the generated Adam kernel -> the state buffers (read and written in place);
            # <w>:step -> the interpreter's step counter, incremented before the kernel
            args["states"] = {f"{opt_w}:{st}{sfx}": f"S:{opt_w}:{st}" for st in ("master", "m", "v") for sfx in ("", "_out")}
            args["adam_step"] = opt_w
            for st in ("master", "m", "v"):
                self.touch(f"S:{opt_w}:{st}", s)
        self.tasks.append(Task(f"K:{k['anchor']}", "kernel", s, s, "sm", sorted(set(deps)), args,
                               calib_key=f"gen:{k['spec'].get('kind', 'gemm')}:{'+'.join(k['ops'])}"))
        for o in mc_out:
            self.tasks.append(Task(f"T:{outs[o]}:mcbar", "barrier", s, s, "sm", [f"K:{k['anchor']}"],
                                   dict(kind="kernel", workspace=args.get("workspace", {}), prefix=f"mcbar:{o}"),
                                   calib_key="barrier:kernel"))
        self.producer_edges()

    def transfer(self, tr):
        if tr.frag is not None and tr.frag.digest in self.bound_transfers:
            return self.bound_transfers[tr.frag.digest]
        # a window member producing a transfer source is not a folded-add cluster member: see the source normally
        cur = self.asg.folded
        if tr.producer in self.kern and tr.producer in self.asg.folded:
            self.asg.folded = cur - set(self.kern)
        try:
            result = self._transfer_base(tr)
        finally:
            self.asg.folded = cur
        if tr.frag is not None:
            self.bound_transfers[tr.frag.digest] = result
        return result

    def _walk_tiling(self, g, a, op):
        """effective_tiling of the op the walk visits next (once per non-folded op, in segment order); first emits
        every kernel window anchored at or before its segment"""
        s = self.pos[op.name] if op.name in self.pos else self.seq.index(op.name)
        if s != self._walk_seg:
            self._walk_seg = s
            self.emit_until(s)
        frag = self.op_frags.get(op.name)
        if frag is not None:
            return dict(frag.body.args)["tiling"]
        return effective_tiling(g, a, op)

    def run(self):
        asg = self.asg
        saved = set(asg.folded)
        asg.folded = saved | set(self.kern)
        self._walk_seg = -1
        try:
            plan = self._walk()
        finally:
            asg.folded = saved
        missing = [a for a, _ in self.anchors if a not in self.emitted]
        if missing:
            raise RuntimeError(f"kernel windows never reached by the walk: {missing}")
        return plan


def assemble(g, asg, pred_us=0.0, pred_peak=0.0, meta=None) -> Plan:
    """Instantiate an assignment whose selected computation and transfer fragments are complete (PLAN_redesign 3.6:
    nothing is re-derived; a missing fragment is an error)."""
    pl = Lowering(g, asg, require_fragments=True).run()
    pl.pred_us, pl.pred_peak_bytes, pl.meta = pred_us, pred_peak, meta or {}
    return pl


def lower(g, asg, pred_us=0.0, pred_peak=0.0, meta=None) -> Plan:
    pl = Lowering(g, asg).run()
    pl.pred_us, pl.pred_peak_bytes, pl.meta = pred_us, pred_peak, meta or {}
    return pl


def summary(plan: Plan):
    from autokernel.runtime.alloc import allocate
    offs, arena, peak = allocate(plan.buffers, len(plan.segments))
    transfers = [t for t in plan.tasks if t.kind in ("coll", "xfer", "lam_ag")
                 or (t.kind == "steps" and t.args.get("frag", {}).get("kind") == "xfer"
                     and t.args["frag"]["body"]["impl"] != "edge")]
    return dict(tasks=len(plan.tasks), colls=len(transfers), async_colls=sum(t.stream == "comm" for t in transfers), buffers=len(plan.buffers),
                arena_GB={k: v / 1e9 for k, v in arena.items()}, peak_live_GB={k: v / 1e9 for k, v in peak.items()})
