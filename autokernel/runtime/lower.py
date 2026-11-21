"""Graph + Assignment (+ chosen kernels) -> Plan: the task list the interpreter executes.

Every op becomes one `op` task on the compute stream reading buffers that hold its inputs in the required layouts.  Every
non-identity transfer becomes one `coll` task (blocking: compute stream in the first consumer's segment; async: comm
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
import os

from autokernel.runtime.plan import Buffer, Plan, Task
from autokernel.mesh.ir import Graph, Layout, layout_of
from autokernel.mesh.reshard import reshard
from autokernel.mesh.schedule import Assignment, Transfer, derive_transfers, effective_tiling, order, produced_layout, split_phases
from autokernel.search.export import layout_from_json

DT = {"bf16": "bf16", "fp32": "fp32", "fp16": "fp16", "int32": "int32", "int64": "int64"}


def routing_meta(g: Graph):
    """(token axis, slot axis, capacity rows per unit) of a routed graph, or None"""
    meta = getattr(g, "meta", None) or {}
    if "cap_rows" not in meta:
        return None
    return meta.get("token_axis", "s"), meta.get("topk_axis", "tk"), int(meta["cap_rows"])


def local_shape(g: Graph, t: str, lay: Layout):
    """shape of one unit's tile.  A routed token axis holds (token, slot) pairs as rows: the token axis
    becomes the capacity row count and the slot axis (if the tensor has one) folds into it."""
    rm = routing_meta(g)
    routed = any(st.kind == "S" and st.dist.kind == "routed" for _, st in lay.per_unit)
    shp = []
    for a in g.tensors[t].axes:
        n = g.axes[a].size
        if routed and rm is not None:
            if a == rm[0]:
                shp.append(rm[2])
                continue
            if a == rm[1]:
                continue
        for u, st in lay.per_unit:
            if st.kind == "S" and (st.axis == a or (g.axes[a].parts and g.axes[a].parts[0] == st.axis)):
                n //= g.mesh.size(u)
        shp.append(n)
    return tuple(shp)


def axis_dim(g: Graph, t: str, axis: str):
    for i, a in enumerate(g.tensors[t].axes):
        if a == axis or (g.axes[a].parts and g.axes[a].parts[0] == axis):
            return i
    raise KeyError((t, axis))


def _lead_axis_of(g, t):
    a = g.tensors[t].axes[0]
    return a


STEP_EXEC = os.environ.get("AK_STEP_EXEC") == "1"    # host-engine step programs as one task (runtime/step_exec.py)


class Lowering:
    def _init_base(self, g: Graph, asg: Assignment):
        self.g, self.asg = g, asg
        self.seq = order(g)
        self.S = len(self.seq)
        self.trs = split_phases(g, derive_transfers(g, asg), asg)
        self.bufs: dict[str, Buffer] = {}
        self.tasks: list[Task] = []
        self.holders: dict = {}       # (tensor, Layout, mode) -> (buffer, producing task, available segment, phase)
        self.streamed: dict = {}      # port -> fused stream descriptor (own, stg, flags, chunks, ...)
        self.rread: dict = {}         # port -> fused remote-read descriptor (own partial buffer)
        self.mcast: dict = {}         # port -> multicast reduce-load descriptor (partial buffer, flags)
        self.uses_symm = False
        self.symm_written = False          # some symmetric buffer is rewritten inside the step (WAR across steps)
        self.out_buffers: dict = {}
        self.tr_by_dst: dict = {}
        for tr in self.trs:
            if tr.mode or not tr.identity or any(p.kind in ("slice", "embed") for p in tr.rs.steps):
                self.tr_by_dst.setdefault(tr.port, []).append(tr)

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
        g = self.g
        if len(g.mesh.dims) > 1:
            return self.transfer_nd(tr)
        key = tr.port
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        r = tr.real
        steps = [p for p in tr.rs.steps if p.kind not in ("identity", "slice", "embed")]
        assert len(steps) == 1, tr.rs.describe()
        p = steps[0]
        src_key = (tr.tensor, tr.src, "")
        if r.kind == "fused_consumer:remote_read" and tr.producer in self.asg.folded:
            return self.fused_rread(tr, p, None, None)         # the folded producer's partial input is read instead
        if src_key not in self.holders or not self._valid(self.holders[src_key], tr.phase):
            raise RuntimeError(f"source {tr.tensor}@{tr.src} missing for {tr.rs.describe()} ({tr.phase})")
        sb, stask, s_issue, _ = self.holders[src_key]
        if r.kind.startswith("fused_consumer:stream"):
            return self.fused_stream(tr, p, sb, stask, lib=r.kind.endswith("stream_lib"))
        if r.kind == "fused_consumer:remote_read":
            return self.fused_rread(tr, p, sb, stask)
        if r.kind == "fused_consumer:mc":
            return self.fused_mc(tr, sb, stask)
        if r.kind in ("fused_producer:push", "fused_producer:push_lib"):
            return self.fused_push(tr, p, sb, stask, lib=r.kind.endswith("push_lib"))
        if r.kind == "async":
            issue = (tr.p_seg + 1) if r.deferred else max(0, c0 - max(1, r.depth))
            # never before the source is issued: a prefetch depth is a bound, and the segment numbering of the
            # lowered graph (recompute ops inserted, a periodic stitch) can leave less room than the solve saw
            issue = max(issue, s_issue)
            stream = "comm"
        else:
            issue, stream = c0, "sm"
        bid = f"X:{tr.tensor}@{tr.dst}#{c0}"
        args = dict(prim=p.kind, src=sb, dst=bid, tensor=tr.tensor, unit=p.unit, bytes=tr.rs.describe(),
                    dist=p.dist or "block", dist2=p.dist2 or "block")
        if p.kind in ("all_gather", "reduce_scatter", "permute"):
            args["dim"] = axis_dim(g, tr.tensor, p.axis)
        elif p.kind == "all_to_all":
            args["dim_src"], args["dim_dst"] = axis_dim(g, tr.tensor, p.axis), axis_dim(g, tr.tensor, p.axis2)
        elif p.kind in ("dispatch", "combine"):
            # token rows routed to / back from the experts' owners: the routing index tensor of the consuming
            # grouped einsum, in the same token layout as the tensor, drives both directions
            rm = routing_meta(g)
            if rm is None:
                raise RuntimeError("dispatch / combine need the graph's routing meta (cap_rows)")
            cons = [g.op_by_name(c) for c in tr.consumers if not c.startswith("out:")]
            idx_t = next((o.spec["index"] for o in cons if o.kind == "grouped_einsum"), None)
            if idx_t is None:
                # the combine feeds a plain consumer (e.g. the slot-sum einsum): the index of the producer
                prod = g.op_by_name(tr.producer) if tr.producer in {o.name for o in g.ops} else None
                idx_t = prod.spec.get("index") if prod is not None else None
            if idx_t is None:
                idx_t = next(o.spec["index"] for o in g.ops if o.kind == "grouped_einsum")
            tok_lay = tr.src if p.kind == "dispatch" else tr.dst            # the S(s) side
            idx_lay = Layout(idx_t, "mesh", tuple((u, st) for u, st in tok_lay.per_unit))
            if tr.tensor != idx_t:
                ib, itask, _ = self.holder_for(idx_t, idx_lay, c0, tr.phase)
                self.touch(ib, c1)
                args["idx"] = ib
                if itask:
                    deps_extra = [itask]
                else:
                    deps_extra = []
            else:
                args["idx"] = sb                                               # routing the index itself
                deps_extra = []
            args.update(tk_axis=(axis_dim(g, tr.tensor, rm[1]) if rm[1] in g.tensors[tr.tensor].axes else None),
                        tok_axis=axis_dim(g, tr.tensor, rm[0]), cap_rows=rm[2],
                        experts=g.axes[next(o.spec["expert_axis"] for o in g.ops if o.kind == "grouped_einsum")].size)
        elif p.kind == "local_merge":
            # P(lse | max) -> R or S(axis): every rank's partial gathered and merged (interp.run_task "coll")
            args["merge"] = p.merge
            args["dim"] = axis_dim(g, tr.tensor, p.axis) if p.axis else None
            deps_extra = self._coupled(tr, args, c0) if p.merge == "lse" else []
        elif p.kind != "all_reduce":
            raise NotImplementedError(p.kind)
        self.buf(bid, tr.tensor, tr.dst, issue, c1, "staging")
        self.touch(sb, c0)                         # the source stays alive until the collective has completed
        tid = f"T:{bid}"
        deps = ([stask] if stask else []) + (deps_extra if p.kind in ("dispatch", "combine", "local_merge") else [])
        kind = "coll"
        if r.kind == "lamport_ag":                 # one-shot Lamport all-gather (run_lam_ag): an SM kernel, blocking
            if p.kind != "all_gather" or (p.dist or "block") != "block":
                raise RuntimeError(f"lamport_ag of {tr.rs.describe()}")
            kind = "lam_ag"
        self.tasks.append(Task(tid, kind, c0, issue, stream, sorted(set(deps)), args,
                               calib_key=f"coll:{p.kind}:{tr.tensor}:{r.kind}{r.depth}"))
        kept = (tr.producer, tr.tensor, str(tr.dst)) in self.asg.keep
        self.holders[key] = (bid, tid, issue, "all" if kept else tr.phase)
        return self.holders[key]

    def transfer_nd(self, tr: Transfer):
        """2-D meshes: a block-level transfer (mesh/transfer.py) as one `xfer` task (library collective over its
        subgroup or pieces over it, runtime/xfer.py); the fused realizations keep the 1-D path's lowering, which needs
        their transfer to span every mesh dim (then the combined shard index is the global rank, as on a 1-D mesh)"""
        from autokernel.mesh.reshard import Prim
        from autokernel.mesh.transfer import derive_transfer
        from autokernel.search.export import layout_to_json
        g = self.g
        T = derive_transfer(g, tr.tensor, tr.src, tr.dst)
        key = tr.port
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        r = tr.real
        fused = r.kind.startswith("fused") or r.kind == "lamport_ag"
        p = None
        if fused:
            if set(T.group) != set(g.mesh.names):
                raise NotImplementedError(f"{tr.tensor}: {r.kind} over a subgroup {T.group} (not implemented: fused realizations over a mesh sub-group)")
            ax = next((st.axis for lay in (tr.src, tr.dst) for _, st in lay.per_unit if st.kind == "S"), "")
            p = Prim(T.pattern, "*", ax, dist="block")
        if r.kind == "fused_consumer:remote_read" and tr.producer in self.asg.folded:
            return self.fused_rread(tr, p, None, None)
        src_key = (tr.tensor, tr.src, "")
        if src_key not in self.holders or not self._valid(self.holders[src_key], tr.phase):
            raise RuntimeError(f"source {tr.tensor}@{tr.src} missing for {T.describe()} ({tr.phase})")
        sb, stask, s_issue, _ = self.holders[src_key]
        if r.kind.startswith("fused_consumer:stream"):
            return self.fused_stream(tr, p, sb, stask, lib=r.kind.endswith("stream_lib"))
        if r.kind == "fused_consumer:remote_read":
            return self.fused_rread(tr, p, sb, stask)
        if r.kind == "fused_consumer:mc":
            return self.fused_mc(tr, sb, stask)
        if r.kind in ("fused_producer:push", "fused_producer:push_lib"):
            return self.fused_push(tr, p, sb, stask, lib=r.kind.endswith("push_lib"))
        if r.kind == "async":
            issue = (tr.p_seg + 1) if r.deferred else max(0, c0 - max(1, r.depth))
            # never before the source is issued: a prefetch depth is a bound, and the segment numbering of the
            # lowered graph (recompute ops inserted, a periodic stitch) can leave less room than the solve saw
            issue = max(issue, s_issue)
            stream = "comm"
        else:
            issue, stream = c0, "sm"
        bid = f"X:{tr.tensor}@{tr.dst}#{c0}"
        self.buf(bid, tr.tensor, tr.dst, issue, c1, "staging")
        self.touch(sb, c0)
        tid = f"T:{bid}"
        ldeps = []
        if r.kind == "lamport_ag":
            args = dict(prim="all_gather", src=sb, dst=bid, tensor=tr.tensor, dim=axis_dim(g, tr.tensor, p.axis), dist="block")
            kind = "lam_ag"
        else:
            args = dict(src=sb, dst=bid, tensor=tr.tensor, src_lay=layout_to_json(tr.src), dst_lay=layout_to_json(tr.dst),
                        desc=T.describe())
            kind = "xfer"
            if T.merge == "lse" and T.merge_dims:
                ldeps = self._coupled(tr, args, c0)
        deps = ([stask] if stask else []) + ldeps
        self.tasks.append(Task(tid, kind, c0, issue, stream, sorted(set(deps)), args,
                               calib_key=f"xfer:{T.describe()}:{tr.tensor}:{r.kind}{r.depth}"))
        kept = (tr.producer, tr.tensor, str(tr.dst)) in self.asg.keep
        self.holders[key] = (bid, tid, issue, "all" if kept else tr.phase)
        return self.holders[key]

    def _coupled(self, tr: Transfer, args, c0):
        """an lse partial of a non-statistic (an attention output): its producer's statistic in the same partial layout
        travels with it (mesh/partial.coupled_stat); returns the extra dependencies"""
        from autokernel.mesh.partial import coupled_stat, stat_dims
        L = coupled_stat(self.g, tr.tensor)
        if L is None:
            return []
        lk = (L, Layout(L, tr.src.level, tr.src.per_unit), "")
        if lk not in self.holders or not self._valid(self.holders[lk], tr.phase):
            raise RuntimeError(f"{tr.tensor}: coupled lse merge needs {L}@{tr.src} (not held)")
        lb, ltask, _, _ = self.holders[lk]
        self.touch(lb, c0)
        args["lse_src"], args["lse_pos"] = lb, stat_dims(self.g, tr.tensor, L)
        return [ltask] if ltask else []

    def fused_stream(self, tr: Transfer, p, sb, stask, lib=False):
        """all-gather fused into the consumer kernels: the gathered buffer G lives in symmetric memory; the
        producer writes its own block into G's own slot (the source buffer becomes a view of G); the peers'
        blocks are CE-copied in chunks into their slots (one mem-op flag per chunk); consumer GEMMs read G and
        spin on the flags of foreign blocks; other consumers read G after the last chunk landed."""
        g = self.g
        W = g.mesh.world
        if p.kind != "all_gather" or axis_dim(g, tr.tensor, p.axis) != 0 or p.dist != "block":
            raise RuntimeError(f"fused stream realization needs a leading-axis block all-gather: {tr.rs.describe()}")
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        chunks = max(1, tr.real.chunks)
        src = self.bufs[sb]
        if src.alias:
            raise RuntimeError(f"{sb} already aliased")
        block_rows = src.shape[0]
        if block_rows % chunks:
            raise RuntimeError(f"{block_rows} rows not divisible into {chunks} chunks")
        stg = f"X:{tr.tensor}@{tr.dst}#{c0}:G"
        first = min(src.live[0], c0)
        self.bufs[stg] = Buffer(stg, (W * block_rows,) + tuple(src.shape[1:]), src.dtype, (first, c1), "staging", "symm",
                                "", str(tr.dst), tr.tensor)
        src.alias = (stg, "rank_block", block_rows)
        src.space = "symm"
        self.touch(sb, src.live[1])                 # G lives as long as the aliased source is read
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        self.bufs[fl] = Buffer(fl, ((W - 1) * chunks,), "int32", (c0, c1), "flags", "flags", "zeros", "", tr.tensor)
        self.touch(sb, c1)
        deps = [stask] if stask else []
        # a graph input is never rewritten: the peer's block is always complete and never overwritten, so no
        # cross-rank barrier before the pulls and no step-end barrier for it
        static_src = src.init.startswith("input:")
        rows = block_rows // chunks
        if static_src:
            bar = None
            last = None
        else:
            bar = f"T:{stg}:bar"
            self.tasks.append(Task(bar, "barrier", c0, c0, "comm", deps, dict(kind="kernel"), calib_key="barrier:kernel"))
            last = bar
        for slot in range(W - 1):
            for ci in range(chunks):
                tid = f"T:{stg}:cp{slot}_{ci}"
                self.tasks.append(Task(tid, "ce_chunk", c0, c0, "comm", ([last] if last else list(deps)),
                                       dict(G=stg, peer_slot=slot, row0=ci * rows, rows=rows, block_rows=block_rows,
                                            flags=fl, flag_index=slot * chunks + ci, flag=not lib),
                                       calib_key=f"copy:ce:{tr.tensor}:c{chunks}"))
                last = tid
        cons_ops = [c for c in tr.consumers if not c.startswith("out:")]
        if lib and STEP_EXEC and cons_ops:
            # one `steps` task at the first consumer runs the copies and its row-chunk GEMMs (runtime/step_exec.py): drop
            # the per-chunk copies and the barrier just emitted; later consumers read G after that task
            drop = {t.id for t in self.tasks if t.args.get("G") == stg and t.kind == "ce_chunk"} | ({bar} if bar else set())
            self.tasks = [t for t in self.tasks if t.id not in drop]
            pos = {n: i for i, n in enumerate(self.seq)}
            cons = min(cons_ops, key=lambda c: pos.get(c, 1 << 30))
            self.holders[tr.port] = (stg, f"O:{cons}", c0, tr.phase)
            self.streamed[tr.port] = dict(stg=stg, flags=fl, chunks=chunks, block_rows=block_rows, first_task=None,
                                                       last_task=None, c_last=c1, lib=True, chunk_tasks=[], static=static_src,
                                                       steps=True, deps=deps, owner=cons)
            self.uses_symm = True
            if not static_src:
                self.symm_written = True
            return self.holders[tr.port]
        self.holders[tr.port] = (stg, last, c0, tr.phase)
        chunk_tasks = [t.id for t in self.tasks if t.kind == "ce_chunk" and t.args.get("G") == stg]
        self.streamed[tr.port] = dict(stg=stg, flags=fl, chunks=chunks, block_rows=block_rows,
                                                   first_task=bar, last_task=last, c_last=c1, lib=lib,
                                                   chunk_tasks=chunk_tasks, static=static_src)
        self.uses_symm = True
        if not static_src:
            self.symm_written = True
        if not lib:                                   # the library consumer waits on events, not on flags
            self.tasks.append(Task(f"T:{stg}:reset", "flag_reset", c1, c1, "sm", [], dict(flags=fl), calib_key="flag_reset"))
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
        self.bufs[sb].space = "symm"
        self.touch(sb, c1)
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        sync = tr.real.sync or "kernel"
        if sync == "kernel":
            # the consumer kernel runs its own epoch barrier: flags = [W-1 peer slots | epoch | done counter],
            # live for the whole step (the epoch persists across steps); no stream mem-op, no reset node
            self.bufs[fl] = Buffer(fl, (W + 1,), "int32", (0, self.S - 1), "flags", "flags", "zeros", "", tr.tensor)
            self.holders[tr.port] = (sb, stask, c0, tr.phase)
            self.rread[tr.port] = dict(own=sb, first_task=stask, c_last=c1, extra=extra, flags=fl, sync="kernel")
            self.uses_symm = True
            if stask is not None:
                self.symm_written = True
            return self.holders[tr.port]
        self.bufs[fl] = Buffer(fl, ((W - 1),), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
        sig = f"T:{tr.tensor}@{tr.dst}#{c0}:signal"
        self.tasks.append(Task(sig, "signal_peers", pseg, pseg, "sm", [stask] if stask else [], dict(flags=fl, src=sb),
                               calib_key="signal"))
        self.holders[tr.port] = (sb, sig, c0, tr.phase)
        self.rread[tr.port] = dict(own=sb, first_task=sig, c_last=c1, extra=extra, flags=fl, sync="memop")
        if stask is not None:
            self.symm_written = True
        self.tasks.append(Task(f"T:{fl}:reset", "flag_reset", c1, c1, "sm", [], dict(flags=fl), calib_key="flag_reset"))
        self.uses_symm = True
        return self.holders[tr.port]

    def fused_mc(self, tr: Transfer, sb, stask):
        """an all-reduce (or its reduce-scatter half) absorbed into the consumer kernel by NVLink multicast reduce-loads:
        the partial lives in symmetric memory, whose multicast address covers every rank's copy; the consumer kernel
        runs the in-kernel epoch barrier (every rank's partial of this step is written) before its first load and reads
        all rows (all-reduce) or its own row block (reduce-scatter: the destination layout is row-sharded)"""
        g = self.g
        W = g.mesh.world
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        self.bufs[sb].space = "symm"
        self.touch(sb, c1)
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        self.bufs[fl] = Buffer(fl, (W + 1,), "int32", (0, self.S - 1), "flags", "flags", "zeros", "", tr.tensor)
        rows = 0
        if any(st.kind == "S" for _, st in tr.dst.per_unit):
            rows = local_shape(g, tr.tensor, tr.dst)[0]           # this rank's row block (global rank = block index)
        self.mcast[tr.port] = dict(own=sb, flags=fl, block_rows=rows, first_task=stask)
        self.holders[tr.port] = (sb, stask, c0, tr.phase)
        self.uses_symm = True
        if stask is not None:
            self.symm_written = True
        return self.holders[tr.port]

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
            from autokernel.search.caps import gemm_natural
            if not gemm_natural(g, op):
                raise RuntimeError(f"{op.name}: push realization needs a GEMM producer in natural [M, K] x [K, N] form")
        src = self.bufs[sb]
        rows = src.shape[0]
        block_rows = rows // W
        pseg = ptask.seg
        prog = f"P:{tr.tensor}@{tr.dst}#{c0}:prog"
        fl = f"F:{tr.tensor}@{tr.dst}#{c0}"
        recv = f"R:{tr.tensor}@{tr.dst}#{c0}"
        self.bufs[recv] = Buffer(recv, ((W - 1) * block_rows,) + tuple(src.shape[1:]), src.dtype, (pseg, c1), "staging", "symm",
                                 "", str(tr.dst), tr.tensor)
        self.touch(sb, c1)
        last = None
        if gen_prod:
            # a general-engine kernel (codegen/general.py, output mode "progress") counts its tiles per row block;
            # the same CE pushes / owner add as the counting template GEMM
            from autokernel.codegen.general import tiles_per_block as _tpb
            self.bufs[prog] = Buffer(prog, (W,), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            self.bufs[fl] = Buffer(fl, ((W - 1),), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            sizes = {a: g.axes[a].size for a in g.axes}
            loc = dict(zip(ptask.args["spec"]["storage"][tr.tensor], src.shape))
            sizes.update(loc)
            tpb = _tpb(ptask.args["spec"], tr.tensor, block_rows, sizes)
            ptask.args = dict(ptask.args, progress={tr.tensor: prog}, progress_blk=block_rows)
            for slot in range(W - 1):
                tid = f"T:{recv}:push{slot}"
                self.tasks.append(Task(tid, "push_block", pseg, pseg, "comm", [last] if last else [], after=[stask],
                                       args=dict(src=sb, prog=prog, peer_slot=slot, block_rows=block_rows, recv=recv, flags=fl,
                                                 tiles_per_block=tpb),
                                       calib_key=f"push:ce:{tr.tensor}"))
                last = tid
        elif lib and STEP_EXEC:
            # the program as one task (runtime/step_exec.py): the producer runs the peers' row-chunk GEMMs, pushes each
            # chunk from its side stream, then accumulates its own block onto what arrived
            c = max(1, tr.real.chunks)
            if block_rows % c:
                raise RuntimeError(f"{block_rows} rows not divisible into {c} chunks")
            self.bufs[fl] = Buffer(fl, ((W - 1) * c,), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            out = f"X:{tr.tensor}@{tr.dst}#{c0}"             # the reduced block = slot 0 of the receive buffer
            self.bufs[out] = Buffer(out, (block_rows,) + tuple(src.shape[1:]), src.dtype, (c0, c1), "staging", "symm", "",
                                    str(tr.dst), tr.tensor, alias=(recv, "rows0", block_rows))
            base = ptask.calib_key.split(":", 1)[1]
            ptask.kind = "steps"
            ptask.args = dict(ptask.args, program="scatter", src=sb, recv=recv, flags=fl, chunks=c, block_rows=block_rows)
            ptask.calib_key = f"steps:scatter:{base}"
            self.holders[tr.port] = (out, ptask.id, c0, tr.phase)
            self.symm_written = True
            self.uses_symm = True
            return self.holders[tr.port]
        elif lib and max(1, tr.real.chunks) > 1:
            # stream-level variant, chunked: the producer runs as W*c library GEMM calls on row chunks, peers'
            # blocks first; each foreign chunk's completion event releases its CE push + flag; the own block's
            # chunks accumulate onto the received block (cuBLAS beta=1 epilogue) once their flags are set, so
            # the reduction costs no extra pass and the pushes overlap the own-block GEMMs.  (One chunk would
            # serialise push and own GEMM: that case keeps the overlapped own GEMM + add pass below.)
            c = max(1, tr.real.chunks)
            if block_rows % c:
                raise RuntimeError(f"{block_rows} rows not divisible into {c} chunks")
            rows_c = block_rows // c
            n_ = ptask.args["op"]
            base = ptask.calib_key.split(":", 1)[1]
            self.bufs[fl] = Buffer(fl, ((W - 1) * c,), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            foreign = []
            for slot in range(W - 1):
                for ci in range(c):
                    a2 = dict(ptask.args)
                    a2["row_chunk"] = dict(who="peer", slot=slot, ci=ci, rows=rows_c, block_rows=block_rows)
                    fid = f"O:{n_}#p{slot}_{ci}"
                    self.tasks.append(Task(fid, "op_chunk", pseg, pseg, "sm", list(ptask.deps), a2, calib_key=f"plib:{base}"))
                    foreign.append(fid)
                    tid = f"T:{recv}:push{slot}_{ci}"
                    self.tasks.append(Task(tid, "push_block", pseg, pseg, "comm", [fid] + ([last] if last else []),
                                           args=dict(src=sb, peer_slot=slot, block_rows=block_rows, row0=ci * rows_c, rows=rows_c,
                                                     chunks=c, ci=ci, recv=recv, flags=fl),
                                           calib_key=f"push:ce:{tr.tensor}"))
                    last = tid
            out = f"X:{tr.tensor}@{tr.dst}#{c0}"             # the reduced block = slot 0 of the receive buffer
            self.bufs[out] = Buffer(out, (block_rows,) + tuple(src.shape[1:]), src.dtype, (c0, c1), "staging", "symm", "",
                                    str(tr.dst), tr.tensor, alias=(recv, "rows0", block_rows))
            own_last = None
            for ci in range(c):
                wid = f"T:{out}:wait{ci}"
                self.tasks.append(Task(wid, "wait_flags", pseg, pseg, "sm", [], dict(flags=fl, indices=[s_ * c + ci for s_ in range(W - 1)]),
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
                t_own.after = list(t_own.after) + foreign
                t_own.calib_key = f"plib:{base}"
                own_last = t_own.id
            # the outgoing pushes (comm stream) read the source: it may be reused only after the last one completed
            self.tasks.append(Task(f"T:{out}:reset", "flag_reset", c1, c1, "sm", sorted({own_last, last}), dict(flags=fl),
                                   calib_key="flag_reset"))
            self.holders[tr.port] = (out, own_last, c0, tr.phase)
            self.symm_written = True
            self.uses_symm = True
            return self.holders[tr.port]
        elif lib:
            # one chunk per block: peers' blocks first (library GEMM), CE push + flag per block, the own block's
            # GEMM overlaps the pushes, then the owner adds the received block(s)
            self.bufs[fl] = Buffer(fl, ((W - 1),), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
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
                self.tasks.append(Task(tid, "push_block", pseg, pseg, "comm", [fid] + ([last] if last else []),
                                       args=dict(src=sb, peer_slot=slot, block_rows=block_rows, recv=recv, flags=fl),
                                       calib_key=f"push:ce:{tr.tensor}"))
                last = tid
            ptask.kind = "op_chunk"                                     # the own block keeps the producer's id
            ptask.args["row_chunk"] = dict(who="own", slot=0, ci=0, rows=block_rows, block_rows=block_rows)
            ptask.after = list(ptask.after) + foreign
            ptask.calib_key = f"plib:{base}"
        else:
            self.bufs[prog] = Buffer(prog, (W,), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            self.bufs[fl] = Buffer(fl, ((W - 1),), "int32", (pseg, c1), "flags", "flags", "zeros", "", tr.tensor)
            # the producer becomes a counting template GEMM, peers' row-blocks first
            ptask.kind = "tgemm_push"
            ptask.args["tgemm_push"] = dict(prog=prog, block_rows=block_rows, out=sb)
            ptask.calib_key = f"tgemm_push:{ptask.calib_key.split(':', 1)[1]}"
            ncols = 1
            for d in src.shape[1:]:
                ncols *= d
            tiles_per_block = (block_rows // 128) * ((ncols + 255) // 256)          # template tiles bm128 x bn256
            for slot in range(W - 1):
                tid = f"T:{recv}:push{slot}"
                self.tasks.append(Task(tid, "push_block", pseg, pseg, "comm", [last] if last else [], after=[stask],
                                       args=dict(src=sb, prog=prog, peer_slot=slot, block_rows=block_rows, recv=recv, flags=fl,
                                            tiles_per_block=tiles_per_block),
                                       calib_key=f"push:ce:{tr.tensor}"))
                last = tid
        out = f"X:{tr.tensor}@{tr.dst}#{c0}"
        self.bufs[out] = Buffer(out, (block_rows,) + tuple(src.shape[1:]), src.dtype, (c0, c1), "staging", "local", "", str(tr.dst), tr.tensor)
        wid = f"T:{out}:wait"
        self.tasks.append(Task(wid, "wait_flags", c0, c0, "sm", [stask], dict(flags=fl, n=W - 1), calib_key="wait_flags"))
        aid = f"T:{out}:add"
        self.tasks.append(Task(aid, "rs_add", c0, c0, "sm", [wid], dict(src=sb, recv=recv, out=out, block_rows=block_rows),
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

    def _holder_for_base(self, t, lay, seg, phase, mode=""):
        """(buffer id, task id, view spec) giving tensor t in layout lay at segment seg of an op in `phase`"""
        key = (t, lay, mode)
        if key in self.holders and self.holders[key][2] <= seg and self._valid(self.holders[key], phase):
            bid, tid, _, _ = self.holders[key]
            return bid, tid, {}
        # free views of an existing holder
        for (tt, hl, hm), (bid, tid, avail, ph) in list(self.holders.items()):
            if mode or hm or tt != t or avail > seg or not (ph == "all" or ph == phase):
                continue
            if len(self.g.mesh.dims) > 1:                   # 2-D: views from the block-level transfer
                from autokernel.mesh.transfer import derive_transfer
                from autokernel.search.export import layout_to_json
                try:
                    T = derive_transfer(self.g, t, hl, lay)
                except Exception:  # noqa: BLE001
                    continue
                if T.pattern == "identity" and not T.embed:
                    return bid, tid, {}
                if T.pattern in ("identity", "slice", "embed"):
                    v = {}
                    if T.pattern == "slice":
                        v["region"] = [layout_to_json(hl), layout_to_json(lay)]
                    if T.embed:
                        v["embed_dims"] = list(T.embed)
                    return bid, tid, v
                continue
            try:
                rs = reshard(self.g, hl, lay)
            except Exception:  # noqa: BLE001
                continue
            kinds = {p.kind for p in rs.steps}
            if kinds <= {"identity", "slice"}:
                # (dim, mesh dim, Dist kind): a zigzag slice is the two chunks of the unit, not a contiguous block
                sl = [(axis_dim(self.g, t, p.axis), p.unit, p.dist or "block") for p in rs.steps if p.kind == "slice"]
                return bid, tid, (dict(slice=sl) if sl else {})
            if kinds <= {"identity", "embed"}:
                return bid, tid, dict(embed=True)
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
        g, asg = self.g, self.asg
        updated = {o.inputs[0] for o in g.ops if o.phase == "opt"}
        for w in g.params:
            lay = asg.resident[w]
            self.buf(f"P:{w}", w, lay, 0, self.S - 1, "param", f"param:{w}")
            self.holders[(w, lay, "")] = (f"P:{w}", None, 0, "all")
            if w not in updated:
                continue                       # not updated by this step (inference weights, KV caches): no optimizer state
            # optimizer state in the resident layout: fp32 master + Adam m, v (schedule.MEM_MODEL master/opt)
            for st in ("master", "m", "v"):
                b = self.buf(f"S:{w}:{st}", w, lay, 0, self.S - 1, "state", "zeros")
                b.dtype = "fp32"
        for t in g.inputs:
            lay = asg.input_layouts[t]
            self.buf(f"I:{t}", t, lay, 0, self.S - 1, "input", f"input:{t}")
            self.holders[(t, lay, "")] = (f"I:{t}", None, 0, "all")
        for s, n in enumerate(self.seq):
            op = g.op_by_name(n)
            if n in asg.folded:
                continue                                   # absorbed into its consumer's kernel
            til = self._walk_tiling(g, asg, op)
            modes = (asg.modes or {}).get(n, {})
            ins, views, deps = {}, {}, []
            for t in op.inputs:
                lay = layout_of(g, t, til, "in")
                bid, tid, view = self.holder_for(t, lay, s, op.phase, modes.get(t, ""))
                ins[t] = bid
                if view:
                    views[t] = view
                if tid:
                    deps.append(tid)
                self.touch(bid, s)
            outs = {}
            for o in op.outputs:
                lay = produced_layout(g, asg, op, o)
                if op.phase == "opt":
                    outs[o] = f"P:{op.inputs[0]}"                  # in-place parameter update
                    continue
                bid = f"B:{o}"
                self.buf(bid, o, lay, s, s, "grad" if g.tensors[o].role == "grad" else "act")
                outs[o] = bid
                self.holders[(o, lay, "")] = (bid, f"O:{n}", s, "all")
            args = dict(op=n, ins=ins, outs=outs, views=views)
            if op.kind in ("attention", "attention_bwd"):
                # the leaf needs the operand layouts: a sequence-sharded causal attention with replicated K/V
                # computes its rows' causal pieces against the full keys (context-parallel leaf)
                args["lays"] = {t: str(layout_of(g, t, til, "in")) for t in op.inputs}
                if len(g.mesh.dims) > 1:
                    from autokernel.search.export import layout_to_json
                    args["lays_json"] = {t: layout_to_json(layout_of(g, t, til, "in")) for t in op.inputs}
            if op.phase == "opt":
                w = op.inputs[0]
                args["states"] = {st: f"S:{w}:{st}" for st in ("master", "m", "v")}
            if til.mesh_serial:
                # a mesh-level serial loop (ring / streamed): one task runs its steps, fetching the visiting blocks
                # and delivering rule-3 partials itself (runtime/serial_exec.py)
                from autokernel.search.export import tiling_to_json
                sr = (getattr(asg, "step_real", None) or {}).get(n)
                args.update(tiling=tiling_to_json(til),
                            step_real=dict(route=sr.route if sr else "owner", merge_site=sr.merge_site if sr else "collective",
                                           mover=getattr(sr, "mover", "nccl") if sr else "nccl"))
                if args["step_real"]["mover"] == "ce":
                    # pulls from the owners' tiles (route owner): those holders live in symmetric memory (a view of a
                    # holder or an aliased buffer keeps the nccl mover); owner_acc partials are pushed into the owners'
                    # symmetric slots (runtime/serial_exec.py allocates them)
                    from autokernel.mesh.steps import derive_steps
                    sp_ = derive_steps(g, op, til)
                    arrive = sp_.arrive if args["step_real"]["route"] == "owner" else ()
                    if arrive and all(t not in views and not self.bufs[ins[t]].alias for t in arrive):
                        for t in arrive:
                            self.bufs[ins[t]].space = "symm"
                        args["ce"] = True
                    if args["step_real"]["merge_site"] == "owner_acc" and "partial" in sp_.out_rule.values():
                        args["ce_push"] = True
                    if args.get("ce") or args.get("ce_push"):
                        self.uses_symm = self.symm_written = True
                self.tasks.append(Task(f"O:{n}", "serial", s, s, "sm", sorted(set(deps)), args,
                                       calib_key=f"serial:{op.kind}:{til.describe()}:{args['step_real']['route']}"
                                                 f"/{args['step_real']['merge_site']}" + (":ce" if args.get("ce") else ":nccl") + (":push" if args.get("ce_push") else "")))
                continue
            rread_in = [t for t in op.inputs if ins[t] == self.rread.get((t, layout_of(g, t, til, "in"), modes.get(t, "")), {}).get("own")]
            if rread_in:
                t0 = rread_in[0]
                rd = self.rread[(t0, layout_of(g, t0, til, "in"), modes.get(t0, ""))]
                if op.kind == "rowwise" and op.spec.get("fn") == "rmsnorm" and op.inputs[0] == t0:
                    args.update(trowwise=dict(own=rd["own"], extra=rd.get("extra", []), flags=rd["flags"], sync=rd.get("sync", "memop")))
                    for e in rd.get("extra", []):
                        self.touch(e, s)
                    self.tasks.append(Task(f"O:{n}", "trowwise", s, s, "sm", sorted(set(deps)), args,
                                           calib_key=f"trowwise:{til.describe()}:rread:{rd.get('sync', 'memop')}"))
                    continue
                raise RuntimeError(f"{n}: remote-read partials are only consumed by an rmsnorm kernel")
            streamed_in = [t for t in op.inputs
                           if ins[t] == self.streamed.get((t, layout_of(g, t, til, "in"), modes.get(t, "")), {}).get("stg")]
            if streamed_in:
                t0 = streamed_in[0]
                sd = self.streamed[(t0, layout_of(g, t0, til, "in"), modes.get(t0, ""))]
                from autokernel.search.caps import gemm_natural
                can_fuse = gemm_natural(g, op) and op.inputs[0] == t0 and not views.get(t0) and len(streamed_in) == 1
                if sd.get("steps") and sd["owner"] == n and not can_fuse:
                    raise RuntimeError(f"{n}: the gathered {t0} is lowered as a steps program but its consumer cannot run it")
                later = bool(sd.get("steps")) and sd["owner"] != n
                if later:
                    deps.append(f"O:{sd['owner']}")          # a later consumer: reads the gathered G after the owner's task
                elif can_fuse and sd.get("steps"):
                    # the program as one task (runtime/step_exec.py): copies on its side stream, row-chunk GEMMs here
                    args.update(program="gather", G=sd["stg"], chunks=sd["chunks"], block_rows=sd["block_rows"],
                                static=sd["static"])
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
                    cfg = None
                    try:                                    # tile configuration measured for this exact local GEMM
                        from autokernel.price.leaf import leaf_key, measured
                        cfg = measured().cfg("tgemm|" + leaf_key(g, op, til))
                    except Exception:  # noqa: BLE001
                        cfg = None
                    args.update(tgemm=dict(G=sd["stg"], flags=sd["flags"], chunks=sd["chunks"], block_rows=sd["block_rows"], cfg=cfg))
                    self.tasks.append(Task(f"O:{n}", "tgemm", s, s, "sm", sorted(set(deps)), args,
                                           calib_key=f"tgemm:{til.describe()}:c{sd['chunks']}"))
                    continue
                # any other consumer reads the gathered buffer once every chunk has landed (event dependency)
            self.tasks.append(Task(f"O:{n}", "op", s, s, "sm", sorted(set(deps)), args,
                                   calib_key=f"op:{op.kind}:{til.describe()}"))
        for b in list(self.bufs.values()):
            if b.alias:
                self.touch(b.alias[0], b.live[1])
                self.touch(b.alias[0], b.live[0])
        # graph outputs in their required layouts (a transfer when the producer's layout differs)
        for t, lay in asg.output_layouts.items():
            prod = g.producer(t)
            if prod is None:
                continue
            bid, tid, view = self.holder_for(t, lay, self.S - 1, prod.phase)
            if view:
                raise RuntimeError(f"output {t}: required layout is a view ({view}); materialize it instead")
            self.out_buffers[t] = bid
            self.touch(bid, self.S - 1)
        if self.uses_symm and self.symm_written:
            # steps are separated by a cross-rank barrier: a peer may not overwrite / re-signal buffers of
            # step s+1 before this rank finished reading and resetting them in step s
            self.tasks.append(Task("T:step_end", "barrier", self.S - 1, self.S - 1, "sm", [], dict(kind="kernel"), calib_key="barrier:kernel"))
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
        return Plan(g.key(), g.mesh.world, segs, list(self.bufs.values()), self.tasks, checks)

    # ---- generated kernels and persistent programs
    def __init__(self, g, asg):
        self._init_base(g, asg)
        self.kern = {}
        # Legacy records did not export Cand.seg and recorded every window at its first member.
        # Adapt them without changing the caller's assignment; new records preserve the solver's placement.
        from autokernel.search.windows import window_anchor
        remap = {}
        for k in getattr(asg, "kernels", []) or []:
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
        for members in getattr(asg, "programs", None) or []:
            members = [remap.get(a, a) for a in members]
            members = sorted(members, key=lambda a: self.pos[a])
            if any(a not in by_anchor for a in members):
                raise RuntimeError(f"program {members}: a member is not a generated kernel window")
            self.progs[members[0]] = members
            for a in members:
                self.at[a] = members[0]
        for tr in self.trs:                     # consumers inside a window consume at the window's (program's) segment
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
        self.tasks.append(Task(tid, "kernel", s, s, "sm", deps, dict(program=[t.args for t in mt], members=list(members),
                                                                     ops=[o for t in mt for o in t.args["ops"]]),
                               calib_key="gen:program:" + "+".join(members)))

    def kernel_task(self, k, s, task_id=None):
        g = self.g
        phase = g.op_by_name(k["anchor"]).phase
        ins, deps, rread, views, staged = {}, [], {}, {}, None
        mc_in, mc_out, peer_folded = {}, {}, []
        for t, lj in k["ins"].items():
            lay = layout_from_json(t, lj)
            mode = (self.asg.modes or {}).get(k["anchor"], {}).get(t, "")
            port = (t, lay, mode)
            bid, tid, view = self._holder_for_base(t, lay, s, phase, mode)
            if str(k.get("modes", {}).get(t, "")).startswith("stream:"):
                sd = self.streamed.get(port)
                if sd is None or sd.get("lib"):
                    raise RuntimeError(f"kernel {k['anchor']}: staged input {t} has no fused-stream descriptor")
                staged = dict(t=t, G=sd["stg"], flags=sd["flags"], chunks=sd["chunks"], block_rows=sd["block_rows"])
                bm = (k.get("spec") or {}).get("BM")
                if bm:                   # the kernel waits per M tile on its owner block's chunk flags (interp._staged_tpb)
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
                if self.rread.get(port) is None:
                    raise RuntimeError(f"kernel {k['anchor']}: peer-folded input {t} has no absorbed merge")
                peer_folded.append(k["modes"][t].split(":", 1)[1])
            if k.get("modes", {}).get(t) == "rread":
                rd = self.rread.get(port)
                if rd is None or rd.get("sync") != "kernel":
                    raise RuntimeError(f"kernel {k['anchor']}: remote-read input {t} has no in-kernel-barrier descriptor")
                rread[t] = rd["flags"]
                self.touch(rd["flags"], s)
            if view:
                # a leading-dim slice (contiguous rows) or a zero embed; a slice of another dim is materialized by
                # the interpreter (per-task contiguous copy) -- the producer kept a larger layout
                views[t] = view
            ins[t] = bid
            if tid:
                deps.append(tid)
            self.touch(bid, s)
        for L in peer_folded:
            self.bufs[ins[L]].space = "symm"
            self.uses_symm = True
        outs = {}
        op0 = g.op_by_name(k["anchor"])
        opt_w = op0.inputs[0] if op0.phase == "opt" else None
        for o, lj in k["outs"].items():
            if opt_w is not None:
                outs[o] = f"P:{opt_w}"                 # the optimizer updates the parameter in place (as an `op` task)
                continue
            lay = layout_from_json(o, lj)
            if k.get("modes", {}).get(o) == "push":
                # pushed to the row owners by the kernel's progress protocol: the kernel writes the whole partial
                # (the producer's own layout); the reduce-scatter to the entry's row-sharded layout is the fused push
                # transfer (fused_push: progress counters, CE pushes, owner add)
                from autokernel.mesh.schedule import produced_layout
                lay = produced_layout(g, self.asg, g.producer(o), o)
            bid = f"B:{o}"
            b = self.buf(bid, o, lay, s, s, "grad" if g.tensors[o].role == "grad" else "act")
            outs[o] = bid
            self.holders[(o, lay, "")] = (bid, task_id or f"K:{k['anchor']}", s, "all")
            if k.get("modes", {}).get(o) == "mcst":
                # the kernel stores its row block into every rank's copy (multicast); the consumers read the copy after
                # a cross-rank barrier (every rank's block has landed)
                b.space = "symm"
                mc_out[o] = dict(block_rows=b.shape[0] // g.mesh.world)
                self.holders[(o, lay, "")] = (bid, f"T:{bid}:mcbar", s, "all")
        args = dict(ops=list(k["ops"]), ins=ins, outs=outs, spec=k["spec"], modes=k.get("modes", {}), rread=rread, views=views,
                    staged=staged)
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
            self.tasks.append(Task(f"T:{outs[o]}:mcbar", "barrier", s, s, "sm", [f"K:{k['anchor']}"], dict(kind="kernel"),
                                   calib_key="barrier:kernel"))

    def transfer(self, tr):
        # a window member producing a transfer source is not a folded-add cluster member: see the source normally
        if tr.producer in self.kern and tr.producer in self.asg.folded:
            cur = self.asg.folded
            self.asg.folded = cur - set(self.kern)
            try:
                return self._transfer_base(tr)
            finally:
                self.asg.folded = cur
        return self._transfer_base(tr)

    def _walk_tiling(self, g, a, op):
        """effective_tiling of the op the walk visits next (once per non-folded op, in segment order); first emits
        every kernel window anchored at or before its segment"""
        s = self.pos[op.name] if op.name in self.pos else self.seq.index(op.name)
        if s != self._walk_seg:
            self._walk_seg = s
            self.emit_until(s)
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
        # windows anchored after the last op the walk visits (e.g. the graph's final op): emit them now and add their
        # buffers / output checks to the plan (the checked graph outputs live to the end of the step)
        late = [a for a, _ in self.anchors if a not in self.emitted]
        if late:
            have = {b.id for b in plan.buffers}
            self.emit_until(self.S)
            g = self.g
            checked = {c["buffer"] for c in plan.checks}
            for t in g.outputs:
                bid = self.out_buffers.get(t, f"B:{t}")
                if bid in self.bufs and bid not in checked:
                    plan.checks.append(dict(buffer=bid, tensor=t))
                    self.touch(bid, self.S - 1)
            plan.buffers += [b for b in self.bufs.values() if b.id not in have]
        missing = [a for a, _ in self.anchors if a not in self.emitted]
        if missing:
            raise RuntimeError(f"kernel windows never reached by the walk: {missing}")
        return plan


def lower(g, asg, pred_us=0.0, pred_peak=0.0, meta=None) -> Plan:
    pl = Lowering(g, asg).run()
    pl.pred_us, pl.pred_peak_bytes, pl.meta = pred_us, pred_peak, meta or {}
    return pl


def summary(plan: Plan):
    from autokernel.runtime.alloc import allocate
    offs, arena, peak = allocate(plan.buffers, len(plan.segments))
    n_coll = sum(1 for t in plan.tasks if t.kind == "coll")
    n_async = sum(1 for t in plan.tasks if t.kind == "coll" and t.stream == "comm")
    return dict(tasks=len(plan.tasks), colls=n_coll, async_colls=n_async, buffers=len(plan.buffers),
                arena_GB={k: v / 1e9 for k, v in arena.items()}, peak_live_GB={k: v / 1e9 for k, v in peak.items()})
