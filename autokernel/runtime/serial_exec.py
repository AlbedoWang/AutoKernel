"""Execution of a mesh-level serial op (ring / streamed) with library kernels, gran=step.

The semantics are the simulator's (mesh/sim.py run_serial): the unit with group index i (group = the serial dims D)
processes, at step s, chunk s % c of block (i + s // c) mod f; visiting inputs arrive per step from the block's owner
or from the previous holder (StepReal.route); outputs follow the step rules (steps.py): accumulate (a plain sum or
an attention's (O, lse) folded by log-sum-exp), store (one chunk per step), partial (merged in a later collective,
pushed to the block owner, or carried to the next unit).  Fully masked steps run no kernel and fetch nothing from
the owner.

Streams: a side stream moves data (one all_to_all_single over the D-subgroup per tensor and step, mover nccl), the
compute stream runs each step's library kernel and folds its result; events order them.  The fetch of step s + 1 is
issued before step s computes, so it overlaps; B staging slots (2, or c + 2 for the neighbor route whose slots are
re-sent) bound how far it runs ahead.  Everything is region-based (mesh/regions.py), so 2-D meshes and subgroups
come for free; the buffers allocated here persist across steps (CUDA-graph capturable).  Every serial op of one
interpreter shares one working memory (Scratch): the runs never overlap, so the memory is the largest op's, not the
sum over the ops (a whole-model plan has one serial op per layer).
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

from autokernel.runtime import lib
from autokernel.runtime.merge import lse_merge
from autokernel.runtime.sync import wait_value, write_value
from autokernel.runtime.xfer import RegionCopy
from autokernel.mesh.ir import Graph, Tiling
from autokernel.mesh.partial import op_kernel_graph, root_of
from autokernel.mesh.regions import intersect, owned, ranges_of, with_axis
from autokernel.mesh.steps import StepReal, derive_steps, label_of, out_layout, step_layout, step_source, step_x_ranges


class Scratch:
    """the working memory of every SerialExec of one interpreter, shared.  Serial ops run one at a time on the compute
    stream and every run is fenced at both ends (the side stream waits for the compute stream at the start, the
    compute stream for the side stream at the end); a ce_push run starts with a cross-rank barrier on the side stream,
    which no rank reaches before its previous run finished, so no peer pushes into the shared receive slots while a
    rank still reads them.  Each instance carves its buffers from offset 0.  Sizing pass first (meta tensors: no
    memory), then materialize() allocates once, then every instance binds (SerialExec._alloc again)."""
    ALIGN = 256

    def __init__(self, device, symm=None):
        self.device, self.symm = device, symm
        self.local = self.sym = None
        self.sym_peers, self.fl, self.fl_peers = {}, None, {}
        self.need = self.sym_need = self.flag_need = 0
        self.off = 0

    @property
    def sizing(self):
        return self.local is None

    def begin(self):
        self.off = 0

    def empty(self, shape, dtype):
        n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        off = self.off
        self.off += (n + self.ALIGN - 1) // self.ALIGN * self.ALIGN
        if self.sizing:
            self.need = max(self.need, self.off)
            return torch.empty(shape, dtype=dtype, device="meta")
        return self.local[off: off + n].view(dtype).view(shape)

    def zeros(self, shape, dtype):
        return self.empty(shape, dtype).zero_()

    def symm_tensor(self, numel, dtype):
        """(my receive slots, {peer: view of the peer's}) of numel elements, in symmetric memory"""
        n = numel * torch.empty((), dtype=dtype).element_size()
        if self.sizing:
            self.sym_need = max(self.sym_need, n)
            return torch.empty(numel, dtype=dtype, device="meta"), {}
        return self.sym[:n].view(dtype), {r: v[:n].view(dtype) for r, v in self.sym_peers.items()}

    def symm_flags(self, n):
        if self.sizing:
            self.flag_need = max(self.flag_need, n)
            return None, {}
        return self.fl[:n], {r: v[:n] for r, v in self.fl_peers.items()}

    def materialize(self):
        self.local = torch.empty(max(self.need, 1), dtype=torch.uint8, device=self.device)
        if self.sym_need:
            self.sym, self.sym_peers = self.symm.tensor((self.sym_need,), torch.uint8)
        if self.flag_need:
            self.fl, self.fl_peers = self.symm.flags(self.flag_need)

    @property
    def nbytes(self):
        return self.need + self.sym_need


def _shape(reg):
    return tuple(sum(hi - lo for lo, hi in r) for _, r in reg)


def _is_view(rc: RegionCopy):
    return rc.identity or all(len(rs) == 1 for rs in rc.runs)


class SerialExec:
    """one rank's execution of one serial op: run(ins, outs) with the input tiles (layouts sp.ins_first) and the
    destination tiles (layouts out_layout(g, tl, o, real))"""

    def __init__(self, g: Graph, op_name: str, tl: Tiling, real: StepReal, rank: int, pgs: dict, device,
                 in_dtypes: dict, out_dtypes: dict, mover: str = "nccl", peers: dict = None, barrier=None, symm=None,
                 scratch: Scratch = None):
        """mover ce (route owner): every visiting block is pulled from its owner's input tile in symmetric memory
        (peers: input -> {rank: that rank's tile}) by a copy on the side stream, between two barriers (the owners'
        tiles are complete; nobody overwrites one while a peer still reads it); otherwise nccl"""
        self.g, self.rank, self.device = g, rank, device
        self.op = op = g.op_by_name(op_name)
        self.tl, self.real = tl, real
        self.sp = sp = derive_steps(g, op, tl)
        mesh = g.mesh
        self.D = tuple(sp.along)
        self.grp = mesh.group(rank, self.D)
        self.i = mesh.index_in(rank, self.D)
        self.f, self.c, self.T = sp.f, sp.chunks, sp.T
        self.pos = {q: k for k, q in enumerate(sorted(self.grp))}       # process-group rank of every member
        if set(self.D) == set(mesh.names):
            self.pg = dist.group.WORLD
        else:
            self.pg = pgs[tuple(u for u in mesh.names if u in self.D)]
        self.in_dt, self.out_dt = in_dtypes, out_dtypes
        self.x = sp.axis
        self.tax = {t: g.tensor_axis_containing(t, self.x, op)[0] for t in op.inputs + op.outputs}
        self.home = {t: owned(g, sp.ins_first[t], rank) for t in op.inputs}
        self.fin_reg = {o: owned(g, out_layout(g, tl, o, real), rank) for o in op.outputs}
        self.base_reg = {o: owned(g, out_layout(g, tl.base(), o), rank) for o in op.outputs}
        self.attn = op.kind in ("attention", "attention_bwd")
        self.softmax = op.kind != "attention" or op.spec.get("norm", "softmax") == "softmax"
        self.lse = op.kind == "attention" and self.softmax and sp.out_rule[op.outputs[0]] in ("accumulate", "partial")
        from autokernel.runtime.dispatch import dispatch
        self.impl = dispatch(g, op)                    # the variant's library implementation (runtime/lib.attention_fwd4)
        self.partials = [o for o, r in sp.out_rule.items() if r == "partial"]
        self.accs = [o for o, r in sp.out_rule.items() if r == "accumulate"]
        self.stores = [o for o, r in sp.out_rule.items() if r == "store"]
        self.site = real.merge_site if self.partials else None
        self._check_supported()
        self.B = (self.c + 2) if real.route == "neighbor" else 2
        self.side = torch.cuda.Stream(device=device)
        self.ce = (mover == "ce" and real.route == "owner" and barrier is not None and peers is not None
                   and all(t in peers for t in sp.arrive) and self.T > self.c)
        self.peers, self.barrier = peers, barrier
        # mover ce, owner_acc: every step's partial is copied into the owner's slot of that step (symmetric memory) and
        # announced by a flag (stream memory ops: no SM); the owner's side stream waits on the flag and accumulates
        self.ce_push = mover == "ce" and self.site == "owner_acc" and symm is not None and self.T > self.c
        self.symm = symm
        self.scratch = scratch       # shared working memory (Scratch); None: this instance's own
        self.delay = None            # gate G3 (verify/soak.py): a callable launching a random delay on the current stream
        self.trace = None            # debugging a hang: a list that receives (label, event) after every step item
        self._plan_fetches()
        self._plan_compute()
        self._alloc()

    # ------------------------------------------------------------------------------------------- legality
    def _check_supported(self):
        g, op, sp = self.g, self.op, self.sp
        if op.kind == "attention" and op.spec.get("score_parts"):
            raise NotImplementedError(f"{op.name}: a serial loop of a multi-part-score attention (MLA's absorbed form)")
        kg = op_kernel_graph(g, op)
        for o, rule in sp.out_rule.items():
            if rule == "store":
                continue
            lab = label_of(g, op, sp, o)
            if self.lse:
                if lab != "lse":
                    raise NotImplementedError(f"{op.name}: {o} merged by {lab} with a library attention")
                if rule == "partial" and self.site == "collective":
                    raise NotImplementedError(f"{op.name}: an lse partial left to a collective (plain sums only)")
                continue
            if lab != "sum":
                raise NotImplementedError(f"{op.name}: {o} merged by {lab}")
            if kg is not None and op.kind != "einsum":
                # a library kernel returns finalized values: only a bare sum over the axis folds by adding
                from autokernel.kernel.expr import Reduce
                root = root_of(kg, o)
                ax = self.x if rule == "accumulate" else sp.partial_axis[o]
                if not (isinstance(root, Reduce) and root.op == "sum" and root.axis == ax):
                    raise NotImplementedError(f"{op.name}: {o} is not a bare sum over {ax} (needs a generated kernel)")

    # ------------------------------------------------------------------------------------------- geometry
    def xr(self, s, r=None):
        """global intervals of x that rank r (default: me) processes at step s"""
        return step_x_ranges(self.g, self.sp, self.rank if r is None else r, s)

    def need(self, t, s, r=None):
        """the region of visiting input t that rank r uses at step s"""
        r = self.rank if r is None else r
        lay = step_layout(self.g, self.tl, t, s)
        return with_axis(owned(self.g, lay, r), self.tax[t], step_x_ranges(self.g, self.sp, r, s))

    def in_region(self, t, s):
        if t in self.sp.arrive:
            return self.need(t, s)
        if self.tax.get(t):
            return with_axis(self.home[t], self.tax[t], self.xr(s))
        return self.home[t]

    def val_region(self, o, s):
        """region of the step-s value of output o"""
        if self.tax.get(o):
            return with_axis(self.base_reg[o], self.tax[o], self.xr(s))
        return self.base_reg[o]

    def skipped(self, s, r=None):
        return ((self.rank if r is None else r), s) in self.sp.skip

    # ------------------------------------------------------------------------------------------- plans
    def _plan_fetches(self):
        """per step >= c and visiting input: my receive (source, region), my sends (destination, RegionCopy, slot)
        and whether the group exchanges anything at all (then every member joins the collective)"""
        g, sp = self.g, self.sp
        from autokernel.mesh.transfer import derive_transfer
        self.fetch_plan, self.ce_rc = {}, {}
        for s in range(self.c, self.T):
            for t in sp.arrive:
                src_lay = step_source(sp, self.tl, g, t, s, self.real.route)
                tr = derive_transfer(g, t, src_lay, step_layout(g, self.tl, t, s))
                src_of, need_of = {}, {}
                for r in self.grp:
                    nd = self.need(t, s, r)
                    pieces = [m for m in tr.moves if m.dst == r and intersect(m.region, nd) is not None]
                    if len(pieces) != 1 or intersect(pieces[0].region, nd) != nd or pieces[0].src not in self.grp:
                        raise RuntimeError(f"{self.op.name} {t} step {s}: rank {r} has {len(pieces)} sources")
                    src_of[r], need_of[r] = pieces[0].src, nd
                owner_route = self.real.route == "owner" or s < 2 * self.c
                dropped = {r for r in self.grp if self.real.route == "owner" and self.skipped(s, r)}
                me = self.rank
                recv = None if me in dropped else src_of[me]
                sends = []
                for r in self.grp:
                    if src_of[r] != me or r in dropped:
                        continue
                    if owner_route:
                        sends.append((r, RegionCopy(self.home[t], need_of[r]), None))
                    else:
                        held = self.need(t, s - self.c)                       # what my slot of step s - c holds
                        sends.append((r, RegionCopy(held, need_of[r]), (s - self.c) % self.B))
                self.fetch_plan[(s, t)] = (recv, sends, len(dropped) < len(self.grp))
                if recv is not None and self.real.route == "owner":
                    self.ce_rc[(s, t)] = RegionCopy(owned(g, sp.ins_first[t], recv), need_of[me])

    def _plan_compute(self):
        g, op = self.g, self.op
        self.rc_in = {}
        for s in range(self.T):
            for t in op.inputs:
                if t in self.sp.arrive and s >= self.c:
                    continue                                                  # the staging slot is the tile
                rc = RegionCopy(self.home[t], self.in_region(t, s))
                self.rc_in[(s, t)] = None if rc.identity else rc
        self.rc_out = {(s, o): RegionCopy(self.fin_reg[o], self.val_region(o, s))
                       for s in range(self.T) for o in self.stores + (self.partials if self.site == "collective" else [])}
        if self.attn:
            qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
            self.q_ax = g.tensor_axis_containing(op.inputs[0], qa, op)[0]
            self.k_ax = g.tensor_axis_containing(op.inputs[1], ka, op)[0]

    def _alloc(self):
        dev, sp, op = self.device, self.sp, self.op
        f32 = torch.float32
        sc = self.scratch
        if sc is not None:
            sc.begin()

        def empty(shape, dtype):
            return sc.empty(tuple(shape), dtype) if sc is not None else torch.empty(tuple(shape), dtype=dtype, device=dev)

        def zeros(shape, dtype):
            return sc.zeros(tuple(shape), dtype) if sc is not None else torch.zeros(tuple(shape), dtype=dtype, device=dev)
        self.stage = {t: [empty(_shape(self.need(t, self.c)), self.in_dt[t]) for _ in range(self.B)]
                      for t in sp.arrive} if self.T > self.c else {}
        # accumulators (fp32) in the destination tiles' shapes; an attention's in its native (B, H, S, D) layout (the
        # library kernel's) so that no step converts layouts: (O, lse) folded by the merge kernel, gradients added
        self.acc = {o: zeros(_shape(self.fin_reg[o]), f32) for o in self.accs if not self.attn}
        self.acc4, self.stat4 = {}, set()
        if self.attn:
            for o in self.accs:
                shp = lib._to4(self.g, op, o, _meta(self.fin_reg[o])).shape
                if len(shp) == 3:                          # a statistic (lse): (B, H, S) kept as (B, H, S, 1)
                    self.stat4.add(o)
                self.acc4[o] = zeros(tuple(shp) + ((1,) if len(shp) == 3 else ()), f32)
        # rule-3 partials: packed per step (2 slots), received into rx, carried per chunk index
        self.pack_dt = None
        if self.partials and self.site != "collective":
            offs, n = {}, 0
            for o in self.partials:
                shp = _shape(self.val_region(o, 0))
                offs[o] = (n, shp)
                n += math.prod(shp)
            dts = {self.out_dt[o] for o in self.partials}
            self.pack_dt = f32 if (self.lse or self.site == "carry" or len(dts) > 1) else dts.pop()

            def views(flat):
                return {o: flat[a: a + math.prod(shp)].view(shp) for o, (a, shp) in offs.items()}
            self.pack = [empty((n,), self.pack_dt) for _ in range(2)]
            self.pack_v = [views(p) for p in self.pack]
            self.rx = empty((n,), self.pack_dt)
            self.rx_v = views(self.rx)
            self._views, self.pack_n = views, n
            if self.ce_push:
                k = self.T - self.c
                if sc is not None:
                    self.rx_all, self.rx_peers = sc.symm_tensor(k * n, self.pack_dt)
                    self.fl_mine, self.fl_peers = sc.symm_flags(self.T)
                else:
                    self.rx_all, self.rx_peers = self.symm.tensor((k * n,), self.pack_dt)
                    self.fl_mine, self.fl_peers = self.symm.flags(self.T)
            if self.site == "owner_acc":
                for o in self.partials:
                    self.acc[o] = zeros(_shape(self.fin_reg[o]), f32)
                self.rc_own = {(j, o): RegionCopy(self.fin_reg[o], with_axis(self.fin_reg[o], self.tax[o], self.xr(j)))
                               for j in range(self.c) for o in self.partials}
            else:
                self.carry = [empty((n,), f32) for _ in range(self.c)]
                self.carry_v = [views(p) for p in self.carry]
        self.ev_fetch = [torch.cuda.Event() for _ in range(self.T)]
        self.ev_comp = [torch.cuda.Event() for _ in range(self.T)]
        self.ev_deliv = [torch.cuda.Event() for _ in range(self.T)]

    # ------------------------------------------------------------------------------------------- comm
    def _exchange(self, sends, recv, dt):
        """one all_to_all_single over the D-group.  sends: [(member, flat tensor)]; recv: (member, flat out) | None.
        A piece to myself is a local copy."""
        n = len(self.grp)
        ss, rs = [0] * n, [0] * n
        out_sends = []
        for q, x in sorted(sends, key=lambda e: self.pos[e[0]]):
            if q == self.rank:
                recv[1].copy_(x)
                recv = None
                continue
            ss[self.pos[q]] = x.numel()
            out_sends.append(x)
        if recv is not None:
            rs[self.pos[recv[0]]] = recv[1].numel()
        sb = out_sends[0] if len(out_sends) == 1 else (torch.cat(out_sends) if out_sends else torch.empty(0, dtype=dt, device=self.device))
        rb = recv[1] if recv is not None else torch.empty(0, dtype=dt, device=self.device)
        dist.all_to_all_single(rb, sb, rs, ss, group=self.pg)

    def fetch(self, s, ins):
        """the visiting blocks of step s into staging slot s % B (side stream)"""
        for t in self.sp.arrive:
            recv, sends, call = self.fetch_plan[(s, t)]
            if self.ce:
                if recv is not None:                       # a pull from the owner's tile (copy engine if contiguous)
                    dst = self.stage[t][s % self.B]
                    dst.copy_(self.ce_rc[(s, t)].take(self.peers[t][recv]).reshape(dst.shape))
                continue
            if not call:
                continue
            dst = self.stage[t][s % self.B]
            flat = [(r, rc.take(ins[t] if slot is None else self.stage[t][slot]).contiguous().view(-1)) for r, rc, slot in sends]
            self._exchange(flat, (recv, dst.view(-1)) if recv is not None else None, dst.dtype)

    # ------------------------------------------------------------------------------------------- compute
    def step_inputs(self, s, ins):
        out = {}
        for t in self.op.inputs:
            if t in self.sp.arrive and s >= self.c:
                out[t] = self.stage[t][s % self.B]
                continue
            rc = self.rc_in[(s, t)]
            out[t] = ins[t] if rc is None else rc.take(ins[t])
        return out

    def compute(self, s, ins, slot):
        """the step's kernels and the fold of their values (compute stream).  Accumulated attention outputs are folded
        inside _attn_*; every other output's value comes back in the operand layout, or was written in place"""
        if self.skipped(s):
            return
        x = self.step_inputs(s, ins)
        op, outs = self.op, self.outs
        if op.kind == "attention":
            vals, done = self._attn_fwd(s, x), set()
        elif op.kind == "attention_bwd":
            vals, done = self._attn_bwd(s, x), set()
        else:
            vals, done = self._generic(s, x, slot)
        for o in self.stores:
            if o not in done:
                self.rc_out[(s, o)].put(outs[o], vals[o].to(outs[o].dtype))
        if not self.attn:
            for o in self.accs:
                if o not in done:
                    self.acc[o].add_(vals[o].reshape(self.acc[o].shape))
        if self.site == "collective":
            for o in self.partials:
                if o not in done:
                    self.rc_out[(s, o)].put(outs[o], vals[o].to(outs[o].dtype))
        elif self.site == "owner_acc":
            for o in self.partials:
                if o not in done:
                    self.pack_v[slot][o].copy_(vals[o].reshape(self.pack_v[slot][o].shape))
        elif self.site == "carry":
            cv = self.carry_v[s % self.c]
            if self.lse:
                oo, lo = op.outputs
                self.lse_fold(cv[oo], cv[lo], vals[oo].float().reshape(cv[oo].shape), vals[lo].float().reshape(cv[lo].shape))
            else:
                for o in self.partials:
                    cv[o].add_(vals[o].reshape(cv[o].shape))

    def _generic(self, s, x, slot):
        """a library op on the step's chunk; outputs written in place where the destination allows: a GEMM's
        accumulation by cuBLAS beta = 1 into the fp32 accumulator, a stored chunk / owner-bound partial straight into
        its (contiguous) destination view"""
        g, op, outs = self.g, self.op, self.outs
        done = set()
        if op.kind == "einsum" and len(op.outputs) == 1 and op.outputs[0] in self.accs:
            o = op.outputs[0]
            if lib.gemm_acc32(g, op, x, self.acc[o]):
                return {}, {o}
        dst = {}
        for o in self.stores + (self.partials if self.site == "collective" else []):
            rc = self.rc_out[(s, o)]
            if _is_view(rc):
                v = rc.take(outs[o])
                if v.is_contiguous():
                    dst[o] = v
        if self.site == "owner_acc" and self.pack_dt is not None:
            for o in self.partials:
                if self.out_dt[o] == self.pack_dt:
                    dst[o] = self.pack_v[slot][o]
        res = lib.run_op(g, op, x, dst or None)
        for o, v in dst.items():
            if o in res and res[o].data_ptr() == v.data_ptr():
                done.add(o)
        return res, done

    # attention pieces: whole-visible blocks and diagonal squares of the causal mask, merged by log-sum-exp
    def _pieces(self, rows, cols):
        """[(row offset, rows, col offset, cols, causal)] in the step tiles' local positions"""
        if not self.op.spec.get("causal", False):
            return [(0, sum(b - a for a, b in rows), 0, sum(b - a for a, b in cols), False)]
        out, r_off = [], 0
        for r0, r1 in rows:
            c_off = 0
            for c0, c1 in cols:
                a, b = max(r0, c0), min(r1, c1)
                if b > a:
                    if a > c0:
                        out.append((r_off + a - r0, b - a, c_off, a - c0, False))      # keys before the diagonal
                    out.append((r_off + a - r0, b - a, c_off + a - c0, b - a, True))    # the diagonal square
                a2 = max(r0, c1)
                if r1 > a2:
                    out.append((r_off + a2 - r0, r1 - a2, c_off, c1 - c0, False))     # rows after every key
                c_off += c1 - c0
            r_off += r1 - r0
        return out

    def _rows_cols(self, s):
        op = self.op
        return (ranges_of(self.in_region(op.inputs[0], s), self.q_ax), ranges_of(self.in_region(op.inputs[1], s), self.k_ax))

    def _attn_fwd(self, s, x):
        """this step's rows against this step's keys.  Accumulated (ring over the keys): every piece is merged into
        the (O, lse) state by the merge kernel (a sigmoid attention's pieces are added); else {O[, L]} of the step in
        the operand layout"""
        g, op = self.g, self.op
        qh, kh, vh = (lib._to4(g, op, t, x[t]) for t in op.inputs[:3])
        kh, vh = lib._gqa(qh, kh), lib._gqa(qh, vh)
        ps = self._pieces(*self._rows_cols(s))
        oo = op.outputs[0]
        if not self.softmax:
            o32 = self.acc4[oo] if oo in self.acc4 else \
                torch.zeros(qh.shape[:3] + (vh.shape[-1],), dtype=torch.float32, device=qh.device)
            for ro, rn, co, cn, cz in ps:
                oc, _ = lib.attention_fwd4(op, qh[:, :, ro:ro + rn], kh[:, :, co:co + cn], vh[:, :, co:co + cn], cz, self.impl)
                o32[:, :, ro:ro + rn] += oc.float()
            if oo in self.acc4:
                return {}
            return {oo: lib._from4(g, op, oo, o32, _meta(self.val_region(oo, s)))}
        lo = op.outputs[1]
        if oo in self.acc4:
            o32, l32 = self.acc4[oo], self.acc4[lo]
        elif len(ps) == 1 and ps[0][1] == qh.shape[2] and ps[0][3] == kh.shape[2]:
            o32, l32 = self._piece(qh, kh, vh, ps[0][4])
            ps = []
        else:
            o32 = torch.zeros(qh.shape[:3] + (vh.shape[-1],), dtype=torch.float32, device=qh.device)
            l32 = torch.full(qh.shape[:3] + (1,), -math.inf, dtype=torch.float32, device=qh.device)
        for ro, rn, co, cn, cz in ps:
            oc, lc = self._piece(qh[:, :, ro:ro + rn], kh[:, :, co:co + cn], vh[:, :, co:co + cn], cz)
            lse_merge(o32[:, :, ro:ro + rn], l32[:, :, ro:ro + rn], oc, lc)
        if oo in self.acc4:
            return {}
        return {oo: lib._from4(g, op, oo, o32, _meta(self.val_region(oo, s))),
                lo: lib._from4(g, op, lo, l32.reshape(l32.shape[:3]), _meta(self.val_region(lo, s)))}

    def _piece(self, q, k, v, causal):
        """(o, lse (B,H,S,1) fp32) of one piece under the op's variant, scale and implementation"""
        o, lse = lib.attention_fwd4(self.op, q, k, v, causal, self.impl)
        return o, lse.float()

    def _attn_bwd(self, s, x):
        """gradients of this step's pieces: accumulated outputs added straight into their 4-D accumulators (dK / dV
        summed over each KV head's query group), the others returned in the operand layout"""
        g, op = self.g, self.op
        qh, kh, vh, oh, doh = (lib._to4(g, op, t, x[t]) for t in op.inputs[:5])
        Hk = kh.shape[1]
        kh, vh = lib._gqa(qh, kh), lib._gqa(qh, vh)
        lh = lib._to4(g, op, op.inputs[5], x[op.inputs[5]]).unsqueeze(-1).float().contiguous()
        ps = self._pieces(*self._rows_cols(s))
        dq_t, dk_t, dv_t = op.outputs
        d = [self.acc4.get(dq_t), self.acc4.get(dk_t), self.acc4.get(dv_t)]
        shapes = (qh.shape, (kh.shape[0], Hk) + tuple(kh.shape[2:]), (vh.shape[0], Hk) + tuple(vh.shape[2:]))
        d = [t if t is not None else torch.zeros(shp, dtype=torch.float32, device=qh.device) for t, shp in zip(d, shapes)]
        for ro, rn, co, cn, cz in ps:
            a, b, c_ = _piece_bwd(qh[:, :, ro:ro + rn], kh[:, :, co:co + cn], vh[:, :, co:co + cn], oh[:, :, ro:ro + rn],
                                  doh[:, :, ro:ro + rn], lh[:, :, ro:ro + rn].contiguous(), cz, lib.attn_scale(op, qh.shape[-1]))
            d[0][:, :, ro:ro + rn] += a
            d[1][:, :, co:co + cn] += lib._gqa_sum(b, Hk)
            d[2][:, :, co:co + cn] += lib._gqa_sum(c_, Hk)
        return {o: lib._from4(g, op, o, v, _meta(self.val_region(o, s))) for o, v in zip(op.outputs, d) if o not in self.acc4}

    def lse_fold(self, o, l, oc, lc):
        """(o, l) <- log-sum-exp merge with (oc, lc), in the operand layout (o normalized, fp32)"""
        g, op = self.g, self.op
        L = torch.logaddexp(l, lc)
        Ls = torch.where(torch.isinf(L), torch.zeros_like(L), L)
        wa, wb = self._bcast(torch.exp(l - Ls)), self._bcast(torch.exp(lc - Ls))
        oo = op.outputs[0]
        lib._split(g, oo, o).mul_(wa).add_(lib._split(g, oo, oc) * wb)
        l.copy_(L)

    def _bcast(self, w):
        """an L-shaped tensor viewed to broadcast against O's leaf view"""
        g, op = self.g, self.op
        oo, lo = op.outputs
        la, oa = lib._op_axes(g, op, lo), lib._op_axes(g, op, oo)
        keep = [a for a in oa if a in la]
        wl = lib._split(g, lo, w).permute([la.index(a) for a in keep])
        sizes = dict(zip(keep, wl.shape))
        return wl.reshape([sizes.get(a, 1) for a in oa])

    # ------------------------------------------------------------------------------------------- rule-3 delivery
    def deliver(self, s, slot):
        """owner_acc: my step-s partial to the owner of its block; the partial of my block from the unit that
        processed it at this step, added (or lse-folded) into my accumulator (side stream)"""
        b = (self.i + s // self.c) % self.f
        owner, sender = self.grp[b], self.grp[(self.i - s // self.c) % self.f]
        if s >= self.c and all(self.skipped(s, r) for r in self.grp):
            return
        mine, theirs = not self.skipped(s), not self.skipped(s, sender)
        if s < self.c:                                   # my own block: no traffic anywhere in the group
            if not mine:
                return
            rxv = self.pack_v[slot]
        elif self.ce_push:
            n, k = self.pack_n, s - self.c
            if mine:
                self.rx_peers[owner][k * n:(k + 1) * n].copy_(self.pack[slot])
                write_value(self.fl_peers[owner], s, 1)
            if not theirs:
                return
            wait_value(self.fl_mine, s, 1)
            rxv = self._views(self.rx_all[k * n:(k + 1) * n])
        else:
            self._exchange([(owner, self.pack[slot])] if mine else [], (sender, self.rx) if theirs else None, self.pack_dt)
            if not theirs:
                return
            rxv = self.rx_v
        j = s % self.c
        if not self.lse:
            for o in self.partials:
                self.rc_own[(j, o)].put(self.acc[o], rxv[o], add=True)
            return
        oo, lo = self.op.outputs
        ro, rl = self.rc_own[(j, oo)], self.rc_own[(j, lo)]
        o_dst, l_dst = ro.take(self.acc[oo]), rl.take(self.acc[lo])
        self.lse_fold(o_dst, l_dst, rxv[oo].float().reshape(o_dst.shape), rxv[lo].float().reshape(l_dst.shape))
        if not _is_view(ro):
            ro.put(self.acc[oo], o_dst)
        if not _is_view(rl):
            rl.put(self.acc[lo], l_dst)

    def carry_in(self, s):
        """carry, step s >= c: the travelling state of my chunk comes from the next unit (which folded it c steps
        ago); mine (folded at step s - c) goes to the previous one (side stream)"""
        j = s % self.c
        nxt, prv = self.grp[(self.i + 1) % self.f], self.grp[(self.i - 1) % self.f]
        self._exchange([(prv, self.carry[j])], (nxt, self.rx), torch.float32)
        self.carry[j].copy_(self.rx)

    # ------------------------------------------------------------------------------------------- run
    def run(self, ins: dict, outs: dict):
        self.outs = outs
        main = torch.cuda.current_stream()
        side, site = self.side, self.site
        T, c, B = self.T, self.c, self.B
        for a in self.acc.values():
            a.zero_()
        for o, a in self.acc4.items():
            a.fill_(-math.inf if (self.lse and o == self.op.outputs[1]) else 0.0)
        if self.lse:
            lo = self.op.outputs[1]
            if lo in self.acc:
                self.acc[lo].fill_(-math.inf)
        if self.sp.skip:
            # a fully masked step leaves the identity of its merge: O = 0, and lse = -inf (no visible key)
            for o in self.stores + (self.partials if site == "collective" else []):
                if self.op.kind == "attention" and len(self.op.outputs) > 1 and o == self.op.outputs[1]:
                    outs[o].fill_(-math.inf)
                else:
                    outs[o].zero_()
        if site == "carry":
            for cv in self.carry_v:
                for o, v in cv.items():
                    v.fill_(-math.inf if (self.lse and o == self.op.outputs[1]) else 0.0)
        side.wait_stream(main)
        self.ev_fetch[0].record(side)                      # step 0 works on my own block
        if self.ce or (self.ce_push and self.barrier is not None):
            with torch.cuda.stream(side):
                # every owner's tile is complete; ce_push: every owner consumed the previous run's slots and zeroed
                # its flags (a push of this run must not land before that zero_: the flag would be lost)
                self.barrier()
        for s in range(T):
            nxt = s + 1
            if nxt < T:
                with torch.cuda.stream(side):
                    if nxt >= B:
                        side.wait_event(self.ev_comp[nxt - B])        # the slot to overwrite was read at step nxt - B
                    if nxt >= c:
                        if self.delay:
                            self.delay()
                        self.fetch(nxt, ins)
                    if site != "carry":
                        self.ev_fetch[nxt].record(side)
            main.wait_event(self.ev_fetch[s])
            slot = s % 2
            if site == "owner_acc" and s >= 2:
                main.wait_event(self.ev_deliv[s - 2])                 # the pack slot was sent
            if self.delay:
                self.delay()
            self.compute(s, ins, slot)
            self.ev_comp[s].record(main)
            if self.trace is not None:
                self.trace.append((f"{self.op.name} compute {s}", self.ev_comp[s]))
            with torch.cuda.stream(side):
                if site == "owner_acc":
                    side.wait_event(self.ev_comp[s])
                    if self.delay:
                        self.delay()
                    self.deliver(s, slot)
                    self.ev_deliv[s].record(side)
                    if self.trace is not None:
                        self.trace.append((f"{self.op.name} deliver {s}", self.ev_deliv[s]))
                if site == "carry" and nxt < T:
                    if nxt >= c:
                        side.wait_event(self.ev_comp[nxt - c])        # the state to hand on was folded
                        self.carry_in(nxt)
                    self.ev_fetch[nxt].record(side)
        if self.ce:
            with torch.cuda.stream(side):
                self.barrier()                             # every pull is done: nobody reads an owner's tile any more
        if self.ce_push:
            with torch.cuda.stream(side):
                self.fl_mine.zero_()                       # every flag of this run was consumed (waits are above)
        main.wait_stream(side)
        self.finish()

    def finish(self):
        outs = self.outs
        g, op = self.g, self.op
        for o in self.accs:
            if o in self.acc4:
                a = self.acc4[o]
                outs[o].copy_(lib._from4(g, op, o, a.reshape(a.shape[:3]) if o in self.stat4 else a, outs[o]))
            else:
                outs[o].copy_(self.acc[o].reshape(outs[o].shape))
        if self.site == "owner_acc":
            for o in self.partials:
                outs[o].copy_(self.acc[o].reshape(outs[o].shape))
        elif self.site == "carry":
            for j in range(self.c):
                s_last = self.T - self.c + j
                for o in self.partials:
                    reg = with_axis(self.base_reg[o], self.tax[o], self.xr(s_last))
                    RegionCopy(self.fin_reg[o], reg).put(outs[o], self.carry_v[j][o].reshape(_shape(reg)).to(outs[o].dtype))


def _meta(reg):
    return torch.empty(_shape(reg), device="meta")


# ----------------------------------------------------------------------------------------------- attention pieces
def _piece_bwd(q, k, v, o, do, lse, causal, scale):
    """(dq, dk, dv) of one piece given the full rows' output and lse (the ring-attention backward)"""
    if q.dtype == torch.float32:
        s = torch.matmul(q, k.transpose(-1, -2)) * scale
        if causal:
            S, K = s.shape[-2], s.shape[-1]
            s = s.masked_fill(~torch.ones(S, K, dtype=torch.bool, device=s.device).tril(K - S), float("-inf"))
        p = torch.exp(s - lse)
        dv = torch.matmul(p.transpose(-1, -2), do)
        dp = torch.matmul(do, v.transpose(-1, -2))
        ds = p * (dp - (do * o).sum(-1, keepdim=True)) * scale
        return torch.matmul(ds, k), torch.matmul(ds.transpose(-1, -2), q), dv
    return lib._sdpa_cudnn_bwd(q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous(), lse, causal, scale)


def _fold4(o, l, oc, lc):
    """(o, l) <- log-sum-exp merge with (oc, lc); (B,H,S,D) normalized outputs, (B,H,S,1) lse"""
    lse_merge(o, l, oc, lc)
