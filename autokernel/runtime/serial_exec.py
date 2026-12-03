"""Library computation and buffer bindings for serial StepPrograms.

StepExec schedules their input transfers, regional work and output transfers. Every serial op of an interpreter
shares Scratch; the stream joins at each program's end keep its receive and computation storage reusable.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

from autokernel.runtime import lib
from autokernel.runtime.merge import merge_outputs
from autokernel.runtime.sync import wait_value, write_value
from autokernel.runtime.xfer import RegionCopy
from autokernel.mesh.ir import Graph, Tiling
from autokernel.mesh.steps import StepReal


class Scratch:
    """the working memory of every SerialExec of one interpreter, shared.  Serial ops run one at a time on the compute
    stream and every run is fenced at both ends (the transfer streams wait for compute at the start, compute waits
    for both at the end); a ce_push run starts with a cross-rank barrier before transfers and work,
    which no rank reaches before its previous run finished, so no peer pushes into the shared receive slots while a
    rank still reads them. Each instance carves its buffers from offset 0. A sizing pass establishes the views before
    the shared backing is bound and each instance rebinds its views."""
    ALIGN = 256

    def __init__(self, device, symm=None):
        self.device, self.symm = device, symm
        self.local = self.sym = None
        self.sym_peers, self.fl, self.fl_peers = {}, None, {}
        self.need = self.sym_need = self.flag_need = 0
        self.off = 0
        self.bound = False

    @property
    def sizing(self):
        return not self.bound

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

    def materialize(self, arena=None):
        if arena is None:                       # direct callers and plans with no arena bindings
            self.local = torch.empty(max(self.need, 1), dtype=torch.uint8, device=self.device)
            if self.sym_need:
                self.sym, self.sym_peers = self.symm.tensor((self.sym_need,), torch.uint8)
            if self.flag_need:
                self.fl, self.fl_peers = self.symm.flags(self.flag_need)
        else:
            if "local" in arena:
                self.local = arena["local"][0].view(torch.uint8)
            if "symm" in arena:
                value, peers = arena["symm"]
                self.sym = value.view(torch.uint8)
                self.sym_peers = {r: v.view(torch.uint8) for r, v in peers.items()}
            if "flags" in arena:
                self.fl, self.fl_peers = arena["flags"]
        self.bound = True

    @property
    def nbytes(self):
        return self.need + self.sym_need + 4 * self.flag_need


def _shape(reg):
    return tuple(sum(hi - lo for lo, hi in r) for _, r in reg)


def _is_view(rc: RegionCopy):
    return rc.identity or all(len(rs) == 1 for rs in rc.runs)


class SerialExec:
    """one rank's execution of one serial op: run(ins, outs) with the input tiles (layouts sp.ins_first) and the
    destination tiles (layouts out_layout(g, tl, o, real))"""

    def __init__(self, g: Graph, op_name: str, tl: Tiling, real: StepReal, rank: int, pgs: dict, device,
                 in_dtypes: dict, out_dtypes: dict, mover: str = "nccl", peers: dict = None, barrier=None, symm=None,
                 scratch: Scratch = None, frag=None):
        """mover ce (route owner): every visiting block is pulled from its owner's input tile in symmetric memory
        (peers: input -> {rank: that rank's tile}) by a copy on the side stream, between two barriers (the owners'
        tiles are complete; nobody overwrites one while a peer still reads it); otherwise nccl"""
        from autokernel.runtime.dispatch import _saved_library_op

        self.g, self.rank, self.device = g, rank, device
        op = g.op_by_name(op_name)
        if frag is None:
            # Direct callers supply operand dtypes (the existing fp32 GPU tests use the same graph in fp32).
            import copy
            from dataclasses import replace
            from autokernel.mesh.frag import serial_frag
            dtype_names = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32",
                           torch.int32: "int32", torch.int64: "int64"}
            typed = copy.copy(g)
            typed.tensors = dict(g.tensors)
            for t, dt in {**in_dtypes, **out_dtypes}.items():
                typed.tensors[t] = replace(g.tensors[t], dtype=dtype_names[dt])
            frag = serial_frag(typed, op, tl, real, mover)
        if not dict(frag.body.args).get("members"):
            from autokernel.mesh.frag import _serial_work
            frag = _serial_work(g, frag)
        self.op = op = _saved_library_op(g, op, frag)
        self.frag = frag
        self.description = desc = dict(frag.body.args)
        from autokernel.mesh.frag import _contract_from_json
        self.merge_contract = _contract_from_json(desc.get("merge_contract"))
        self.normalized = ()
        if self.merge_contract is not None:
            value, = (o for o in op.outputs if o not in op.stats)
            stat, = (o for o in op.outputs if o in op.stats)
            self.normalized = value, stat
        self.members = {f.digest: f for f in desc["members"]}
        self.library_members = {digest: _saved_library_op(g, op, f) for digest, f in self.members.items()
                                if f.body.impl != "gen"}
        generated = next((dict(f.body.args) for f in self.members.values() if f.body.impl == "gen"), None)
        self.generated = generated is not None
        state_inputs = {source for _, source, _ in generated["carry"]} if self.generated else set()
        self.compute_inputs = (tuple(t for t in generated["spec"]["inputs"] if t not in state_inputs)
                               if self.generated else op.inputs)
        self.raw_fields = () if generated is None else generated.get("fields", ())
        self.finalizer = None if generated is None else generated.get("finalize")
        self.finalize_ports = () if self.finalizer is None else generated["carry"]
        self.generated_sms = 0 if generated is None else generated["sms"]
        self.generated_kernels = {}
        self.tl, self.real = desc["tiling"], desc["step_real"]
        state = dict(desc["ranks"][rank])
        self.mask_bases = state.get("mask_bases", ())
        self.sp = sp = frag.steps.plan
        self.steps = frag.steps.steps[rank]
        mesh = g.mesh
        self.D = tuple(sp.along)
        self.grp = mesh.group(rank, self.D)
        self.incoming = {st.s: [] for st in self.steps}
        self.delivery_steps = set()
        for peer in self.grp:
            for step in frag.steps.steps[peer]:
                if step.deliver:
                    self.delivery_steps.add(step.s)
                    self.incoming[step.s].extend(piece for piece in step.deliver if piece.dst == rank)
        self.f, self.c, self.T = sp.f, sp.chunks, sp.T
        self.pos = {q: k for k, q in enumerate(sorted(self.grp))}       # process-group rank of every member
        if set(self.D) == set(mesh.names):
            self.pg = dist.group.WORLD
        else:
            self.pg = pgs[tuple(u for u in mesh.names if u in self.D)]
        self.in_dt, self.out_dt = in_dtypes, out_dtypes
        self.x = sp.axis
        self.home, self.fin_reg = (dict(state[k]) for k in ("home", "fin_reg"))
        self.in_regions, self.val_regions = dict(state["in_regions"]), dict(state["val_regions"])
        self.impl = frag.body.impl
        self.partials = [o for o, r in sp.out_rule.items() if r == "partial"]
        self.accs = [o for o, r in sp.out_rule.items() if r == "accumulate"]
        self.stores = [o for o, r in sp.out_rule.items() if r == "store"]
        self.site = self.real.merge_site if self.partials else None
        self.B = desc["B"]
        self.ce, self.ce_push = desc["ce"], desc["ce_push"]
        if self.ce and (barrier is None or peers is None or any(t not in peers for t in sp.arrive)):
            raise ValueError(f"{op.name}: selected CE fetch requires every input's peer tiles and a barrier")
        if self.ce_push and (symm is None or barrier is None):
            raise ValueError(f"{op.name}: selected CE delivery requires symmetric scratch and a barrier")
        self.peers, self.barrier = peers, barrier
        self.symm = symm
        self.scratch = scratch       # shared working memory (Scratch); None: this instance's own
        self.delay = None            # gate G3 (verify/soak.py): a callable launching a random delay on the current stream
        self.trace = None            # debugging a hang: a list that receives (label, event) after every step item
        self.fetches = {st.s: {p.tensor: p for p in st.fetch} for st in self.steps}
        if self.ce:
            homes = {q: dict(dict(desc["ranks"][q])["home"]) for q in self.grp}
            self.ce_rc = {(st.s, p.tensor): RegionCopy(homes[p.src[0]][p.tensor], p.region)
                          for st in self.steps for p in st.fetch}
        else:
            from autokernel.mesh.serial import _serial_fetch_sources

            # Every rank participates in its group's collectives, even when it has no send or receive.
            self.fetch_plan = {(st.s, p.tensor): [] for q in self.grp for st in frag.steps.steps[q] for p in st.fetch}
            for s, piece, held, slot in _serial_fetch_sources(frag.steps, {rank: self.home}, self.B):
                self.fetch_plan[s, piece.tensor].append((piece.dst, RegionCopy(held, piece.region), slot))
            for sends in self.fetch_plan.values():
                sends.sort(key=lambda send: self.pos[send[0]])
        self.rc_in = {key: RegionCopy(self.home[key[1]], reg) for key, reg in self.in_regions.items()
                      if key[1] not in sp.arrive or key[0] < self.c}
        self.rc_in = {key: None if rc.identity else rc for key, rc in self.rc_in.items()}
        self.rc_out = {key: RegionCopy(self.fin_reg[key[1]], reg) for key, reg in self.val_regions.items()
                       if key[1] in self.stores + (self.partials if self.site == "collective" else [])}
        self.allocations = {name: (shape, dt, space) for name, shape, dt, space in state["allocations"]}
        self.packed = state["packed"]
        self._alloc()

    # ------------------------------------------------------------------------------------------- geometry
    def xr(self, s, r=None):
        """global intervals of x that rank r (default: me) processes at step s"""
        return self.description["x_ranges"][self.rank if r is None else r][s]

    def in_region(self, t, s):
        return self.in_regions[s, t]

    def val_region(self, o, s):
        return self.val_regions[s, o]

    def _alloc(self):
        dev, sp, op = self.device, self.sp, self.op
        sc = self.scratch
        if sc is not None:
            sc.begin()

        from autokernel.runtime.interp import TORCH_DT

        def alloc(name):
            shape, dtype, space = self.allocations[name]
            if space != "local":
                raise ValueError(f"{op.name}: {name} is not local scratch")
            dtype = TORCH_DT[dtype]
            return sc.empty(shape, dtype) if sc is not None else torch.empty(shape, dtype=dtype, device=dev)

        self.stage = {t: [alloc(f"stage:{j}:{slot}") for slot in range(self.B)]
                      for j, t in enumerate(sp.arrive)} if self.T > self.c else {}
        self.fetch_send = {TORCH_DT[dtype]: alloc(name) for name, (_, dtype, _) in self.allocations.items()
                           if name.startswith("fetch:send:")}
        self.acc = {o: alloc(f"acc:{j}").zero_() for j, o in enumerate(op.outputs) if f"acc:{j}" in self.allocations}
        self.dense_inputs = {t: alloc(f"dense:{t}") for t in op.inputs if f"dense:{t}" in self.allocations}
        self.raw_state = {name: alloc(f"contract:{name}") for name, *_ in self.raw_fields if self.site != "carry"}
        self.finish_values = {o: alloc(f"finish:{o}") for o in op.outputs if f"finish:{o}" in self.allocations}
        if self.site == "carry":
            names = tuple(self.finish_values) or self.partials
            self.rc_finish = {(j, o): RegionCopy(self.fin_reg[o], self.val_region(o, self.T - self.c + j))
                              for j in range(self.c) for o in names}
        if not self.generated:
            values = {o: alloc(f"work:{j}") for j, o in enumerate(op.outputs)}
            self.work_values = {st.s: {o: values[o][:math.prod(_shape(self.val_region(o, st.s)))].view(
                                         _shape(self.val_region(o, st.s))) for o in op.outputs} for st in self.steps}
        self.merge_workspace = {name: alloc(name) for name in self.allocations if name.startswith("merge:")} or None
        self.delivery_merge = {name.removeprefix("delivery:"): alloc(name) for name in self.allocations
                               if name.startswith("delivery:merge:")} or None
        self.delivery_targets = {o: alloc(f"delivery:target:{j}") for j, o in enumerate(op.outputs)
                                 if f"delivery:target:{j}" in self.allocations}
        self.pack_dt = None
        if self.packed:
            def views(flat):
                return {o: flat[a: a + math.prod(shape)].view(shape) for o, a, shape in self.packed}
            self.rx = alloc("rx")
            self.pack_dt = self.rx.dtype
            self.rx_v = views(self.rx)
            self._views, self.pack_n = views, self.rx.numel()
            if self.ce_push:
                shape, dtype, _ = self.allocations["rx_all"]
                nf = self.allocations["flags"][0][0]
                if sc is not None:
                    self.rx_all, self.rx_peers = sc.symm_tensor(math.prod(shape), TORCH_DT[dtype])
                    self.fl_mine, self.fl_peers = sc.symm_flags(nf)
                else:
                    self.rx_all, self.rx_peers = self.symm.tensor(shape, TORCH_DT[dtype])
                    self.fl_mine, self.fl_peers = self.symm.flags(nf)
            if self.site == "owner_acc":
                self.pack = [alloc("pack:0"), alloc("pack:1")]
                self.pack_v = [views(p) for p in self.pack]
                regions = {(j, o): self.val_region(o, j) for j in range(self.c) for o in self.partials}
                regions.update({(s, piece.tensor): piece.region for s, pieces in self.incoming.items() for piece in pieces})
                self.rc_own = {(s, o): RegionCopy(self.fin_reg[o], region) for (s, o), region in regions.items()}
            else:
                self.carry = [alloc(f"carry:{j}") for j in range(self.c)]
                self.carry_v = [views(p) for p in self.carry]

    # ------------------------------------------------------------------------------------------- comm
    def _exchange(self, sends, recv, dt, packed=None):
        """One all_to_all_single. Sends are in subgroup rank order and may already share a packed buffer."""
        n = len(self.grp)
        ss, rs = [0] * n, [0] * n
        out_sends = []
        for q, x in sends:
            if q == self.rank:
                recv[1].copy_(x)
                recv = None
                continue
            ss[self.pos[q]] = x.numel()
            out_sends.append(x)
        if recv is not None:
            rs[self.pos[recv[0]]] = recv[1].numel()
        if len(out_sends) == 1:
            sb = out_sends[0]
        elif packed is not None:
            sb = packed[:sum(ss)]
        elif out_sends:
            sb = torch.cat(out_sends)
        else:
            sb = torch.empty(0, dtype=dt, device=self.device)
        rb = recv[1] if recv is not None else torch.empty(0, dtype=dt, device=self.device)
        dist.all_to_all_single(rb, sb, rs, ss, group=self.pg)

    def fetch(self, s, ins):
        """the visiting blocks of step s into their declared staging slots (inbound stream)"""
        pieces = self.fetches[s]
        for t in self.sp.arrive:
            piece = pieces.get(t)
            recv = piece.src[0] if piece is not None else None
            if self.ce:
                if recv is not None:                       # a pull from the owner's tile (copy engine if contiguous)
                    dst = self.stage[t][piece.slot]
                    rc = self.ce_rc[(s, t)]
                    rc.take(self.peers[t][recv], out=dst.view(rc.shape))
                continue
            sends = self.fetch_plan.get((s, t))
            if sends is None:
                continue
            dst = self.stage[t][piece.slot] if piece is not None else None
            packed = self.fetch_send.get(self.in_dt[t])
            flat, offset = [], 0
            for r, rc, slot in sends:
                source = ins[t] if slot is None else self.stage[t][slot]
                target = None
                if packed is not None and (len(sends) > 1 or not _is_view(rc)):
                    count = math.prod(rc.shape)
                    target = packed.narrow(0, offset, count).view(rc.shape)
                    offset += count
                value = rc.take(source, out=target)
                if not value.is_contiguous():
                    value = (value.contiguous() if packed is None
                             else packed.narrow(0, 0, value.numel()).view(rc.shape).copy_(value))
                flat.append((r, value.view(-1)))
            self._exchange(flat, (recv, dst.view(-1)) if recv is not None else None, self.in_dt[t], packed=packed)

    # ------------------------------------------------------------------------------------------- compute
    def _output_slot(self, step):
        if step.deliver:
            return step.deliver[0].slot
        return step.s % (self.c if self.site == "carry" else len(self.pack))

    def step_inputs(self, s, ins):
        out = {}
        pieces = self.fetches[s]
        for t in self.compute_inputs:
            if t in self.sp.arrive and s >= self.c:
                out[t] = self.stage[t][pieces[t].slot]
                continue
            rc = self.rc_in[(s, t)]
            dense = self.dense_inputs.get(t) if self.generated or (rc is not None and not _is_view(rc)) else None
            if rc is not None:
                out[t] = rc.take(ins[t], out=dense)
            elif dense is not None:
                out[t] = dense.copy_(ins[t])
            else:
                out[t] = ins[t]
        return out

    def _run_carried(self, step, leaf, inputs):
        body = dict(leaf.body.args)
        state = self.carry_v[self._output_slot(step)] if self.site == "carry" else self.raw_state if self.raw_fields else self.acc
        inputs, outputs = dict(inputs), {}
        for field, source, destination in body["carry"]:
            if field not in step.work.state:
                raise ValueError(f"{self.op.name}: Work does not own carried field {field}")
            inputs[source] = outputs[destination] = state[field]
        self._launch_generated(body["spec"], inputs, outputs, self.mask_bases[step.s] if self.mask_bases else ())

    def _launch_generated(self, spec, inputs, outputs, bases=()):
        import ctypes
        from autokernel.codegen.general import adapter_words, compile_spec

        key = spec["fn"]
        k = self.generated_kernels.get(key)
        if k is None:
            k = self.generated_kernels[key] = compile_spec(spec)
        ins, outs = spec["inputs"], spec["outputs"]
        ptrs = [inputs[n].data_ptr() for n in ins] + [outputs[n].data_ptr() for n in outs] + [0, 0]
        ptrs += adapter_words(ins, outs)
        ptrs = (ctypes.c_ulonglong * len(ptrs))(*ptrs)
        words = (ctypes.c_longlong * len(bases))(*bases) if bases else None
        rc = k["launch"](ptrs, words, len(bases), min(spec["grid"], self.generated_sms), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"{self.op.name}: carried kernel launch returned {rc}")

    def _accumulate_in_place(self, step, bound, x):
        """a step of a GEMM-shaped library einsum whose one output is plain-sum accumulated: cuBLAS adds the step's
        product into the fp32 accumulator itself (beta = 1, the step price of price/serial._library_compute) instead
        of writing it into the zeroed work buffer and adding that.  False: not such a step (the general path runs)"""
        if self.merge_contract is not None or bound.kind != "einsum" or len(bound.outputs) != 1:
            return False
        o = bound.outputs[0]
        if o not in self.accs or o not in step.work.state:
            return False
        shape = self.work_values[step.s][o].shape
        if self.acc[o].numel() != math.prod(shape):
            return False
        return lib.gemm_acc32(self.g, bound, x, self.acc[o].view(shape))

    def compute(self, step, ins):
        """Run the step's frozen regional leaf, binding any carried state to its ports."""
        s = step.s
        x = self.step_inputs(s, ins)
        outs = self.outs
        leaf = self.members[step.work.frag]
        if leaf.body.impl == "gen":
            self._run_carried(step, leaf, x)
            return
        bound = self.library_members[step.work.frag]
        if self._accumulate_in_place(step, bound, x):
            return
        regions = {t: self.in_region(t, s) for t in bound.inputs}
        regions.update({o: self.val_region(o, s) for o in bound.outputs})
        # a stored (or collectively merged) value whose step region is one contiguous block of the output is written
        # there by the library call itself, not into the work buffer and copied after
        work = dict(self.work_values[s])
        placed = {}
        for o in (*self.stores, *(self.partials if self.site == "collective" else ())):
            if o in work and o in outs:
                v = self.rc_out[(s, o)].view_into(outs[o])
                if v is not None and v.dtype == work[o].dtype:
                    work[o] = placed[o] = v.view(work[o].shape)
        vals = lib._run_bound_op(self.g, bound, x, work,
                                 meta=dict(impl=leaf.body.impl, regions=regions,
                                           merge_contract=self.merge_contract, workspace=self.merge_workspace))

        def put(o):
            if o not in placed or vals[o].data_ptr() != placed[o].data_ptr():
                self.rc_out[(s, o)].put(outs[o], vals[o])
        for o in self.stores:
            put(o)
        local_state = {o: self.acc[o] for o in step.work.state if o in self.accs}
        if local_state:
            merge_outputs(self.g, bound, local_state, vals, self.merge_contract, self.merge_workspace)
        if self.site == "collective":
            for o in self.partials:
                put(o)
        elif self.site == "owner_acc":
            pack = self.pack_v[self._output_slot(step)]
            for o in step.work.state:
                if o in pack:
                    target = pack[o]
                    target.copy_(vals[o].reshape(target.shape))
        elif self.site == "carry":
            cv = self.carry_v[self._output_slot(step)]
            carried_state = {o: cv[o] for o in step.work.state if o in cv}
            merge_outputs(self.g, bound, carried_state, vals, self.merge_contract, self.merge_workspace)

    # ------------------------------------------------------------------------------------------- rule-3 delivery
    def deliver(self, s):
        """owner_acc: my step-s partial to the owner of its block; the partial of my block from the unit that
        processed it at this step, added (or lse-folded) into my accumulator (outbound stream)"""
        outgoing, incoming = self.steps[s].deliver, self.incoming[s]
        if s >= self.c and s not in self.delivery_steps:
            return
        if s < self.c:                                   # my own block: no traffic anywhere in the group
            if self.steps[s].skip:
                return
            rxv = self.pack_v[self._output_slot(self.steps[s])]
        elif self.ce_push:
            n = self.pack_n
            if outgoing:
                piece = outgoing[0]
                _, index, value = piece.event
                off = (index - self.c) * n
                self.rx_peers[piece.dst][off:off + n].copy_(self.pack[piece.slot])
                write_value(self.fl_peers[piece.dst], index, value)
            if not incoming:
                return
            _, index, value = incoming[0].event
            wait_value(self.fl_mine, index, value)
            off = (index - self.c) * n
            rxv = self._views(self.rx_all[off:off + n])
        else:
            self._exchange([(outgoing[0].dst, self.pack[outgoing[0].slot])] if outgoing else [],
                           (incoming[0].src[0], self.rx) if incoming else None, self.pack_dt)
            if not incoming:
                return
            rxv = self.rx_v
        if s < self.c:
            tensors = tuple(rxv)
            merge = "lse" if self.merge_contract is not None else "sum"
        else:
            tensors = tuple(piece.tensor for piece in incoming)
            merge = incoming[0].merge
        if merge == "sum":
            for o in tensors:
                self.rc_own[s, o].put(self.acc[o], rxv[o], add=True)
            return
        destinations = {}
        for o in tensors:
            rc = self.rc_own[s, o]
            scratch = self.delivery_targets.get(o) if not _is_view(rc) else None
            # Older plans may have no declared destination scratch.
            target = None if scratch is None else scratch[:math.prod(rc.shape)].view(rc.shape)
            destinations[o] = rc.take(self.acc[o], out=target)
        values = {o: rxv[o].reshape(dst.shape) for o, dst in destinations.items()}
        merge_outputs(self.g, self.op, destinations, values, self.merge_contract, self.delivery_merge)
        for o, dst in destinations.items():
            rc = self.rc_own[s, o]
            if not _is_view(rc):
                rc.put(self.acc[o], dst)

    def carry_in(self, s):
        """Exchange step s's packed state for the next visit to its carry slot."""
        sent, received = self.steps[s].deliver[0], self.incoming[s][0]
        self._exchange([(sent.dst, self.carry[sent.slot])], (received.src[0], self.rx), self.pack_dt)
        self.carry[received.slot].copy_(self.rx)

    # ------------------------------------------------------------------------------------------- run
    def run(self, ins: dict, outs: dict):
        from autokernel.runtime.step_exec import StepExec
        if not hasattr(self, "executor"):
            self.executor = StepExec._for_serial(self)
        self.executor.run(ins, outs)

    def begin(self, outs):
        self.outs = outs
        site = self.site
        if self.raw_fields:
            states = self.carry_v if site == "carry" else (self.raw_state,)
            for state in states:
                for name, _, _, kind in self.raw_fields:
                    state[name].fill_(-math.inf if kind == "max" else 0.0)
            return
        stat = self.normalized[1] if self.normalized else None
        for o, a in self.acc.items():
            a.fill_(-math.inf if o == stat else 0.0)
        if any(step.skip for step in self.steps):
            for o in self.stores + (self.partials if site == "collective" else []):
                outs[o].fill_(-math.inf if o == stat else 0.0)
        if site == "carry":
            for cv in self.carry_v:
                for o, v in cv.items():
                    v.fill_(-math.inf if o == stat else 0.0)

    def finish(self, ins=None):
        outs = self.outs
        if self.finalizer is not None:
            state_inputs = {source for _, source, _ in self.finalize_ports}
            resident = {t: self.dense_inputs[t].copy_(ins[t]) for t in self.finalizer["inputs"] if t not in state_inputs}
            states = self.carry_v if self.site == "carry" else (self.raw_state,)
            for j, state in enumerate(states):
                inputs = {**resident, **{source: state[field] for field, source, _ in self.finalize_ports}}
                values = self.finish_values or outs
                self._launch_generated(self.finalizer, inputs, values)
                for o in self.finish_values:
                    self.rc_finish[j, o].put(outs[o], values[o])
            return
        for o in self.accs:
            outs[o].copy_(self.acc[o].reshape(outs[o].shape))
        if self.site == "owner_acc":
            for o in self.partials:
                outs[o].copy_(self.acc[o].reshape(outs[o].shape))
        elif self.site == "carry":
            for j in range(self.c):
                for o in self.partials:
                    rc = self.rc_finish[j, o]
                    rc.put(outs[o], self.carry_v[j][o].reshape(rc.shape))
