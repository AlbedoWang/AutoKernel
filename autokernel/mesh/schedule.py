"""Schedule, transfers, live ranges and memory, for a *complete*
assignment.  This is the reference evaluator the solver's linear memory rows and the executor's static
allocator must both agree with.

Fixed canonical order: forward ops in program order, backward ops as autodiff emitted them (reverse program
order, dgrad before wgrad), optimizer ops last.  One segment per op (clusters merge segments in search/).

A *transfer* is one materialized reshard of a tensor into one destination layout; every consumer that
requires that layout reads the same transfer (one all-gather of Xn feeds q, k and v).  A forward transfer
reused by the backward is either kept alive (memory) or redone (its reshard runs again in the backward).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from autokernel.mesh.ir import Graph, Illegal, Layout, Op, Tensor, Tiling, alloc_bytes, bytes_local, layout_of, replicated
from autokernel.mesh.frag import LAMPORT_IMPLS, Frag
from autokernel.mesh.transfer import Transfer as BlockTransfer, derive_transfer


def reshard(g, src, dst):
    """The same block transfer used by candidate construction, independent of mesh dimensionality."""
    return derive_transfer(g, dst.tensor, src, dst)

MEM_MODEL = dict(weight=2, master=4, opt=8, grad=0)       # resident bytes per parameter element (bf16 weight,
                                                           # fp32 master, Adam m+v); gradients are produced tensors
                                                           # with their own live ranges, so grad=0 here


def resident_bytes_per_elt(g, w, mem_model=MEM_MODEL):
    """resident bytes per element of parameter w: the full model (weight + master + optimizer state) when the graph
    updates w (an optimizer op reads it), else its own storage only (an inference graph's weights, a KV cache)"""
    upd = getattr(g, "_updated_params", None)
    if upd is None or upd[0] != len(g.ops):
        upd = (len(g.ops), {o.inputs[0] for o in g.ops if o.phase == "opt"})
        g._updated_params = upd
    if w in upd[1]:
        return mem_model["weight"] + mem_model["master"] + mem_model["opt"] + mem_model["grad"]
    return g.tensors[w].esize


def checked_tensors(g):
    """Produced outputs retained by the runtime's end-of-step checks (optimizer updates alias parameters)."""
    tensors = set(g.outputs)
    tensors.update(o.inputs[1] for w in g.params for o in g.ops if o.name == f"opt_{w}")
    return {t for t in tensors if g.producer(t) is not None and g.producer(t).phase != "opt"}


def _checked_statistics(g, checked, requested, produced):
    """Statistics consumed at the end of the step by checked coupled LSE partials."""
    from autokernel.mesh.egraph import value_sources
    from autokernel.mesh.partial import _prefix_statistics, _statistic_layout

    layouts = [(t, requested.get(t, produced[t])) for t in checked.intersection(produced)]
    for t, layout in requested.items():
        if t in g.outputs and g.producer(t) is None:
            layouts.extend((source, layout) for source in value_sources(g, t)
                           if source in produced and g.producer(source) is not None)
    statistics = set()
    for t, layout in layouts:
        prod = g.producer(t)
        if len(prod.stats) != 1 and not _prefix_statistics(g, prod):
            continue
        wanted = _statistic_layout(g, t, layout)
        if wanted is not None and wanted == produced.get(wanted.tensor):
            statistics.add(wanted.tensor)
    return statistics


def _output_phase(g, tensor):
    producer = g.producer(tensor)
    if producer is not None:
        return producer.phase
    ex = g.extraction
    if ex is not None and tensor in g.outputs and tensor in ex.sources:
        phases = {op.phase for t in ex.sources[tensor] if (op := g.producer(t)) is not None}
        if len(phases) > 1:
            raise Illegal(f"{tensor}: output sources span multiple phases")
        return next(iter(phases), "fwd")
    return None


# transfer kinds that run blocking on the consumer's first segment (the compute stream): the library collective and the
# one-shot Lamport exchanges (SM kernels); every other non-fused kind is an async window
BLOCKING_KINDS = ("lib", *LAMPORT_IMPLS)


@dataclass(frozen=True)
class Realization:
    kind: str = "lib"                 # ident | lib | async | prefetch | copy_ce | copy_sm | fused_consumer:* | fused_producer:*
    depth: int = 0                    # async: segments before the consumer (prefetch) / after the producer (deferred)
    chunks: int = 1
    deferred: bool = False            # async after the producer (gradient reduce-scatter)
    sync: str = ""                    # fused realizations: "" (default for the machine) | "kernel" | "memop"


@dataclass
class Transfer:
    tensor: str
    producer: str                     # producing op name, or "param:<w>" / "input"
    kind: str                         # act | saved | param | input | grad
    src: Layout
    dst: Layout
    rs: BlockTransfer
    consumers: list = field(default_factory=list)     # op names
    c_segs: list = field(default_factory=list)
    p_seg: int = -1
    real: Realization = Realization()
    keep: bool = False                # forward transfer kept alive for its backward consumers
    _phase: str = "mixed"
    mode: str = ""                    # input port's absorbed edge program; empty means materialized
    frag: Frag | None = None          # selected construction; absent in legacy assignments

    @property
    def phase(self):
        """phase of this transfer's consumers (fwd | bwd | opt); mixed before split_phases"""
        return self._phase

    @property
    def key(self):
        key = (self.phase, self.producer, self.tensor, str(self.dst))
        return key + (self.mode,) if self.mode else key

    @property
    def port(self):
        return (self.tensor, self.dst, self.mode)

    @property
    def identity(self):
        return self.rs.identity and not (self.frag and any(b.name == "dst" for b in self.frag.buffers))

    def instance_name(self):
        return f"{self.tensor}@{self.dst}"


@dataclass
class Assignment:
    tilings: dict                     # op -> Tiling
    resident: dict = field(default_factory=dict)      # param -> Layout
    input_layouts: dict = field(default_factory=dict) # graph input tensor -> Layout
    real: dict = field(default_factory=dict)          # Transfer.key -> Realization
    keep: set = field(default_factory=set)            # Transfer.key kept from forward to backward
    recompute: set = field(default_factory=set)       # saved tensors recomputed in the backward (SAC)
    output_layouts: dict = field(default_factory=dict)  # graph output tensor -> required Layout
    folded: set = field(default_factory=set)            # ops absorbed into a consumer's kernel prologue (clusters)
    step_real: dict = field(default_factory=dict)       # serial op -> steps.StepReal (fetch route, rule-3 merge site)
    modes: dict | None = None          # selected input/output modes per op; None for legacy plan records
    frags: tuple[Frag, ...] = ()       # selected constructed executions, including free-view transfers
    segments: tuple = ()             # same idx/op/phase records as runtime.Plan; names bind fragment positions
    graph: dict | None = None        # constructed extraction graph; legacy plans reconstruct their original workload


def order(g: Graph):
    """canonical segment order: op names"""
    fwd = [o.name for o in g.ops if o.phase == "fwd"]
    bwd = [o.name for o in g.ops if o.phase == "bwd"]
    opt = [o.name for o in g.ops if o.phase == "opt"]
    return fwd + bwd + opt


def opt_tiling(g: Graph, op, resident: Layout) -> Tiling:
    """the optimizer op's tiling is dictated by the parameter's resident layout"""
    mp = tuple((u, st.axis, st.dist) for u, st in resident.per_unit if st.kind == "S")
    return Tiling("mesh", op.name, mp)


def effective_tiling(g: Graph, asg: Assignment, op):
    for f in asg.frags:
        if f.kind == "op" and f.body.impl in ("gen", "program") and op.name in f.key:
            return dict(dict(f.body.args)["tilings"])[op.name]
        if f.kind == "op" and f.key[0] == op.name:
            return dict(f.body.args)["tiling"]
    if op.phase == "opt":
        return opt_tiling(g, op, asg.resident.get(op.inputs[0], replicated(g, op.inputs[0])))
    return asg.tilings[op.name]


def produced_layout(g: Graph, asg: Assignment, op, o: str) -> Layout:
    """the layout op produces o in: the tiling's projection, for a serial op's rule-3 partial the one its merge site
    leaves (owner_acc / carry: complete at the block owner / last holder); an output the op's kernel multicast-stores
    (boundary mode mcst: every rank's row block written into every rank's copy) is produced gathered -- the kernel
    entry's output layout, as the search priced it and the lowering allocates it"""
    for f in asg.frags:
        if f.kind == "op" and f.body.impl in ("gen", "program") and op.name in f.key:
            port = next((p for p in f.outs if p.tensor == o), None)
            if port is not None:
                return port.layout
            break
        if f.kind == "op" and f.key[0] == op.name:
            return next(p.layout for p in f.outs if p.tensor == o)
    for k in getattr(asg, "kernels", None) or ():
        if op.name in k.get("ops", ()) and (k.get("modes") or {}).get(o) == "mcst" and o in (k.get("outs") or {}):
            from autokernel.search.export import layout_from_json
            return layout_from_json(o, k["outs"][o])
    t = effective_tiling(g, asg, op)
    sr = (getattr(asg, "step_real", None) or {}).get(op.name) if t.mesh_serial else None
    return layout_of(g, o, t, "out", merge_site=sr.merge_site if sr is not None else None)


def _saved_transfers(g, asg):
    selected = {}
    pushed = {}
    for frag in asg.frags:
        if frag.kind != "xfer" or frag.body.impl == "prefetch":
            continue
        rs = dict(frag.body.args)["transfer"]
        t, ph, _, _, real, p_seg, first, last = frag.key
        prod = g.producer(rs.src.tensor)
        producer = prod.name if prod else (f"param:{t}" if t in g.params else "input")
        kind = "param" if t in g.params else ("input" if prod is None else "act")
        if prod and prod.phase == "fwd" and ph != "fwd":
            kind = "saved"
        if prod and ph == "opt":
            kind = "grad"
        tr = Transfer(t, producer, kind, rs.src, rs.dst, rs, c_segs=[first, last], p_seg=p_seg,
                      real=Realization(*real), keep=(producer, t, str(rs.dst)) in asg.keep, _phase=ph,
                      mode="" if frag.outs[0].mode == "mat" or real[0].startswith("fused_producer:push") else frag.outs[0].mode,
                      frag=frag)
        if tr.real.kind.startswith("fused_producer:push"):
            if t in pushed:
                raise Illegal(f"duplicate selected producer delivery {t}")
            pushed[t] = tr
            continue
        key = (t, ph, str(rs.dst), tr.mode)
        if key in selected:
            raise Illegal(f"duplicate selected transfer {key}")
        selected[key] = tr
    return selected, pushed


def bind_transfers(g: Graph, asg: Assignment):
    """Bind complete saved fragments to consumers. None indicates an assignment needing legacy construction."""
    if not asg.segments or not asg.frags:
        return None
    ops = [f for f in asg.frags if f.kind == "op"]
    covered = {name for f in ops for name in f.key}
    if ({s["op"] for s in asg.segments} - asg.folded - covered
            or any(set(k["ops"]) - covered for k in getattr(asg, "kernels", ()) or ())
            or any(f.steps is not None and f.steps.source == "serial" and not dict(f.body.args).get("members")
                   for f in ops)):
        return None
    selected, pushed = _saved_transfers(g, asg)
    materialized = set(asg.input_layouts.items()) | set(asg.resident.items())
    materialized.update((p.tensor, pushed[p.tensor].dst if p.tensor in pushed else p.layout)
                        for f in ops for p in f.outs)

    def consume(t, layout, mode, phase, consumer):
        tr = selected.get((t, phase, str(layout), mode))
        if tr is None and phase == "bwd":
            kept = selected.get((t, "fwd", str(layout), mode))
            if kept is not None and kept.keep:
                tr = kept
        if t in pushed:
            pushed[t].consumers.append(consumer)
        if tr is not None:
            tr.consumers.append(consumer)
            return True
        return not mode and (t, layout) in materialized

    for f in ops:
        state = asg.segments[f.place.seg]
        for p in f.ins:
            if not consume(p.tensor, p.layout, "" if p.mode == "mat" else p.mode, state["phase"], state["op"]):
                return None
    for t, lay in asg.output_layouts.items():
        phase = _output_phase(g, t)
        if phase is not None and not consume(t, lay, "", phase, f"out:{t}"):
            return None
    for t, tr in pushed.items():
        if not tr.consumers or t in g.outputs and t not in asg.output_layouts:
            tr.consumers.append(f"out:{t}")
    return [*pushed.values(), *selected.values()]


def derive_transfers(g: Graph, asg: Assignment):
    """Derive legacy assignments' transfers and bind those already saved as fragments."""
    from autokernel.mesh.recompute import for_assignment
    g = for_assignment(g, asg)
    seq = order(g)
    from autokernel.mesh.egraph import optional_ops
    inactive = optional_ops(g) & asg.folded
    pos = {n: i for i, n in enumerate(seq)}
    op_frags = {n: f for f in asg.frags if f.kind == "op" for n in f.key}
    pos.update({n: f.place.seg for n, f in op_frags.items() if f.body.impl in ("gen", "program")})
    selected, pushed = _saved_transfers(g, asg)
    out_layout = {}
    for n in seq:
        if n in inactive:
            continue
        op = g.op_by_name(n)
        for o in op.outputs:
            out_layout[o] = produced_layout(g, asg, op, o)
    trs: dict = {(tr.producer, t, str(tr.dst), ""): tr for t, tr in pushed.items()}
    # A selected pushed producer delivers a row shard even when no consumer requests that shard.
    # Its native partial is private to the producer edge; subsequent transfers start at the delivered layout.
    for key, real in asg.real.items():
        if real.kind not in ("fused_producer:push", "fused_producer:push_lib"):
            continue
        prod, t, dsts = key if len(key) == 3 else key[1:4]
        if t in pushed and pushed[t].frag is not None:
            continue
        from autokernel.search.caps import edge_layout, mode_cap
        src = out_layout[t]
        dst = edge_layout(g, mode_cap("push", "out"), t, src)
        if dst is None or str(dst) != dsts or t in pushed:
            raise Illegal(f"{prod}: invalid pushed output {t}@{dsts}")
        tr = Transfer(t, prod, "act", src, dst, reshard(g, src, dst), p_seg=pos[prod], real=real)
        pushed[t] = tr
        trs[(prod, t, dsts, "")] = tr
    for t, tr in pushed.items():
        out_layout[t] = tr.dst
    for n in seq:
        if n in inactive:
            continue
        op = g.op_by_name(n)
        frag = op_frags.get(n)
        if frag is not None and frag.body.impl in ("gen", "program") and n != dict(frag.body.args)["anchor"]:
            continue
        t = effective_tiling(g, asg, op)
        ports = {p.tensor: p.layout for p in op_frags[n].ins} if n in op_frags else {}
        for i in ports if frag is not None and frag.body.impl in ("gen", "program") else op.inputs:
            dst = ports[i] if ports else layout_of(g, i, t, "in")
            mode = next((p.mode for p in op_frags[n].ins if p.tensor == i and p.mode != "mat"), "") if n in op_frags \
                else (asg.modes or {}).get(n, {}).get(i, "")
            if i in pushed and (pushed[i].frag is not None or dst != pushed[i].dst or mode):
                pushed[i].consumers.append(n)
                if pushed[i].frag is None:
                    pushed[i].c_segs.append(pos[n])
            frozen = selected.get((i, op.phase, str(dst), mode))
            if frozen is None and op.phase == "bwd":
                kept = selected.get((i, "fwd", str(dst), mode))
                if kept is not None and kept.keep:
                    frozen = kept
            if frozen is not None:
                frozen.consumers.append(n)
                continue
            if i in g.params:
                src, prod, kind = asg.resident.get(i, replicated(g, i)), f"param:{i}", "param"
            elif g.producer(i) is not None:
                source = i
                original = getattr(g, "recompute_aliases", {}).get(i)
                if original is not None:
                    pk = g.producer(original).name
                    key = (op.phase, pk, i, str(dst)) + ((mode,) if mode else ())
                    if key in asg.real:
                        source = original
                p = g.producer(source)
                src, prod = out_layout[source], p.name
                kind = "saved" if (p.phase == "fwd" and op.phase != "fwd") else ("grad" if op.phase == "opt" else "act")
            else:
                src, prod, kind = asg.input_layouts.get(i, replicated(g, i)), "input", "input"
            key = (prod, i, str(dst), mode)
            tr = trs.get(key)
            if tr is None:
                try:
                    rs = reshard(g, src, dst)
                    hop_src = src
                except Illegal:
                    # no direct reshard (e.g. shard -> partial): go through another layout of this tensor that
                    # some consumer of the same phase needs and from which `dst` is a free view (embed / slice)
                    hop_src = _hop_source(g, i, src, dst, n, seq, pos, asg)
                    if hop_src is None:
                        raise
                    hk = (prod, i, str(hop_src), "")
                    if hk not in trs:
                        trs[hk] = Transfer(i, prod, kind, src, hop_src, reshard(g, src, hop_src), p_seg=pos.get(prod, -1))
                        trs[hk].keep = hk[:3] in asg.keep
                    trs[hk].consumers.append(n)            # the hop's buffer must live until this consumer
                    trs[hk].c_segs.append(pos[n])
                    rs = reshard(g, hop_src, dst)
                tr = Transfer(i, prod, kind, hop_src, dst, rs, p_seg=pos.get(prod, -1), mode=mode)
                tr.keep = not mode and (prod, i, str(dst)) in asg.keep
                trs[key] = tr
            tr.consumers.append(n)
            tr.c_segs.append(pos[n])
    for t, dst in asg.output_layouts.items():
        prod = g.producer(t)
        phase = _output_phase(g, t)
        if phase is None:
            continue
        if t in pushed and (pushed[t].frag is not None or dst != pushed[t].dst):
            pushed[t].consumers.append(f"out:{t}")
            if pushed[t].frag is None:
                pushed[t].c_segs.append(len(seq) - 1)
        frozen = selected.get((t, phase, str(dst), ""))
        if frozen is not None:
            frozen.consumers.append(f"out:{t}")
            continue
        if prod is None:
            raise Illegal(f"{t}: extracted output requires a saved transfer binding")
        src = out_layout[t]
        key = (prod.name, t, str(dst), "")
        tr = trs.get(key)
        if tr is None:
            tr = Transfer(t, prod.name, "act", src, dst, reshard(g, src, dst), p_seg=pos[prod.name])
            trs[key] = tr
        tr.consumers.append(f"out:{t}")
        tr.c_segs.append(len(seq) - 1)
    for t, tr in pushed.items():
        if not tr.consumers or (t in g.outputs and t not in asg.output_layouts):
            tr.consumers.append(f"out:{t}")
            if tr.frag is None:
                tr.c_segs.append(len(seq) - 1 if t in g.outputs else tr.p_seg)
    out = list(trs.values())
    phase_of = {n: g.op_by_name(n).phase for n in seq}
    phase_of.update({f"out:{t}": (_output_phase(g, t) or "fwd")
                     for t in set(asg.output_layouts) | set(pushed)})
    for tr in out:
        if tr.frag is not None:
            continue
        phs = {phase_of[c] for c in tr.consumers}
        tr._phase = phs.pop() if len(phs) == 1 else "mixed"
        if (f"out:{tr.tensor}" in tr.consumers and tr.rs.identity and
                (tr.rs.pattern == "slice" or tr.rs.embed or tr.src.per_unit != tr.dst.per_unit)):
            from autokernel.mesh.frag import xfer_frag
            # Legacy output requirements predate saved buffers. Construct the same copy used by search.
            tr.real = Realization("lib")
            frag = xfer_frag(g, tr.tensor, tr.src, tr.dst, tr.real, tr.p_seg, tr.c_segs,
                             [phase_of[n] for n in seq], phase=tr.phase)
            if tr.src != out_layout[tr.tensor]:
                frag = replace(frag, body=replace(frag.body, args=(*frag.body.args, ("via_need", True))))
            tr.frag = frag
        else:
            _assign_real(asg, tr)
    return out + list(selected.values())


def _hop_source(g, t, src, dst, consumer, seq, pos, asg):
    """a layout of tensor t required by another consumer in the same phase, reachable from src and giving
    dst for free (slice / embed); None if there is none"""
    phase = g.op_by_name(consumer).phase
    for n in seq:
        op = g.op_by_name(n)
        if op.phase != phase or t not in op.inputs:
            continue
        lay = layout_of(g, t, effective_tiling(g, asg, op), "in")
        if str(lay) == str(dst):
            continue
        try:
            reshard(g, src, lay)
            rs2 = reshard(g, lay, dst)
        except Illegal:
            continue
        if all(p.kind in ("identity", "slice", "embed") for p in rs2.steps):
            return lay
    return None


def _assign_real(asg, tr):
    """The input mode is part of a need's identity; legacy records use four- or three-part keys."""
    k4 = (tr.phase, tr.producer, tr.tensor, str(tr.dst))
    k3 = (tr.producer, tr.tensor, str(tr.dst))
    if tr.mode:
        tr.real = Realization() if tr.phase == "mixed" else asg.real[k4 + (tr.mode,)]
    else:
        tr.real = asg.real.get(k4, asg.real.get(k3, Realization("ident" if tr.rs.identity else "lib")))


def split_phases(g: Graph, trs, asg=None):
    """a forward transfer with forward and backward consumers becomes two (unless kept): the backward
    one redoes the reshard.  Returns the expanded list."""
    from autokernel.mesh.schedule import Assignment as _A
    asg = asg or _A({})
    seq = order(g)
    nfwd = sum(1 for o in g.ops if o.phase == "fwd")
    out = []
    for tr in trs:
        if tr.frag is not None:
            out.append(tr)
            continue
        fw = [(c, s) for c, s in zip(tr.consumers, tr.c_segs) if s < nfwd]
        bw = [(c, s) for c, s in zip(tr.consumers, tr.c_segs) if s >= nfwd]
        _assign_real(asg, tr)
        if tr.real.kind.startswith("fused_producer"):
            # absorbed into its producer (a pushed reduce-scatter): the producer emits the result layout, and a
            # backward consumer (e.g. a recomputed op) reads that result -- it cannot be redone without the producer
            out.append(tr)
            continue
        if fw and bw and not tr.keep and (not tr.identity or tr.mode):
            a = Transfer(tr.tensor, tr.producer, tr.kind, tr.src, tr.dst, tr.rs, [c for c, _ in fw], [s for _, s in fw],
                         tr.p_seg, tr.real, False, "fwd", tr.mode)
            b = Transfer(tr.tensor, tr.producer, "saved" if tr.kind == "act" else tr.kind, tr.src, tr.dst, tr.rs,
                         [c for c, _ in bw], [s for _, s in bw], tr.p_seg, tr.real, False,
                         "opt" if all(s >= nfwd and g.op_by_name(seq[s]).phase == "opt" for _, s in bw) else "bwd", tr.mode)
            _assign_real(asg, a)
            _assign_real(asg, b)
            out += [a, b]
        else:
            out.append(tr)
    return out


def volume_cost(g: Graph, trs):
    """Alpa-style total bytes over all transfers (the cost of the volume-only ablation)"""
    return sum(t.rs.algo_bytes(g) for t in trs)


def memory_profile(g: Graph, asg: Assignment, trs=None, mem_model=MEM_MODEL):
    """bytes resident on one unit at every segment: parameters (+master, opt state, grads), produced
    tensors between production and last use (saved activations across fwd->bwd unless recomputed), and
    transfer destination buffers (blocking: consumer segment(s); async: issue..consume; kept: to last use)."""
    from autokernel.mesh.recompute import for_assignment
    g = for_assignment(g, asg)
    if trs is None:
        trs = bind_transfers(g, asg)
        if trs is None:
            trs = split_phases(g, derive_transfers(g, asg), asg)
    seq = order(g)
    S_ = len(seq)
    nfwd = sum(1 for o in g.ops if o.phase == "fwd")
    base = sum(alloc_bytes(g, asg.input_layouts.get(t, replicated(g, t))) for t in g.inputs)
    from autokernel.mesh.egraph import optional_residents
    optional = optional_residents(g)
    for w in g.params:
        if w in optional and w not in asg.resident:
            continue
        lay = asg.resident.get(w, replicated(g, w))
        n = bytes_local(g, lay) // g.tensors[w].esize
        base += n * resident_bytes_per_elt(g, w, mem_model)
    from autokernel.mesh.frag import op_frag, serial_frag
    from autokernel.mesh.ledger import op_scratch, optimizer_reserve, serial_scratch, workspace_groups
    from autokernel.mesh.steps import StepReal
    selected = {f.key[0]: f for f in asg.frags if f.kind == "op"}
    producer_segments = {port.tensor: f.place.seg for f in selected.values() for port in f.outs}
    scratch = []
    for op in g.ops:
        if op.name in asg.folded:
            continue
        tiling = effective_tiling(g, asg, op)
        if op.phase == "opt" and op.name not in selected:
            selected[op.name] = op_frag(g, (op.name,), {op.name: tiling}, {})
        if not tiling.mesh_serial:
            continue
        frag = selected.get(op.name)
        if frag is None:
            sr = asg.step_real.get(op.name)
            frag = serial_frag(g, op, tiling, StepReal(sr.route, sr.merge_site) if sr else StepReal(),
                               getattr(sr, "mover", "nccl") if sr else "nccl")
            selected[op.name] = frag
        scratch.append(serial_scratch(frag))
    base += sum(max((b[space] for b in scratch), default=0) for space in ("local", "symm", "flags"))
    base += sum(b.bytes for b, _ in workspace_groups([*selected.values(), *(tr.frag for tr in trs)]))
    base -= sum(optimizer_reserve(f, mem_model) for f in selected.values())
    mem = [base] * S_
    for f in {f.digest: f for f in selected.values()}.values():         # a library leaf's work / merge scratch
        for s, b in op_scratch(f, S_).items():
            mem[s] += b
    # produced tensors: [producer, last consumer] in the producer's layout
    last = {t: s for t, s in producer_segments.items() if g.producer(t).phase != "opt"}
    covered = {n for f in selected.values() for n in f.key}
    for op in g.ops:
        if op.phase != "opt" and op.name not in covered and op.name not in asg.folded:
            for t in op.outputs:
                last[t] = seq.index(op.name)
    for tr in trs:
        if tr.kind in ("act", "saved", "grad"):
            sources = [port.tensor for port in tr.frag.ins] if tr.frag is not None else [tr.src.tensor]
            if tr.frag is not None and dict(tr.frag.body.args).get("via_need"):
                sources = sources[1:]
            # (the MILP's rule, Xfer._source_read_end: a view and a fused transfer read their source until their last
            # consumer; a copy reads it only until the copy has run)
            copy_end = (tr.frag.place._copy_read_end if tr.frag is not None and tr.real.kind != "ident"
                        and not tr.real.kind.startswith("fused") else None)
            for source in sources:
                if g.producer(source) is None:
                    continue
                for c in tr.c_segs:
                    if c >= nfwd and source in asg.recompute:
                        continue
                    last[source] = max(last.get(source, -1), c if copy_end is None else min(c, copy_end))
    last.update({t: S_ - 1 for t in checked_tensors(g)})
    for t, c in last.items():
        prod = g.producer(t)
        p = producer_segments.get(t, seq.index(prod.name))
        edge = next((tr.frag for tr in trs if tr.tensor == t and tr.real.kind.startswith("fused_producer:push")
                     and tr.frag is not None), None)
        from autokernel.runtime.alloc import _ceil       # (allocations are aligned: the MILP's rows and the arena)
        b = sum(b.bytes for b in edge.buffers if b.space == "local") if edge else _ceil(alloc_bytes(g, produced_layout(g, asg, prod, t)))
        for s in range(p, c + 1):
            mem[s] += b
    # buffers in the peer-accessed (symmetric) space are held for the whole step: the runtime never reuses them
    # (runtime/alloc.PEER_SPACES -- a peer reads or writes them on its own timeline): a transfer absorbed into a kernel
    # or a chunked library program stages its source / destination there; a multicast-stored output and the inputs a
    # consumer folds through the peer axis live there
    S_all = len(mem)
    for k in getattr(asg, "kernels", None) or ():
        for t, v in (k.get("modes") or {}).items():
            peer = []
            if v == "mcst" and t in (k.get("outs") or {}):
                from autokernel.search.export import layout_from_json
                peer.append(layout_from_json(t, k["outs"][t]))
            elif str(v).startswith("rfold:") and t in (k.get("ins") or {}):
                from autokernel.search.export import layout_from_json
                peer.append(layout_from_json(t, k["ins"][t]))
            for lay in peer:
                for s in range(S_all):
                    mem[s] += alloc_bytes(g, lay)
    # transfer destination buffers
    for tr in trs:
        if tr.identity:
            from autokernel.mesh.ledger import live_segments
            for b in tr.frag.buffers if tr.frag is not None else ():
                if b.name.startswith("context:"):
                    continue
                for s in live_segments(b, tr.frag.place, S_all):
                    mem[s] += b.bytes
            continue
        if tr.real.kind.startswith("fused"):
            b = sum(b.bytes for b in tr.frag.buffers
                    if not b.name.startswith("context:") and (not tr.real.kind.startswith("fused_producer:push") or b.space != "local")) \
                if tr.frag is not None else max(alloc_bytes(g, tr.src), alloc_bytes(g, tr.dst))
            for s in range(S_all):
                mem[s] += b
            continue
        if tr.real.kind in ("lib", "async", *LAMPORT_IMPLS) and tr.rs.pattern not in ("dispatch", "combine"):
            from autokernel.mesh.frag import xfer_frag
            from autokernel.mesh.ledger import live_segments
            frag = tr.frag or xfer_frag(g, tr.tensor, tr.src, tr.dst, tr.real, tr.p_seg, tr.c_segs,
                                       [g.op_by_name(n).phase for n in seq], phase=tr.phase)
            for buf in frag.buffers:
                if buf.name.startswith("context:"):
                    continue
                for s in live_segments(buf, frag.place, S_all):
                    mem[s] += buf.bytes
            continue
        b = alloc_bytes(g, tr.dst)
        c0, c1 = min(tr.c_segs), max(tr.c_segs)
        from autokernel.mesh.placement import xfer_place
        place = xfer_place(tr.p_seg, c0, c1, tr.real, [g.op_by_name(n).phase for n in seq])
        for s in place.live:
            mem[s] += b
    return mem


def describe(g: Graph, trs):
    lines = []
    for tr in trs:
        if not tr.identity:
            lines.append(f"{tr.producer:>16s} {tr.tensor:<12s} {str(tr.src):>12s} -> {str(tr.dst):<12s} {tr.rs.describe():<14s} "
                         f"{tr.kind:<6s} -> {','.join(tr.consumers)}")
    return "\n".join(lines)


def apply_recompute(g: Graph, asg: Assignment):
    """Load a fixed recompute graph; adapt old records that predate optional candidates.

    New assignments have empty `recompute`: their nodes and segments were constructed before solving. The
    legacy branch below is only for saved plans whose tensor-level SAC decisions need the old rewrite.
    """
    import copy
    from autokernel.kernel.expr import Tensor as Read, replace as replace_expr, walk
    from autokernel.mesh.recompute import for_assignment
    g = for_assignment(g, asg)
    if not asg.recompute:
        return g, asg
    g2 = copy.copy(g)
    g2.__dict__.pop("_partial_kg_memo", None)
    g2.__dict__.pop("_partial_contract_memo", None)
    g2.ops = list(g.ops)
    g2.tensors = dict(g.tensors)
    g2._prod = dict(g._prod)
    g2.saved = dict(g.saved)
    til = dict(asg.tilings)
    bwd_first = {}
    for i, o in enumerate(g2.ops):
        if o.phase != "fwd":
            for t in o.inputs:
                if t in asg.recompute and t not in bwd_first:
                    bwd_first[t] = i
    # process in order of first backward use so that chained recomputes stay well-formed
    for t in sorted(asg.recompute, key=lambda t: bwd_first.get(t, 1 << 30)):
        if t not in bwd_first:
            continue
        prod = g2.producer(t)
        rc_name = prod.name + "#rc"
        outs = tuple(o + "#rc" for o in prod.outputs)
        renamed = dict(zip(prod.outputs, outs))
        for o, o2 in zip(prod.outputs, outs):
            tt = g2.tensors[o]
            g2.tensors[o2] = Tensor(o2, tt.axes, tt.dtype, tt.role)
        spec = dict(prod.spec)
        if "rename" in spec:
            spec["rename"] = {(k + "#rc" if k in prod.outputs else k): v for k, v in spec["rename"].items()}
        if "stats" in spec:
            spec["stats"] = tuple(x + "#rc" for x in spec["stats"])
        roots = {renamed.get(n, n): root for n, root in prod.roots.items()}
        stats = {renamed.get(n, n): root for n, root in prod.stats.items()}
        op2 = Op(rc_name, prod.kind, prod.inputs, outs, prod.iter_axes, prod.contract_axes, spec, prod.linear_in, "bwd",
                 roots, stats)
        idx = bwd_first[t]
        g2.ops.insert(idx, op2)
        for o2 in outs:
            g2._prod[o2] = op2
        # backward consumers read the recomputed copies
        for j in range(idx + 1, len(g2.ops)):
            o = g2.ops[j]
            if o.phase == "fwd":
                continue
            if any(x in prod.outputs for x in o.inputs):
                new_in = tuple(renamed.get(x, x) for x in o.inputs)
                ren = dict(o.spec.get("rename", {}))
                for x in prod.outputs:
                    if x in ren:
                        ren[x + "#rc"] = ren.pop(x)
                sp = dict(o.spec)
                if ren:
                    sp["rename"] = ren
                reads = {n.id: Read(renamed[n.name], n.axes) for n in walk(o.roots.values())
                         if isinstance(n, Read) and n.name in renamed}
                roots = dict(zip(o.roots, replace_expr(o.roots.values(), reads)))
                stats = {n: roots[n] for n in o.stats}
                linear = tuple(renamed.get(x, x) for x in o.linear_in)
                updated = Op(o.name, o.kind, new_in, o.outputs, o.iter_axes, o.contract_axes, sp, linear, o.phase,
                             roots, stats)
                g2.ops[j] = updated
                g2._prod.update((name, updated) for name in updated.outputs)
        t0 = til[prod.name]
        til[rc_name] = Tiling(t0.level, rc_name, t0.map, t0.serial, t0.accept_partial)
        # later recomputes see the updated op list
        bwd_first = {}
        for i, o in enumerate(g2.ops):
            if o.phase != "fwd":
                for x in o.inputs:
                    if x in asg.recompute and x not in bwd_first:
                        bwd_first[x] = i
    asg2 = Assignment(til, asg.resident, asg.input_layouts, asg.real, asg.keep, set())
    return g2, asg2
