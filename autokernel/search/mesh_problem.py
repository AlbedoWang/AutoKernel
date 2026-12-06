"""The unified placement problem: candidates, variables and linear rows, solver-agnostic.

Sets (a cluster candidate covers one op, or several with Cand.cover_tilings):
  κ  cluster candidates  = (op, tiling)                    x[κ]       Σ_{κ ∋ op} x = 1
  ρ  resident layouts of parameter w                       z[w, ρ]    Σ_ρ z = 1
  (t, φ, λd)  tensor t needed in layout λd by consumers of phase φ ∈ {fwd, bwd, opt}
                                                           need[t,φ,λd] ≥ x[κ] for every consumer κ requiring λd
  (t, φ, λs, λd, r)  a transfer realizing that need from a source layout λs with realization r
                                                           Σ_{λs,r} y + keep[t,λd]·[φ=bwd] = need[t,φ,λd]
                                                           y ≤ (producer provides λs): Σ x[κ_prod: out=λs] | z[w,λs] | 1
  keep[t,λd]  the forward transfer's result kept for the backward (memory instead of a second transfer)
  ext[t]      a forward tensor kept alive (in its producer layout) until its backward consumers
  use[op]     optional recompute nodes have independent candidates and fixed backward segments
Segment rows (one segment per op, fixed canonical order):
  comp_s  = Σ T_κ x + Σ_blocking D y + Σ_async (γ-1) D y / |W|
  comm_s  = Σ_async scale·D·y over windows   (interval rows for |I| ≤ d_max+1)
  mem_s   = resident + produced tensors over their live ranges + kept/extended spans + transfer buffers
  min Σ t_s,  t_s ≥ comp_s,  Σ_{s∈I} t_s ≥ Σ_{s∈I} comm_s(I),  mem_s ≤ cap
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cache

from autokernel.mesh import candidates as C
from autokernel.mesh.ir import Graph, Illegal, Layout, S, Tiling, alloc_bytes, bytes_local, layout_of, replicated
from autokernel.mesh.egraph import optional_ops, optional_residents, value_sources
from autokernel.price.leaf_tables import stream_time
from autokernel.price.leaf import _cp_flash_time, _unread_statistic_saving, contention, leaf_key, measured, op_time
from autokernel.price.transfer import local_view_time, transfer_time
from autokernel.price.frag import _cost

from autokernel.search.caps import STREAM_CHUNKS, caps, edge_layout, legal, limit_op, mode_cap, source_matches
from autokernel.price.steps import edge_time
from autokernel.mesh.transfer import Transfer as BlockTransfer, derive_transfer
from autokernel.mesh.placement import Place, xfer_place
from autokernel.mesh.frag import LAMPORT_IMPLS, Frag, KernelContract, _step_work, edge_program, op_frag, xfer_frag
from autokernel.mesh.ledger import (live_segments, op_scratch, optimizer_reserve, peer_outputs, resident_allocation_bytes,
                                    serial_scratch, workspace_groups)
from autokernel.mesh.schedule import (BLOCKING_KINDS, MEM_MODEL, Realization, _checked_statistics, _output_phase,
                                     checked_tensors, opt_tiling, order)
from autokernel.runtime.alloc import _ceil
from autokernel.runtime.dispatch import SKIPS_UNREAD_STATISTIC, _cp_flash_fits, capable_impls

PHASES = ("fwd", "bwd", "opt")


@dataclass
class Cand:
    op: str
    tiling: Tiling
    seg: int
    time: float
    ins: dict                         # tensor -> Layout required
    outs: dict                        # tensor -> Layout produced
    out_bytes: dict                   # tensor -> bytes_local
    modes: dict = field(default_factory=dict)    # tensor -> "stream:c": input consumed as a fused gather stream
    link: float = 0.0                 # link seconds this candidate occupies in its own segment (fused transfer)
    cover_tilings: dict = field(default_factory=dict)   # other ops this cluster candidate covers -> their Tiling
    frag: Frag | None = None
    edges: tuple[Frag, ...] = ()      # absorbed inputs and mandatory producer deliveries
    prefetched: tuple[str, ...] = ()  # original inputs assumed resident in L2

    def in_key(self, t):
        return str(self.ins[t]) + (f"|{self.modes[t]}" if t in self.modes else "")

    @property
    def name(self):
        md = ",".join(f"{t}:{v}" for t, v in self.modes.items())
        warm = "|l2:" + ",".join(self.prefetched) if self.prefetched else ""
        return f"{self.op}|{self.tiling.describe()}" + (f"|{md}" if md else "") + warm


@dataclass(frozen=True)
class Xfer:
    phase: str
    real: Realization
    time: float
    bytes_dst: int
    c_last: int
    p_seg: int                        # producer segment (-1 for params / inputs)
    place: Place                     # constructed once; time, memory and slot rows read this placement
    transfer: BlockTransfer          # the exact block moves for this source and destination
    rs_desc: str
    via_need: bool = False            # source is another need's tile or view, rather than the native producer
    nk: str = ""                      # need key suffix (layout string, plus "|stream:c" for fused streams)
    frag: Frag | None = None          # the selected physical transfer, including absorbed and routed leaves

    @property
    def tensor(self):
        return self.transfer.tensor

    @property
    def src(self):
        return self.transfer.src

    @property
    def dst(self):
        return self.transfer.dst

    @property
    def sources(self):
        return tuple(p.layout for p in self.frag.ins) if self.frag is not None else (self.src,)

    def source_segment(self, i):
        if i > 0 and self.frag is not None and self.frag.body.impl == "routed":
            return dict(self.frag.body.args)["index_seg"]
        return self.p_seg

    @property
    def _source_read_end(self):
        return self.c_last if self.real.kind.startswith("fused") else self.place._copy_read_end

    @property
    def c_first(self):
        return self.place.seg

    def need_key(self):
        return (self.tensor, self.phase, self.nk or str(self.dst))

    @property
    def name(self):
        r = self.real.kind + (f"{self.real.depth}" if self.real.kind == "async" else "")
        return f"{self.tensor}:{self.phase}:{self.src}->{self.dst}:{r}"


@dataclass
class Problem:
    g: Graph
    seq: list
    pos: dict
    cands: list                       # Cand or a repeated occurrence
    by_op: dict                       # op -> [cand index]
    resident: dict                    # w -> [Layout]
    xfers: list                       # Xfer or a repeated occurrence
    needs: dict                       # (t, phase, str(dst)) -> dict(consumers=[cand idx], dst=Layout)
    phase_of_seg: list
    nfwd: int
    gamma: float
    scale: float
    mem_cap: float
    base_mem: float
    d_max: int
    allow_recompute: bool
    saved_tensors: set
    fixed_inputs: dict                # input tensor -> Layout


def _phase(op):
    return op.phase


STEP_OVERHEAD = 4e-6          # CUDA-graph replay launch floor per step (graph-timed harness), same for every plan


def _unused_statistics(g, output_layouts):
    """op -> its statistic output port that has no graph reader (port liveness), including alternative producers.
    Whether the op's selected library implementation can skip producing it is that implementation's capability
    (runtime/dispatch.SKIPS_UNREAD_STATISTIC)."""
    from autokernel.kernel.expr import Tensor, walk

    stats = {}
    for op in g.ops:
        ports = tuple(op.stats) or tuple(op.spec.get("stats", ()))
        if len(ports) == 1 and ports[0] in op.outputs:
            stats[op.name] = ports[0]
    if not stats:
        return {}
    referenced = set(g.outputs) | set(checked_tensors(g)) | set(output_layouts or ())
    referenced.update(t for op in g.ops for t in op.inputs)
    referenced.update(t for saved in g.saved.values() for t in saved)
    referenced.update(node.name for node in walk(g.definitions.values()) if isinstance(node, Tensor))
    aliases = getattr(g, "recompute_aliases", {})
    referenced.update(aliases)
    referenced.update(aliases.values())
    if g.extraction is not None:
        referenced.update(g.extraction.required)
    referenced.update(source for t in tuple(referenced) for source in value_sources(g, t))
    return {op: stat for op, stat in stats.items() if stat not in referenced}


def library_class_key(repeated, unused_stats, n):
    """the class of op n's library candidates: ops of one class take their candidates from its first op's"""
    return repeated.window_key((n,), serial=True), unused_stats.get(n) is not None


def _library_candidates(g, op, tl, unused_stat, fixed_inputs, pos, cands, by_op, realizations, m, tab, mem_cap):
    """Append op's library candidates under the tilings tl to cands / by_op: per mesh tiling its default
    implementation, the flash variant, every other capable implementation and the edge candidates; then the serial
    candidates.  unused_stat: its statistic output no one reads (_unused_statistics), None when it has none."""
    n = op.name
    serial_tl = [t for t in tl if t.mesh_serial]
    tl = [t for t in tl if not t.mesh_serial]
    for t in tl:
        try:
            frag = op_frag(g, (n,), {n: t}, {})
            ins = {p.tensor: p.layout for p in frag.ins}
            outs = {p.tensor: p.layout for p in frag.outs}
            if op.kind == "scatter" and op.spec.get("inplace"):
                state = op.inputs[0]
                if ins[state] != fixed_inputs[state]:
                    continue
        except Illegal:
            continue                       # e.g. sharding a non-leading part of a composite axis of an operand
        tm = 0.0 if op.phase == "opt" else op_time(g, op, t, m, tab)
        if (unused_stat in outs and frag.body.impl in SKIPS_UNREAD_STATISTIC
                and not any(state.kind == "P" and state.merge == "lse"
                            for layout in outs.values() for _, state in layout.per_unit)):
            tm -= _unread_statistic_saving(g, op, t, outs[unused_stat], m)
        if op.phase == "opt":
            # its measured leaf (the measurement loop's rows, as every library op) when there is one, else the
            # bandwidth model of the fused update
            tm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h100").t.get(leaf_key(g, op, t))
            if tm is None:
                n_el = bytes_local(g, ins[op.inputs[0]]) // g.tensors[op.inputs[0]].esize
                tm = stream_time(m, n_el * 32) + 2 * m.launch("graph")
        output_bytes = {b.name: b.bytes for b in frag.buffers} if op.phase != "opt" else {o: alloc_bytes(g, l) for o, l in outs.items()}
        c = Cand(n, t, pos[n], tm, ins, outs, output_bytes)
        c.frag = frag
        by_op.setdefault(n, []).append(len(cands))
        cands.append(c)
        if (frag.body.impl in ("cudnn", "cp_cudnn") and op.spec.get("causal")
                and "regions" not in dict(frag.body.args) and _cp_flash_fits(g, op, t, m.name)):
            flash = replace(frag, body=replace(frag.body, impl="flash"))
            # Same boundary and buffer contract, with its own library execution price.
            by_op[n].append(len(cands))
            cands.append(replace(c, time=_cp_flash_time(g, op, t, flash, m), frag=flash))
        if op.phase != "opt":
            # every other library implementation able to run the op: same boundary and buffers, its own price
            # (the default's adjustments above carried over)
            adjust = op_time(g, op, t, m, tab) - tm
            for other in capable_impls(g, op, t)[1:]:
                alt = replace(frag, body=replace(frag.body, impl=other))
                by_op[n].append(len(cands))
                cands.append(replace(c, time=op_time(g, op, t, m, tab, impl=other) - adjust, frag=alt))
        _add_edge_cands(g, op, t, c, pos, cands, by_op, realizations, m, tab)
    if serial_tl:
        _add_serial(g, op, serial_tl, pos, cands, by_op, m, tab, mem_cap)


def build(g: Graph, m, tab, mem_cap=float("inf"), input_layouts=None, mem_model=MEM_MODEL, output_layouts=None,
          extra_candidates=None, extra_xfer=None, repeated=None, fold=None):
    """extra_candidates(g, cands, by_op, pos, fixed_inputs) may append multi-op candidates (fusion windows)
    after the per-op candidates and before needs / transfers are derived from all candidates.
    fold (search/cluster.Fold): only its built ops get candidates, only the parameters they read a layout.
    extra_xfer(g, tensor, reshard, src, dst, m) -> [(Realization, seconds)] adds further blocking realizations of a
    plain transfer (e.g. the one-shot Lamport all-gather).
    The space is search/space.py's, whole.  Transfers are block-level transfers (mesh/transfer.py), priced per
    realization by price/transfer.py (on a 1-D mesh equal to the per-dim reshard prices)."""
    from autokernel.mesh.ir import check_mesh
    from autokernel.mesh.extract import expand as extract
    from autokernel.search.space import D_MAX, REALIZATIONS
    d_max, realizations = D_MAX, REALIZATIONS
    g = extract(g)
    check_mesh(g.mesh)
    seq = order(g)
    pos = {n: i for i, n in enumerate(seq)}
    nfwd = sum(1 for o in g.ops if o.phase == "fwd")
    phase_of_seg = [g.op_by_name(n).phase for n in seq]
    gamma, scale = contention(m)
    fixed_inputs = {t: (input_layouts or {}).get(t, replicated(g, t)) for t in g.inputs}
    # resident layouts
    if repeated is not None:
        resident = repeated.resident
    else:
        resident = {w: C.resident_layouts(g, w) for w in g.params}
    if fold is not None:
        resident = fold.residents(g, resident)
    # cluster candidates (per op); optimizer ops: one candidate per resident layout of their parameter
    cands, by_op = [], {}
    library_classes = {}
    unused_stats = _unused_statistics(g, output_layouts)
    for n in seq:
        if fold is not None and not fold.built(pos[n]):
            continue
        op = g.op_by_name(n)
        unused_stat = unused_stats.get(n)
        key = library_class_key(repeated, unused_stats, n) if repeated is not None else None
        if key in library_classes:
            from autokernel.search.repeated import CandidateOccurrence

            rep, indices = library_classes[key]
            names = repeated.binding((rep,), (n,))
            if names is not None:
                by_op.setdefault(n, []).extend(range(len(cands), len(cands) + len(indices)))
                cands.extend(CandidateOccurrence(cands[i], names, pos[n]) for i in indices)
                continue
        start = len(cands)
        if op.phase == "opt":
            tl = [opt_tiling(g, op, lay) for lay in resident[op.inputs[0]]]
        elif repeated is None:
            tl = C.tilings(g, op, serial=True)
        else:
            tl = repeated.tilings(n, serial=True)
        _library_candidates(g, op, tl, unused_stat, fixed_inputs, pos, cands, by_op, realizations, m, tab, mem_cap)
        if key is not None and all(not c.cover_tilings for c in cands[start:]):
            indices = range(start, len(cands))
            library_classes[key] = n, indices
            for i in indices:
                cands[i].repeat_key = i
    if extra_candidates is not None:
        extra_candidates(g, cands, by_op, pos, fixed_inputs)
    for n in seq:
        by_op.setdefault(n, [])                 # an op with no executable candidate makes coverage infeasible
    pr = Problem(g, seq, pos, cands, by_op, resident, [], {}, phase_of_seg, nfwd, gamma, scale, mem_cap,
                 0.0, d_max, False, set(), fixed_inputs)
    pr.repeated = repeated
    pr.fold = fold
    pr.output_layouts = dict(output_layouts or {})
    pr._transfer_args = (m, realizations, extra_xfer)
    _refresh_transfers(pr)
    return pr


def _needs(g, seq, cands, phase_of_seg, output_layouts):
    """(tensor, phase, dst) -> its consumer candidates and their segments"""
    needs = {}
    for ci, c in enumerate(cands):
        ph = phase_of_seg[c.seg]
        for t, lay in c.ins.items():
            key = (t, ph, c.in_key(t))
            d = needs.setdefault(key, dict(consumers=[], dst=lay, segs=[], mode=c.modes.get(t)))
            d["consumers"].append(ci)
            d["segs"].append(c.seg)
    # required layouts of graph outputs: needs without consumers, forced active (phase of the producer)
    for t, lay in (output_layouts or {}).items():
        ph = _output_phase(g, t) or "fwd"
        key = (t, ph, str(lay))
        d = needs.setdefault(key, dict(consumers=[], dst=lay, segs=[], mode=None))
        d["forced"] = True
        d["segs"].append(len(seq) - 1)
    return needs


def _refresh_transfers(p):
    """Rebuild boundary choices after adding ordinary coverage columns, including persistent programs."""
    g, seq, pos, cands, by_op = p.g, p.seq, p.pos, p.cands, p.by_op
    resident, fixed_inputs = p.resident, p.fixed_inputs
    phase_of_seg, d_max = p.phase_of_seg, p.d_max
    output_layouts = p.output_layouts
    m, realizations, extra_xfer = p._transfer_args
    repeated = getattr(p, "repeated", None)
    needs = _needs(g, seq, cands, phase_of_seg, output_layouts)
    fold = getattr(p, "fold", None)
    if fold is not None:
        kept = {key for key, d in needs.items() if fold.keeps(repeated, key, d["segs"], d_max)}
        # (a backward need's forward one with it: the pair is what a keep reads)
        kept |= {(t, "fwd", d) for t, ph, d in kept if ph == "bwd" and (t, "fwd", d) in needs}
        needs = {key: d for key, d in needs.items() if key in kept}
    # transfers: for every need, every possible source layout x realization
    @cache
    def sources(t):
        choices = []
        for name in value_sources(g, t):
            prod = g.producer(name)
            if name in resident:
                choices.extend((lay, -1) for lay in resident[name])
            elif prod is None:
                choices.append((fixed_inputs[name], -1))
            else:
                choices.extend((cands[ci].outs[name], cands[ci].seg) for ci in by_op.get(prod.name, ()) if name in cands[ci].outs)
        return list(dict.fromkeys(choices))

    # Free views may read a materialization before or after its ordinary consumers. Enumerate those landing
    # points too; the selected dependency, rather than every possible view, determines the retained lifetime.
    views, incoming = {}, {}
    by_tensor_phase = {}
    for key, d in needs.items():
        if not d.get("mode"):
            by_tensor_phase.setdefault(key[:2], []).append((key, d))
    for key, d in needs.items():
        if d.get("mode"):
            continue
        for source, sd in by_tensor_phase[key[:2]]:
            if source == key:
                continue
            try:
                tr = derive_transfer(g, key[0], sd["dst"], d["dst"])
            except Illegal:
                continue
            if tr.pattern in ("slice", "embed"):
                views.setdefault(source, []).append((key, tr))
                incoming.setdefault(key, []).append((source, tr))

    landing_cache = {}
    def landing_points(key):
        if key in landing_cache:
            return landing_cache[key]
        points = set(needs[key]["segs"])
        for child, _ in views.get(key, ()):
            points.update(landing_points(child))
        landing_cache[key] = points
        return points

    xfers = []
    saved, transfer_classes = set(), {}
    transfer_keys, need_keys, need_classes = {}, {}, {}
    if repeated is not None:
        candidate_classes = [getattr(c, "repeat_key", i) for i, c in enumerate(cands)]
        activations = {key: (True, frozenset()) if d.get("forced") else
                       (False, frozenset(candidate_classes[i] for i in d["consumers"]))
                       for key, d in needs.items()}

    @cache
    def source_guard(layout, seg):
        t = layout.tensor
        if t in resident:
            i = resident[t].index(layout)
            return "resident", repeated.resident_class(t, resident[t]), i
        prod = g.producer(t)
        if prod is None:
            return "fixed", fixed_inputs.get(t) == layout
        return "produced", frozenset(candidate_classes[i] for i in by_op.get(prod.name, ())
                                     if cands[i].seg == seg and cands[i].outs.get(t) == layout)

    def choices(key, d, origins, lands, c_last):
        t, ph, nk = key
        dst = d["dst"]
        if d.get("mode"):
            # an input absorbed by its consumer's kernel (capability row of the mode, search/caps.py): one fused
            # transfer per producer layout that is the row's source over every mesh dim; its cost is in the consumer
            kind, _, ch = d["mode"].partition(":")
            cap = mode_cap(kind)
            hook = {"rread": "peer_sum", "mc": "mc_reduce", "mcrs": "mc_reduce",
                    "rfold": "peer_axis", "lamport": "lamport"}.get(kind)
            edges = [f for ci in d["consumers"] for f in cands[ci].edges
                     if f.steps.source == "gather" and f.outs[0].tensor == t and f.outs[0].mode == d["mode"]]
            edge = edges[0] if edges else None

            def identity(f):
                # what fixes a gather construction (its step program is derived from them); comparing the fragments'
                # digests would encode every consumer's program
                return f.key, f.ins, f.outs, f.body, f.buffers, f.waits
            if edge is not None and any(f is not edge and identity(f) != identity(edge) for f in edges):
                raise Illegal(f"{t}: consumers disagree on their shared gather construction")
            for src, p_seg in origins:
                if kind == "peer" and edge is None:
                    continue
                if edge is not None and src.per_unit != edge.ins[0].layout.per_unit:
                    continue
                if not source_matches(g, cap, t, src):
                    continue
                if cap.pattern == "all_reduce":
                    rs = derive_transfer(g, t, src, dst)
                    desc = (rs.describe() if str(src) != str(dst) else "P") + "|" + d["mode"]
                    real = Realization(cap.realization)
                else:
                    rs = derive_transfer(g, t, src, dst)
                    desc = rs.describe() + f"|{kind}{ch}"
                    real = Realization(cap.realization, chunks=int(ch or 1))
                if hook is not None:
                    try:
                        edge = edge_program(g, t, src, dst, real, 1,
                                            KernelContract("tmpl" if kind == "rread" else "gen", g.tensors[t].axes,
                                                           hook))
                    except Illegal:
                        continue
                    if edge.outs[0].mode != d["mode"]:
                        continue
                elif edge is not None and src.tensor != t:
                    from autokernel.mesh.frag import Port
                    args = dict(edge.body.args)
                    args["transfer"] = rs
                    edge = replace(edge, ins=(Port(src.tensor, src, edge.ins[0].mode), *edge.ins[1:]),
                                   body=replace(edge.body, args=tuple(args.items())))
                for land in lands:
                    if p_seg <= land:
                        place = xfer_place(p_seg, land, c_last, real, phase_of_seg)
                        frag = replace(edge, key=(t, ph, *edge.key[2:5], p_seg, land, c_last), place=place) if edge else None
                        xfers.append(Xfer(ph, real, 0.0, 0, c_last, p_seg,
                                          place, rs, desc, False, nk, frag))
            return
        producers = [g.producer(source) for source in value_sources(g, t)]
        if ph != "fwd" and any(prod is not None and prod.phase == "fwd" for prod in producers):
            saved.add(t)
        # landing segments: one set of transfers per distinct consumer segment -- the MILP (search/milp.py, "land")
        # makes the chosen one land by the earliest *chosen* consumer, not the earliest candidate consumer (a fused
        # window anchored early would otherwise pull every other consumer's transfer forward)
        for src, p_seg in origins:
            try:
                rs = derive_transfer(g, t, src, dst)
                tm = transfer_time(g, rs, m)
            except Illegal:
                continue                  # e.g. an lse partial into a deferred-merge consumer: no such transfer
            for land in lands:
                if p_seg > land:
                    continue
                if rs.identity:
                    _view_xfers(xfers, g, rs, ph, p_seg, land, c_last, phase_of_seg, m,
                                materialize=d.get("forced", False))
                    continue
                _plain_xfers(xfers, g, t, ph, src, dst, rs, tm, land, c_last, p_seg, realizations, d_max, phase_of_seg,
                             seq, extra_xfer, m, sources)
        # Second hop: a local view or copy of another need's layout of the same tensor and phase.
        p_seg = pos[g.producer(t).name] if g.producer(t) is not None else -1
        for _, rs in incoming.get(key, ()):
            for land in lands:
                _view_xfers(xfers, g, rs, ph, p_seg, land, c_last, phase_of_seg, m, via_need=True,
                            materialize=d.get("forced", False))

    for key, d in needs.items():
        t, ph, nk = key
        first, last = min(d["segs"]), max(d["segs"])
        lands = tuple(sorted(s for s in landing_points(key) if s <= last))
        origins = sources(t)
        signature = None
        if repeated is not None:
            mode = d.get("mode") or ""
            layouts = [d["dst"], *(lay for lay, _ in origins), *(rs.src for _, rs in incoming.get(key, ()))]
            coupled = any(st.merge == "lse" or st.dist is not None and st.dist.kind == "routed"
                          for lay in layouts for _, st in lay.per_unit)
            # Gather contracts and coupled statistics need additional ports: keep those instances independent.
            if not coupled and not mode.startswith(("stream", "slib", "peer", "rfold:")):
                p_seg = pos[g.producer(t).name] if g.producer(t) is not None else -1
                relative = lambda s: None if s < 0 else s - first  # noqa: E731
                signature = (repeated.tensor_role(t), repeated.tensor_keys[t],
                             tuple(repeated.tensor_keys[s] for s in value_sources(g, t)), ph, nk, bool(d.get("forced")),
                             last - first, tuple(s - first for s in lands),
                             tuple((str(lay), relative(s)) for lay, s in origins),
                             tuple((tag[2], relative(p_seg)) for tag, _ in incoming.get(key, ())),
                             min(first, d_max))
        # A new class constructs its transfer domain once. The instances retain their own placement and physical ports.
        start = len(xfers)
        if signature in transfer_classes:
            offset, indices = transfer_classes[signature]
            from autokernel.search.repeated import TransferOccurrence

            # the template's tensor and its value sources (a resident, the producers of a class) map to this need's,
            # in the extraction's order (equal source keys: the signature)
            for i in indices:
                t0 = xfers[i].tensor
                names = {t0: t, **dict(zip(value_sources(g, t0), value_sources(g, t), strict=True))}
                xfers.append(TransferOccurrence(xfers[i], key, first - offset, names))
        else:
            choices(key, d, origins, lands, last)
            if signature is not None:
                transfer_classes[signature] = first, range(start, len(xfers))
        if signature is not None:
            guards = (tuple(source_guard(lay, seg) for lay, seg in origins),
                      tuple(activations[tag] for tag, _ in incoming.get(key, ())))
            representative, index = need_classes.setdefault((signature, activations[key], guards), (key, start))
            if representative != key:
                need_keys[key] = representative
                # With one choice, satisfy forces y == need. Multiple choices can differ across real
                # segments even when their sources match, e.g. because of wait conflicts or live memory.
                if len(xfers) - start == 1:
                    transfer_keys[start] = index
    p.needs, p.xfers, p.saved_tensors = needs, xfers, saved
    p.repeated_needs, p.repeated_transfers = need_keys, transfer_keys


def _view_xfers(xfers, g, tr, phase, p_seg, first, last, phases, m, via_need=False, materialize=False):
    kinds = ("ident",)
    if tr.pattern == "slice" or tr.embed or (materialize and tr.src.per_unit != tr.dst.per_unit):
        kinds = ("lib",) if materialize else ("ident", "lib")
    for kind in kinds:
        real = Realization(kind)
        try:
            frag = xfer_frag(g, tr.tensor, tr.src, tr.dst, real, p_seg, (first, last), phases, phase)
        except Illegal:
            continue
        if via_need:
            frag = replace(frag, body=replace(frag.body, args=(*frag.body.args, ("via_need", True))))
        duration = local_view_time(frag, m) + _member_transfer_time(g, frag, m)
        xfers.append(Xfer(phase, real, duration, sum(b.bytes for b in frag.buffers if b.name == "dst"),
                          last, p_seg, frag.place, tr, tr.describe(), via_need, frag=frag))


def _member_transfer_time(g, frag, m):
    total = 0.0
    for member in dict(frag.body.args).get("members", ()):
        tr = dict(member.body.args)["transfer"]
        total += local_view_time(member, m) if tr.identity else transfer_time(g, tr, m)
    return total


def _stream_groups(p):
    """Streams of the same physical source, in landing order, and producers that already alias it."""
    groups, aliased = {}, {}
    for i, xf in enumerate(p.xfers):
        if xf.real.kind in ("fused_consumer:stream", "fused_consumer:stream_lib"):
            groups.setdefault((xf.src, xf.p_seg), []).append(i)
    if not groups:
        return
    for i, c in enumerate(p.cands):
        for edge in c.edges:
            key = (edge.outs[0].layout, c.seg)
            if key in groups and edge.steps.source == "scatter" and dict(edge.body.args).get("output_alias"):
                aliased.setdefault(key, []).append(i)
    for key, indices in groups.items():
        producers = aliased.get(key, ())
        if producers or len({p.xfers[i].need_key() for i in indices}) > 1:
            yield sorted(indices, key=lambda i: p.xfers[i].c_first), producers


def _stream_copy_time(p, xf):
    machine = p._transfer_args[0]
    return stream_time(machine, 2 * bytes_local(p.g, xf.src)) + machine.launch("graph")


def _stream_copies(p, candidates, transfers):
    copies = set()
    for group, aliased in _stream_groups(p):
        occupied = not candidates.isdisjoint(aliased)
        for i in group:
            if i in transfers:
                if occupied:
                    copies.add(i)
                occupied = True
    return copies


def _stream_fragment(p, index, copies):
    xf = p.xfers[index]
    if index not in copies or xf.frag is None:
        return xf.frag
    from autokernel.mesh.frag import _with_gather_source_copy
    from autokernel.price.frag import _priced
    return _priced(_with_gather_source_copy(p.g, xf.frag), _stream_copy_time(p, xf))


# ----------------------------------------------------------------------------------------------- evaluation
class Infeasible(Exception):
    pass


def _view_uses(p, keep):
    """Paths from a materialized need to its free-view/keep readers. Guards are transfer indices or keep keys.

    A view only removes replication (R -> S/P); keep only goes from forward to backward, so this graph is acyclic.
    Each path carries the first and final read of the source buffer.
    """
    edges = {}
    for i, xf in enumerate(p.xfers):
        if xf.via_need:
            source = (xf.src.tensor, xf.phase, str(xf.src))
            alias = xf.real.kind == "ident"
            edges.setdefault(source, []).append((xf.need_key(), i, xf.c_first,
                                                 xf.c_last if alias else xf._source_read_end, alias))
    aliases = getattr(p.g, "recompute_aliases", {})
    for t, dst in keep:
        source = (aliases.get(t, t), "fwd", dst)
        key = (t, "bwd", dst)
        segs = p.needs[key]["segs"]
        # Ordinary keep readers already have candidate-specific landing rows. Downstream views add their own
        # earlier landing requirement through this edge without assuming unselected ordinary consumers exist.
        edges.setdefault(source, []).append((key, (t, dst), max(segs), max(segs), True))
    memo = {}

    def visit(key):
        if key not in memo:
            uses = []
            for child, guard, first, last, alias in edges.get(key, ()):
                uses.append(((guard,), first, last))
                if alias:
                    uses.extend(((guard, *guards), min(first, a), max(last, b)) for guards, a, b in visit(child))
            memo[key] = tuple(uses)
        return memo[key]
    return {key: visit(key) for key in p.needs}


def _selected_lifetimes(p, real, keep):
    """Resolve the same guarded view paths used by the MILP into each selected physical source's final read."""
    uses = _view_uses(p, keep)
    selected = {i for i in real.values() if i is not None} | set(keep)
    ends = {}
    for i in real.values():
        if i is None or (p.xfers[i].via_need and p.xfers[i].real.kind == "ident"):
            continue
        xf = p.xfers[i]
        last = xf.c_last
        for guards, first, end in uses[xf.need_key()]:
            if all(guard in selected for guard in guards):
                if xf.c_first > first:
                    raise Infeasible(f"{xf.name}: view reads its materialization before it lands")
                last = max(last, end)
        ends[i] = last
    return ends


def produced_lifetimes(p, chosen_cands, ends):
    """tensor -> the last segment of its produced allocation: its producer's segment, every selected transfer's read of
    it (an identity's whole lifetime, another transfer's source read; a retained forward value used by a backward
    clone's logical port included), the end of the step for a checked output or statistic.  ends: _selected_lifetimes"""
    g = p.g
    last = {t: p.cands[ci].seg for ci in chosen_cands if g.op_by_name(p.cands[ci].op).phase != "opt"
            for t in p.cands[ci].outs}
    for xi, end in ends.items():
        xf = p.xfers[xi]
        sources = [l.tensor for j, l in enumerate(xf.sources) if not (xf.via_need and j == 0)]
        end = end if xf.real.kind == "ident" else xf._source_read_end
        for source in sources:
            if g.producer(source) is None:
                continue
            last[source] = max(last.get(source, -1), end)
    checked = checked_tensors(g)
    requested = getattr(p, "output_layouts", {})
    stats = {t for ci in chosen_cands for t in _checked_statistics(g, checked, requested, p.cands[ci].outs)}
    last.update({t: len(p.seq) - 1 for t in checked | stats})
    return last


def async_segments(p, xf):
    """(segments an async transfer's time is spread over, segments its destination buffer lives in): issued depth
    segments before its first consumer (prefetch) or after its producer (deferred)"""
    return list(xf.place.issue), list(xf.place.live)


def _candidate_waits(c):
    if c.frag is not None:
        return c.frag.waits
    if getattr(c, "provider", "lib") == "gen":
        cg = getattr(c.kernel, "codegen", None)
        if cg is not None:
            from autokernel.codegen.modes import in_kernel_waits
            return in_kernel_waits(dict(cg[1], kind=cg[0]))
        # Analysis-only candidates can still use an elementwise emitter's peer epoch barrier.
        # Peer-axis folds only have a KProg emitter with a host-issued barrier.
        from autokernel.kernel.kir import INKERNEL_WAIT_HOOKS
        return {h.split(":")[0] for h in c.kernel.plan.hooks} & (INKERNEL_WAIT_HOOKS | {"partials", "mc_reduce"})
    # Template GEMM chunk flags and RMSNorm epoch barriers wait inside the kernel. Library slib/plib
    # programs wait on stream events, without holding an SM.
    return {t for t, mode in c.modes.items() if mode.split(":")[0] in ("stream", "rread")}


def wait_conflicts(p):
    """A full-wave peer wait cannot overlap a NCCL transfer that also needs SM slots."""
    spans = [(i, async_segments(p, xf)[0]) for i, xf in enumerate(p.xfers) if xf.real.kind == "async"]
    for ci, c in enumerate(p.cands):
        if _candidate_waits(c):
            for i, issue in spans:
                if c.seg in issue:
                    yield ci, i


def wait_groups(p):
    """wait_conflicts by segment: [(candidates waiting in segment s, NCCL transfers issuing in s)], every candidate of
    a group conflicting with every transfer of it"""
    spans = [(i, async_segments(p, xf)[0]) for i, xf in enumerate(p.xfers) if xf.real.kind == "async"]
    by_seg = {}
    for ci, c in enumerate(p.cands):
        if _candidate_waits(c):
            by_seg.setdefault(c.seg, []).append(ci)
    return [(cs, [i for i, issue in spans if s in issue]) for s, cs in sorted(by_seg.items())]


def _serial_owner_identity(xf):
    return (not xf.via_need and xf.transfer.pattern == "identity" and not xf.transfer.embed
            and (xf.src.level, xf.src.per_unit) == (xf.dst.level, xf.dst.per_unit))


def serial_input_conflicts(p):
    """CE serial inputs must bind to materialized, unaliased peer tiles; NCCL is a separate candidate."""
    identities, streams = {}, {}
    for xi, xf in enumerate(p.xfers):
        if xf.real.kind == "ident":
            identities.setdefault(xf.need_key(), []).append(xi)
        elif xf.real.kind in ("fused_consumer:stream", "fused_consumer:stream_lib"):
            streams.setdefault((xf.src, xf.p_seg), []).append(xi)
    for ci, c in enumerate(p.cands):
        if c.frag is None or c.frag.steps is None or c.frag.steps.source != "serial" or not dict(c.frag.body.args)["ce"]:
            continue
        phase = p.g.op_by_name(c.op).phase
        for t in c.frag.steps.plan.arrive:
            key = t, phase, c.in_key(t)
            for xi in identities.get(key, ()):
                xf = p.xfers[xi]
                if not _serial_owner_identity(xf):
                    yield (ci,), (xi,)
                    continue
                physical = xf.src.tensor
                prod = p.g.producer(physical)
                if prod is not None:
                    for pi in p.by_op.get(prod.name, ()):
                        producer = p.cands[pi]
                        if (producer.seg == xf.p_seg and producer.outs.get(physical) == xf.src
                                and producer.modes.get(physical, "").startswith(("push", "plib"))):
                            yield (ci, pi), (xi,)
                for si in streams.get((xf.src, xf.p_seg), ()):
                    yield (ci,), (xi, si)


def _serial_peer_allocations(p, candidates, by_need, keep):
    """Physical owners promoted to the peer arena by a selected serial CE input."""
    aliases = getattr(p.g, "recompute_aliases", {})
    for ci in candidates:
        c = p.cands[ci]
        f = c.frag
        if f is None or f.steps is None or f.steps.source != "serial" or not dict(f.body.args)["ce"]:
            continue
        phase = p.phase_of_seg[c.seg]
        for t in f.steps.plan.arrive:
            dest = c.in_key(t)
            choices = [(i, (i,)) for i in by_need.get((t, phase, dest), ())]
            if phase == "bwd" and (t, dest) in keep:
                source = aliases.get(t, t)
                choices.extend((i, (i, (t, dest))) for i in by_need.get((source, "fwd", dest), ())
                               if p.xfers[i].real.kind != "ident")
            for i, guards in choices:
                xf = p.xfers[i]
                if xf.real.kind == "ident":
                    if _serial_owner_identity(xf) and p.g.producer(xf.src.tensor) is not None:
                        yield (xf.src, xf.p_seg), ci, guards
                elif xf.frag is None or any(b.name == "dst" and b.space == "local" for b in xf.frag.buffers):
                    yield i, ci, guards


def input_storage_conflicts(p, keep):
    """Incompatible constructed consumers and selected view paths; copies start a new dense allocation."""
    rejected, uses = input_storage_rejections(p, keep)
    for ci, group in uses:
        for guards in rejected[group]:
            yield ci, guards


def input_storage_rejections(p, keep):
    """input_storage_conflicts grouped: (rejected, uses) -- rejected: group (need key, tile shape, input contract) -> the
    guards of the need's view paths the contract rejects; uses: (candidate, group) for every constructed input, in
    candidate order.  Candidate ci conflicts with every path of each of its groups."""
    from autokernel.mesh.shapes import accepts_storage, dense_strides, tile_shape
    by_need = {}
    for i, xf in enumerate(p.xfers):
        by_need.setdefault(xf.need_key(), []).append(i)
    memo = {}
    aliases = getattr(p.g, "recompute_aliases", {})

    def states(key):
        if key in memo:
            return memo[key]
        result = []
        for i in by_need.get(key, ()):
            xf = p.xfers[i]
            if xf.real.kind != "ident":
                strides = dense_strides(tile_shape(p.g, xf.dst))
                result.append(((i,), (strides,) * p.g.mesh.world))
                continue
            if xf.via_need:
                parents = states((xf.src.tensor, xf.phase, str(xf.src)))
            else:
                strides = dense_strides(tile_shape(p.g, xf.src))
                parents = [((), (strides,) * p.g.mesh.world)]
            views = dict(xf.frag.body.args).get("views") if xf.frag else None
            for guards, strides in parents:
                if views:
                    dense = dense_strides(tile_shape(p.g, xf.dst))
                    strides = tuple(dense if v["zero"] or (v["region"] and any(len(rs) > 1 for rs in v["region"]["runs"]))
                                    else s for v, s in zip(views, strides))
                result.append(((i, *guards), strides))
        t, phase, dst = key
        if phase == "bwd" and (t, dst) in keep:
            result.extend((((t, dst), *guards), strides) for guards, strides in states((aliases.get(t, t), "fwd", dst)))
        memo[key] = result
        return result

    rejected, uses = {}, []
    for ci, c in enumerate(p.cands):
        if c.frag is None:
            continue
        for name, contract in dict(c.frag.body.args).get("input_storage", ()):
            key = (name, p.phase_of_seg[c.seg], c.in_key(name))
            shape = tuple(tile_shape(p.g, c.ins[name]))
            group = (key, shape, repr(contract))
            if group not in rejected:
                accepts = {}
                for _, strides in states(key):
                    for s in strides:
                        if s not in accepts:
                            accepts[s] = accepts_storage(shape, s, contract)
                rejected[group] = [guards for guards, strides in states(key) if not all(accepts[s] for s in strides)]
            uses.append((ci, group))
    return rejected, uses


def evaluate(p: Problem, pick: dict, res: dict, real: dict, keep=(), recompute=(), mem_model=MEM_MODEL,
             return_detail=False, strict=False, *, prefetch=()):
    """time of a complete assignment under the problem's semantics, or None if inconsistent / over the cap
    (strict=True raises Infeasible with the reason instead).
    pick: op -> cand index; res: w -> resident index; real: (t, phase, dst str) -> Xfer index (transfers chosen
    for every need that is active); keep: set of (t, dst str) kept from fwd for bwd."""
    try:
        return _evaluate(p, pick, res, real, keep, recompute, mem_model, return_detail, prefetch)
    except Infeasible:
        if strict:
            raise
        return None


def _evaluate(p, pick, res, real, keep, recompute, mem_model, return_detail, prefetch):
    def fail(msg):
        raise Infeasible(msg)
    g = p.g
    chosen_cands, chosen_xfers = set(pick.values()), set(real.values()) - {None}
    for ci, xi in wait_conflicts(p):
        if ci in chosen_cands and xi in chosen_xfers:
            fail(f"candidate {ci} waits on peers while NCCL transfer {xi} occupies its segment")
    for cs, xs in serial_input_conflicts(p):
        if set(cs) <= chosen_cands and set(xs) <= chosen_xfers:
            fail(f"serial CE inputs are not materialized peer tiles: candidates {cs}, transfers {xs}")
    selected = chosen_xfers | set(keep)
    for ci, guards in input_storage_conflicts(p, keep):
        if ci in chosen_cands and all(k in selected for k in guards):
            fail(f"candidate {ci} input storage requires a materialized transfer: {guards}")
    S_ = len(p.seq)
    comp = [0.0] * S_
    comm = [0.0] * S_
    mem = [sum(_ceil(alloc_bytes(g, lay)) for lay in p.fixed_inputs.values())] * S_
    for w, ri in res.items():
        lay = p.resident[w][ri]
        b = resident_allocation_bytes(g, lay, mem_model)
        for s in range(S_):
            mem[s] += b
    chosen = {n: p.cands[ci] for n, ci in pick.items()}
    optional = optional_ops(g)
    optional_storage = optional_residents(g)
    if set(p.resident) - optional_storage - res.keys():
        fail("a required resident tensor has no selected layout")
    if getattr(g, "extraction", None) is not None:
        primary = optional_storage.intersection(res).difference(g.extraction.residents.values())
        if primary:
            reads = {source.tensor for xi in chosen_xfers if xi is not None
                     for j, source in enumerate(p.xfers[xi].sources) if j != 0 or not p.xfers[xi].via_need}
            if primary - reads:
                fail(f"unread primary residents: {', '.join(sorted(primary - reads))}")
        try:
            g.extraction.check(pick, res, getattr(g, "recompute_aliases", {}))
        except ValueError as error:
            fail(str(error))
    if set(p.by_op) - optional - pick.keys():
        fail("a required operation has no selected candidate")
    for n, ci in pick.items():
        if ci not in p.by_op.get(n, ()):
            fail(f"{n}: candidate {ci} does not cover the operation")
    for n, ci in pick.items():                          # a multi-op candidate covers all its ops or none
        c = p.cands[ci]
        for o in [c.op, *c.cover_tilings]:
            if pick.get(o) != ci:
                fail(f"{n}: cluster candidate {ci} not picked by its member {o}")
    for ci in set(pick.values()):                       # a multi-op candidate is paid once (as in the MILP)
        c = p.cands[ci]
        compute, link = _cost(c)
        comp[c.seg] += compute
        comm[c.seg] += link
        if c.frag is None or c.frag.steps is None:
            mem[c.seg] += getattr(c, "mem", 0)
        for s, b in op_scratch(c.frag, len(mem)).items():
            mem[s] += b
    scratch = [serial_scratch(p.cands[ci].frag) for ci in chosen_cands]
    shared = sum(max((b[space] for b in scratch), default=0) for space in ("local", "symm", "flags"))
    shared += sum(_ceil(b.bytes) for ci in chosen_cands for edge in p.cands[ci].edges
                  if edge.steps.source == "scatter" for b in edge.buffers if b.space != "local" and not b.name.startswith("context:"))
    fragments = [f for ci in chosen_cands for f in (p.cands[ci].frag, *p.cands[ci].edges)]
    fragments.extend(p.xfers[xi].frag for xi in chosen_xfers)
    shared += sum(_ceil(b.bytes) for b, _ in workspace_groups(fragments))
    shared -= sum(optimizer_reserve(p.cands[ci].frag, mem_model) for ci in chosen_cands)
    mem = [b + shared for b in mem]
    # which needs are active, and consistency of the chosen transfer with the producer / consumer layouts
    active = {}
    for key, d in p.needs.items():
        cons = [ci for ci in d["consumers"] if pick.get(p.cands[ci].op) == ci]
        if cons or d.get("forced"):
            active[key] = cons
    ends = _selected_lifetimes(p, real, keep)
    stream_copies = _stream_copies(p, chosen_cands, chosen_xfers)
    selected_needs = {key: (i,) for key, i in real.items() if i is not None}
    peer_allocations = {owner for owner, _, guards in _serial_peer_allocations(p, chosen_cands, selected_needs, keep)
                        if all(guard in selected for guard in guards)}
    aliases = getattr(g, "recompute_aliases", {})
    recomputed = {c for name in pick for c in g.extraction.outputs.get(name, ())} if g.extraction is not None else set()
    for key in active:
        t, ph, dsts = key
        if (t, dsts) in keep and ph == "bwd":
            source = aliases.get(t, t)
            if t in aliases and t in recomputed:
                fail(f"keep {key} also selects a recomputed definition")
            if (source, "fwd", dsts) not in active:
                fail(f"keep {key} without an active forward need")
            fi = real.get((source, "fwd", dsts))
            if fi is None or p.xfers[fi].real.kind == "ident":
                fail(f"keep {key} without a moving forward transfer")
            segs = [p.cands[i].seg for i in active[key]]
            if p.needs[key].get("forced"):
                segs += p.needs[key]["segs"]
            if min(segs) < p.xfers[fi].c_first:
                fail(f"keep {key} reads its forward transfer before it lands")
            continue
        xi = real.get(key)
        if xi is None:
            fail(f"no transfer chosen for active need {key}")
        x = p.xfers[xi]
        if x.need_key() != key:
            fail(f"transfer {x.name} does not serve need {key}")
        if t in aliases and t in recomputed and not x.via_need and x.src.tensor in value_sources(g, aliases[t]):
            fail(f"{x.name}: retained forward source conflicts with the recomputed definition")
        for j, source in enumerate(x.sources):
            t = source.tensor
            if x.via_need and j == 0:
                if (t, ph, str(source)) not in active:
                    fail(f"{x.name}: source layout not materialized")
            elif t in g.params:
                if t not in res:
                    fail(f"{x.name}: resident source {t} was not selected")
                if p.resident[t][res[t]] != source:
                    fail(f"{x.name}: resident layout is {p.resident[t][res[t]]}")
            elif g.producer(t) is not None:
                pc = chosen.get(g.producer(t).name)
                if pc is None or t not in pc.outs or pc.outs[t] != source or pc.seg != x.source_segment(j):
                    fail(f"{x.name}: producer candidate does not provide {t}@{source} at segment {x.source_segment(j)}")
            elif p.fixed_inputs.get(t) != source:
                fail(f"{x.name}: input {t} is not available as {source}")
        if any(p.cands[ci].seg < x.c_first for ci in active[key]):
            fail(f"{x.name}: transfer lands after its consumer")
        if x.real.kind == "ident":
            for b in x.frag.buffers if x.frag is not None else ():
                if b.name.startswith("context:"):
                    continue
                for s in live_segments(b, x.frag.place, S_):
                    mem[s] += _ceil(b.bytes)
            continue
        if x.real.kind.startswith("fused"):
            # its time is inside the consumer candidate; its staging is in the peer-accessed space, held for the step
            if xi in stream_copies:
                comp[x.c_first] += _stream_copy_time(p, x)
            b = sum(_ceil(b.bytes) for b in x.frag.buffers if not b.name.startswith("context:")) \
                if x.frag is not None else _ceil(max(x.bytes_dst, alloc_bytes(g, x.src)))
            for s in range(S_):
                mem[s] += b
            continue
        duration, _ = _cost(x)
        if x.real.kind in BLOCKING_KINDS:
            comp[x.place.seg] += duration
            comm[x.place.seg] += duration          # it also occupies the link (search/milp.py)
        else:
            issue, _ = async_segments(p, x)
            for s in issue:
                comm[s] += duration * p.scale / len(issue)
                gamma = p.gamma_at(s, x) if getattr(p, "gamma_at", None) else p.gamma
                comp[s] += (gamma - 1) * duration / len(issue)
        if x.frag is not None:
            for b in x.frag.buffers:
                if b.name.startswith("context:"):
                    continue
                live = set(live_segments(b, x.frag.place, S_))
                if b.name == "dst" and xi in peer_allocations:
                    live.update(range(S_))
                elif b.live == ("xfer",) and b.space == "local":
                    live.update(range(x.c_first, ends[xi] + 1))
                for s in live:
                    mem[s] += _ceil(b.bytes)
        else:
            live = range(S_) if xi in peer_allocations else set(x.place.live) | set(range(x.c_first, ends[xi] + 1))
            for s in live:
                mem[s] += _ceil(x.bytes_dst)
    last = produced_lifetimes(p, chosen_cands, ends)
    for t, s1 in last.items():
        prod = g.producer(t)
        c = chosen.get(prod.name)
        if c is None:
            continue
        if t not in c.outs:
            continue                                       # folded into a cluster: never materialized
        b = _ceil(c.out_bytes[t])
        live = range(S_) if (c.outs[t], c.seg) in peer_allocations or t in peer_outputs(c.frag) else range(c.seg, s1 + 1)
        for s in live:
            mem[s] += b
    for t in recompute:
        prod = g.producer(t)
        c = chosen[prod.name]
        bwd_segs = [p.cands[ci].seg for key, cons in active.items() if key[0] == t and key[1] != "fwd" for ci in cons]
        if bwd_segs:
            comp[min(bwd_segs)] += c.time
    if any(x > p.mem_cap * (1 + 1e-9) for x in mem):
        fail(f"memory {max(mem) / 1e9:.2f} GB over cap")
    # The MILP includes length-one intervals, so every segment is bounded by both compute and communication.
    detail = dict(comp=comp, comm=comm, mem=mem)
    if getattr(p, "prefetch", None):
        from autokernel.search.prefetch import account
        hbm, l2 = account(p, prefetch, chosen_cands)
        detail.update(hbm=hbm, l2=l2)
        t_tot = sum(map(max, comp, comm, hbm)) + STEP_OVERHEAD
    else:
        t_tot = sum(map(max, comp, comm)) + STEP_OVERHEAD
    if return_detail:
        return t_tot, detail
    return t_tot


def _add_edge_cands(g, op, t, c, pos, cands, by_op, realizations, m, tab):
    """the candidates of op under tiling t whose library kernel absorbs a boundary transfer: one per library
    capability row (search/caps.py) whose pattern the edge has over every mesh dim and whose implementation limit
    admits op, and chunk count.  Order (MILP tie-breaking): reduce-scatter rows, then all-gather rows (per chunk
    count)"""
    if op.phase == "opt":
        return
    from autokernel.runtime.dispatch import _saved_library_op

    op = _saved_library_op(g, op, c.frag)
    n = op.name
    rows = [k for k in caps(impl="lib", gates=realizations) if legal(k)]

    def add(cand):
        by_op[n].append(len(cands))
        cands.append(cand)
    rs = [k for k in rows if k.pattern == "reduce_scatter"]
    for cap in rs:
        o = op.outputs[0]
        lay2 = edge_layout(g, cap, o, c.outs[o])
        if lay2 is None or limit_op(g, cap, op, o):
            continue
        for ch in (STREAM_CHUNKS if cap.chunked else (1,)):
            contract = KernelContract(cap.impl, g.tensors[o].axes, "rows", 1, 1)
            try:
                edge = edge_program(g, o, c.outs[o], lay2, Realization(cap.realization, chunks=ch), ch, contract)
                kernel = _step_work(g, c.frag, edge)
            except Illegal:
                continue
            tp_, link = edge_time(g, cap, op, t, o, lay2, c.outs[o], ch, m, tab, frag=edge)
            local = sum(b.bytes for b in edge.buffers if b.space == "local")
            add(Cand(n, t, pos[n], tp_, dict(c.ins), {o: lay2}, {o: local},
                     {o: cap.mode_str(ch)}, link, frag=kernel, edges=(edge,)))
    ag = [k for k in rows if k.pattern == "all_gather"]
    t0 = op.inputs[0]
    usable = [k for k in ag if edge_layout(g, k, t0, c.ins[t0]) is not None and not limit_op(g, k, op, t0)]
    for ch in STREAM_CHUNKS:
        for cap in usable:
            src = edge_layout(g, cap, t0, c.ins[t0])
            try:
                contract = KernelContract("lib", g.tensors[t0].axes, "rows")
                edge = edge_program(g, t0, src, c.ins[t0], Realization(cap.realization, chunks=ch), ch, contract)
                kernel = _step_work(g, c.frag, edge)
            except Illegal:
                continue
            tf, link = edge_time(g, cap, op, t, t0, src, c.ins[t0], ch, m, tab, frag=edge)
            add(Cand(n, t, pos[n], tf, dict(c.ins), dict(c.outs), dict(c.out_bytes),
                     {t0: cap.mode_str(ch)}, link, frag=kernel, edges=(edge,)))



def _plain_xfers(xfers, g, t, ph, src, dst, rs, tm, c_first, c_last, p_seg, realizations, d_max, phase_of_seg, seq,
                 extra_xfer, m, sources):
    """the library / async (every depth) / extra blocking realizations of one transfer landing by segment c_first"""
    routing, indices = None, (None,)
    if rs.pattern in ("dispatch", "combine"):
        from autokernel.mesh.frag import routing_binding
        try:
            routing = routing_binding(g, rs)
        except Illegal:
            return
        index = routing[0]
        indices = ((src, p_seg),) if src == index else sources(index.tensor)

    def add(real, time):
        place = xfer_place(p_seg, c_first, c_last, real, phase_of_seg)
        for index_source in indices:
            frag, duration = None, time
            if index_source is not None and index_source[1] > min((*place.issue, place.seg)):
                continue
            if real.kind in ("lib", "async", *LAMPORT_IMPLS) or routing is not None:
                try:
                    frag = xfer_frag(g, t, src, dst, real, p_seg, (c_first, c_last), phase_of_seg, ph,
                                     routing=routing, index_source=index_source)
                except Illegal:
                    continue
                duration += _member_transfer_time(g, frag, m)
                if routing is not None:
                    from autokernel.mesh.frag import frag_from_json
                    index_work = dict(frag.body.args).get("index_work")
                    if index_work is not None:
                        work = frag_from_json(index_work)
                        transfer = dict(work.body.args)["transfer"]
                        duration += local_view_time(work, m) if transfer.identity else transfer_time(g, transfer, m)
            xfers.append(Xfer(ph, real, duration, alloc_bytes(g, dst), c_last, p_seg,
                              place, rs, rs.describe(), frag=frag))

    for r in realizations:
        if r == "lib":
            add(Realization("lib"), tm)
        elif r == "async":
            deferred = ph == "opt"
            for dd in range(1, d_max + 1):
                if deferred:
                    if p_seg < 0 or p_seg + dd >= len(seq) - 1:
                        continue
                else:
                    if c_first - dd < 0:
                        continue
                    if p_seg >= 0 and c_first - dd <= p_seg:
                        continue              # the source is not produced yet
                add(Realization("async", dd, deferred=deferred), tm)
    if extra_xfer is not None:
        for real, tm2 in extra_xfer(g, t, rs, src, dst, m):
            add(real, tm2)

def _add_serial(g, op, serial_tl, pos, cands, by_op, m, tab, mem_cap):
    """candidates of an op's serial tilings (search/serial_cands.py); a serial tiling is pruned against the non-serial
    candidate of its own base tiling (the same boundary layouts) plus the transfers its steps can absorb (gathers of the
    visiting inputs, the reduction of its partial outputs): that candidate with those transfers replaces it at no more
    cost -- sound under the model, and only without a memory cap.  (Not the op's cheapest non-serial candidate over all
    tilings: one in other layouts needs transfers of its own -- the all-to-alls of a head-sharded attention, which a ring
    over the sequence avoids -- and pruning against its compute alone removed every ring of Wan's self-attention.)"""
    from autokernel.mesh.ir import layout_of as _lo
    from autokernel.search.serial_cands import serial_candidates
    n = op.name
    plain = {}
    for i in by_op.get(n, []):
        if not cands[i].modes:
            key = cands[i].tiling.describe()
            plain[key] = min(plain.get(key, float("inf")), cands[i].time)
    from autokernel.mesh.steps import derive_steps as _ds
    for t in serial_tl:
        best = plain.get(t.base().describe()) if mem_cap == float("inf") else None
        absorbed = 0.0
        if best is not None:
            try:
                sp = _ds(g, op, t)
            except Illegal:
                continue
            base = t.base()
            for i in sp.arrive:
                try:
                    absorbed += transfer_time(g, derive_transfer(g, i, sp.ins_first[i], _lo(g, i, base, "in")), m)
                except Illegal:
                    pass
            for o, rule in sp.out_rule.items():
                if rule == "partial":
                    lp = _lo(g, o, base, "out")
                    lo = _lo(g, o, t, "out", merge_site="owner_acc")
                    try:
                        absorbed += transfer_time(g, derive_transfer(g, o, lp, lo), m)
                    except Illegal:
                        pass
        ds, _ = serial_candidates(g, op, t, pos[n], m, tab, best, absorbed)
        ds = _pareto(ds)
        for d in ds:
            c = Cand(n, t, pos[n], d["time"], d["ins"], d["outs"], d["out_bytes"], {}, d["link"])
            c.frag = d["frag"]
            c.steps, c.step_real, c.step_mover, c.mem = d["steps"], d["step_real"], d["step_mover"], d["mem"]
            c.prog_key = d.get("prog_key", "")
            by_op.setdefault(n, []).append(len(cands))
            cands.append(c)


def _pareto(ds):
    """among serial realizations with the same boundary layouts and peer-binding requirements, keep the Pareto set
    (e.g. a neighbour route that costs a third staging buffer and is not faster)"""
    groups = {}
    for d in ds:
        key = (tuple(sorted((t, str(l)) for t, l in d["ins"].items())), tuple(sorted((t, str(l)) for t, l in d["outs"].items())),
               dict(d["frag"].body.args)["ce"])
        groups.setdefault(key, []).append(d)
    out = []
    for grp in groups.values():
        costs = [(d["time"], d["link"], *serial_scratch(d["frag"]).values()) for d in grp]
        for i, d in enumerate(grp):
            dominated = any(all(a <= b for a, b in zip(v, costs[i])) and (v != costs[i] or j < i)
                            for j, v in enumerate(costs) if j != i)
            if not dominated:
                out.append(d)
    return out
