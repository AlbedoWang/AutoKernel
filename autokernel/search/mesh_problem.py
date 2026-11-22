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

from autokernel.mesh import candidates as C
from autokernel.mesh.ir import Graph, Illegal, Layout, S, Tiling, alloc_bytes, bytes_local, layout_of, replicated
from autokernel.mesh.egraph import optional_ops, optional_residents, value_sources
from autokernel.price.leaf import EW_EFF, contention, op_time
from autokernel.price.transfer import local_view_time, transfer_time
from autokernel.price.frag import _cost

from autokernel.search.caps import STREAM_CHUNKS, caps, edge_layout, legal, limit_op, mode_cap, source_matches
from autokernel.price.steps import edge_time
from autokernel.mesh.transfer import Transfer as BlockTransfer, derive_transfer
from autokernel.mesh.placement import Place, xfer_place
from autokernel.mesh.frag import Frag, KernelContract, Port, _step_work, _template_gemm, _template_rowwise, edge_program, op_frag, xfer_frag
from autokernel.mesh.ledger import (live_segments, op_scratch, optimizer_reserve, resident_allocation_bytes, serial_scratch,
                                    workspace_groups)
from autokernel.mesh.schedule import (BLOCKING_KINDS, MEM_MODEL, Realization, _checked_statistics, _output_phase,
                                     checked_tensors, opt_tiling, order)
from autokernel.runtime.alloc import _ceil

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

    def in_key(self, t):
        return str(self.ins[t]) + (f"|{self.modes[t]}" if t in self.modes else "")

    @property
    def name(self):
        md = ",".join(f"{t}:{v}" for t, v in self.modes.items())
        return f"{self.op}|{self.tiling.describe()}" + (f"|{md}" if md else "")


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
    cands: list                       # Cand
    by_op: dict                       # op -> [cand index]
    resident: dict                    # w -> [Layout]
    xfers: list                       # Xfer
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


def load_calib(m):
    import json
    import os
    host = m.name.split("x")[0] if hasattr(m, "name") else "h200"
    from autokernel.paths import calib
    path = calib(host)                                  # per-op library calibration ratios (none on h100)
    if os.path.exists(path):
        return {k: v["ratio"] for k, v in json.load(open(path)).items()}
    return {}


def build(g: Graph, m, tab, mem_cap=float("inf"), d_max=3, realizations=("lib", "async"), input_layouts=None,
          allow_recompute=False, mem_model=MEM_MODEL, tiling_filter=None, calib=None, output_layouts=None,
          extra_candidates=None, extra_xfer=None, space=None, resident_filter=None, periodic=False):
    """extra_candidates(g, cands, by_op, pos, fixed_inputs) may append multi-op candidates (fusion windows)
    after the per-op candidates and before needs / transfers are derived from all candidates.
    extra_xfer(g, tensor, reshard, src, dst, m) -> [(Realization, seconds)] adds further blocking realizations of a
    plain transfer (e.g. the one-shot Lamport all-gather).
    space: search/space.Space (default BASE: no serial loops).  Transfers are block-level transfers (mesh/transfer.py),
    priced per realization by price/transfer.py (on a 1-D mesh equal to the per-dim reshard prices)."""
    from autokernel.search.space import BASE
    from autokernel.mesh.ir import check_mesh
    from autokernel.mesh.extract import expand as extract
    space = space or BASE
    g = extract(g, space)
    if allow_recompute:
        from autokernel.mesh.recompute import expand
        g = expand(g)
    check_mesh(g.mesh)
    calib = load_calib(m) if calib is None else calib
    # regime of the whole graph (latency regime below 100 us): a rough library-only estimate decides whether the
    # latency-regime family ratios ("<fam>-lat") apply
    pre = 0.0
    for op0 in g.ops:
        if op0.phase == "opt" or op0.name in optional_ops(g):
            continue
        try:
            pre += min(op_time(g, op0, t0_, m, tab) for t0_ in C.tilings(g, op0)[:3])
        except Exception:  # noqa: BLE001
            pass
    lat_regime = pre < 100e-6
    def cal(fam):
        if lat_regime and (fam + "-lat") in calib:
            return calib[fam + "-lat"]
        return calib.get(fam, 1.0)
    seq = order(g)
    pos = {n: i for i, n in enumerate(seq)}
    nfwd = sum(1 for o in g.ops if o.phase == "fwd")
    phase_of_seg = [g.op_by_name(n).phase for n in seq]
    gamma, scale = contention(m)
    fixed_inputs = {t: (input_layouts or {}).get(t, replicated(g, t)) for t in g.inputs}
    # resident layouts
    resident = {w: C.resident_layouts(g, w) for w in g.params}
    if resident_filter is not None:                     # e.g. 1/N parameter memory (sharded over every mesh dim)
        resident = {w: [lay for lay in lays if resident_filter(w, lay)] or lays for w, lays in resident.items()}
    # cluster candidates (per op); optimizer ops: one candidate per resident layout of their parameter
    cands, by_op = [], {}
    for n in seq:
        op = g.op_by_name(n)
        if op.phase == "opt":
            tl = [opt_tiling(g, op, lay) for lay in resident[op.inputs[0]]]
        else:
            tl = C.tilings(g, op, serial=space.serial)
            if tiling_filter:
                tl = [t for t in tl if tiling_filter(op, t)]
        serial_tl = [t for t in tl if t.mesh_serial]
        tl = [t for t in tl if not t.mesh_serial]
        for t in tl:
            try:
                frag = op_frag(g, (n,), {n: t}, {})
                ins = {p.tensor: p.layout for p in frag.ins}
                outs = {p.tensor: p.layout for p in frag.outs}
            except Illegal:
                continue                       # e.g. sharding a non-leading part of a composite axis of an operand
            tm = 0.0 if op.phase == "opt" else op_time(g, op, t, m, tab)
            if op.phase == "opt":
                n_el = bytes_local(g, ins[op.inputs[0]]) // g.tensors[op.inputs[0]].esize
                tm = n_el * 32 / (m.memories["hbm"].peak * 0.8) + 2 * m.launch("graph")
            output_bytes = {b.name: b.bytes for b in frag.buffers} if op.phase != "opt" else {o: alloc_bytes(g, l) for o, l in outs.items()}
            c = Cand(n, t, pos[n], tm * cal("lib"), ins, outs, output_bytes)
            c.frag = frag
            by_op.setdefault(n, []).append(len(cands))
            cands.append(c)
            _add_edge_cands(g, op, t, c, pos, cands, by_op, fixed_inputs, realizations, m, tab, tm, cal, space.caps_off)
        if serial_tl:
            _add_serial(g, op, serial_tl, pos, cands, by_op, m, tab, space, cal("lib"), mem_cap)
    if extra_candidates is not None:
        extra_candidates(g, cands, by_op, pos, fixed_inputs)
    for n in seq:
        by_op.setdefault(n, [])                 # an op with no executable candidate makes coverage infeasible
    pr = Problem(g, seq, pos, cands, by_op, resident, [], {}, phase_of_seg, nfwd, gamma, scale, mem_cap,
                 0.0, d_max, allow_recompute, set(), fixed_inputs)
    pr.periodic = periodic
    pr.output_layouts = dict(output_layouts or {})
    pr._transfer_args = (m, realizations, extra_xfer)
    _refresh_transfers(pr)
    return pr


def _refresh_transfers(p):
    """Rebuild boundary choices after adding ordinary coverage columns, including persistent programs."""
    g, seq, pos, cands, by_op = p.g, p.seq, p.pos, p.cands, p.by_op
    resident, fixed_inputs = p.resident, p.fixed_inputs
    phase_of_seg, nfwd, d_max = p.phase_of_seg, p.nfwd, p.d_max
    periodic, output_layouts = p.periodic, p.output_layouts
    m, realizations, extra_xfer = p._transfer_args
    # needs: (tensor, phase, dst) with consumer candidates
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
    # transfers: for every need, every possible source layout x realization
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
    views = {}
    for key, d in needs.items():
        if d.get("mode"):
            continue
        for source, sd in needs.items():
            if source[:2] != key[:2] or source == key or sd.get("mode"):
                continue
            try:
                tr = derive_transfer(g, key[0], sd["dst"], d["dst"])
            except Illegal:
                continue
            if tr.pattern in ("slice", "embed"):
                views.setdefault(source, []).append((key, tr))

    def landing_points(key):
        points = set(needs[key]["segs"])
        for child, _ in views.get(key, ()):
            points.update(landing_points(child))
        return points

    xfers = []
    saved = set()
    for (t, ph, nk), d in needs.items():
        dst = d["dst"]
        c_first, c_last = min(d["segs"]), max(d["segs"])
        lands = sorted(s for s in landing_points((t, ph, nk)) if s <= c_last)
        if d.get("mode"):
            # an input absorbed by its consumer's kernel (capability row of the mode, search/caps.py): one fused
            # transfer per producer layout that is the row's source over every mesh dim; its cost is in the consumer
            kind, _, ch = d["mode"].partition(":")
            cap = mode_cap(kind)
            hook = {"rread": "peer_sum", "mc": "mc_reduce", "mcrs": "mc_reduce",
                    "rfold": "peer_axis", "lamport": "lamport"}.get(kind)
            for src, p_seg in sources(t):
                edges = [f for ci in d["consumers"] for f in cands[ci].edges
                         if f.steps.source == "gather" and f.outs[0].tensor == t and f.outs[0].mode == d["mode"]]
                edge = edges[0] if edges else None
                if any(f != edge for f in edges):
                    raise Illegal(f"{t}: consumers disagree on their shared gather construction")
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
                        place = xfer_place(p_seg, land, c_last, real, phase_of_seg, periodic)
                        frag = replace(edge, key=(t, ph, *edge.key[2:5], p_seg, land, c_last), place=place) if edge else None
                        xfers.append(Xfer(ph, real, 0.0, 0, c_last, p_seg,
                                          place, rs, desc, False, nk, frag))
            continue
        producers = [g.producer(source) for source in value_sources(g, t)]
        if ph != "fwd" and any(prod is not None and prod.phase == "fwd" for prod in producers):
            saved.add(t)
        # landing segments: one set of transfers per distinct consumer segment -- the MILP (search/milp.py, "land")
        # makes the chosen one land by the earliest *chosen* consumer, not the earliest candidate consumer (a fused
        # window anchored early would otherwise pull every other consumer's transfer forward)
        for src, p_seg in sources(t):
            try:
                rs = derive_transfer(g, t, src, dst)
                tm = transfer_time(g, rs, m)
            except Illegal:
                continue                  # e.g. an lse partial into a deferred-merge consumer: no such transfer
            for land in lands:
                if p_seg > land:
                    continue
                if rs.identity:
                    _view_xfers(xfers, g, rs, ph, p_seg, land, c_last, phase_of_seg, periodic, m,
                                materialize=d.get("forced", False))
                    continue
                _plain_xfers(xfers, g, t, ph, src, dst, rs, tm, land, c_last, p_seg, realizations, d_max, phase_of_seg,
                             periodic, nfwd, seq, extra_xfer, m, sources)
    # Second hop: a local view or copy of another need's layout of the same tensor and phase.
    for source, children in views.items():
        t, ph, _ = source
        p_seg = pos[g.producer(t).name] if g.producer(t) is not None else -1
        for key, rs in children:
            c_last = max(needs[key]["segs"])
            for c_first in sorted(s for s in landing_points(key) if s <= c_last):
                _view_xfers(xfers, g, rs, ph, p_seg, c_first, c_last, phase_of_seg, periodic, m, via_need=True,
                            materialize=needs[key].get("forced", False))
    p.needs, p.xfers, p.saved_tensors = needs, xfers, saved


def _view_xfers(xfers, g, tr, phase, p_seg, first, last, phases, periodic, m, via_need=False, materialize=False):
    kinds = ("ident",)
    if tr.pattern == "slice" or tr.embed or (materialize and tr.src.per_unit != tr.dst.per_unit):
        kinds = ("lib",) if materialize else ("ident", "lib")
    for kind in kinds:
        real = Realization(kind)
        try:
            frag = xfer_frag(g, tr.tensor, tr.src, tr.dst, real, p_seg, (first, last), phases, periodic, phase)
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
    return 2 * bytes_local(p.g, xf.src) / (machine.memories["hbm"].peak * EW_EFF) + machine.launch("graph")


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


def async_segments(p, xf):
    """(segments an async transfer's time is spread over, segments its destination buffer lives in): issued depth
    segments before its first consumer (prefetch) or after its producer (deferred).  A periodic layer problem
    (tools/solve_model.py) lets a weight prefetch start before the layer -- the segments before 0 wrap onto the layer's
    own forward tail, standing for the next layer's prefetch issued there -- and a weight gradient's deferred transfer
    run on past the layer's backward -- the segments after it wrap onto the layer's own backward head, standing for the
    previous layer's gradient transfer running into this layer's backward"""
    return list(xf.place.issue), list(xf.place.live)


def _candidate_waits(c):
    if c.frag is not None:
        return c.frag.waits
    if getattr(c, "provider", "lib") == "gen":
        cg = getattr(c.kernel, "codegen", None)
        if cg is not None:
            from autokernel.codegen.adapters import in_kernel_waits
            return in_kernel_waits(*cg)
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

    for ci, c in enumerate(p.cands):
        if c.frag is None:
            continue
        for name, contract in dict(c.frag.body.args).get("input_storage", ()):
            shape = tile_shape(p.g, c.ins[name])
            key = (name, p.phase_of_seg[c.seg], c.in_key(name))
            for guards, strides in states(key):
                if any(not accepts_storage(shape, s, contract) for s in strides):
                    yield ci, guards


def evaluate(p: Problem, pick: dict, res: dict, real: dict, keep=(), recompute=(), mem_model=MEM_MODEL,
             return_detail=False, strict=False):
    """time of a complete assignment under the problem's semantics, or None if inconsistent / over the cap
    (strict=True raises Infeasible with the reason instead).
    pick: op -> cand index; res: w -> resident index; real: (t, phase, dst str) -> Xfer index (transfers chosen
    for every need that is active); keep: set of (t, dst str) kept from fwd for bwd."""
    try:
        return _evaluate(p, pick, res, real, keep, recompute, mem_model, return_detail)
    except Infeasible:
        if strict:
            raise
        return None


def _evaluate(p, pick, res, real, keep, recompute, mem_model, return_detail):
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
    # Physical sources, including a retained forward value used by a backward clone's logical port.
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
    last.update({t: S_ - 1 for t in checked | stats})
    for t, s1 in last.items():
        prod = g.producer(t)
        c = chosen.get(prod.name)
        if c is None:
            continue
        if t not in c.outs:
            continue                                       # folded into a cluster: never materialized
        b = _ceil(c.out_bytes[t])
        live = range(S_) if (c.outs[t], c.seg) in peer_allocations else range(c.seg, s1 + 1)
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
    t_tot = sum(max(comp[s], comm[s]) for s in range(S_)) + STEP_OVERHEAD      # + one CUDA-graph launch per step
    if return_detail:
        return t_tot, dict(comp=comp, comm=comm, mem=mem)
    return t_tot


CAL_KEY = {"slib": "slib", "plib": "plib", "stream": "tgemm", "push": "push", "rread": "rread"}


def _add_edge_cands(g, op, t, c, pos, cands, by_op, fixed_inputs, realizations, m, tab, tm, cal, caps_off=()):
    """the candidates of op under tiling t whose library / template kernel absorbs a boundary transfer: one per
    capability row (search/caps.py) whose pattern the edge has over every mesh dim and whose implementation limit
    admits op, and chunk count.  Order (MILP tie-breaking): all-reduce rows, reduce-scatter rows (template, then the
    library chunk counts), all-gather rows (per chunk count: template, library)"""
    if op.phase == "opt":
        return
    from autokernel.kernel.expr import Tensor as Read, add_terms
    from autokernel.runtime.dispatch import _saved_library_op

    op = _saved_library_op(g, op, c.frag)
    n = op.name
    rows = [k for k in caps(impl=("lib", "tmpl"), gates=realizations) if legal(k) and k.mode not in caps_off]

    def add(cand):
        by_op[n].append(len(cands))
        cands.append(cand)
    for cap in [k for k in rows if k.pattern == "all_reduce" and k.impl == "tmpl"]:
        t0 = op.inputs[0]
        src = edge_layout(g, cap, t0, c.ins[t0])
        if src is None or limit_op(g, cap, op, t0):
            continue
        try:
            real = Realization(cap.realization)
            contract = KernelContract("tmpl", g.tensors[t0].axes, "peer_sum")
            edge = edge_program(g, t0, src, c.ins[t0], real, 1, contract)
            frag = _template_rowwise(g, c.frag, edge)
        except Illegal:
            continue
        tf, link = edge_time(g, cap, op, t, t0, src, c.ins[t0], 1, m, tab, tm, frag=edge)
        add(Cand(n, t, pos[n], tf * cal(CAL_KEY[cap.mode]), dict(c.ins), dict(c.outs), dict(c.out_bytes),
                 {t0: cap.mode}, link, frag=frag, edges=(edge,)))
        # Fold an add of one partial input and replicated residuals into the same template.
        prod = g.producer(t0)
        if (prod is None or prod.phase != op.phase or t0 not in prod.roots
                or len(prod.outputs) != 1 or t0 in g.outputs or len(g.consumers(t0)) != 1 or prod.name not in by_op
                or any(i not in fixed_inputs for i in prod.inputs)):
            continue
        terms = add_terms(prod.roots[t0])
        if (len(terms) < 2 or any(not isinstance(term, Read) or term.name not in fixed_inputs
                                 or term.axes != tuple(a for ax in g.tensors[term.name].axes for a in g.leaf_axes(ax))
                                 for term in terms)):
            continue
        names = tuple(term.name for term in terms)
        if set(names) != set(prod.inputs):
            continue
        partials = [i for i in names if source_matches(g, cap, i, fixed_inputs[i])]
        if len(partials) != 1:
            continue
        pt = partials[0]
        residuals = tuple(Port(i, fixed_inputs[i]) for i in names if i != pt)
        if any(any(st.kind != "R" for _, st in p.layout.per_unit) for p in residuals):
            continue
        try:
            dst = replace(c.ins[t0], tensor=pt)
            folded_edge = edge_program(g, pt, fixed_inputs[pt], dst, real, 1, contract)
            folded = _template_rowwise(g, c.frag, folded_edge, residuals, covered=(prod.name,))
        except Illegal:
            continue
        read_time = sum(bytes_local(g, p.layout) for p in residuals) / (m.memories["hbm"].peak * EW_EFF)
        tf, link = edge_time(g, cap, op, t, pt, fixed_inputs[pt], dst, 1, m, tab, tm + read_time,
                             static_src=False, frag=folded_edge)
        tcl = Tiling("mesh", prod.name, (), accept_partial=tuple((u, pt) for u in g.mesh.names))
        by_op[prod.name].append(len(cands))
        add(Cand(n, t, pos[n], tf * cal(CAL_KEY[cap.mode]), {p.tensor: p.layout for p in folded.ins}, dict(c.outs),
                 dict(c.out_bytes), {pt: cap.mode}, link, {prod.name: tcl}, folded, (folded_edge,)))
    rs = sorted((k for k in rows if k.pattern == "reduce_scatter"), key=lambda k: k.impl != "tmpl")
    for cap in rs:
        o = op.outputs[0]
        lay2 = edge_layout(g, cap, o, c.outs[o])
        if lay2 is None or limit_op(g, cap, op, o):
            continue
        for ch in (STREAM_CHUNKS if cap.chunked else (1,)):
            contract = KernelContract(cap.impl, g.tensors[o].axes, "rows" if cap.impl == "lib" else "progress",
                                      1 if cap.impl == "lib" else 128, 1 if cap.impl == "lib" else 256)
            kernel = c.frag if cap.impl == "lib" else None
            try:
                if cap.impl == "tmpl":
                    kernel = op_frag(g, (n,), {n: t}, {o: cap.mode_str(ch)}, _template_gemm(g, op, t, m, push=True))
                    contract = KernelContract(**dict(kernel.body.contract))
                edge = edge_program(g, o, c.outs[o], lay2, Realization(cap.realization, chunks=ch), ch, contract)
                if cap.impl == "lib":
                    kernel = _step_work(g, kernel, edge)
            except Illegal:
                continue
            tp_, link = edge_time(g, cap, op, t, o, lay2, c.outs[o], ch, m, tab, tm, frag=edge, kernel=kernel)
            local = sum(b.bytes for b in edge.buffers if b.space == "local")
            add(Cand(n, t, pos[n], tp_ * cal(CAL_KEY[cap.mode]), dict(c.ins), {o: lay2}, {o: local},
                     {o: cap.mode_str(ch)}, link, frag=kernel, edges=(edge,)))
    ag = sorted((k for k in rows if k.pattern == "all_gather"), key=lambda k: k.impl != "tmpl")
    t0 = op.inputs[0]
    usable = [k for k in ag if edge_layout(g, k, t0, c.ins[t0]) is not None and not limit_op(g, k, op, t0)]
    for ch in STREAM_CHUNKS:
        for cap in usable:
            src = edge_layout(g, cap, t0, c.ins[t0])
            kernel = c.frag if cap.impl == "lib" else None
            try:
                contract = KernelContract("lib", g.tensors[t0].axes, "rows")
                if cap.impl == "tmpl":
                    kernel = op_frag(g, (op.name,), {op.name: t}, {t0: cap.mode_str(ch)}, _template_gemm(g, op, t, m))
                    contract = KernelContract(**dict(kernel.body.contract))
                edge = edge_program(g, t0, src, c.ins[t0], Realization(cap.realization, chunks=ch), ch, contract)
                if cap.impl == "lib":
                    kernel = _step_work(g, kernel, edge)
            except Illegal:
                continue
            tf, link = edge_time(g, cap, op, t, t0, src, c.ins[t0], ch, m, tab, tm, frag=edge, kernel=kernel)
            add(Cand(n, t, pos[n], tf * cal(CAL_KEY[cap.mode]), dict(c.ins), dict(c.outs), dict(c.out_bytes),
                     {t0: cap.mode_str(ch)}, link, frag=kernel, edges=(edge,)))



def _plain_xfers(xfers, g, t, ph, src, dst, rs, tm, c_first, c_last, p_seg, realizations, d_max, phase_of_seg, periodic,
                 nfwd, seq, extra_xfer, m, sources):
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
        place = xfer_place(p_seg, c_first, c_last, real, phase_of_seg, periodic)
        for index_source in indices:
            frag, duration = None, time
            if index_source is not None and index_source[1] > min((*place.issue, place.seg)):
                continue
            if real.kind in ("lib", "async", "lamport_ag") or routing is not None:
                try:
                    frag = xfer_frag(g, t, src, dst, real, p_seg, (c_first, c_last), phase_of_seg, periodic, ph,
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
                    nb = sum(1 for ph_ in phase_of_seg if ph_ != "opt")
                    wraps = periodic and nfwd <= p_seg < nb and p_seg + dd >= nb
                    if wraps and p_seg + dd - nb >= nb - nfwd:
                        continue
                    if p_seg < 0 or (p_seg + dd >= len(seq) - 1 and not wraps):
                        continue              # (periodic: a gradient issued into the next layer's backward --
                                              #  async_segments wraps it onto this layer's backward head)
                else:
                    if c_first - dd < 0 and not (periodic and t in g.params and ph == "fwd" and dd <= nfwd):
                        continue              # (periodic: a layer's weight prefetch issued in the previous
                                              #  layer's forward tail -- async_segments wraps it)
                    if p_seg >= 0 and c_first - dd <= p_seg:
                        continue              # the source is not produced yet
                add(Realization("async", dd, deferred=deferred), tm)
    if extra_xfer is not None:
        for real, tm2 in extra_xfer(g, t, rs, src, dst, m):
            add(real, tm2)

def _add_serial(g, op, serial_tl, pos, cands, by_op, m, tab, space, cal, mem_cap):
    """candidates of an op's serial tilings (search/serial_cands.py); pruned against the op's cheapest non-serial
    library candidate plus the transfers its steps can absorb (gathers of the visiting inputs, the reduction of its
    partial outputs) -- sound under the model, and only without a memory cap"""
    from autokernel.mesh.ir import layout_of as _lo
    from autokernel.search.serial_cands import serial_candidates
    n = op.name
    plain = [cands[i].time for i in by_op.get(n, []) if not cands[i].modes]
    best = min(plain) if plain and mem_cap == float("inf") else None
    from autokernel.mesh.steps import derive_steps as _ds
    for t in serial_tl:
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
        ds, _ = serial_candidates(g, op, t, pos[n], m, tab, space, cal, best, absorbed)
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
