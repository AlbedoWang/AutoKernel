"""Mesh-level serial loops.

An op tiled with serial (x, c, D, dist) needs all of axis x along the mesh dims D but consumes it in
T = gsize(D) * c steps: the unit with group index i processes, at step s, chunk s % c of block (i + s // c) mod f.
Everything else is derived:
  visiting inputs   the tensors carrying x that the map does not cut along D: their block rotates every c steps
                    (fetched from the block's owner or from the previous holder: StepReal.route)
  rule 2 accumulate an output without x whose expression reduces over x: the reduce's contract is carried across
                    steps on the unit (ring attention: (m, l, acc))
  rule 3 partial    a visiting output that is partial over a contraction the map cuts along D: each step produces
                    a partial of one block; it is merged by the partial's contract at the block owner (owner_acc),
                    travels with the block (carry) or stays partial for a later collective (collective)
  rule 4 store      an output carrying x: each step writes one chunk of it
Masked steps (causal attention: every key of the chunk after every query of the unit) are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from autokernel.mesh.ir import Graph, Illegal, Layout, Op, Tiling, Unsupported, _project_map, bytes_local, layout_of, visiting
from autokernel.mesh.partial import _serial_normalizer, contract_label, merge_label, op_kernel_graph, partial_contract, root_of
from autokernel.mesh.regions import axis_pieces, intersect, nbytes, owned, ranges_of, sub_ranges, with_axis


@dataclass(frozen=True)
class StepReal:
    route: str = "owner"              # owner | neighbor: where a visiting block is fetched from
    merge_site: str = "collective"    # collective | owner_acc | carry: where rule-3 partials are merged


@dataclass
class StepPlan:
    op: str
    axis: str
    chunks: int
    along: tuple
    dist: object
    f: int
    T: int
    visiting: tuple
    arrive: tuple                     # visiting inputs
    ins_first: dict                   # input -> Layout required at step 0 (what the outer schedule sees)
    out_rule: dict                    # output -> accumulate | partial | store
    contract: dict                    # output -> Contract over x (accumulate) or over the partial axis (partial); None = plain sum (op does not lower)
    partial_axis: dict                # output -> contraction axis it is partial over (rule 3)
    skip: frozenset = field(default_factory=frozenset)       # (rank, step) pairs fully masked

    def block_at(self, i, s):
        """(block, chunk) the unit with group index i processes at step s"""
        return (i + s // self.chunks) % self.f, s % self.chunks


def _serial_delivery_slots(plan, real):
    """Number of outbound slots protecting the part of the state reused by later work."""
    if "partial" not in plan.out_rule.values():
        return 0
    if real.merge_site == "owner_acc":
        return 2
    if real.merge_site == "carry":
        return plan.chunks
    return 0


def step_x_ranges(g: Graph, sp: StepPlan, r: int, s: int):
    """global intervals of x that rank r processes at step s"""
    b, j = sp.block_at(g.mesh.index_in(r, sp.along), s)
    return sub_ranges(axis_pieces(g.axes[sp.axis].size, sp.f, b, sp.dist), j, sp.chunks)


def derive_steps(g: Graph, op: Op, tl: Tiling) -> StepPlan:
    x, c, D, dist = tl.mesh_serial
    f = g.mesh.gsize(D)
    vis = tuple(visiting(g, op, tl, x, D))
    for t in op.inputs + op.outputs:
        ta = g.tensor_axis_containing(t, x, op)[0]
        if ta is not None and g.axes[ta].parts:
            raise Unsupported(f"not implemented: {t} carrying the serial axis {x} inside the composite axis {ta}")
    ins_first = {t: layout_of(g, t, tl, "in", step=0) for t in op.inputs}
    arrive = tuple(t for t in op.inputs if t in vis)
    base = tl.base()
    kg = op_kernel_graph(g, op)
    out_rule, contract, paxis = {}, {}, {}
    for o in op.outputs:
        has_x = g.tensor_axis_containing(o, x, op)[0] is not None
        if o not in vis:
            if x in op.out_contract(o):
                out_rule[o] = "accumulate"
                contract[o] = partial_contract(g, op, o, x)
                if contract[o] is None and op.merge_of(x) != "sum":
                    raise Illegal(f"{op.name}: {o} accumulates over {x} with a declared {op.merge_of(x)} merge")
            elif has_x:
                out_rule[o] = "store"
                _no_reduce_over(kg, o, x)
            else:
                raise Illegal(f"{op.name}: output {o} does not depend on the serial axis {x}")
            continue
        blay = _project_map(g, o, base, "out")
        Dt = [u for u in D if blay.state(u).kind == "P"]
        if Dt:
            if len(Dt) != len(D):
                raise Illegal(f"{op.name}: {o} partial on only some serial dims (redundant work)")
            overs = {blay.state(u).over for u in D}
            if len(overs) != 1:
                raise Illegal(f"{op.name}: {o} partial over several axes along the serial dims")
            a = overs.pop()
            out_rule[o] = "partial"
            paxis[o] = a
            contract[o] = partial_contract(g, op, o, a)
            if contract[o] is None and op.merge_of(a) != "sum":
                raise Illegal(f"{op.name}: {o} partial with a declared {op.merge_of(a)} merge")
        else:
            out_rule[o] = "store"
            _no_reduce_over(kg, o, x)
    sp = StepPlan(op.name, x, c, tuple(D), dist, f, f * c, vis, arrive, ins_first, out_rule, contract, paxis)
    sp.skip = masked_steps(g, op, tl, sp)
    return sp


def _no_reduce_over(kg, o, x):
    """an output written chunk by chunk must not need a reduction over x (that would need the whole fold first)"""
    if kg is None:
        return
    from autokernel.kernel.expr import Reduce, walk
    if any(isinstance(n, Reduce) and n.axis == x for n in walk(root_of(kg, o))):
        raise Illegal(f"{o}: written per chunk of {x} but reduces over {x}")


def masked_steps(g: Graph, op: Op, tl: Tiling, sp: StepPlan):
    """(rank, step) pairs whose chunk is fully masked by a causal mask: every key after every query"""
    from autokernel.kernel.expr import Mask, struct_key, walk
    from autokernel.mesh.serial import _logical_region, _mask_axis_reads
    from autokernel.runtime.dispatch import library_op

    masks = {struct_key(node): node for node in walk(op.roots.values()) if isinstance(node, Mask)}
    if len(masks) != 1:
        return frozenset()
    mask, = masks.values()
    qax, kax = mask.row_axis, mask.col_axis
    if (sp.axis not in (qax, kax) or mask.window is not None
            or mask.row_map != ("block", 0) or mask.col_map != ("block", 0)):
        return frozenset()
    try:
        # Preserve the requirement that the mask controls the entire library leaf.
        library_op(g, op)
    except Unsupported:
        return frozenset()

    fixed_axis = qax if sp.axis == kax else kax
    fixed_ports = {(t, storage) for t, axis, storage in _mask_axis_reads(g, mask) if axis == fixed_axis}
    if not fixed_ports or any(t not in sp.ins_first for t, _ in fixed_ports):
        return frozenset()
    out = set()
    for r in range(g.mesh.world):
        regions = [_logical_region(g, owned(g, sp.ins_first[t], r))[a] for t, a in fixed_ports]
        if not all(regions):
            continue
        fixed = tuple(run for region in regions for run in region)
        for s in range(sp.T):
            xr = step_x_ranges(g, sp, r, s)
            rows, cols = (fixed, xr) if sp.axis == kax else (xr, fixed)
            if rows and cols and min(lo for lo, _ in cols) >= max(hi for _, hi in rows):
                out.add((r, s))
    return frozenset(out)


def step_layout(g: Graph, tl: Tiling, t: str, s: int) -> Layout:
    """the layout a visiting input is required in at step s"""
    return layout_of(g, t, tl, "in", step=s)


def step_source(sp: StepPlan, tl: Tiling, g: Graph, t: str, s: int, route: str) -> Layout:
    """the layout the step-s block of visiting input t is fetched from: its owner's copy (step 0) or the copy the
    previous holder used c steps earlier"""
    if route == "owner" or s < 2 * sp.chunks:
        return sp.ins_first[t]
    return step_layout(g, tl, t, s - sp.chunks)


def out_layout(g: Graph, tl: Tiling, o: str, real: StepReal = None) -> Layout:
    return layout_of(g, o, tl, "out", merge_site=(real or StepReal()).merge_site)


def label_of(g: Graph, op: Op, sp: StepPlan, o: str) -> str:
    rule = sp.out_rule[o]
    if rule == "store":
        return ""
    contract = sp.contract.get(o)
    if contract is not None:
        return contract_label(contract)
    return merge_label(g, op, o, sp.partial_axis[o] if rule == "partial" else sp.axis)


# ----------------------------------------------------------------------------------------------- step programs
# One structure for every way a transfer is spread over the steps of a computation: a mesh-level serial loop (ring /
# streamed op, T = f * c steps), a gather absorbed into its consumer (own rows first, then each foreign block in c
# chunks), a reduce-scatter absorbed into its producer (the peers' blocks first, each pushed when done), a partial sum
# folded into its consumer (the peers' addends arrive while the own one is used), and a one-shot exchange.  A step
# program lists, per rank and step, the pieces that must land before the step's work (fetch) and the pieces its result
# sends (deliver).  price/steps.program_time prices every program with one timeline; the executor runs the same
# pieces (runtime/step_exec.py).


@dataclass(frozen=True)
class Piece:
    """one block moved by a step program"""
    tensor: str
    src: tuple                        # source rank(s); several: their partials are merged on arrival
    dst: int
    nbytes: int
    merge: str = ""                   # "" a copy | the merge label of a partial (sum | lse | ...)
    region: tuple = ()                # global tensor-axis intervals
    mover: str = ""
    event: tuple | None = None
    slot: int | None = None


@dataclass(frozen=True)
class Work:
    frag: str                        # digest of the computation fragment
    region: tuple                    # global intervals restricting the work
    state: tuple = ()                # carried contract state buffers


@dataclass(frozen=True)
class Step:
    s: int
    fetch: tuple = ()                 # Pieces that land before the step's work
    deliver: tuple = ()               # Pieces the step's result sends
    skip: bool = False                # fully masked: no work, nothing fetched from the owner
    rows: int = 0                     # edge programs: rows of the boundary tensor the step's work covers
    work: Work | None = None


@dataclass
class StepProgram:
    source: str                       # serial | gather | scatter | fold | exchange
    T: int
    steps: dict                       # rank -> tuple(Step)
    plan: StepPlan = None             # serial programs: the derived step plan
    tensor: str = ""                  # edge programs: the boundary tensor
    group: tuple = ()                 # mesh dims the pieces move along
    chunks: int = 1

    def fetch_bytes(self, r):
        return sum(p.nbytes for st in self.steps[r] for p in st.fetch)

    def deliver_bytes(self, r):
        return sum(p.nbytes for st in self.steps[r] for p in st.deliver)

    def key(self):
        """names-free identity of the program's communication structure (measurements carry over across plans):
        source, steps, and per step the sorted piece sizes and merges of rank 0"""
        r0 = min(self.steps)
        return (self.source, self.T, self.chunks, len(self.steps),
                tuple((st.skip, st.rows, tuple(sorted((p.nbytes, p.merge) for p in st.fetch)),
                       tuple(sorted((p.nbytes, p.merge) for p in st.deliver))) for st in self.steps[r0]))


def _check_library_folds(g, op, sp, site):
    """A finalized library result must itself be foldable across regional calls."""
    from autokernel.kernel.expr import Reduce

    kg = op_kernel_graph(g, op)
    lse = _serial_normalizer(g, op, sp) is not None
    for o, rule in sp.out_rule.items():
        if rule == "store":
            continue
        lab = label_of(g, op, sp, o)
        if lse:
            if lab != "lse":
                raise Illegal(f"{op.name}: {o} merged by {lab} with a normalized output pair")
            if rule == "partial" and site == "collective":
                raise Illegal(f"{op.name}: an lse partial left to a collective (plain sums only)")
            continue
        if lab != "sum":
            raise Illegal(f"{op.name}: {o} merged by {lab}")
        if kg is not None:
            root = root_of(kg, o)
            ax = sp.axis if rule == "accumulate" else sp.partial_axis[o]
            while isinstance(root, Reduce) and root.op == "sum" and root.axis != ax:
                root = root.x
            if not (isinstance(root, Reduce) and root.op == "sum" and root.axis == ax):
                raise Illegal(f"{op.name}: {o} is not a bare sum over {ax} (needs a generated kernel)")


def _prune_neighbor_fetches(fetch, sp):
    """Keep a masked step's input only if a later hop needs it."""
    needed = set()
    for rank, step in sorted(fetch, key=lambda pair: pair[1], reverse=True):
        pieces = fetch[rank, step]
        if (rank, step) in sp.skip:
            pieces = [p for p in pieces if (rank, step, p.tensor) in needed]
            fetch[rank, step] = pieces
        # The first transfer reads from the home shard. Every later hop reads the
        # previous holder's copy of the same chunk, received one rotation earlier.
        if step >= 2 * sp.chunks:
            needed.update((p.src[0], step - sp.chunks, p.tensor) for p in pieces)


def derive_program(g: Graph, op, tl: Tiling = None, real=None, sp: StepPlan = None) -> StepProgram:
    """the step program of a serial tiling under its step realization: per rank and step the visiting blocks fetched
    (from the owner or the previous holder) and the rule-3 partials delivered (to the block owner or the next unit)"""
    from autokernel.mesh.frag import LAMPORT_IMPLS
    from autokernel.mesh.transfer import Transfer, derive_transfer
    if isinstance(op, Transfer):
        if tl is not None or sp is not None or real is None or real.kind not in ("ident", "lib", "async", *LAMPORT_IMPLS):
            raise Illegal("ordinary transfer program requires its selected transfer realization")
        tr = op
        steps = {}
        group = () if tr.identity else tuple(tr.group)
        mover = "nccl" if group else "ce"
        # An alias owns no copy, including when its rows are assigned by a routing index.
        alias = real.kind == "ident" and tr.pattern == "identity"
        lamport = real.kind in LAMPORT_IMPLS
        if lamport:
            lse = bool(tr.merge_dims) and tr.merge == "lse"
            if not {"lamport_ag": tr.pattern == "all_gather", "lamport_a2a": tr.pattern == "all_to_all",
                    "lamport_merge": lse}[real.kind]:
                raise Illegal(f"{tr.tensor}: {real.kind} does not realize {tr.pattern}")
            mover = "kernel_store"
        stat = None
        if tr.merge_dims and tr.merge == "lse":
            from autokernel.mesh.partial import coupled_stat
            try:
                stat = coupled_stat(g, tr.src.tensor)
            except NotImplementedError as error:
                raise Illegal(str(error)) from error
        for rank in range(g.mesh.world):
            if alias or any(g.mesh.coord(rank, u) != 0 for u in tr.embed):
                steps[rank] = (Step(0),)
                continue
            fetch = []
            if not lamport:
                own = intersect(owned(g, tr.src, rank), owned(g, tr.dst, rank))
                if own is not None:
                    fetch.append(Piece(tr.tensor, (rank,), rank, nbytes(g, tr.tensor, own), tr.merge, own, mover))
            fetch.extend(Piece(tr.tensor, (mv.src,), rank, nbytes(g, tr.tensor, mv.region), tr.merge, mv.region, mover)
                         for mv in tr.moves if mv.dst == rank)
            if stat is not None:
                stats = []
                for piece in fetch:
                    # in the statistic's own axis order (it may differ from the value's, partial.stat_dims)
                    region = tuple((a, dict(piece.region)[a]) for a in g.tensors[stat].axes)
                    stats.append(Piece(stat, piece.src, rank, nbytes(g, stat, region), "lse", region, mover))
                fetch.extend(stats)
            steps[rank] = (Step(0, tuple(fetch)),)
        return StepProgram("exchange", 1, steps, tensor=tr.tensor, group=group)
    sp = sp or derive_steps(g, op, tl)
    route, site = real.route, real.merge_site or "collective"
    # The inbound slots retain each chunk until its next hop (s + chunks).
    # Multi-chunk neighbor schedules here use the ordinary per-rank state and no traveling output.
    if route not in ("owner", "neighbor") or (route == "neighbor" and
            (not sp.arrive or (sp.chunks != 1 and site == "carry"))):
        raise Illegal(f"{op.name}: unsupported serial route {route} with {sp.chunks} chunks and inputs {sp.arrive}")
    if site not in ("collective", "owner_acc", "carry"):
        raise Illegal(f"{op.name}: unsupported serial merge site {site}")
    world = range(g.mesh.world)
    fetch = {}
    visiting_axes = {t: g.tensor_axis_containing(t, sp.axis, op)[0] for t in sp.arrive}
    for s in range(sp.chunks, sp.T):
        for t in sp.arrive:
            tr = derive_transfer(g, t, step_source(sp, tl, g, t, s, route), step_layout(g, tl, t, s))
            for r in world:
                region = with_axis(owned(g, tr.dst, r), visiting_axes[t], step_x_ranges(g, sp, r, s))
                sources = [m for m in tr.moves if m.dst == r and intersect(m.region, region) is not None]
                if (len(sources) != 1 or intersect(sources[0].region, region) != region
                        or sources[0].src not in g.mesh.group(r, sp.along)):
                    raise Illegal(f"{op.name} {t} step {s}: rank {r} needs one source for the entire visiting block")
                fetch.setdefault((r, s), []).append(Piece(t, (sources[0].src,), r, nbytes(g, t, region), region=region))
    if route == "neighbor" and site == "collective" and sp.skip:
        _prune_neighbor_fetches(fetch, sp)
    partial = [o for o, rr in sp.out_rule.items() if rr == "partial"]
    block = {}
    if partial and site in ("owner_acc", "carry"):
        for o in partial:
            if site == "carry":
                n = bytes_local(g, layout_of(g, o, tl.base(), "out")) // g.tensors[o].esize
                c = sp.contract.get(o)
                inner = [g.axes[a].size for a in g.tensors[o].axes if g.axes[a].has("inner")]
                extra = 2 * n // inner[0] if (c is not None and any(a.kind == "max" for a in c.accs) and inner) else 0
                block[o] = 4 * (n + extra) // sp.T
            else:
                block[o] = bytes_local(g, layout_of(g, o, tl.base(), "out")) // sp.T
    steps = {}
    for r in world:
        i = g.mesh.index_in(r, sp.along)
        row = []
        for s in range(sp.T):
            masked = (r, s) in sp.skip
            fp = tuple(fetch.get((r, s), ())) if not (masked and route == "owner") else ()
            dl = ()
            if block and not (masked and site == "owner_acc") and s >= sp.chunks:
                b_, _ = sp.block_at(i, s)
                dl = tuple(Piece(o, (r,), _block_holder(g, sp, r, b_, s, site), block[o], label_of(g, op, sp, o))
                           for o in partial)
            row.append(Step(s, fp, dl, masked))
        steps[r] = tuple(row)
    return StepProgram("serial", sp.T, steps, sp, group=tuple(sp.along), chunks=sp.chunks)


def _block_holder(g, sp, r, b, s, site):
    """the rank a step's partial of block b goes to: the block's owner, the unit that processes block b at step 0
    (owner_acc), or the unit that processes block b next (carry: group index one lower)"""
    grp = g.mesh.group(r, sp.along)
    idx = {g.mesh.index_in(q, sp.along): q for q in grp}
    if site == "carry":
        return idx[(g.mesh.index_in(r, sp.along) - 1) % len(grp)]
    return idx[b % len(grp)]


def _rank_pieces(g, tr, r):
    """the moves of a transfer into rank r: [(source ranks, bytes)] in source order"""
    from autokernel.mesh.regions import nbytes
    by = {}
    for mv in tr.moves:
        if mv.dst == r:
            by.setdefault(mv.src, 0)
            by[mv.src] += nbytes(g, tr.tensor, mv.region)
    return sorted(by.items())


def gather_program(g: Graph, tr, chunks=1, rows=0, mover="ce", *, signal=False) -> StepProgram:
    """a gather absorbed into its consumer (stream): every rank first works on its own rows (`chunks` steps, nothing
    to fetch), then on each foreign block in `chunks` pieces as they land.  rows: rows of the gathered tensor per
    block (the work of one step covers rows // chunks of them). Staged kernels consume flag events on arrival."""
    c = max(1, chunks)
    from autokernel.mesh.regions import nbytes, with_axis
    lead = g.tensors[tr.tensor].axes[0]
    moves = {(mv.src, mv.dst): mv.region for mv in tr.moves}
    steps = {}
    for r in range(g.mesh.world):
        row = [Step(j, rows=rows // c) for j in range(c)]
        group = g.mesh.group(r, tr.group)
        for src, _ in sorted(_rank_pieces(g, tr, r), key=lambda p: (group.index(p[0]) - group.index(r)) % len(group)):
            slot = group.index(src)
            slot -= slot > group.index(r)
            for j in range(c):
                region = moves[src, r]
                region = with_axis(region, lead, sub_ranges(ranges_of(region, lead), j, c))
                event = ("copy", r, len(row)) if mover == "ce" else None
                if signal:
                    event = ("flags", slot * c + j, 1)
                piece = Piece(tr.tensor, (src,), r, nbytes(g, tr.tensor, region), region=region,
                              mover=mover, event=event)
                row.append(Step(len(row), (piece,), rows=rows // c))
        steps[r] = tuple(row)
    T = max(len(v) for v in steps.values())
    return StepProgram("gather", T, steps, tensor=tr.tensor, group=tuple(tr.group), chunks=c)


def scatter_program(g: Graph, tr, chunks=1, rows=0) -> StepProgram:
    """a reduce-scatter absorbed into its producer (push): every rank computes the peers' blocks first, each in
    `chunks` pieces, and delivers each piece to the block's owner as it completes; then its own block, whose rows
    add the received pieces.  tr: the transfer from the producer's partial to the row-sharded layout"""
    c = max(1, chunks)
    from autokernel.mesh.regions import nbytes, with_axis
    lead = g.tensors[tr.tensor].axes[0]
    owners = {}
    for mv in tr.moves:
        owners.setdefault(mv.src, {})[mv.dst] = mv.region
    steps = {}
    for r in range(g.mesh.world):
        row = []
        group = g.mesh.group(r, tr.group)
        for dst, region in sorted(owners.get(r, {}).items(), key=lambda p: (group.index(p[0]) - group.index(r)) % len(group)):
            slot = sorted(q for q in group if q != dst).index(r)
            for j in range(c):
                part = with_axis(region, lead, sub_ranges(ranges_of(region, lead), j, c))
                piece = Piece(tr.tensor, (r,), dst, nbytes(g, tr.tensor, part), tr.merge or "sum", part,
                              "ce", ("flags", slot * c + j, 1), slot)
                row.append(Step(len(row), (), (piece,), rows=rows // c))
        for j in range(c):
            row.append(Step(len(row), rows=rows // c))
        steps[r] = tuple(row)
    T = max(len(v) for v in steps.values())
    return StepProgram("scatter", T, steps, tensor=tr.tensor, group=tuple(tr.group), chunks=c)


def fold_program(g: Graph, tr, mover="", statistic=None, *, signal=False) -> StepProgram:
    """a partial merged inside its consumer: the own addend is used first, then each peer's addend as it arrives
    (pushed into the consumer's slots or read by the consumer itself)"""
    from autokernel.mesh.regions import nbytes
    regions = {(mv.src, mv.dst): mv.region for mv in tr.moves}
    stat_regions = [owned(g, statistic, r) for r in range(g.mesh.world)] if statistic is not None else ()
    steps = {}
    for r in range(g.mesh.world):
        row = [Step(0)]
        for slot, (src, b) in enumerate(_rank_pieces(g, tr, r)):
            event = ("flags", slot, 1) if signal else None
            fetch = [Piece(tr.tensor, (src,), r, b, tr.merge or "sum", regions[src, r], mover, event)]
            if statistic is not None:
                name = statistic.tensor
                fetch.append(Piece(name, (src,), r, nbytes(g, name, stat_regions[src]), "lse", stat_regions[src], mover))
            row.append(Step(len(row), tuple(fetch)))
        steps[r] = tuple(row)
    T = max(len(v) for v in steps.values())
    return StepProgram("fold", T, steps, tensor=tr.tensor, group=tuple(tr.group))


def byte_program(source, W, piece_bytes, chunks=1, merge="", tensor=""):
    """the same programs from byte counts only (a kernel's boundary hooks know the boundary tensor's size, not its
    layouts): W ranks, every rank receiving (gather, fold, exchange) or sending (scatter) W - 1 pieces of
    piece_bytes per peer, split in `chunks`"""
    c = max(1, chunks)
    steps = {}
    for r in range(W):
        peers = [q for q in range(W) if q != r]
        if source == "scatter":
            row = [Step(k * c + j, (), (Piece(tensor, (r,), q, piece_bytes // c, merge or "sum"),))
                   for k, q in enumerate(peers) for j in range(c)] + [Step(len(peers) * c + j) for j in range(c)]
        else:
            row = [Step(j) for j in range(c)]
            row += [Step(c + k * c + j, (Piece(tensor, (q,), r, piece_bytes // c, merge),)) for k, q in enumerate(peers)
                    for j in range(c)]
        steps[r] = tuple(row)
    return StepProgram(source, W * c, steps, tensor=tensor, chunks=c)
