"""Constructed execution fragments shared by search and task assembly.

Library ops, generated windows, row gathers, producer pushes and block transfers retain selected bodies and ports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
import weakref
from functools import wraps

from autokernel.mesh.ir import Illegal, Layout, Unsupported, alloc_bytes
from autokernel.mesh.partial import _statistic_layout, coupled_stat, stat_dims
from autokernel.mesh.placement import Place, xfer_place
from autokernel.mesh.transfer import derive_transfer


@dataclass(frozen=True)
class BufferSpec:
    name: str
    bytes: int
    space: str
    live: tuple


@dataclass(frozen=True)
class Port:
    tensor: str
    layout: Layout
    mode: str = "mat"


@dataclass(frozen=True)
class KernelContract:
    impl: str
    storage: tuple
    hook: str
    row_tile: int = 1
    col_tile: int = 1
    tiles: tuple = ()
    shape: tuple = ()               # generated leaf extents; counting template's flattened (M, N)


@dataclass(frozen=True)
class LibCall:
    impl: str
    args: tuple                      # named arguments in canonical name order
    contract: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "args", tuple(sorted(self.args, key=lambda item: item[0])))


@dataclass(frozen=True)
class Frag:
    kind: str
    key: tuple
    place: Place
    ins: tuple
    outs: tuple
    body: object
    steps: object = field(compare=False)  # semantic equality is covered by the canonical digest
    buffers: tuple
    waits: frozenset
    env: tuple
    digest: str = field(init=False)

    def __getattr__(self, name):
        """The digest is computed on first read (most constructed candidates never read it; every dataclasses.replace
        would otherwise encode the whole fragment again).  The value and encoding are those of an eager digest."""
        if name != "digest":
            raise AttributeError(name)
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "digest"}
        if self.steps is not None:
            data["steps"] = _program_to_json(self.steps)
        def encode(value):
            if isinstance(value, frozenset):
                return sorted(value)
            return asdict(value)
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=encode)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        object.__setattr__(self, "digest", digest)
        return digest


def _runtime_buffers(construct):
    """Attach the executor context to the fragments that use it; shared owners are charged once per run."""
    @wraps(construct)
    def build(g, *args, **kwargs):
        frag = construct(g, *args, **kwargs)
        call = dict(frag.body.args)
        # copy-engine movers read / write peers' memory (their inputs become symmetric at lowering): the fragment
        # synchronizes with peers like one that owns a symmetric buffer
        ce = bool(call.get("ce") or call.get("ce_push"))
        peer = ce or any(b.space in ("symm", "mc", "flags") for b in frag.buffers)
        if not peer and frag.body.impl != "program" and not (frag.body.impl == "gen" and call["spec"].get("kind") == "general"):
            return frag
        from autokernel.mesh.ir import DTYPE_BYTES
        from autokernel.runtime.alloc import _ceil
        import math
        declarations = [(f"context:{name}", (1,), "int32", "local") for name in ("err", "one", "check")]
        barriers = ["context:barrier"] if peer else []
        if frag.body.impl == "edge" and frag.steps.source == "gather" and g.tensors[frag.ins[0].tensor].role != "input":
            barriers.append("barrier")
        if ce:
            barriers.append("barrier")
        barriers.extend(f"mcbar:{p.tensor}" for p in frag.outs if p.mode == "mcst")
        for prefix in barriers:
            declarations.extend(((f"{prefix}:flags", (g.mesh.world,), "int32", "flags"),
                                 (f"{prefix}:peers", (g.mesh.world,), "int64", "local"),
                                 (f"{prefix}:counter", (1,), "int32", "local")))
        have = {b.name for b in frag.buffers}                 # (nested constructors: declared once)
        declarations = [d for d in declarations if d[0] not in have]
        if not declarations:
            return frag
        call["allocations"] = tuple(call.get("allocations", ())) + tuple(declarations)
        call["shared"] = tuple(call.get("shared", ())) + tuple((name, ("runtime",)) for name, *_ in declarations
                                                               if name.startswith("context:"))
        buffers = frag.buffers + tuple(BufferSpec(name, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), space, ("run",))
                                       for name, shape, dtype, space in declarations)
        return replace(frag, body=replace(frag.body, args=tuple(call.items())), buffers=buffers)
    return build


_XFER_PROGRAMS = weakref.WeakKeyDictionary()   # graph -> {(transfer, realization class): [program, execution, allocations]}
_SERIAL_PROGRAMS = weakref.WeakKeyDictionary()  # graph -> {(op, serial tiling, step realization): step program}


def _transfer_program(g, tr, real, with_execution=False):
    """(exchange program, per-rank execution specs, scratch allocations) of a block transfer, memoized per graph.  The
    search constructs one transfer fragment per realization and placement candidate; the program depends only on the
    transfer and the realization class (mesh/steps.derive_program: an identity alias, a Lamport kernel's stores, or a
    library / async exchange), and the specs only on the transfer and its program."""
    import math
    from autokernel.mesh.steps import derive_program
    from autokernel.mesh.transfer import execution_spec
    memo = _XFER_PROGRAMS.get(g)
    if memo is None:
        memo = _XFER_PROGRAMS[g] = {}
    cls = real.kind if real.kind in LAMPORT_IMPLS or real.kind == "ident" else "lib"
    hit = memo.get((tr, cls))
    if hit is None:
        hit = memo[(tr, cls)] = [derive_program(g, tr, real=real), None, None]
    if with_execution and hit[1] is None:
        execution = tuple(execution_spec(g, tr, rank, program=hit[0]) for rank in range(g.mesh.world))
        sizes = {}
        for spec in execution:
            for name, shape, dtype in spec["allocations"]:
                sizes[name, dtype] = max(sizes.get((name, dtype), 0), math.prod(shape))
        hit[2] = tuple((name, (size,), dtype, "local") for (name, dtype), size in sorted(sizes.items()))
        hit[1] = tuple(json.loads(json.dumps(execution)))
    return tuple(hit)


PREFETCH_MIN_BYTES = 256 * 1024


def prefetch_bytes(g, layout, machine):
    """Return the per-rank reservation for a resident layout eligible for L2 prefetch."""
    if "hbm_l2_prefetch" not in machine.movers or layout.partial:
        return 0
    t = layout.tensor
    while t not in g.params and t not in g.inputs:
        op = g.producer(t)
        if op is None or not op.spec.get("inplace"):
            return 0
        t = op.inputs[0]
    nbytes = alloc_bytes(g, layout)
    return nbytes if PREFETCH_MIN_BYTES <= nbytes <= int(machine.gpu.l2_usable_frac * machine.gpu.l2_bytes) else 0


@_runtime_buffers
def xfer_frag(g, tensor, src, dst, real, p_seg, cons_segs, phases, phase=None, routing=None, index_source=None, *,
              machine=None):
    """Construct a block transfer, its per-rank copy program and declared buffers without executor state."""
    if real.kind == "prefetch":
        first, last = min(cons_segs), max(cons_segs)
        nbytes = prefetch_bytes(g, src, machine) if machine is not None else 0
        if not nbytes or src != dst or src.tensor != tensor or real.deferred or real.depth < 1:
            raise Illegal(f"{tensor}: invalid L2 prefetch boundary")
        if p_seg >= 0 and first - real.depth <= p_seg:
            raise Illegal(f"{tensor}: L2 prefetch requires the source before issue")
        place = xfer_place(p_seg, first, last, real, phases)
        if not place.issue:
            raise Illegal(f"{tensor}: L2 prefetch must issue before its consumer")
        key = (tensor, phase or phases[first], str(src), str(dst),
               (real.kind, real.depth, real.chunks, real.deferred, real.sync), p_seg, first, last)
        port = Port(tensor, src)
        return Frag("xfer", key, place, (port,), (port,), LibCall("prefetch", (("stream", "comm"),)),
                    None, (BufferSpec("l2", nbytes, "l2", ("xfer",)),), frozenset(),
                    (("mesh", g.mesh.dims), ("dtype", g.tensors[tensor].dtype),
                     ("l2_budget", int(machine.gpu.l2_usable_frac * machine.gpu.l2_bytes))))
    if real.kind not in ("ident", "lib", "async", *LAMPORT_IMPLS):
        raise Illegal(f"{tensor}: {real.kind} requires an edge program")
    tr = derive_transfer(g, tensor, src, dst)
    if tr.merge_dims and tr.merge not in ("", "sum", "max", "lse"):
        raise Illegal(f"{tensor}: unsupported transfer merge {tr.merge}")
    first, last = min(cons_segs), max(cons_segs)
    place = xfer_place(p_seg, first, last, real, phases)
    if tr.pattern in ("dispatch", "combine"):
        if index_source is None or real.kind not in ("lib", "async"):
            raise Illegal(f"{tensor}: {tr.pattern} requires a declared index source and a collective")
        return _routed_frag(g, tr, place, real, p_seg, first, last, phases, phase, routing, index_source)
    steps = _transfer_program(g, tr, real)[0]
    if real.kind in LAMPORT_IMPLS:
        ins = (Port(src.tensor, src),)
        if real.kind == "lamport_merge":
            try:
                stat = _statistic_layout(g, src.tensor, src)
                pos = stat_dims(g, tensor, stat.tensor) if stat is not None else ()
            except NotImplementedError as error:
                raise Illegal(str(error)) from error
            body, buffers = _lamport_merge(g, tr, stat, pos)
            ins += (Port(stat.tensor, stat),)
        else:
            body, buffers = (_lamport_gather if real.kind == "lamport_ag" else _lamport_a2a)(g, tr)
        key = (tensor, phase or phases[first], str(src), str(dst),
               (real.kind, real.depth, real.chunks, real.deferred, real.sync), p_seg, first, last)
        frag = Frag("xfer", key, place, ins, (Port(tensor, dst),), body, steps, buffers,
                    frozenset(), (("mesh", g.mesh.dims), ("dtype", g.tensors[tensor].dtype)))
        return _output_stat_transfer(g, frag, phases)
    ins = [Port(src.tensor, src)]
    args = [("transfer", tr), ("stream", "comm" if real.kind == "async" else "sm")]
    # Checking an aliased output still reads the original producer's statistic.
    checked_alias = (real.kind == "ident" and tr.pattern == "identity" and not tr.embed
                     and src.tensor != tensor and tensor in g.outputs and src.per_unit == dst.per_unit)
    if checked_alias or (tr.merge == "lse" and tr.merge_dims):
        try:
            stat_layout = _statistic_layout(g, src.tensor, src)
            if stat_layout is not None:
                ins.append(Port(stat_layout.tensor, stat_layout))
                if not checked_alias:
                    args.append(("lse_pos", tuple(stat_dims(g, tensor, stat_layout.tensor))))
        except NotImplementedError as error:
            raise Illegal(str(error)) from error
        producer = g.producer(src.tensor)
        if producer is not None and tr.merge_axis:
            from autokernel.mesh.partial import _prefix_statistics, partial_contract
            from autokernel.codegen.fold import normalized_fields
            contract = partial_contract(g, producer, src.tensor, tr.merge_axis)
            if contract is not None:
                try:
                    _, _, value = normalized_fields(contract)
                except ValueError as error:
                    raise Illegal(f"{tensor}: {error}") from error
                if (value is not None) != (stat_layout is not None):
                    raise Illegal(f"{tensor}: normalized merge fields differ from its statistic ports")
                args.append(("merge_contract", _contract_to_json(contract)))
            elif tr.merge_axis != producer.spec.get("key_axis") or not _prefix_statistics(g, producer):
                raise Illegal(f"{tensor}: normalized merge has no expression or prefix contract")
    buffers = () if tr.identity else (BufferSpec("dst", alloc_bytes(g, dst), "local", ("xfer",)),)
    materialized = real.kind in ("lib", "async")
    if tr.identity and (tr.pattern == "slice" or tr.embed or (materialized and src.per_unit != dst.per_unit)):
        from autokernel.mesh.regions import owned, region_copy
        from autokernel.mesh.shapes import tile_shape
        views = tuple(dict(region=region_copy(owned(g, src, rank), owned(g, dst, rank)) if tr.pattern == "slice" else None,
                           zero=any(g.mesh.coord(rank, u) != 0 for u in tr.embed)) for rank in range(g.mesh.world))
        views = tuple(json.loads(json.dumps(views)))
        shape, dtype = tile_shape(g, dst), g.tensors[tensor].dtype
        allocations = []
        if materialized:
            allocations.append(("dst", shape, dtype, "local"))
            buffers = (BufferSpec("dst", alloc_bytes(g, dst), "local", ("xfer",)),)
        elif any(not v["zero"] and v["region"] and any(len(rs) > 1 for rs in v["region"]["runs"]) for v in views):
            raise Illegal(f"{tensor}: disjoint view requires a materialized transfer")
        elif any(v["zero"] for v in views):
            allocations.append(("view:zero", shape, dtype, "local"))
        args += [("views", views), ("allocations", tuple(allocations))]
        buffers += tuple(BufferSpec(name, alloc_bytes(g, dst), space, ("run",))
                         for name, _, _, space in allocations if name != "dst")
    elif not tr.identity:
        import math
        from autokernel.mesh.ir import DTYPE_BYTES
        from autokernel.mesh.shapes import tile_shape
        from autokernel.runtime.alloc import _ceil
        _, execution, allocations = _transfer_program(g, tr, real, with_execution=True)
        dest = ("dst", tile_shape(g, dst), g.tensors[tensor].dtype, "local")
        args += [("execution", execution), ("allocations", (dest, *allocations))]
        lifetime = ("seg", min((*place.issue, place.seg)), max((*place.issue, place.seg)))
        buffers += tuple(BufferSpec(name, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), space, lifetime)
                         for name, shape, dtype, space in allocations)
    key = (tensor, phase or phases[first], str(src), str(dst),
           (real.kind, real.depth, real.chunks, real.deferred, real.sync), p_seg, first, last)
    frag = Frag("xfer", key, place, tuple(ins), (Port(tensor, dst),),
                LibCall("xfer", tuple(args), (tr.merge, tr.merge_axis)), steps, buffers, frozenset(),
                (("mesh", g.mesh.dims), ("dtype", g.tensors[tensor].dtype)))
    return _output_stat_transfer(g, frag, phases)


def _output_stat_transfer(g, frag, phases):
    """Retain a normalized terminal value's companion when its ownership also changes."""
    t, phase, _, _, real, p_seg, first, last = frag.key
    if t not in g.outputs or last != len(phases) - 1:
        return frag
    transfer = dict(frag.body.args)["transfer"]
    try:
        dst = _statistic_layout(g, transfer.src.tensor, transfer.dst)
        if dst is None:
            return frag
        src = _statistic_layout(g, transfer.src.tensor, transfer.src)
    except NotImplementedError as error:
        raise Illegal(str(error)) from error
    if src == dst:
        return frag
    if src is None or real[0] == "ident":
        raise Illegal(f"{t}: terminal LSE requires a materialized companion transfer")

    from autokernel.mesh.schedule import Realization
    # A Lamport value transfer is blocking, as is its FP32 statistic's library transfer.
    mover = Realization("lib") if real[0] in LAMPORT_IMPLS else Realization(*real)
    member = xfer_frag(g, dst.tensor, src, dst, mover, p_seg, (first, last), phases, phase)
    if member.place != frag.place or not any(b.name == "dst" for b in member.buffers):
        raise Illegal(f"{t}: companion statistic must materialize with the value transfer")
    port = Port(src.tensor, src)
    buffers = tuple(replace(b, name=f"member:{b.name}") for b in member.buffers)
    return replace(frag, ins=tuple(dict.fromkeys((*frag.ins, port))), buffers=frag.buffers + buffers,
                   body=replace(frag.body, args=(*frag.body.args, ("members", (member,)))))


def routing_binding(g, tr):
    """The nearest grouped contracts connected to this token or token-slot tensor name its index."""
    from autokernel.mesh.shapes import axis_dim, routing_meta
    meta = routing_meta(g)
    if meta is None:
        raise Illegal(f"{tr.tensor}: missing routing capacity")
    token, topk, cap_rows = meta
    axes = g.tensors[tr.tensor].axes
    try:
        tok_axis = axis_dim(g, tr.tensor, token)
    except KeyError as error:
        raise Illegal(f"{tr.tensor}: routed storage has no leading token axis") from error
    tk_axis = axes.index(topk) if topk in axes else None
    if tok_axis != 0 or tk_axis not in (None, 1) or tr.pattern == "combine" and tk_axis is None:
        raise Illegal(f"{tr.tensor}: routed storage requires leading tokens and optional slots")
    frontier, seen = {tr.tensor}, set()
    routes = set()
    while frontier and not routes:
        seen.update(frontier)
        neighbors = set()
        for t in frontier:
            producer = g.producer(t)
            for op in (*g.consumers(t), *((producer,) if producer else ())):
                if op.kind == "grouped_einsum":
                    routes.add((op.spec["index"], op.spec["expert_axis"]))
                neighbors.update(n for n in (*op.inputs, *op.outputs)
                                 if token in g.tensors[n].axes and topk in g.tensors[n].axes)
        frontier = neighbors - seen
    if len(routes) != 1:
        raise Illegal(f"{tr.tensor}: routed storage requires one unambiguous index")
    idx, expert_axis = routes.pop()
    index = g.tensors[idx]
    experts, world = g.axes[expert_axis].size, g.mesh.world
    if (index.axes != (token, topk) or index.dtype not in ("int32", "int64")
            or min(experts, cap_rows) < world or experts % world or cap_rows % world):
        raise Illegal(f"{tr.tensor}: incompatible index, expert count or capacity")
    token_layout = tr.src if tr.pattern == "dispatch" else tr.dst
    return replace(token_layout, tensor=idx), dict(cap_rows=cap_rows, experts=experts, tok_axis=tok_axis, tk_axis=tk_axis)


def _routed_frag(g, tr, place, real, p_seg, first, last, phases, phase, routing, index_source):
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.mesh.shapes import tile_shape
    from autokernel.mesh.steps import Piece, Step, StepProgram
    from autokernel.runtime.alloc import _ceil
    from autokernel.mesh.schedule import Realization

    tensor, world = tr.tensor, g.mesh.world
    dtype = g.tensors[tensor].dtype
    index, binding = routing or routing_binding(g, tr)
    index_src, index_seg = index_source
    index_def, source_def = g.tensors[index.tensor], g.tensors[index_src.tensor]
    if (source_def.axes, source_def.dtype) != (index_def.axes, index_def.dtype):
        raise Illegal(f"{tensor}: routing source does not match the index axes and dtype")
    if any(st.kind == "S" and st.dist.kind == "routed" for _, st in index_src.per_unit):
        raise Illegal(f"{tensor}: routing requires the original token-order index")
    src_shape, dst_shape = tile_shape(g, tr.src), tile_shape(g, tr.dst)
    index_shape = tile_shape(g, index)
    dispatch = tr.pattern == "dispatch"
    ordinary, packed = (src_shape, dst_shape) if dispatch else (dst_shape, src_shape)
    ndim = 1 if binding["tk_axis"] is None else 2
    if (ordinary[:ndim] != index_shape[:ndim] or packed[0] != binding["cap_rows"]
            or packed[1:] != ordinary[ndim:]):
        raise Illegal(f"{tensor}: token, slot or feature shape differs from the routed binding")
    feat = math.prod(packed[1:])
    pairs = math.prod(index_shape)
    allocations = [("dst", dst_shape, dtype, "local"),
                   ("route:exchange", (packed[0], feat), dtype, "local"),
                   ("route:pairs", (pairs, feat), dtype, "local")]
    allocations += [(f"route:{name}", (pairs,), "int64", "local")
                    for name in ("eid", "sorted", "perm", "slot", "ones")]
    allocations += [(f"route:{name}", (world,), "int64", "local") for name in ("count", "start")]
    call = dict(transfer=tr, stream="comm" if real.kind == "async" else "sm", routing=binding, index_seg=index_seg)
    ins = (Port(tr.src.tensor, tr.src),)
    if index_src != tr.src:
        ins += (Port(index_src.tensor, index_src),)
    if replace(index_src, tensor=index.tensor) != index:
        work = xfer_frag(g, index.tensor, index_src, index, Realization("lib"), index_seg, (first,), phases, phase=phase)
        child_allocations = dict(work.body.args).get("allocations", ())
        if any(n == "dst" for n, _, _, _ in child_allocations):
            call["index_work"] = frag_to_json(work)
            allocations.extend((f"index:{n}", shape, dt, space) for n, shape, dt, space in child_allocations)
        elif tile_shape(g, index_src) != index_shape:
            raise Illegal(f"{tensor}: routing index needs a materialized token-order buffer")
    call["allocations"] = tuple(allocations)
    active = ("seg", min((*place.issue, place.seg)), max((*place.issue, place.seg)))
    buffers = tuple(BufferSpec(n, math.prod(shape) * DTYPE_BYTES[dt] if n == "dst" else _ceil(math.prod(shape) * DTYPE_BYTES[dt]),
                               space, ("xfer",) if n == "dst" else active) for n, shape, dt, space in allocations)
    packet = packed[0] // world * feat * DTYPE_BYTES[dtype]
    steps = StepProgram("exchange", 1, {r: (Step(0, tuple(Piece(tensor, (q,), r, packet, mover="nccl")
                                                         for q in range(world) if q != r)),) for r in range(world)},
                        tensor=tensor, group=tuple(tr.group))
    key = (tensor, phase or phases[first], str(tr.src), str(tr.dst),
           (real.kind, real.depth, real.chunks, real.deferred, real.sync), p_seg, first, last)
    return Frag("xfer", key, place, ins, (Port(tensor, tr.dst),), LibCall("routed", tuple(call.items())),
                steps, buffers, frozenset(), (("mesh", g.mesh.dims), ("dtype", dtype)))


LAMPORT_AG_MAX_SHARD = 8 << 20       # existing one-shot exchange envelope: <= 528 CTAs x 256 threads x 4 vectors
# the one-shot Lamport exchanges (codegen/skel/ak_lamport_ag.cu): realization kind -> fragment implementation
LAMPORT_IMPLS = {"lamport_ag": "lam_ag", "lamport_a2a": "lam_a2a", "lamport_merge": "lam_merge"}


def _lamport_gather(g, tr):
    """The existing one-shot kernel's exact launch geometry and persistent allocation declarations."""
    import math
    from autokernel.mesh.shapes import axis_dim, tile_shape
    t, W = tr.tensor, g.mesh.world
    if tr.pattern != "all_gather" or len(g.mesh.dims) != 1 or W not in (2, 4, 8) or g.tensors[t].dtype != "bf16" \
            or set(tr.group) != set(g.mesh.names):
        raise Illegal(f"{t}: Lamport gather requires a bf16 all-gather over 2, 4 or 8 ranks")
    shard = tr.src.state(tr.group[0])
    if shard.kind != "S" or shard.dist.kind != "block" or shard.dist.rot:
        raise Illegal(f"{t}: Lamport gather requires an unrotated block shard")
    source, dest = tile_shape(g, tr.src), tile_shape(g, tr.dst)
    d = axis_dim(g, t, shard.axis)
    outer, inner = math.prod(source[:d]), math.prod(source[d:])
    n = outer * inner
    if inner % 8 or n < 1 or 2 * n > LAMPORT_AG_MAX_SHARD or math.prod(dest) != W * n:
        raise Illegal(f"{t}: Lamport gather requires aligned 16-byte vectors within its shard limit")
    grid, unroll = _lamport_launch(t, n // 8, 4)
    allocations = (("dst", dest, "bf16", "local"), ("slots", (3 * W * n,), "bf16", "symm"),
                   ("peers", (W,), "int64", "local"), ("meta", (4 + grid,), "int32", "local"))
    call = LibCall("lam_ag", tuple(dict(transfer=tr, stream="sm", allocations=allocations, source_shape=source,
                                       dim=d, outer=outer, inner=inner, grid=grid, unroll=unroll).items()))
    return call, _lamport_buffers(allocations)


def _lamport_launch(t, n8, max_unroll):
    """(grid, vectors per thread) of a one-shot exchange kernel over n8 16-byte vectors per piece"""
    grid = max(1, min(-(-n8 // 256), 528))
    unroll = 1
    while grid * 256 * unroll < n8:
        unroll *= 2
    if unroll > max_unroll:
        raise Illegal(f"{t}: Lamport exchange exceeds its launch shape")
    return grid, unroll


def _lamport_buffers(allocations):
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.runtime.alloc import _ceil
    return tuple(BufferSpec(name, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), space,
                            ("xfer",) if name == "dst" else ("run",)) for name, shape, dtype, space in allocations)


def _lamport_mesh(g, tr, what):
    """the one-shot kernels' common envelope: bf16 over the whole 1-D mesh of 2, 4 or 8 ranks, unrotated block shards"""
    if len(g.mesh.dims) != 1 or g.mesh.world not in (2, 4, 8) or g.tensors[tr.tensor].dtype != "bf16" \
            or set(tr.group) != set(g.mesh.names):
        raise Illegal(f"{tr.tensor}: {what} requires bf16 over a 1-D mesh of 2, 4 or 8 ranks")
    for lay in (tr.src, tr.dst):
        st = lay.state(tr.group[0])
        if st.kind == "S" and (st.dist.kind != "block" or st.dist.rot):
            raise Illegal(f"{tr.tensor}: {what} requires unrotated block shards")


def _piece_side(shape, d, block):
    """(inner, stride, step) in elements of the pieces that narrow dim d of a row-major tile to `block` entries"""
    import math
    after = math.prod(shape[d + 1:])
    return block * after, shape[d] * after, block * after


def _lamport_a2a(g, tr):
    """One-shot all-to-all (S(a) -> S(b)): piece j of the source tile (rank j's block of b) is pushed into rank j's
    slots and lands in its block of a for this rank (codegen/skel/ak_lamport_ag.cu ak_lamport_a2a)."""
    import math
    from autokernel.mesh.shapes import axis_dim, tile_shape
    t, W = tr.tensor, g.mesh.world
    _lamport_mesh(g, tr, "Lamport all-to-all")
    a, b = tr.src.state(tr.group[0]), tr.dst.state(tr.group[0])
    if tr.pattern != "all_to_all" or tr.merge_dims or a.kind != "S" or b.kind != "S":
        raise Illegal(f"{t}: Lamport all-to-all requires an S -> S reshard")
    source, dest = tile_shape(g, tr.src), tile_shape(g, tr.dst)
    try:
        da, db = axis_dim(g, t, a.axis), axis_dim(g, t, b.axis)
    except KeyError as error:
        raise Illegal(f"{t}: Lamport all-to-all requires shards of leading storage axes") from error
    n = math.prod(source) // W
    src, dst = _piece_side(source, db, dest[db]), _piece_side(dest, da, source[da])
    if math.prod(dest) != W * n or n * W != math.prod(source) or n % 8 or any(x % 8 for x in (*src, *dst)):
        raise Illegal(f"{t}: Lamport all-to-all requires aligned 16-byte vectors")
    grid, unroll = _lamport_launch(t, n // 8, 4)
    allocations = (("dst", dest, "bf16", "local"), ("slots", (3 * W * n,), "bf16", "symm"),
                   ("peers", (W,), "int64", "local"), ("meta", (4 + grid,), "int32", "local"))
    call = LibCall("lam_a2a", tuple(dict(transfer=tr, stream="sm", allocations=allocations, source_shape=source, n=n,
                                        src=src, dst=dst, grid=grid, unroll=unroll).items()))
    return call, _lamport_buffers(allocations)


def _lamport_merge(g, tr, stat, pos):
    """One-shot lse merge of a partial output (P(lse) -> R / S(a)) with its statistic `stat` (layout; the statistic's
    axes at the value's dims `pos`, in any order): piece j of both -- rank j's rows -- is pushed into rank j's slots,
    which merges the W pieces into its output (codegen/skel/ak_lamport_ag.cu ak_lamport_merge)."""
    import math
    from autokernel.mesh.shapes import axis_dim, dense_strides, tile_shape
    t, W = tr.tensor, g.mesh.world
    _lamport_mesh(g, tr, "Lamport merge")
    if not (tr.merge == "lse" and tr.merge_dims) or stat is None or g.tensors[stat.tensor].dtype != "fp32":
        raise Illegal(f"{t}: Lamport merge requires an lse partial with its fp32 statistic")
    value, dest = tile_shape(g, tr.src), tile_shape(g, tr.dst)
    k = len(pos)
    if sorted(pos) != list(range(k)) or not 1 <= k <= 4:
        raise Illegal(f"{t}: Lamport merge requires the statistic over at most 4 leading dims of the value")
    shard = tr.dst.state(tr.group[0])
    n, v = math.prod(dest), math.prod(value[k:])
    if shard.kind == "S":
        try:
            d = axis_dim(g, t, shard.axis)
        except KeyError as error:
            raise Illegal(f"{t}: Lamport merge requires a shard of a leading storage axis") from error
        if d >= k:
            raise Illegal(f"{t}: Lamport merge requires its output sharded along a statistic axis")
        src = _piece_side(value, d, dest[d])
    elif shard.kind == "R":
        d, src = None, (n, n, 0)
    else:
        raise Illegal(f"{t}: Lamport merge requires a replicated or sharded output")
    lstr = dense_strides(tile_shape(g, stat))
    lstride = [lstr[pos.index(i)] for i in range(k)]
    lstep = 0 if d is None else dest[d] * lstride[d]
    if n * (1 if d is None else W) != math.prod(value) or n % 8 or v % 8 or any(x % 8 for x in src):
        raise Illegal(f"{t}: Lamport merge requires aligned 16-byte vectors")
    grid, unroll = _lamport_launch(t, n // 8, 2)
    allocations = (("dst", dest, "bf16", "local"), ("slots", (3 * W * n,), "bf16", "symm"),
                   ("lslots", (3 * W * (n // v),), "fp32", "symm"), ("peers", (W,), "int64", "local"),
                   ("lpeers", (W,), "int64", "local"), ("meta", (4 + grid,), "int32", "local"))
    rows = (k, *dest[:k], *(1,) * (4 - k), *lstride, *(0,) * (4 - k), lstep)
    call = LibCall("lam_merge", tuple(dict(transfer=tr, stream="sm", allocations=allocations, source_shape=value,
                                          stat_shape=tile_shape(g, stat), lse_pos=tuple(pos), n=n, v=v, src=src, rows=rows,
                                          grid=grid, unroll=unroll).items()))
    return call, _lamport_buffers(allocations)


@_runtime_buffers
def op_frag(g, ops, tilings, edges, impl=None):
    """Construct a library leaf, staged GEMM template or emitted kernel window; serial work has its own constructor.

    Consumer bindings extend output lifetimes. Shared workspaces retain the runtime cache owner.
    """
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.schedule import order
    from autokernel.mesh.shapes import tile_shape
    from autokernel.runtime.dispatch import (PREFIX_ATTN_IMPLS, _causal_geometry, attention_leaf, leaf_dispatch,
                                           library_binding, library_op, softmax_attention_leaf)
    if isinstance(impl, LibCall) and impl.impl == "program":
        import math
        from autokernel.codegen.program import _SpecEm, _param_size
        from autokernel.mesh.ir import DTYPE_BYTES
        from autokernel.runtime.alloc import _ceil
        from autokernel.search.program import SpecBody, program_from_json, program_tables
        args = dict(impl.args)
        members = args["members"]
        if len(members) < 2 or tuple(n for f in members for n in f.key) != tuple(ops) or edges:
            raise Illegal("persistent program requires its ordered member windows and local boundaries")
        if any(f.kind != "op" or f.body.impl != "gen" or dict(f.body.args)["spec"].get("kind") != "general"
               or any(p.mode != "mat" for p in (*f.ins, *f.outs)) or g.op_by_name(f.key[0]).phase == "opt" for f in members):
            raise Illegal("persistent program members must be local general kernels without optimizer state")
        seq = order(g)
        seg = members[0].place.seg
        if any(f.place.seg < seg or f.env != members[0].env or g.op_by_name(f.key[0]).phase != g.op_by_name(ops[0]).phase
               for f in members):
            raise Illegal("persistent program members disagree on placement, phase or environment")
        ins, outs, buffers = {}, {}, []
        for i, f in enumerate(members):
            for port in f.ins:
                source = outs.get(port.tensor)
                if source is not None and source != port:
                    raise Illegal(f"{port.tensor}: internal program edge changes layout")
                if source is None:
                    if port.tensor in ins and ins[port.tensor] != port:
                        raise Illegal(f"{port.tensor}: program requires distinct external layouts")
                    ins[port.tensor] = port
            for port in f.outs:
                if port.tensor in outs or port.tensor in ins:
                    raise Illegal(f"{port.tensor}: program output is duplicated or read before its producer")
                outs[port.tensor] = port
            for b in f.buffers:
                if b.name.startswith("context:"):
                    continue
                buffers.append(replace(b, name=f"member:{i}:{b.name}") if b.live == ("run",)
                               else replace(b, live=("seg", seg, seg)))
        bodies = [SpecBody(f.key[0], dict(f.body.args)["spec"], tuple(p.tensor for p in f.ins), tuple(p.tensor for p in f.outs))
                  for f in members]
        prog = program_from_json(args["program"], bodies)
        if prog.sched not in ("queue", "static") or not 0 < len(prog.lists) <= dict(members[0].env)["sms"]:
            raise Illegal("persistent program requires a schedule within its declared SM count")
        tables = program_tables(prog)
        allocations = [(f"program:{k}", (max(1, len(v)),), "int64" if k == "rw" else "int32", "local")
                       for k, v in tables.items()]
        allocations += [("program:args", (len(members),), "int64", "local")]
        allocations += [(f"program:param:{i}", (_param_size(_SpecEm(b.spec)) // 8,), "int64", "local") for i, b in enumerate(bodies)]
        buffers += [BufferSpec(n, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), space, ("run",))
                    for n, shape, dtype, space in allocations]
        args.update(anchor=seq[seg], tilings=tuple(tilings.items()), tables=tables, allocations=tuple(allocations),
                    input_storage=tuple((name, ("dense",)) for name in ins))
        return Frag("op", tuple(ops), Place(seg, (seg,), (seg,)), tuple(ins.values()), tuple(outs.values()),
                    LibCall("program", tuple(args.items())), None, tuple(buffers), frozenset(), members[0].env)
    if isinstance(impl, LibCall) and impl.impl == "gen":
        import math
        from autokernel.codegen.modes import in_kernel_waits
        from autokernel.kernel.lower_ops import _leaf_axes
        from autokernel.search.windows import window_anchor
        args = dict(impl.args)
        ins = tuple(Port(t, lay, edges.get(t, "mat")) for t, lay in args.pop("ins"))
        outs = tuple(Port(t, lay if edges.get(t) == "mcst" else layout_of(g, t, tilings[g.producer(t).name], "out"),
                          edges.get(t, "mat")) for t, lay in args.pop("outs"))
        if not ops or set(tilings) != set(ops) or any(p.tensor not in g.tensors for p in (*ins, *outs)):
            raise Illegal("generated window has inconsistent members, tilings or boundary tensors")
        for p in (*ins, *outs):
            if p.mode.split(":")[0] in ("mc", "mcrs", "mcst") and g.tensors[p.tensor].dtype != "bf16":
                raise Illegal(f"{p.tensor}: generated multicast loads / stores are bf16 vectors")
        seq = order(g)
        anchor = window_anchor(g, ops, seq)
        seg = seq.index(anchor)
        outputs = tuple((p.tensor, tile_shape(g, p.layout), g.tensors[p.tensor].dtype) for p in outs)
        spec = args["spec"] = json.loads(json.dumps(args["spec"]))
        aliases, points = {}, {}
        for n in ops:
            op = g.op_by_name(n)
            if op.kind != "scatter":
                continue
            from autokernel.kernel.lower_ops import point_store
            state, index, out, axis, inner = point_store(g, op, tilings[n])
            if (edges or state not in {p.tensor for p in ins} or index not in spec["inputs"]
                    or out not in spec["outputs"] or out not in {p.tensor for p in outs}):
                raise Illegal(f"{n}: generated indexed store does not bind its original state")
            aliases[out] = state
            points[out] = [index, axis, inner]
        if spec.get("point_stores", {}) != points:
            raise Illegal("generated indexed store metadata disagrees with its graph")
        if aliases:
            args["output_aliases"] = tuple(aliases.items())
        buffers = tuple(BufferSpec(p.tensor, alloc_bytes(g, p.layout), "symm" if p.mode == "mcst" else "local",
                                   ("seg", seg, seg)) for p in outs
                        if g.op_by_name(anchor).phase != "opt" and p.tensor not in aliases)
        storage = {p.tensor: ("dense",) for p in ins if p.mode == "mat"}
        args["input_storage"] = tuple(storage.items())
        allocations = []
        shared = []
        if spec.get("kind") == "general":
            if "mask_bases" in spec:
                bases = spec["mask_bases"]
                if len(bases) != g.mesh.world or any(len(row) != spec["nbase"] for row in bases):
                    raise Illegal("generated mask positions differ from the mesh or launch parameters")
            allocations = [("workspace:ws", (max(1, spec["ws_floats"]),), "fp32", "local")]
            if spec.get("merge_site") != "kernel":
                allocations.append(("workspace:cnt", (max(1, spec["cnt"]),), "int32", "local"))
            for i, name in enumerate(spec["inputs"]):
                if spec.get("src_modes", {}).get(name) in ("peer", "peer_sum", "peer_axis"):
                    allocations.append((f"peer:{i}", (g.mesh.world,), "int64", "local"))
                if spec.get("src_modes", {}).get(name) != "lamport":
                    continue
                port = next(p for p in ins if p.tensor == name)
                n = math.prod(tile_shape(g, port.layout))
                dims = spec["geom"]["in_axes"][name]
                if port.mode != "lamport" or math.prod(spec["geom"]["sizes"][a] for a in dims) != n:
                    raise Illegal(f"{name}: Lamport slot geometry differs from its input port")
                allocations.extend((f"lamport:{i}:{key}", shape, dtype, space) for key, shape, dtype, space in
                                   (("slots", (3 * g.mesh.world * n,), "bf16", "symm"),
                                    ("peers", (g.mesh.world,), "int64", "local"),
                                    ("meta", (4 + spec["grid"],), "int32", "local")))
            if {"peer_sum", "peer_axis", "mc_reduce"} & set(spec.get("src_modes", {}).values()):
                allocations.extend((("barrier:flags", (g.mesh.world,), "int32", "flags"),
                                    ("barrier:peers", (g.mesh.world,), "int64", "local"),
                                    ("barrier:counter", (1,), "int32", "local")))
            for p in (*ins, *outs):
                if p.mode not in ("mc", "mcrs", "mcst"):
                    continue
                name = p.tensor
                if p.mode == "mcst":
                    from autokernel.search.caps import edge_layout, mode_cap
                    source = layout_of(g, name, tilings[g.producer(name).name], "out")
                    if (edge_layout(g, mode_cap("mcst", "out"), name, source) != p.layout
                            or derive_transfer(g, name, source, p.layout).pattern != "all_gather"):
                        raise Illegal(f"{name}: multicast store requires rank-ordered row blocks")
                    mover, axes = spec.get("dst_modes", {}).get(name), spec["storage"][name]
                    expected, shape = "mc_store", tile_shape(g, source)
                else:
                    mover, axes = spec.get("src_modes", {}).get(name), spec["geom"]["in_axes"][name]
                    expected, shape = "mc_reduce", tile_shape(g, p.layout)
                sizes = spec["geom"]["sizes"]
                logical = _leaf_axes(g, name, g.producer(name) if p.mode == "mcst" else None)
                if mover != expected or tuple(axes) != logical or any(a not in sizes for a in logical):
                    raise Illegal(f"{name}: multicast mover does not match its port axes")
                extents = dict(zip(_leaf_axes(g, name), (sizes[a] for a in logical)))
                if tuple(math.prod(extents[a] for a in g.leaf_axes(d)) for d in g.tensors[name].axes) != shape:
                    raise Illegal(f"{name}: multicast mover does not match its port geometry")
        elif spec.get("kind") == "grouped" and spec.get("indexed"):
            from autokernel.codegen.wgmma import INDEXED_GROUP_LIMIT

            index = next((p for p in ins if p.tensor == spec["idx"]), None)
            if index is None or g.tensors[index.tensor].dtype not in ("int32", "int64"):
                raise Illegal("indexed contraction needs an integer routing tensor")
            pairs = math.prod(tile_shape(g, index.layout))
            groups = spec["E_loc"]
            rows = pairs + groups * spec["align"]
            if not 1 <= groups <= INDEXED_GROUP_LIMIT or pairs < 1 or rows + spec["align"] >= 2**31:
                raise Illegal("indexed contraction exceeds the runtime group table or row range")
            packed = ((spec["A"], spec["M"]), (spec["B"], spec["N"])) if spec["a_mmajor"] else ((spec["X"], spec["K"]),)
            allocations.extend((f"grouped:rows:{name}", (rows, feat), "bf16", "local") for name, feat in dict(packed).items())
        if g.op_by_name(anchor).phase == "opt":
            weight = g.op_by_name(anchor).inputs[0]
            layout = next(p.layout for p in ins if p.tensor == weight)
            shape = tile_shape(g, layout)
            allocations.extend((f"state:{state}", shape, "fp32", "local") for state in ("master", "m", "v"))
            shared.extend((f"state:{state}", ("adam", weight, str(layout))) for state in ("master", "m", "v"))
            allocations.append(("workspace:step", (), "fp32", "local"))
            shared.append(("workspace:step", ("adam", weight)))
        if shared:
            args["shared"] = tuple(shared)
        if allocations:
            from autokernel.mesh.ir import DTYPE_BYTES
            from autokernel.runtime.alloc import _ceil
            args["allocations"] = tuple(allocations)
            buffers += tuple(BufferSpec(name, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), space, ("run",))
                             for name, shape, dtype, space in allocations)
        contracts, staged = {}, {}
        for p in ins:
            peer = p.mode == "peer"
            if not (peer or p.mode.startswith("stream:")):
                continue
            chunks = 1 if peer else int(p.mode[7:])
            hook = "peer" if peer else "staged"
            shape = tile_shape(g, p.layout)
            if chunks < 1 or shape[0] % (g.mesh.world * chunks):
                raise Illegal(f"{p.tensor}: staged chunks must divide each owner's rows")
            desc = dict(block_rows=shape[0] // g.mesh.world, chunks=chunks)
            if spec.get("kind") == "general":
                if spec.get("src_modes", {}).get(p.tensor) != hook:
                    raise Illegal(f"{p.tensor}: generated consumer has no {hook} hook")
                axes = spec["geom"]["in_axes"][p.tensor]
                leaf_shape = tuple(spec["geom"]["sizes"][a] for a in axes)
                storage = _leaf_axes(g, p.tensor)
                if len(storage) != len(leaf_shape):
                    raise Illegal(f"{p.tensor}: {hook} axes differ from its input port")
                physical = tuple(math.prod(leaf_shape[storage.index(a)] for a in g.leaf_axes(ax))
                                 for ax in g.tensors[p.tensor].axes)
                if physical != shape or leaf_shape[0] != shape[0]:
                    raise Illegal(f"{p.tensor}: {hook} storage differs from its input port")
                row = axes[0]
                tile = dict(spec["tiles"]).get(row)
                if row in spec.get("rotate", ()) and tile is not None and desc["block_rows"] % tile:
                    raise Illegal(f"{p.tensor}: rotated staged rows must contain whole {tile}-row kernel tiles")
                contract = KernelContract("gen", storage, hook, tiles=tuple(tuple(t) for t in spec["tiles"]),
                                          shape=leaf_shape)
            else:
                if peer:
                    raise Illegal(f"{p.tensor}: owner reads require KProg")
                if spec.get("kind", "gemm") not in ("gemm", "dual") or spec.get("A") != p.tensor or not spec.get("hooks", 0) & 1:
                    raise Illegal(f"{p.tensor}: generated consumer has no staged row operand")
                M, K, bm = spec["M"], spec["K"], spec["BM"]
                if math.prod(shape) != M * K or M % shape[0] or M % (g.mesh.world * bm * chunks):
                    raise Illegal(f"{p.tensor}: staged chunks must contain whole {bm}-row kernel tiles")
                contract = KernelContract("tmpl", g.tensors[p.tensor].axes, "staged", bm // math.gcd(bm, M // shape[0]))
                desc.update(t_per_block=M // g.mesh.world // bm, ch_t=M // g.mesh.world // bm // chunks)
            contracts[p.tensor] = tuple(asdict(contract).items())
            if not peer:
                staged[p.tensor] = desc
        if staged:
            args["staged"] = staged
        waits = in_kernel_waits(spec)
        if spec.get("cluster_m", 1) > 1 and spec.get("persistent"):
            sms = args["sms"] - (args["wait_reserve"] if waits else 0)
            if sms < spec["cluster_m"]:
                raise Illegal("persistent cluster exceeds the SM allocation")
        args.update(tilings=tuple(tilings.items()), anchor=anchor, outputs=outputs)
        return Frag("op", tuple(ops), Place(seg, (seg,), (seg,)), ins, outs,
                    LibCall("gen", tuple(args.items()), tuple(contracts.items())), None, buffers, waits,
                    (("mesh", g.mesh.dims), ("sms", args["sms"]), ("wait_reserve", args["wait_reserve"])))
    if len(ops) != 1 or edges:
        raise Illegal("ordinary library fragment requires one op without absorbed edges")
    op = library_op(g, g.op_by_name(ops[0]))
    tiling = tilings[op.name]
    if op.spec.get("position_mask"):
        chosen = leaf_dispatch(g, op, tiling)
        if chosen not in PREFIX_ATTN_IMPLS or impl not in (None, chosen):
            raise Illegal(f"{op.name}: dynamic-position attention has a reference path but no priced kernel")
    if tiling.mesh_serial:
        raise Illegal(f"{op.name}: serial work requires its step program")
    seg = order(g).index(op.name)
    ins = tuple(Port(t, layout_of(g, t, tiling, "in"), edges.get(t, "mat")) for t in op.inputs)
    outs = tuple(Port(t, layout_of(g, t, tiling, "out"), edges.get(t, "mat")) for t in op.outputs)
    outputs = tuple((p.tensor, tile_shape(g, p.layout), g.tensors[p.tensor].dtype) for p in outs)
    inplace = op.kind == "scatter" and op.spec.get("inplace", False)
    if inplace:
        src, dst = ins[0], outs[0]
        if (src.tensor not in g.inputs or src.tensor in g.outputs or dst.tensor not in g.outputs
                or g.consumers(src.tensor) != [g.op_by_name(op.name)]
                or src.layout.per_unit != dst.layout.per_unit
                or g.tensors[src.tensor].axes != g.tensors[dst.tensor].axes
                or g.tensors[src.tensor].dtype != g.tensors[dst.tensor].dtype):
            raise Illegal(f"{op.name}: in-place scatter must preserve an exclusively consumed input shard")
    buffers = tuple(BufferSpec(p.tensor, 0 if inplace else alloc_bytes(g, p.layout), "local", ("seg", seg, seg)) for p in outs
                    if op.phase != "opt")
    args = dict(op=op.name, tiling=tiling, outputs=outputs,
                spec=library_binding(op))
    if attention_leaf(op):
        from autokernel.runtime.dispatch import library_attention_views
        reason = library_attention_views(g, op)
        if reason:
            raise Illegal(f"{op.name}: no library attention view ({reason})")
    geometry = _causal_geometry(g, op, tiling) if attention_leaf(op) else None
    if geometry == "cp_ranges":
        from autokernel.mesh.regions import owned
        from autokernel.runtime.dispatch import _attention_ranges, _cp_triplets

        q = ins[0]
        axis = op.spec.get("query_axis", "s")
        args["cp_ranges"] = tuple(_cp_triplets(_attention_ranges(g, op, q.tensor, axis, owned(g, q.layout, rank)))
                                  for rank in range(g.mesh.world))
    elif geometry == "regions":
        import math
        from autokernel.mesh.ir import DTYPE_BYTES
        from autokernel.mesh.regions import owned
        from autokernel.runtime.alloc import _ceil

        args["regions"] = tuple(tuple((p.tensor, owned(g, p.layout, rank)) for p in ins[:2]) for rank in range(g.mesh.world))
        scratch = [(f"work:{j}", shape, "fp32") for j, (_, shape, dtype) in enumerate(outputs) if dtype != "fp32"]
        if softmax_attention_leaf(op):
            from autokernel.codegen.fold import normalized_fields
            from autokernel.mesh.partial import partial_contract
            from autokernel.mesh.serial import _attention_merge_shapes

            value, = (o for o in op.outputs if o not in op.stats)
            contract = partial_contract(g, op, value, op.spec.get("key_axis", "k"))
            try:
                if normalized_fields(contract)[2] is None:
                    raise ValueError("normalized attention requires a value field")
            except ValueError as error:
                raise Illegal(f"{op.name}: {error}") from error
            args["merge_contract"] = _contract_to_json(contract)
            counts = {o: math.prod(shape) for o, shape, _ in outputs}
            if op.stats:
                stat, = op.stats
                stat_size = counts[stat]
            else:
                if any(st.kind == "P" and st.merge == "lse" for p in outs for _, st in p.layout.per_unit):
                    raise Illegal(f"{op.name}: key-sharded softmax requires its companion statistic output")
                from autokernel.runtime.dispatch import _operand_size, attention_roles

                q = ins[0]
                shape = tile_shape(g, q.layout)
                stat_shape = tuple(math.prod(_operand_size(shape, g, op, q.tensor, axis) for axis in axes)
                                   for axes in attention_roles(g, op, q.tensor)[1:4]) + (1,)
                stat_size = math.prod(stat_shape)
                scratch.append(("work:lse", stat_shape, "fp32"))
            scratch.extend(_attention_merge_shapes(stat_size, counts[value]))
        args["allocations"] = tuple((name, shape, dtype, "local") for name, shape, dtype in scratch)
        buffers += tuple(BufferSpec(name, _ceil(math.prod(shape) * DTYPE_BYTES[dtype]), "local", ("seg", seg, seg))
                         for name, shape, dtype in scratch)
    if op.phase == "opt":
        import math
        from autokernel.runtime.alloc import _ceil
        shape = tile_shape(g, ins[0].layout)
        allocations = tuple((f"state:{state}", shape, "fp32", "local") for state in ("master", "m", "v"))
        allocations += (("workspace:step", (), "fp32", "local"),)
        args.update(allocations=allocations,
                    shared=tuple((name, ("adam", op.inputs[0], str(ins[0].layout)) if name.startswith("state:")
                                  else ("adam", op.inputs[0])) for name, *_ in allocations))
        buffers += tuple(BufferSpec(name, _ceil(math.prod(shape) * 4), space, ("run",))
                         for name, shape, _, space in allocations)
    return Frag("op", (op.name,), Place(seg, (seg,), (seg,)), ins, outs,
                LibCall(impl or leaf_dispatch(g, op, tiling), tuple(args.items())),
                None, buffers, frozenset(), (("mesh", g.mesh.dims),))


def _peer_edge(g, tensor, src, dst, real, chunks, contract):
    """Declare the source promotion and synchronization shared by peer-read/reduce-load consumers."""
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.mesh.shapes import tile_shape
    from autokernel.mesh.steps import fold_program
    from autokernel.runtime.alloc import _ceil
    from autokernel.search.caps import edge_layout, mode_cap, source_matches
    mc = real.kind == "fused_consumer:mc"
    kind = {"peer_sum": "rread", "peer_axis": "rfold", "lamport": "lamport", "mc_reduce": "mc"}.get(contract.hook)
    if (kind is None or mc != (kind == "mc") or chunks != 1 or real.chunks != 1 or contract.storage != g.tensors[tensor].axes
            or contract.impl not in (("gen",) if kind in ("rfold", "lamport") else ("tmpl", "gen"))):
        raise Illegal(f"{tensor}: invalid peer reduction contract")
    tr = derive_transfer(g, tensor, src, dst)
    mode = "mcrs" if mc and tr.pattern == "reduce_scatter" else kind
    cap = mode_cap(mode)
    if edge_layout(g, cap, tensor, dst) is None or not source_matches.__wrapped__(g, cap, tensor, src) \
            or tr.pattern != cap.pattern or set(tr.group) != set(g.mesh.names):
        raise Illegal(f"{tensor}: {mode} requires {cap.pattern} over the whole mesh")
    sync = real.sync or "kernel"
    if sync not in (("kernel", "memop") if kind == "rread" else ("kernel",)):
        raise Illegal(f"{tensor}: unsupported {mode} synchronization {sync}")
    source = tile_shape(g, src)
    dtype = g.tensors[tensor].dtype
    ins = (Port(src.tensor, src),)
    stat_layout = None
    allocations = ()
    if kind == "lamport":
        if dtype != "bf16":
            raise Illegal(f"{tensor}: Lamport slots require BF16")
    else:
        allocations += (("source", source, dtype, "symm"),)
    if kind == "rfold":
        try:
            stat, actual = coupled_stat(g, tensor), coupled_stat(g, src.tensor)
        except NotImplementedError as error:
            raise Illegal(str(error)) from error
        if stat is None or actual is None or (g.tensors[stat].axes, g.tensors[stat].dtype) != (
                g.tensors[actual].axes, g.tensors[actual].dtype):
            raise Illegal(f"{tensor}: peer fold requires the same coupled statistic on both ports")
        stat_layout = replace(src, tensor=actual)
        ins += (Port(actual, stat_layout),)
        allocations += (("stat", tile_shape(g, stat_layout), g.tensors[actual].dtype, "symm"),)
        mode = f"rfold:{stat}"
    if kind in ("mc", "rread"):
        allocations += (("flags", (g.mesh.world + 1 if sync == "kernel" else g.mesh.world - 1,), "int32", "flags"),)
    buffers = tuple(BufferSpec(n, _ceil(math.prod(shape) * DTYPE_BYTES[d]), space, ("xfer",))
                    for n, shape, d, space in allocations)
    args = dict(transfer=tr, allocations=allocations, source_shape=source, sync=sync,
                block_rows=tile_shape(g, dst)[0] if mode == "mcrs" else 0)
    key = (tensor, "fwd", str(src), str(dst),
           (real.kind, real.depth, real.chunks, real.deferred, real.sync), -1, 0, 0)
    mover = {"lamport": "push", "rfold": "pull", "rread": "kernel_load"}.get(kind, "")
    program = fold_program(g, tr, mover, stat_layout, signal=sync == "memop")
    return Frag("xfer", key, Place(0, (0,), (0,)), ins, (Port(tensor, dst, mode),),
                LibCall("edge", tuple(args.items()), tuple(asdict(contract).items())), program,
                buffers, frozenset(), (("mesh", g.mesh.dims), ("dtype", dtype)))


@_runtime_buffers
def _with_gather_source_copy(g, frag):
    """Have a gather with a separate source holder fill its own slot before row work."""
    from autokernel.mesh.regions import nbytes, owned
    from autokernel.mesh.steps import Piece

    steps = {}
    src = frag.ins[0].layout
    tensor = frag.outs[0].tensor
    for rank, (first, *rest) in frag.steps.steps.items():
        region = owned(g, src, rank)
        piece = Piece(tensor, (rank,), rank, nbytes(g, tensor, region), region=region,
                      mover="ce", event=("copy", rank, first.s))
        steps[rank] = (replace(first, fetch=(piece,)), *rest)
    return replace(frag, steps=replace(frag.steps, steps=steps))


@_runtime_buffers
def edge_program(g, tensor, src, dst, real, chunks, contract):
    """Construct absorbed transfers. Placement is bound when their consumers are selected.

    Gather staging owns the source's rank-block alias. Push results either own a local output or alias the receive
    slots. Generated progress counts come from the emitted storage shape and grid tiles.
    """
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.mesh.shapes import tile_shape
    from autokernel.mesh.steps import gather_program, scatter_program
    from autokernel.runtime.alloc import _ceil
    from autokernel.search.caps import edge_layout, mode_cap
    if real.kind in ("fused_consumer:remote_read", "fused_consumer:mc"):
        return _peer_edge(g, tensor, src, dst, real, chunks, contract)
    pull = real.kind == "fused_consumer:pull"
    gather = pull or real.kind in ("fused_consumer:stream_lib", "fused_consumer:stream")
    push = real.kind in ("fused_producer:push_lib", "fused_producer:push")
    library = real.kind.endswith("_lib")
    generated = contract.impl == "gen" and not library
    hook = "rows" if library else "peer" if pull else "staged" if gather else "progress"
    if not (gather or push) or (not generated and contract.impl != ("lib" if library else "tmpl")) \
            or contract.hook != hook or (pull and (not generated or chunks != 1)):
        raise Illegal(f"{tensor}: unsupported edge contract {contract} for {real.kind}")
    from autokernel.kernel.lower_ops import _leaf_axes
    storage = _leaf_axes(g, tensor, g.producer(tensor) if push else None) if generated else g.tensors[tensor].axes
    if contract.storage != storage or (library and (contract.row_tile, contract.col_tile) != (1, 1)):
        raise Illegal(f"{tensor}: row hook requires the tensor's storage order")
    if push and not library and not generated and ((contract.row_tile, contract.col_tile) != (128, 256) or chunks != 1):
        raise Illegal(f"{tensor}: counting GEMM template requires its 128 x 256 tile and one chunk")
    if chunks < 1 or chunks != real.chunks:
        raise Illegal(f"{tensor}: invalid row chunk count {chunks}")
    cap = mode_cap("peer" if pull else "slib" if library else "stream") if gather else mode_cap("plib" if library else "push", "out")
    if (edge_layout(g, cap, tensor, dst) != src if gather else edge_layout(g, cap, tensor, src) != dst):
        raise Illegal(f"{tensor}: {cap.mode} requires leading-axis block shards and its declared full layout")
    tr = derive_transfer(g, tensor, src, dst)
    if tr.pattern != cap.pattern or set(tr.group) != set(g.mesh.names):
        raise Illegal(f"{tensor}: {cap.mode} requires {cap.pattern} over the whole mesh")
    source, dest = tile_shape(g, src), tile_shape(g, dst)
    block, full = (source, dest) if gather else (dest, source)
    rows = block[0]
    if rows % chunks:
        raise Illegal(f"{tensor}: {rows} rows not divisible into {chunks} chunks")
    matrix = push and contract.impl == "tmpl" and bool(contract.shape)
    if not generated and not matrix and (contract.row_tile < 1 or rows % (contract.row_tile * (chunks if gather else 1))):
        raise Illegal(f"{tensor}: {rows} rows are not whole {contract.row_tile}-row tiles")
    if matrix:
        # Counting templates flatten all leading output axes into M; CE copies still use physical storage rows.
        if len(contract.shape) != 2 or min(contract.shape) < 1:
            raise Illegal(f"{tensor}: counting template requires its matrix output shape")
        M, N = contract.shape
        if M * N != math.prod(full) or M % full[0] or M % (g.mesh.world * contract.row_tile):
            raise Illegal(f"{tensor}: template matrix tiles do not match the row-block layout")
        count = M // g.mesh.world // contract.row_tile * -(-N // contract.col_tile)
    if generated:
        if (push and chunks != 1) or len(contract.shape) != len(storage) or any(n <= 0 for n in contract.shape):
            raise Illegal(f"{tensor}: invalid generated hook shape or chunk count")
        sizes = dict(zip(storage, contract.shape))
        extents = dict(zip(_leaf_axes(g, tensor), contract.shape))
        physical = tuple(math.prod(extents[a] for a in g.leaf_axes(ax)) for ax in g.tensors[tensor].axes)
        if physical != full or contract.shape[0] % g.mesh.world:
            raise Illegal(f"{tensor}: generated storage differs from its full layout or row ownership")
        if push:
            from autokernel.codegen.general import tiles_per_block
            progress_rows = contract.shape[0] // g.mesh.world
            count = tiles_per_block(dict(tiles=contract.tiles, storage={tensor: storage}), tensor, progress_rows, sizes)
    dtype = g.tensors[tensor].dtype
    key = (tensor, "fwd", str(src), str(dst),
           (real.kind, real.depth, real.chunks, real.deferred, real.sync), -1, 0, 0)
    if pull:
        allocations = (("source", source, dtype, "symm"),)
        from autokernel.mesh.egraph import produced_in_step
        if produced_in_step(g, src.tensor):
            # a source produced in this step: the consumer's loads wait for every owner's producer (lower._bind_peer)
            allocations += (("barrier:flags", (g.mesh.world,), "int32", "flags"),
                            ("barrier:peers", (g.mesh.world,), "int64", "local"),
                            ("barrier:counter", (1,), "int32", "local"))
        # the barrier's peer table (written once, at its first call) and arrival counter carry over between steps:
        # live for the run, as a kernel's barrier workspace -- with the transfer's lifetime the arena hands their bytes
        # to other buffers and the next step's barrier reads a clobbered table
        buffers = tuple(BufferSpec(n, _ceil(math.prod(shape) * DTYPE_BYTES[d]), space,
                                   ("run",) if n.startswith("barrier:") else ("xfer",))
                        for n, shape, d, space in allocations)
        args = dict(transfer=tr, allocations=allocations, block_rows=rows)
        # Each consumer has its own tile contract. The edge binds only the common storage and ownership.
        return Frag("xfer", key, Place(0, (0,), (0,)), (Port(src.tensor, src),), (Port(tensor, dst, "peer"),),
                    LibCall("edge", tuple(args.items())), gather_program(g, tr, rows=rows, mover="pull"), buffers,
                    frozenset(), (("mesh", g.mesh.dims), ("dtype", dtype)))
    step_exec = library
    alias = push and library and (step_exec or chunks > 1)
    if gather:
        allocations = (("staging", full, dtype, "symm"),)
    else:
        allocations = (("source", full, dtype, "local"),
                       ("recv", ((g.mesh.world - 1) * rows,) + block[1:], dtype, "symm"),
                       ("output", block, dtype, "symm" if alias else "local"))
    allocations += (("flags", ((g.mesh.world - 1) * chunks,), "int32", "flags"),)
    if push and not library:
        allocations += (("progress", (g.mesh.world,), "int32", "flags"),)
    buffers = tuple(BufferSpec(n, 0 if n == "output" and alias else _ceil(math.prod(s) * DTYPE_BYTES[d]), space, ("xfer",))
                    for n, s, d, space in allocations)
    pieces = tuple((slot, ci * (rows // chunks), rows // chunks, slot * chunks + ci)
                   for slot in range(g.mesh.world - 1) for ci in range(chunks))
    args = dict(transfer=tr, allocations=allocations, source_shape=source, block_rows=rows, chunks=chunks,
                copies=pieces, step_exec=step_exec)
    if push:
        cols = math.prod(dest[1:])
        args.update(rows_per_chunk=rows // chunks, output_alias=("recv", "rows0", rows) if alias else (),
                    tiles_per_block=(rows // contract.row_tile) * -(-cols // contract.col_tile) if not library else 0)
        if generated:
            args.update(tiles_per_block=count, progress_rows=progress_rows)
        elif matrix:
            args["tiles_per_block"] = count
    if gather and not library:
        # Consumers keep their tile contracts in their own op fragments. The shared CE copies and flags depend
        # only on storage rows/chunks, so consumers with different legal GEMM tiles share this same body.
        contract = KernelContract("tmpl", g.tensors[tensor].axes, "staged")
    program = (gather_program(g, tr, chunks, rows, signal=not library) if gather
               else scatter_program(g, tr, chunks, rows))
    return Frag("xfer", key, Place(0, (0,), (0,)), (Port(src.tensor, src),),
                (Port(tensor, dst, cap.mode_str(chunks)),), LibCall("edge", tuple(args.items()), tuple(asdict(contract).items())),
                program, buffers, frozenset(),
                (("mesh", g.mesh.dims), ("dtype", dtype)))


def _step_work(g, leaf, edge):
    """Bind a row program to its selected library computation before pricing or exporting it."""
    from autokernel.mesh.regions import owned, ranges_of, sub_ranges, with_axis
    from autokernel.mesh.shapes import tile_shape
    from autokernel.mesh.steps import Work
    program = edge.steps
    if program.source not in ("gather", "scatter") or leaf.kind != "op" or leaf.steps is not None:
        raise Illegal("row work requires an ordinary library fragment and a row transfer program")
    if dict(edge.body.contract)["impl"] != "lib":
        raise Illegal("host row work requires a library edge contract")
    tensor = program.tensor
    lead = g.tensors[tensor].axes[0]
    tr = dict(edge.body.args)["transfer"]
    gather = program.source == "gather"
    if not leaf.ins or len(leaf.outs) != 1:
        raise Illegal(f"{leaf.key}: row work requires a leading input and one output")
    source, dest = leaf.ins[0], leaf.outs[0]
    # The host runs the library computation on row intervals of the leading input and the output; every other
    # operand is passed whole, so it must not carry the row axis (a weight of a row-wise GEMM, not a second
    # row-sliced operand such as the other summand of an add).
    from autokernel.mesh.semantics import _leaf_axes
    rows_axes = set(g.leaf_axes(g.tensors[tensor].axes[0]))
    for p in leaf.ins[1:]:
        if p.tensor in g.tensors and rows_axes & set(_leaf_axes(g, p.tensor)):
            raise Illegal(f"{leaf.key}: row work slices the leading input only; {p.tensor} also carries the rows")
    port, full = (source, tr.dst) if gather else (dest, tr.src)
    nrows = tile_shape(g, full)[0]
    if (port.tensor != tensor or port.layout != full
            or any(tile_shape(g, p.layout)[:1] != (nrows,) for p in (source, dest))):
        raise Illegal(f"{leaf.key}: row program does not match its input and output ports")
    shard = tr.src if gather else tr.dst
    steps = {}
    for rank, row in program.steps.items():
        bound = []
        for st in row:
            fetches = st.fetch
            if gather and st.s == 0 and fetches and fetches[0].src == (rank,):
                fetches = ()  # The transfer task fills the complete own slot before any chunk runs.
            pieces = (*fetches, *st.deliver)
            if len(pieces) > 1 or any(p.tensor != tensor for p in pieces):
                raise Illegal(f"{leaf.key}: row step needs at most one piece of {tensor}")
            peer = pieces[0].src[0] if fetches else pieces[0].dst if st.deliver else rank
            region = owned(g, shard, peer)
            ranges = ranges_of(pieces[0].region, lead) if pieces and pieces[0].region else sub_ranges(
                ranges_of(region, lead), st.s % program.chunks, program.chunks)
            if len(ranges) != 1:
                raise Illegal(f"{leaf.key}: row step needs one contiguous interval")
            (lo, hi), = ranges
            if not 0 <= lo < hi <= nrows or hi - lo != st.rows:
                raise Illegal(f"{leaf.key}: row interval {ranges} differs from the step's {st.rows} rows")
            region = with_axis(region, lead, ranges)
            # Old saved edges have byte counts and peers only. Bind their missing addresses once on import.
            fetch, deliver = [], []
            for p in fetches:
                fetch.append(replace(p, region=p.region or region, mover=p.mover or "ce",
                                     event=p.event or ("copy", rank, st.s)))
            for p in st.deliver:
                group = g.mesh.group(rank, program.group)
                slot = p.slot if p.slot is not None else sorted(q for q in group if q != p.dst).index(rank)
                deliver.append(replace(p, region=p.region or region, mover=p.mover or "ce", slot=slot,
                                       event=p.event or ("flags", slot * program.chunks + st.s % program.chunks, 1)))
            state = (tensor,) if program.source == "scatter" and not pieces else ()
            bound.append(replace(st, fetch=tuple(fetch), deliver=tuple(deliver),
                                 work=Work(leaf.digest, ((lead, ranges),), state)))
        steps[rank] = tuple(bound)
    args = dict(leaf.body.args, members=(leaf,))
    modes = {p.tensor: p.mode for p in edge.outs}
    ins = tuple(replace(p, mode=modes.get(p.tensor, p.mode)) for p in leaf.ins)
    return replace(leaf, ins=ins, body=replace(leaf.body, args=tuple(args.items())), steps=replace(program, steps=steps))


def _serial_work(g, frag, op=None):
    """Bind serial work and traffic to the regions and storage frozen by its constructor."""
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.mesh.partial import _serial_normalizer
    from autokernel.mesh.regions import nbytes
    from autokernel.mesh.steps import Piece, Work, _serial_delivery_slots, label_of
    from autokernel.runtime.dispatch import _regional_output_dtype, library_binding
    args = dict(frag.body.args)
    program, sp = frag.steps, frag.steps.plan
    if op is None:
        from autokernel.runtime.dispatch import library_op
        op = library_op(g, g.op_by_name(sp.op))
    args["spec"] = library_binding(op)
    call = dict(op=op.name, tiling=args["tiling"], spec=args["spec"])
    leaf = replace(frag, body=LibCall(frag.body.impl, tuple(call.items())),
                   steps=None, buffers=())
    partials = tuple(o for o, rule in sp.out_rule.items() if rule == "partial")
    site = args["step_real"].merge_site if partials else None
    delivery_slots = _serial_delivery_slots(sp, args["step_real"])
    state = tuple(o for o, rule in sp.out_rule.items() if rule == "accumulate" or
                  (rule == "partial" and site in ("owner_acc", "carry")))
    if args.get("merge_contract") is None:
        contract = _serial_normalizer(g, op, sp)
        if contract is not None:
            args["merge_contract"] = _contract_to_json(contract)
    buffers = {b.name: b for b in frag.buffers if not b.name.startswith("acc4:")}
    ranks = []
    steps = {}
    for rank, row in program.steps.items():
        saved = dict(args["ranks"][rank])
        ins, vals = (dict(saved[k]) for k in ("in_regions", "val_regions"))
        legacy_fetches = dict(saved.pop("fetches", ()))
        saved.pop("pulls", None)
        allocations = {name: (shape, dtype, space) for name, shape, dtype, space in saved["allocations"]}
        # Older saved serial leaves used attention-order accumulators and implicit work outputs. Their already
        # frozen regions suffice to bind the common operand-order buffers without projecting layouts again.
        for j, o in enumerate(op.outputs):
            if f"acc4:{j}" in allocations:
                _, dtype, space = allocations.pop(f"acc4:{j}")
                shape = tuple(sum(hi - lo for lo, hi in ranges) for _, ranges in dict(saved["fin_reg"])[o])
                allocations[f"acc:{j}"] = shape, dtype, space
            if f"work:{j}" not in allocations:
                size = max(math.prod(sum(hi - lo for lo, hi in ranges) for _, ranges in vals[st.s, o]) for st in row)
                dtype = _regional_output_dtype(op, g.tensors[o].dtype, sp.out_rule[o])
                allocations[f"work:{j}"] = (size,), dtype, "local"
        for name, (shape, dtype, space) in allocations.items():
            size = math.prod(shape) * DTYPE_BYTES[dtype]
            buffers[name] = BufferSpec(name, max(size, buffers[name].bytes if name in buffers else 0), space, ("run",))
        saved["allocations"] = tuple((name, shape, dtype, space) for name, (shape, dtype, space) in allocations.items())
        saved.pop("stat4", None)
        ranks.append(tuple(saved.items()))
        group = g.mesh.group(rank, sp.along)
        index = g.mesh.index_in(rank, sp.along)
        bound = []
        for st in row:
            arrivals, deliver = st.fetch, []
            if legacy_fetches and st.s >= sp.chunks:
                arrivals = []
                for t in sp.arrive:
                    source, _, _ = legacy_fetches[st.s, t]
                    if source is not None:
                        region = ins[st.s, t]
                        arrivals.append(Piece(t, (source,), rank, nbytes(g, t, region), region=region))
            fetch = tuple(replace(p, mover="ce" if args["ce"] else "nccl", event=("fetch", rank, st.s), slot=st.s % args["B"])
                          for p in arrivals)
            if site == "owner_acc" and st.s >= sp.chunks and not st.skip:
                destination = group[sp.block_at(index, st.s)[0]]
                mover = "ce" if args["ce_push"] else "nccl"
                event = ("flags", st.s, 1) if args["ce_push"] else ("deliver", rank, st.s)
            elif site == "carry" and st.s + sp.chunks < sp.T:
                destination = group[(index - 1) % sp.f]
                mover, event = "nccl", ("carry", rank, st.s + sp.chunks)
            else:
                destination = None
            if destination is not None:
                slot = st.s % delivery_slots
                dtype = allocations["pack:0"][1]
                for o in partials:
                    region = vals[st.s, o]
                    size = math.prod(sum(hi - lo for lo, hi in ranges) for _, ranges in region) * DTYPE_BYTES[dtype]
                    deliver.append(Piece(o, (rank,), destination, size, label_of(g, op, sp, o),
                                         region, mover, event, slot))
            region = ((sp.axis, args["x_ranges"][rank][st.s]),)
            bound.append(replace(st, fetch=fetch, deliver=tuple(deliver), work=Work(leaf.digest, region, state)))
        steps[rank] = tuple(bound)
    args["members"] = (leaf,)
    args["ranks"] = tuple(ranks)
    return replace(frag, body=replace(frag.body, args=tuple(args.items())), steps=replace(program, steps=steps),
                   buffers=tuple(buffers.values()))


def _serial_library(g, op):
    from autokernel.runtime.dispatch import dispatch, library_op

    op = library_op(g, op)
    if op.kind in ("attention", "attention_bwd") and op.spec.get("score_parts"):
        raise Unsupported(f"{op.name}: no regional library leaf for multi-part attention scores")
    return op, "cudnn" if op.kind == "attention_bwd" else dispatch(g, op)


def serial_frag(g, op, tiling, step_real, mover):
    """Construct a serial library leaf with its exact regions and persistent scratch."""
    from autokernel.mesh.steps import _check_library_folds

    op, impl = _serial_library(g, op)
    frag = _serial_base(g, op, tiling, step_real, mover, impl)
    _check_library_folds(g, op, frag.steps.plan, step_real.merge_site or "collective")
    return frag


@_runtime_buffers
def _serial_base(g, op, tiling, step_real, mover, impl):
    """Bind the regions and movers shared by regional library and generated work."""
    import math
    from autokernel.mesh.ir import DTYPE_BYTES, layout_of
    from autokernel.mesh.schedule import order
    from autokernel.mesh.serial import _serial_state
    from autokernel.mesh.shapes import tile_shape
    from autokernel.mesh.steps import derive_program
    if not tiling.mesh_serial:
        raise Illegal(f"{op.name}: serial fragment requires a serial tiling")
    memo = _SERIAL_PROGRAMS.get(g)
    if memo is None:
        memo = _SERIAL_PROGRAMS[g] = {}
    program = memo.get((op.name, tiling, step_real))
    if program is None:        # (each mover's candidate binds its own pieces from it: mesh/frag._serial_work)
        program = memo[(op.name, tiling, step_real)] = derive_program(g, op, tiling, step_real)
    args = _serial_state(g, op, tiling, step_real, program, mover)
    seg = order(g).index(op.name)
    ins = tuple(Port(t, program.plan.ins_first[t]) for t in op.inputs)
    outs = tuple(Port(t, layout_of(g, t, tiling, "out", merge_site=step_real.merge_site)) for t in op.outputs)
    outputs = tuple((p.tensor, tile_shape(g, p.layout), g.tensors[p.tensor].dtype) for p in outs)
    buffers = [BufferSpec(f"output:{j}", alloc_bytes(g, p.layout), "local", ("seg", seg, seg)) for j, p in enumerate(outs)]
    scratch = {}
    for rank in args["ranks"]:
        for name, shape, dtype, space in dict(rank)["allocations"]:
            size = math.prod(shape) * DTYPE_BYTES[dtype]
            scratch[name] = BufferSpec(name, max(size, scratch[name].bytes if name in scratch else 0), space, ("run",))
    buffers.extend(scratch.values())
    args.update(op=op.name, tiling=tiling, step_real=step_real, mover=mover, outputs=outputs)
    frag = Frag("op", (op.name,), Place(seg, (seg,), (seg,)), ins, outs, LibCall(impl, tuple(args.items())),
                program, tuple(buffers), frozenset(),
                (("mesh", g.mesh.dims),))
    return _serial_work(g, frag, op)


def carry_frag(g, frag, selected, machine):
    """Bind the regional leaf, state arrays, and actual payloads of traveling fields."""
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    from autokernel.mesh.regions import _runs
    from autokernel.mesh.serial import _logical_region, _shape

    spec, state, fields = selected.spec, selected.state, selected.fields
    args = dict(frag.body.args)
    program, sp = frag.steps, frag.steps.plan
    leaf, = args["members"]
    call = dict(spec=spec, carry=state, sms=machine.gpu.sms, tilings=((args["op"], args["tiling"]),))
    if fields:
        call.update(fields=fields, finalize=selected.finalize)
    leaf = replace(leaf, body=LibCall("gen", tuple(call.items())))
    args["members"] = (leaf,)
    traveling = bool(fields and args["step_real"].merge_site == "carry"
                     and "partial" in sp.out_rule.values())
    obsolete = ("work:", "dense:", "acc:", "merge:", "pack:", "carry:", "rx") if fields else ("work:", "dense:")
    buffers = {b.name: b for b in frag.buffers if not b.name.startswith(obsolete)}
    ranks, steps, compute, finishing = [], {}, {}, {}
    state_names = tuple(out for out, _, _ in state)
    state_inputs = {source for _, source, _ in state}
    tensors = tuple(t for t in spec["inputs"] if t not in state_inputs)
    final_inputs = tuple(t for t in (selected.finalize or {}).get("inputs", ()) if t not in state_inputs)
    packed, words = [], 0
    if traveling:
        for name, _, shape, _ in fields:
            packed.append((name, words, shape))
            words += math.prod(shape)
    for rank, record in enumerate(args["ranks"]):
        saved = dict(record)
        home, regions = dict(saved["home"]), dict(saved["in_regions"])
        values = dict(saved["val_regions"])
        allocs = [a for a in saved["allocations"] if not a[0].startswith(obsolete)]

        def reserve(name, shape, dtype):
            allocs.append((name, tuple(shape), dtype, "local"))
            nbytes = math.prod(shape) * DTYPE_BYTES[dtype]
            previous = buffers.get(name)
            buffers[name] = BufferSpec(name, max(nbytes, previous.bytes if previous else 0), "local", ("run",))

        for t in dict.fromkeys(tensors + final_inputs):
            reserve(f"dense:{t}", _shape(regions[0, t]), g.tensors[t].dtype)
        if traveling:
            saved["packed"] = tuple(packed)
            reserve("rx", (words,), "fp32")
            for j in range(sp.chunks):
                reserve(f"carry:{j}", (words,), "fp32")
            for t in sp.out_rule:
                reserve(f"finish:{t}", _shape(values[0, t]), g.tensors[t].dtype)
        elif fields:
            for name, _, shape, _ in fields:
                reserve(f"contract:{name}", shape, "fp32")
        if selected.bases:
            saved["mask_bases"] = selected.bases[rank]
        saved["allocations"] = tuple(allocs)
        ranks.append(tuple(saved.items()))
        times, bound = [], []
        for st in program.steps[rank]:
            if not fields and set(st.work.state) != set(state_names):
                raise Illegal("regional kernel does not bind this step's carried fields")
            work = replace(st.work, frag=leaf.digest, state=state_names)
            payload = st.deliver
            if traveling and payload:
                tile = {}
                for t in sp.out_rule:
                    for axis, spans in _logical_region(g, values[st.s, t]).items():
                        if tile.setdefault(axis, spans) != spans:
                            raise Illegal("carried outputs disagree on a state axis")
                raw = []
                for name, axes, shape, _ in fields:
                    if not set(axes) <= tile.keys():
                        raise Illegal("traveling field has no output region")
                    region = tuple((a, tile[a]) for a in axes)
                    if _shape(region) != shape:
                        raise Illegal("traveling field has a different shape from its state buffer")
                    raw.append(replace(payload[0], tensor=name, region=region, nbytes=4 * math.prod(shape), merge=""))
                payload = tuple(raw)
            bound.append(replace(st, work=work, deliver=payload))
            t_work = 0.0 if st.skip else selected.seconds
            if not st.skip:
                for t in tensors:
                    if t in sp.arrive and st.s >= sp.chunks:
                        continue
                    region = regions[st.s, t]
                    copies = math.prod(len(_runs(dict(home[t])[a], ranges)) for a, ranges in region)
                    size = math.prod(_shape(region)) * DTYPE_BYTES[g.tensors[t].dtype]
                    t_work += 2 * size / machine.memories["hbm"].peak + copies * machine.launch("graph")
            if payload:
                t_work += 2 * sum(p.nbytes for p in payload) / machine.memories["hbm"].peak + machine.launch("graph")
            times.append(t_work)
        steps[rank] = tuple(bound)
        compute[rank] = times
        final = selected.finalize_seconds * (sp.chunks if traveling else 1)
        for t in final_inputs:
            size = math.prod(_shape(home[t])) * DTYPE_BYTES[g.tensors[t].dtype]
            final += 2 * size / machine.memories["hbm"].peak + machine.launch("graph")
        if traveling:
            dest = {t: dict(reg) for t, reg in saved["fin_reg"]}
            for s in range(sp.T - sp.chunks, sp.T):
                for t in sp.out_rule:
                    region = values[s, t]
                    copies = math.prod(len(_runs(dest[t][a], rs)) for a, rs in region)
                    size = math.prod(_shape(region)) * DTYPE_BYTES[g.tensors[t].dtype]
                    final += 2 * size / machine.memories["hbm"].peak + copies * machine.launch("graph")
        finishing[rank] = final
    args["ranks"] = tuple(ranks)
    return (replace(frag, body=replace(frag.body, args=tuple(args.items())), steps=replace(program, steps=steps),
                    buffers=tuple(buffers.values())), compute, finishing)


def _contract_to_json(c):
    from autokernel.kernel.expr import to_json, walk
    if c is None:
        return None
    roots, accs = [], []
    def root(node):
        if node is None:
            return None
        roots.append(node)
        return len(roots) - 1
    for a in c.accs:
        accs.append(dict(node=root(a.node), kind=a.kind, operand=root(a.operand),
                         norm=c.accs.index(a.norm) if a.norm is not None else None, g=a.g,
                         coupled_factor=root(a.coupled_factor), pulled=[root(n) for n in a.pulled]))
    nodes = {n.id: n for n in walk(roots)}
    known = [root(nodes[i]) for i in sorted(c.known)]
    return dict(axis=c.axis, accs=accs, known=known, expr=to_json(roots))


def _contract_from_json(data):
    from autokernel.kernel.contract import Acc, Contract, attach_g
    from autokernel.kernel.expr import from_json
    if data is None:
        return None
    roots = from_json(data["expr"])
    accs = [Acc(roots[a["node"]], a["kind"], roots[a["operand"]], g=a["g"],
                coupled_factor=roots[a["coupled_factor"]] if a["coupled_factor"] is not None else None,
                pulled=[roots[i] for i in a["pulled"]]) for a in data["accs"]]
    for a, saved in zip(accs, data["accs"]):
        a.norm = accs[saved["norm"]] if saved["norm"] is not None else None
    return attach_g(Contract(data["axis"], accs, {roots[i].id for i in data["known"]}))


def _program_to_json(program):
    from autokernel.search.export import layout_to_json
    sp = program.plan
    plan = None
    if sp is not None:
        plan = {f.name: getattr(sp, f.name) for f in fields(sp)}
        plan.update(dist=asdict(sp.dist), ins_first={t: layout_to_json(l) for t, l in sp.ins_first.items()},
                    contract={t: _contract_to_json(c) for t, c in sp.contract.items()}, skip=sorted(sp.skip))
    def step(s):
        data = asdict(s)
        if s.work is None:
            del data["work"]
        for direction in ("fetch", "deliver"):
            for piece in data[direction]:
                for key, default in (("region", ()), ("mover", ""), ("event", None), ("slot", None)):
                    if piece[key] == default:
                        del piece[key]
        return data
    return dict(source=program.source, T=program.T, tensor=program.tensor, group=program.group, chunks=program.chunks,
                plan=plan, steps=[(r, [step(s) for s in steps]) for r, steps in sorted(program.steps.items())])


def _program_from_json(data):
    from autokernel.mesh.ir import Dist
    from autokernel.mesh.steps import Piece, Step, StepPlan, StepProgram, Work
    from autokernel.search.export import layout_from_json
    p = dict(data["plan"]) if data["plan"] is not None else None
    if p is not None:
        p.update(dist=Dist(**p["dist"]), ins_first={t: layout_from_json(t, l) for t, l in p["ins_first"].items()},
             contract={t: _contract_from_json(c) for t, c in p["contract"].items()},
             skip=frozenset(tuple(x) for x in p["skip"]))
        for key in ("along", "visiting", "arrive"):
            p[key] = tuple(p[key])
    def piece(v):
        return Piece(v["tensor"], tuple(v["src"]), v["dst"], v["nbytes"], v["merge"], region(v.get("region", ())),
                     v.get("mover", ""), tuple(v["event"]) if v.get("event") is not None else None, v.get("slot"))
    def region(value):
        return tuple((a, tuple(tuple(r) for r in ranges)) for a, ranges in value)
    def work(v):
        return Work(v["frag"], region(v["region"]), tuple(v["state"])) if v is not None else None
    steps = {r: tuple(Step(s["s"], tuple(piece(v) for v in s["fetch"]), tuple(piece(v) for v in s["deliver"]),
                           s["skip"], s["rows"], work(s.get("work"))) for s in row) for r, row in data["steps"]}
    return StepProgram(data["source"], data["T"], steps, StepPlan(**p) if p is not None else None,
                       data["tensor"], tuple(data["group"]), data["chunks"])


_XFER_BODIES = ("xfer", "edge", "routed", "prefetch", *LAMPORT_IMPLS.values())


def frag_to_json(frag):
    """Serialize constructed leaves and transfers, including their body, step program and digest."""
    from autokernel.search.export import layout_to_json, tiling_to_json, transfer_to_json
    if frag.kind not in ("op", "xfer") or (frag.kind == "xfer" and frag.body.impl not in _XFER_BODIES):
        raise Illegal(f"{frag.kind}: fragment body has no JSON codec")
    def port(p):
        return dict(tensor=p.tensor, layout=layout_to_json(p.layout), mode=p.mode)
    args = dict(frag.body.args)
    if "members" in args:
        args["members"] = [frag_to_json(f) for f in args["members"]]
    if frag.kind == "xfer" and frag.body.impl != "prefetch":
        args["transfer"] = transfer_to_json(args["transfer"])
    elif frag.kind == "op":
        if frag.body.impl in ("gen", "program"):
            args["tilings"] = [(n, tiling_to_json(t)) for n, t in args["tilings"]]
        else:
            args["tiling"] = tiling_to_json(args["tiling"])
        if frag.steps is not None and frag.steps.source == "serial":
            args["step_real"] = asdict(args["step_real"])
    return dict(kind=frag.kind, key=frag.key, place=asdict(frag.place), ins=[port(p) for p in frag.ins],
                outs=[port(p) for p in frag.outs], body=dict(impl=frag.body.impl, args=args, contract=frag.body.contract),
                steps=_program_to_json(frag.steps) if frag.steps is not None else None,
                buffers=[asdict(b) for b in frag.buffers], waits=sorted(frag.waits), env=frag.env,
                digest=frag.digest)


def frag_from_json(data):
    """Load the saved construction without layout projection, transfer derivation or dispatch."""
    from autokernel.search.export import layout_from_json, tiling_from_json, transfer_from_json
    if data["kind"] not in ("op", "xfer") \
            or (data["kind"] == "xfer" and data["body"]["impl"] not in _XFER_BODIES):
        raise Illegal(f"{data['kind']}: fragment body has no JSON codec")
    def tuples(value):
        return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
    def port(p):
        return Port(p["tensor"], layout_from_json(p["tensor"], p["layout"]), p["mode"])
    place = data["place"]
    from autokernel.mesh.steps import StepReal
    codecs = {"transfer": transfer_from_json, "tiling": tiling_from_json, "step_real": lambda v: StepReal(**v),
              "tilings": lambda v: tuple((n, tiling_from_json(t)) for n, t in v),
              "members": lambda v: tuple(frag_from_json(f) for f in v)}
    args = tuple((k, codecs[k](v) if k in codecs else tuples(v))
                 for k, v in data["body"]["args"].items())
    frag = Frag(data["kind"], tuples(data["key"]), Place(place["seg"], tuples(place["issue"]), tuples(place["live"])),
                tuple(port(p) for p in data["ins"]), tuple(port(p) for p in data["outs"]),
                LibCall(data["body"]["impl"], args, tuples(data["body"]["contract"])),
                _program_from_json(data["steps"]) if data["steps"] is not None else None,
                tuple(BufferSpec(b["name"], b["bytes"], b["space"], tuples(b["live"])) for b in data["buffers"]),
                frozenset(tuples(x) for x in data["waits"]), tuples(data["env"]))
    if frag.digest != data["digest"]:
        raise Illegal(f"fragment digest mismatch: {data['digest']} != {frag.digest}")
    return frag
