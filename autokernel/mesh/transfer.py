"""Block-level transfers: a pure function of (source layout, destination layout).

Instead of chaining per-dim 1-D steps, a transfer computes, for every rank, which region of the tensor it needs
under the destination layout and which ranks hold it under the source layout.  The participants are the ranks
that differ only on the mesh dims whose state changes (`group`); a source that is replicated on a changed dim is
read from the replica with the receiver's own coordinate; a source that is partial on a changed dim contributes
from every member (the pieces are merged by the partial's contract).  The pattern label only says whether a
library collective over the subgroup implements it; `general` moves (e.g. a shard moving from one mesh dim to
another) have no library collective and are realized point to point.
"""
from __future__ import annotations

from dataclasses import dataclass

from autokernel.mesh.ir import Graph, Illegal, Layout, State, Unsupported, bytes_local
from autokernel.mesh.reshard import prim_1d
from autokernel.mesh.regions import elems, intersect, nbytes, owned


@dataclass(frozen=True)
class Move:
    src: int
    dst: int
    region: tuple


@dataclass(frozen=True)
class Transfer:
    tensor: str
    src: Layout
    dst: Layout
    group: tuple                      # mesh dims whose state changes (mesh order), embeds excluded
    moves: tuple                      # (Move, ...) between distinct ranks
    pattern: str
    merge_dims: tuple = ()            # dims of `group` on which the source is partial (merged on the way)
    merge: str = ""                   # merge label of that partial (sum | lse | max)
    merge_axis: str = ""              # the contraction axis it is partial over
    embed: tuple = ()                 # dims where a replicated source becomes a partial (free view)

    @property
    def identity(self):
        return self.pattern in ("identity", "slice", "embed")

    @property
    def steps(self):
        """Reshard compatibility (code that inspects a Reshard's per-dim steps): one pseudo step of this pattern"""
        from types import SimpleNamespace
        out = [SimpleNamespace(kind=self.pattern)]
        if self.embed and self.pattern != "embed":
            out.append(SimpleNamespace(kind="embed"))
        return tuple(out)

    def bytes_in(self, g: Graph, r: int) -> int:
        return sum(nbytes(g, self.tensor, m.region) for m in self.moves if m.dst == r)

    def max_bytes_in(self, g: Graph) -> int:
        return max((self.bytes_in(g, r) for r in range(g.mesh.world)), default=0)

    def algo_bytes(self, g: Graph) -> float:
        """bytes per rank of the usual algorithm of the pattern (ring all-reduce, gathered merge states);
        otherwise the largest volume a rank receives"""
        n = g.mesh.gsize(self.group) if self.group else 1
        N = bytes_local(g, self.src)
        if self.pattern == "all_reduce" and self.merge == "sum":
            return 2 * (n - 1) / n * N
        if self.merge and self.merge != "sum":
            return 3 * (n - 1) / n * N            # (O, m, l) states exchanged
        return float(self.max_bytes_in(g))

    def describe(self):
        g = "".join(self.group)
        m = f"[{self.merge}]" if self.merge and self.merge != "sum" else ""
        return f"{self.pattern}{m}@{g}" if self.group else self.pattern


def _routed(st: State):
    return st.kind == "S" and st.dist is not None and st.dist.kind == "routed"


def derive_transfer(g: Graph, t: str, src: Layout, dst: Layout) -> Transfer:
    """memoized on the graph (a pure function of the two layouts)"""
    memo = g.__dict__.setdefault("_transfer_memo", {})
    key = (t, src, dst)
    v = memo.get(key)
    if v is None:
        v = memo[key] = _derive_transfer(g, t, src, dst)
    return v


def _derive_transfer(g: Graph, t: str, src: Layout, dst: Layout) -> Transfer:
    from autokernel.mesh.egraph import value_sources
    original = getattr(g, "recompute_aliases", {}).get(t)
    if dst.tensor != t or (src.tensor != t and src.tensor != original and src.tensor not in value_sources(g, t)):
        raise Illegal(f"{src.tensor} -> {t}: transfer source is not the same logical value")
    if src.tensor != t and (g.tensors[src.tensor].axes, g.tensors[src.tensor].dtype) != (g.tensors[t].axes, g.tensors[t].dtype):
        raise Illegal(f"{src.tensor} -> {t}: equivalent values have different storage contracts")
    names = g.mesh.names
    changed = {u for u in names if src.state(u) != dst.state(u)}
    # an axis sharded over a different set of dims is a different shard on every dim of both sets (S(s) on a,b,c is
    # 8 blocks; S(s) on b,c is 4), even where the per-dim state reads the same
    for leaf in {st.axis for lay in (src, dst) for _, st in lay.per_unit if st.kind == "S"}:
        ds = {u for u in names if src.state(u).kind == "S" and src.state(u).axis == leaf}
        dd = {u for u in names if dst.state(u).kind == "S" and dst.state(u).axis == leaf}
        if ds != dd:
            changed |= ds | dd
    changed = [u for u in names if u in changed]
    for u in changed:
        prim_1d(u, src.state(u), dst.state(u))               # the 1-D rule table rejects illegal pairs
    embed = tuple(u for u in changed if src.state(u).kind == "R" and dst.state(u).kind == "P")
    D = tuple(u for u in changed if u not in embed)
    if not D:
        return Transfer(t, src, dst, (), (), "embed" if embed else "identity", embed=embed)
    Dp = tuple(u for u in D if src.state(u).kind == "P")
    merge, merge_axis = "", ""
    if Dp:
        labels = {src.state(u).merge for u in Dp}
        if len(labels) != 1:
            raise Illegal(f"{t}: partial over several merges {labels}")
        merge = labels.pop()
        merge_axis = src.state(Dp[0]).over or ""
    if any(_routed(src.state(u)) or _routed(dst.state(u)) for u in D):
        if len(names) > 1:
            # the executor routes tokens (dispatch / combine) over a 1-D mesh only (runtime/lower.Lowering.transfer); a
            # block-level transfer cannot express index-routed ownership (regions.axis_pieces)
            raise Unsupported(f"{t}: index-routed transfer on a {len(names)}-D mesh (no executor)")
        return Transfer(t, src, dst, D, (), classify(src, dst, D, Dp), Dp, merge, merge_axis, embed)   # index-routed
    Dr = tuple(u for u in D if src.state(u).kind == "R")
    moves = []
    need_of = [owned(g, dst, r) for r in range(g.mesh.world)]
    have_of = [owned(g, src, q) for q in range(g.mesh.world)]
    for r in range(g.mesh.world):
        cr = g.mesh.coords(r)
        for q in g.mesh.group(r, D):
            if q == r:
                continue
            cq = g.mesh.coords(q)
            if any(cq[names.index(u)] != cr[names.index(u)] for u in Dr):
                continue                                        # replicas: read the one with my coordinate
            piece = intersect(need_of[r], have_of[q])
            if piece is not None:
                moves.append(Move(q, r, piece))
    # the dims data actually moves along (an axis whose shard set grows by a dim keeps its blocks on the old dims)
    G = tuple(u for u in names if any(g.mesh.coord(m.src, u) != g.mesh.coord(m.dst, u) for m in moves))
    G = tuple(u for u in names if u in set(G) | set(Dp))
    if not G:
        return Transfer(t, src, dst, D, (), "slice" if Dr else "identity", (), "", "", embed)
    pattern = classify(src, dst, G, tuple(u for u in Dp if u in G))
    zz = any(st.kind == "S" and st.dist.kind != "block" for lay in (src, dst) for u in G for st in [lay.state(u)])
    if pattern in ("all_gather", "reduce_scatter", "all_to_all") and not zz and not _library_order(g, t, src, dst, G, pattern):
        pattern = "general"            # (a zigzag shard is the library collective plus a re-pack copy, priced as such)
    return Transfer(t, src, dst, G, tuple(moves), pattern, Dp, merge, merge_axis, embed)


def _x_axis(g, t, leaf):
    return next(a for a in g.tensors[t].axes if g.leaf_axes(a)[0] == leaf)


def _blocks_in_order(outer, parts):
    """parts (interval lists, in group order) are the consecutive equal blocks of `outer`"""
    from autokernel.mesh.regions import length, sub_ranges
    if sum(length(p) for p in parts) != length(outer):
        return False
    return all(tuple(p) == sub_ranges(outer, i, len(parts)) for i, p in enumerate(parts))


def _library_order(g, t, src, dst, G, pattern):
    """the per-rank blocks follow the subgroup's rank order, so the library collective over G produces them"""
    from autokernel.mesh.regions import ranges_of
    for r in range(g.mesh.world):
        grp = g.mesh.group(r, G)
        if pattern == "all_gather":
            ax = _x_axis(g, t, next(src.state(u).axis for u in G))
            if not _blocks_in_order(ranges_of(owned(g, dst, r), ax), [ranges_of(owned(g, src, q), ax) for q in grp]):
                return False
        elif pattern == "reduce_scatter":
            ax = _x_axis(g, t, next(dst.state(u).axis for u in G))
            if not _blocks_in_order(ranges_of(owned(g, src, r), ax), [ranges_of(owned(g, dst, q), ax) for q in grp]):
                return False
        else:
            xa = _x_axis(g, t, next(src.state(u).axis for u in G))
            ya = _x_axis(g, t, next(dst.state(u).axis for u in G))
            if not _blocks_in_order(ranges_of(owned(g, dst, r), xa), [ranges_of(owned(g, src, q), xa) for q in grp]):
                return False
            if not _blocks_in_order(ranges_of(owned(g, src, r), ya), [ranges_of(owned(g, dst, q), ya) for q in grp]):
                return False
    return True


def classify(src: Layout, dst: Layout, D, Dp) -> str:
    pairs = [(src.state(u), dst.state(u)) for u in D]
    kinds = {(a.kind, b.kind) for a, b in pairs}
    src_axes = {a.axis for a, _ in pairs if a.kind == "S"}
    dst_axes = {b.axis for _, b in pairs if b.kind == "S"}
    if kinds == {("R", "S")}:
        return "slice"
    if kinds == {("S", "R")} and len(src_axes) == 1:
        return "all_gather"
    if kinds == {("P", "R")}:
        return "all_reduce"
    if kinds == {("P", "S")} and len(dst_axes) == 1:
        return "reduce_scatter"
    if kinds == {("S", "S")} and len(src_axes) == 1 and len(dst_axes) == 1:
        a, b = pairs[0]
        if a.axis != b.axis:
            return "all_to_all"
        if "routed" in (a.dist.kind, b.dist.kind):
            return "dispatch" if b.dist.kind == "routed" else "combine"
        if all((x.dist.kind, x.dist.arg) == (y.dist.kind, y.dist.arg) for x, y in pairs):
            return "shift"                                       # only the rotation differs
        return "permute"
    return "general"


def grad_state(st: State) -> State:
    """the state of a gradient flowing back through a layout: replicas sum their contributions"""
    if st.kind == "R":
        return State("P", merge="sum")
    if st.kind == "P":
        return State("R")
    return st


def grad_layout(lay: Layout, tensor: str = None) -> Layout:
    return Layout(tensor or lay.tensor, lay.level, tuple((u, grad_state(s)) for u, s in lay.per_unit))


def reversed_moves(tr: Transfer):
    return {(m.dst, m.src, m.region) for m in tr.moves}


def transpose(g: Graph, tr: Transfer, grad_tensor: str = None) -> Transfer:
    """the gradient's transfer: every move reversed; a region sent to several ranks comes back as several partial
    contributions (summed).  A slice (R -> S) is transposed to the all-gather of the shards (as in the 1-D rule
    table), an embed to the identity."""
    gt = grad_tensor or tr.tensor
    if tr.pattern == "slice":
        src = Layout(gt, tr.dst.level, tr.dst.per_unit)
        return derive_transfer_named(g, tr.tensor, gt, src, Layout(gt, tr.src.level, tr.src.per_unit))
    if tr.pattern in ("identity", "embed"):
        return Transfer(gt, Layout(gt, tr.dst.level, tr.dst.per_unit), Layout(gt, tr.src.level, tr.src.per_unit), (), (), "identity")
    return derive_transfer_named(g, tr.tensor, gt, grad_layout(tr.dst, gt), grad_layout(tr.src, gt))


def derive_transfer_named(g: Graph, like: str, t: str, src: Layout, dst: Layout) -> Transfer:
    """derive_transfer for a tensor `t` shaped like `like` (gradients share their forward tensor's axes)"""
    if t not in g.tensors:
        g.tensors[t] = g.tensors[like]
    return derive_transfer(g, t, Layout(t, src.level, src.per_unit), Layout(t, dst.level, dst.per_unit))


def check_coverage(g: Graph, tr: Transfer):
    """every rank receives exactly the part of its destination region it does not already hold (no gaps, no
    overlap along sharded source dims; partial sources contribute every member)"""
    names = g.mesh.names
    for r in range(g.mesh.world):
        need = owned(g, tr.dst, r)
        pieces = [m.region for m in tr.moves if m.dst == r]
        own = intersect(need, owned(g, tr.src, r))
        if tr.merge_dims:
            # one contribution per partial member: the distinct regions must tile the need
            seen = {}
            for p in pieces + ([own] if own else []):
                seen[p] = seen.get(p, 0) + 1
            n_members = g.mesh.gsize(tr.merge_dims)
            for p, k in seen.items():
                if k != n_members:
                    raise AssertionError(f"{tr.tensor} r{r}: region {p} from {k} of {n_members} partial members")
            regs = list(seen)
        else:
            regs = pieces + ([own] if own else [])
        tot = sum(elems(p) for p in regs)
        if tot != elems(need):
            raise AssertionError(f"{tr.tensor} r{r}: {tot} elements arrive for a need of {elems(need)} ({tr.describe()})")
        for i in range(len(regs)):
            for j in range(i + 1, len(regs)):
                if intersect(regs[i], regs[j]) is not None:
                    raise AssertionError(f"{tr.tensor} r{r}: overlapping pieces")
    del names


def _rank_block_all_to_all(g: Graph, tr: Transfer):
    """Physical split dimensions and whether rank blocks are contiguous at the receiver."""
    from autokernel.mesh.shapes import axis_dim, tile_shape

    if tr.pattern != "all_to_all" or len(g.mesh.dims) != 1 or len(tr.group) != 1 or tr.embed or tr.merge_dims:
        return None
    u, = tr.group
    source, target = tr.src.state(u), tr.dst.state(u)
    if any(st.kind != "S" or st.dist.kind != "block" or st.dist.rot for st in (source, target)):
        return None
    send_dim = axis_dim(g, tr.tensor, target.axis)
    recv_dim = axis_dim(g, tr.tensor, source.axis)
    direct_recv = all(n == 1 for n in tile_shape(g, tr.dst)[:recv_dim])
    if direct_recv or all(n == 1 for n in tile_shape(g, tr.src)[:send_dim]):
        return send_dim, recv_dim, direct_recv
    return None


def execution_spec(g: Graph, tr: Transfer, rank: int, program=None):
    """Freeze one rank's library path, region copies and scratch shapes before runtime binding."""
    import math
    from autokernel.mesh.partial import coupled_stat, stat_dims
    from autokernel.mesh.regions import region_copy
    from autokernel.mesh.shapes import tile_shape
    if program is None:
        from autokernel.mesh.schedule import Realization
        from autokernel.mesh.steps import derive_program
        program = derive_program(g, tr, real=Realization("lib"))
    grp = g.mesh.group(rank, program.group) if program.group else (rank,)
    if any(g.mesh.coord(rank, u) != 0 for u in tr.embed):
        return dict(group=program.group, ranks=grp, embed_off=True, merge=False, lse=False, couple=None,
                    lib=False, own=None, allocations=())
    src, dst = owned(g, tr.src, rank), owned(g, tr.dst, rank)

    def regions(tensor):
        send, recv = {q: [] for q in grp}, {q: [] for q in grp}
        for q in grp:
            step, = program.steps[q]
            for piece in step.fetch:
                if piece.tensor != tensor:
                    continue
                peer, = piece.src
                if q == rank:
                    recv[peer].append(piece.region)
                if peer == rank:
                    send[q].append(piece.region)
        own, = recv[rank] or (None,)
        return own, send, recv

    own, send, recv = regions(tr.tensor)
    lse = bool(tr.merge_dims) and tr.merge == "lse"
    couple = coupled_stat(g, tr.src.tensor) if lse else None
    lib = tr.pattern in ("all_gather", "reduce_scatter", "all_reduce") and not lse and all(
        st.kind != "S" or st.dist.kind == "block" for lay in (tr.src, tr.dst) for _, st in lay.per_unit)
    blocks = _rank_block_all_to_all(g, tr)
    direct_recv = blocks is not None and blocks[2]
    spec = dict(group=program.group, ranks=grp, embed_off=False,
                merge=bool(tr.merge_dims), lse=lse, couple=couple, lib=lib or blocks is not None,
                own=(region_copy(src, own), region_copy(dst, own)) if own is not None and not direct_recv else None)
    allocations = []
    dtype = g.tensors[tr.tensor].dtype

    def alloc(name, shape, dt=dtype):
        allocations.append((name, tuple(shape), dt))

    def packed(name, desc, dt=dtype):
        if desc is not None and any(len(rs) > 1 for rs in desc["runs"]):
            alloc(name, desc["shape"], dt)

    def counts(parts):
        return tuple(sum(math.prod(rc["shape"]) for rc in ps) for ps in parts)

    def copies(tile, regions):
        return tuple(tuple(region_copy(tile, region) for region in regions[q]) if q != rank else () for q in grp)

    if direct_recv:
        alloc("send", tile_shape(g, tr.src))
    elif lib and tr.pattern == "all_gather":
        spec["parts"] = tuple(region_copy(dst, region) for (region,) in recv.values())
        alloc("source", tile_shape(g, tr.src))
        alloc("exchange", (len(grp), *tile_shape(g, tr.src)))
    elif lib and tr.pattern == "reduce_scatter":
        spec["parts"] = tuple(region_copy(src, region) for (region,) in send.values())
        alloc("exchange", (len(grp), *tile_shape(g, tr.dst)))
    elif not lib:
        spec["send"], spec["recv"] = copies(src, send), copies(dst, recv)
        spec["send_n"], spec["recv_n"] = counts(spec["send"]), counts(spec["recv"])
        if blocks is not None:
            # This space also fits the rank-ordered receive, including the self block.
            alloc("exchange", (sum(spec["send_n"]) + sum(spec["recv_n"]),))
        else:
            alloc("send", (sum(spec["send_n"]),))
            alloc("recv", (sum(spec["recv_n"]),))
        packed("own", spec["own"][0] if own is not None else None)
    pieces = ([spec["own"][1]] if spec["own"] is not None else []) + [rc for ps in spec.get("recv", ()) for rc in ps]
    size = max((math.prod(rc["shape"]) for rc in pieces), default=0)
    if couple:
        keep = set(g.tensors[couple].axes)
        leaves = keep | {lf for ax in keep for lf in g.leaf_axes(ax)}
        spec["pos"] = tuple(stat_dims(g, tr.tensor, couple))
        spec["broadcast_stat"] = any(st.kind == "S" and st.axis not in leaves for _, st in tr.src.per_unit)
        stat_src, stat_dst = (tuple((ax, dict(tile)[ax]) for ax in g.tensors[couple].axes) for tile in (src, dst))
        stat_own, stat_send, stat_recv = regions(couple)
        spec["lsend"], spec["lrecv"] = copies(stat_src, stat_send), copies(stat_dst, stat_recv)
        spec["lsend_n"], spec["lrecv_n"] = counts(spec["lsend"]), counts(spec["lrecv"])
        spec["lown"] = region_copy(stat_src, stat_own) if stat_own is not None else None
        ltype = g.tensors[couple].dtype
        alloc("lsend", (sum(spec["lsend_n"]),), ltype)
        alloc("lrecv", (sum(spec["lrecv_n"]),), ltype)
        packed("lown", spec["lown"], ltype)
        shape = tile_shape(g, tr.dst)
        spec["acc_shape"] = shape
        spec["stat_shape"] = shape if spec["broadcast_stat"] else tuple(shape[d] for d in spec["pos"])
        alloc("oacc", shape, "fp32")
        alloc("lacc", spec["stat_shape"], "fp32")
        lp = ([spec["lown"]] if spec["lown"] else []) + [rc for ps in spec["lrecv"] for rc in ps]
        ns = size if spec["broadcast_stat"] else max((math.prod(rc["shape"]) for rc in lp), default=0)
        for name in ("merge:m", "merge:a", "merge:b", "merge:s", "merge:input", "merge:state"):
            alloc(name, (ns,), "fp32")
        alloc("merge:value", (size,), "fp32")
        alloc("merge:mask", ((ns + 3) // 4,), "int32")
    elif lse:
        for name in ("merge:m", "merge:a", "merge:b", "merge:s", "merge:input", "merge:state", "merge:value"):
            alloc(name, (size,), "fp32")
        alloc("merge:mask", ((size + 3) // 4,), "int32")
    spec["allocations"] = tuple(allocations)
    return spec
