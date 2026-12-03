"""Prices of block-level transfers.

Library collectives over a subgroup of n ranks: the machine's NCCL tables were measured over the whole mesh (W ranks);
for n < W the bandwidth part is scaled by the ring factor ((n-1)/n) / ((W-1)/W) and the fixed latency kept, until
subgroup tables are profiled.  Message size convention (as in price/leaf.py prim_time): all-gather / all-to-all = the
bytes each rank ends up holding of the gathered dims, reduce-scatter / all-reduce = the bytes each rank holds before,
all-to-all / permute = the bytes of each rank's own shard (the buffer all_to_all_single exchanges).
On a 1-D mesh every library transfer is priced exactly as the per-dim reshard's prim_time (tests/unit/test_search.py).
Point-to-point patterns (ring shift, cross-dim moves) and copy-engine / SM-copy movers are priced from the volume the
busiest rank receives.
"""
from __future__ import annotations

import math

from autokernel.mesh.ir import Graph, alloc_bytes
from autokernel.mesh.regions import intersect, nbytes, owned
from autokernel.mesh.transfer import Transfer
from autokernel.price.leaf import _leading_axis
from autokernel.price.leaf_tables import stream_time

NCCL_OF = dict(all_gather="nccl_all_gather", reduce_scatter="nccl_reduce_scatter", all_reduce="nccl_all_reduce",
               all_to_all="nccl_all_to_all", permute="nccl_all_to_all", dispatch="nccl_all_to_all",
               combine="nccl_all_to_all")
P2P_PATTERNS = ("shift", "general")


def local_view_time(frag, m):
    """Analytical local-copy price using the existing HBM repack model and graph launch floor."""
    import math
    from autokernel.mesh.ir import DTYPE_BYTES
    args = dict(frag.body.args)
    if not any(b.name == "dst" for b in frag.buffers) or "views" not in args:
        return 0.0
    _, shape, dtype, _ = next(a for a in args["allocations"] if a[0] == "dst")
    nbytes = math.prod(shape) * DTYPE_BYTES[dtype]
    def rank_time(view):
        copies = math.prod(len(rs) for rs in view["region"]["runs"]) if view["region"] and not view["zero"] else 1
        return stream_time(m, (1 if view["zero"] else 2) * nbytes) + copies * m.launch("graph")
    return max(map(rank_time, args["views"]))


_SUB = {}


def subgroup_table(m, name, n):
    """the measured table of an NCCL collective over subgroups of n ranks (every group of a mesh dim at once;
    tools/profile_subgroups.py -> data/subgroups/<machine>.jsonl), or None"""
    key = getattr(m, "name", "")
    if key not in _SUB:
        import json
        import os
        tabs = {}
        from autokernel.paths import subgroup_table as table_path
        path = table_path(key)
        if os.path.exists(path):
            rows = {}
            for ln in open(path):
                r = json.loads(ln)
                rows.setdefault((r["prim"], r["n"]), {}).setdefault(r["bytes"], []).append(r["us"] * 1e-6)
            for k, v in rows.items():                     # several groups of one size (2x4:a, 4x2:b): the slower
                tabs[k] = tuple(sorted((b, max(ts)) for b, ts in v.items()))
        _SUB[key] = tabs
    prim = name.replace("nccl_", "")
    return _SUB[key].get((prim, n))


def mover_time(m, name, nbytes, n=None):
    """a library mover's time for nbytes over a subgroup of n ranks: the measured subgroup table when there is one,
    else the whole-mesh table scaled by the ring factor"""
    mv = m.movers[name]
    t = mv.time(nbytes)
    W = getattr(m, "world", None) or n
    if n is None or W is None or n == W or n < 2:
        return t
    tab = subgroup_table(m, name, n) if name.startswith("nccl_") else None
    if tab:
        from autokernel.price.machine import hw
        return hw._loglog(tab, nbytes)
    fixed = getattr(mv, "fixed", 0.0) or 0.0
    ratio = ((n - 1) / n) / ((W - 1) / W)
    return fixed + max(0.0, t - fixed) * ratio


def held_bytes(g: Graph, tr: Transfer) -> int:
    """bytes of the tensor a rank holds outside the transfer's group (the collective's message size)"""
    from dataclasses import replace
    from autokernel.mesh.ir import R
    from autokernel.mesh.shapes import tile_bytes
    outside = replace(tr.src, per_unit=tuple((u, st if u not in tr.group else R) for u, st in tr.src.per_unit))
    return tile_bytes(g, outside, expected=True)


def _axis_of(tr: Transfer, side):
    lay = tr.src if side == "src" else tr.dst
    for u in tr.group:
        st = lay.state(u)
        if st.kind == "S":
            return st.axis
    return None


def _zigzag_all_to_all_repack(g, tr, m):
    """HBM traffic and launches of the region copies in the general NCCL exchange."""
    copies = [0] * g.mesh.world
    moved = [0] * g.mesh.world
    for move in tr.moves:
        size = nbytes(g, tr.tensor, move.region)
        runs = math.prod(len(spans) for _, spans in move.region)
        for rank in (move.src, move.dst):
            moved[rank] += size
            copies[rank] += runs
    for rank in range(g.mesh.world):
        own = intersect(owned(g, tr.src, rank), owned(g, tr.dst, rank))
        if own is not None:
            runs = math.prod(len(spans) for _, spans in own)
            # RegionCopy takes a view for one run per axis. Disjoint self
            # pieces are packed into scratch before they are written back.
            passes = 1 if runs == 1 else 2
            moved[rank] += passes * nbytes(g, tr.tensor, own)
            copies[rank] += passes * runs
    launch = m.launch("graph")
    return max(stream_time(m, 2 * size) + calls * launch for size, calls in zip(moved, copies, strict=True))


def lib_time(g: Graph, tr: Transfer, m) -> float:
    """seconds of a transfer executed by a library collective over its group (graph mode)"""
    if tr.identity:
        return 0.0
    n = g.mesh.gsize(tr.group)
    if tr.pattern in ("dispatch", "combine"):
        held = alloc_bytes(g, tr.dst if tr.pattern == "dispatch" else tr.src)
    else:
        held = held_bytes(g, tr)
    if tr.merge and tr.merge != "sum":
        # gather of the (O, m, l) states + a rescale pass (the per-dim reshard's local_merge)
        return mover_time(m, "nccl_all_gather", held + held // 64 * 2, n) + stream_time(m, held) + m.launch("graph")
    if tr.pattern in P2P_PATTERNS:
        vol = tr.max_bytes_in(g)
        eq = vol * n / max(1, n - 1)                       # the all-to-all moving the same volume into each rank
        t = mover_time(m, "nccl_all_to_all", eq, n)
        return t + (stream_time(m, 2 * held) + m.launch("graph") if tr.pattern == "general" else 0.0)
    name = NCCL_OF.get(tr.pattern, "nccl_all_gather")
    if name not in m.movers:
        name = "nccl_all_gather"
    if tr.pattern in ("all_to_all", "permute"):
        held //= n                                         # each rank exchanges its own shard of the group's tensor
    t = mover_time(m, name, held // 2 if tr.pattern == "permute" else held, n)      # block <-> zigzag moves half
    # library collectives shard the leading dim in rank blocks: a non-leading sharded axis, a zigzag Dist, an
    # all-to-all or a permute costs a re-pack copy of the full local result (or of the input)
    lead = _leading_axis(g, tr.tensor)
    ax = None if tr.pattern == "all_to_all" else (_axis_of(tr, "src") if tr.pattern == "all_gather" else _axis_of(tr, "dst"))
    dists = {st.dist.kind for lay in (tr.src, tr.dst) for u in tr.group for st in [lay.state(u)] if st.kind == "S"}
    if tr.pattern == "all_to_all" and len(g.mesh.dims) == 1 and "zigzag" in dists:
        return t + _zigzag_all_to_all_repack(g, tr, m)
    if tr.pattern in ("all_to_all", "permute") or (ax and ax != lead) or "zigzag" in dists:
        t += stream_time(m, 2 * held) + m.launch("graph")
    return t


def copy_time(g: Graph, tr: Transfer, m, mover="ce", chunks=1) -> float:
    """seconds of a transfer executed as point-to-point copies (copy engine or SM copy kernel) issued by the busiest
    receiver, one copy per source piece and chunk"""
    if tr.identity:
        return 0.0
    name = {"ce": "peer_ce", "sm_copy": "peer_sm_copy"}[mover]
    mv = m.movers.get(name)
    worst = 0.0
    for r in range(g.mesh.world):
        pieces = [mv_.region for mv_ in tr.moves if mv_.dst == r]
        tot = 0.0
        for reg in pieces:
            from autokernel.mesh.regions import nbytes
            b = nbytes(g, tr.tensor, reg) / chunks
            for _ in range(chunks):
                tot += mv.time(b, bidir=True) if mv is not None else b / 3.5e11
        worst = max(worst, tot)
    if tr.merge:
        worst += stream_time(m, held_bytes(g, tr)) + m.launch("graph")    # the receiver's merge pass
    return worst


def transfer_time(g: Graph, tr: Transfer, m, real=None) -> float:
    """seconds of a non-fused transfer under its realization (library collective unless a copy mover is named)"""
    mover = getattr(real, "mover", "nccl") if real is not None else "nccl"
    if mover in ("ce", "sm_copy"):
        return copy_time(g, tr, m, mover, getattr(real, "chunks", 1))
    return lib_time(g, tr, m)
