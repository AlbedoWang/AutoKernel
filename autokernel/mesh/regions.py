"""Regions of a tensor a unit holds.

A region is a tuple ((tensor axis, ranges), ...) in the tensor's axis order; ranges is a sorted tuple of disjoint
half-open (lo, hi) intervals of that axis' global indices.  Block / zigzag / cyclic shards of one axis over
several mesh dims are one combined shard (group index = mixed radix of the dims' coordinates, mesh order), rotated
by Dist.rot.  Replicated and partial dims hold the whole axis.  Shared by the transfer derivation, the simulator and
the executor.
"""
from __future__ import annotations

import math

import numpy as np

from autokernel.mesh.ir import Graph, Illegal, Layout


def axis_pieces(n, f, b, dist):
    """the intervals of block b when an axis of size n is cut into f blocks by `dist`"""
    if dist.kind == "block":
        return ((b * n // f, (b + 1) * n // f),)
    if dist.kind == "zigzag":
        h = n // (2 * f)
        return ((b * h, (b + 1) * h), ((2 * f - 1 - b) * h, (2 * f - b) * h))
    if dist.kind == "cyclic":
        return tuple((i, i + 1) for i in range(b, n, f))
    raise Illegal(f"{dist}: ownership is index-routed")


def shard_dims(g: Graph, lay: Layout, leaf: str):
    """mesh dims (mesh order) on which `lay` shards the canonical axis `leaf`"""
    return tuple(u for u in g.mesh.names if lay.state(u).kind == "S" and lay.state(u).axis == leaf)


def owned(g: Graph, lay: Layout, r: int):
    """the region of tensor lay.tensor that rank r holds under `lay` (memoized on the graph)"""
    memo = g.__dict__.setdefault("_owned_memo", {})
    key = (lay, r)
    v = memo.get(key)
    if v is None:
        v = memo[key] = _owned(g, lay, r)
    return v


def _owned(g: Graph, lay: Layout, r: int):
    reg = []
    for ax in g.tensors[lay.tensor].axes:
        leaf = g.leaf_axes(ax)[0]
        n = g.axes[ax].size
        D = shard_dims(g, lay, leaf)
        if not D:
            reg.append((ax, ((0, n),)))
            continue
        dist = lay.state(D[0]).dist
        f = g.mesh.gsize(D)
        b = (g.mesh.index_in(r, D) + dist.rot) % f
        k = n // g.axes[leaf].size                       # composite axis: blocks of the leading part
        reg.append((ax, tuple((lo * k, hi * k) for lo, hi in axis_pieces(g.axes[leaf].size, f, b, dist))))
    return tuple(reg)


def full(g: Graph, t: str):
    return tuple((ax, ((0, g.axes[ax].size),)) for ax in g.tensors[t].axes)


def _isect(p, q):
    out, i, j = [], 0, 0
    while i < len(p) and j < len(q):
        lo, hi = max(p[i][0], q[j][0]), min(p[i][1], q[j][1])
        if lo < hi:
            out.append((lo, hi))
        if p[i][1] < q[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def intersect(a, b):
    """region intersection, or None if empty"""
    out = []
    for (ax, p), (ax2, q) in zip(a, b):
        assert ax == ax2
        x = _isect(p, q)
        if not x:
            return None
        out.append((ax, x))
    return tuple(out)


def length(ranges):
    return sum(hi - lo for lo, hi in ranges)


def elems(reg):
    return math.prod(length(r) for _, r in reg)


def nbytes(g: Graph, t: str, reg) -> int:
    return elems(reg) * g.tensors[t].esize


def sub_ranges(ranges, j, c):
    """the j-th of c equal parts of an interval list (in index order)"""
    n = length(ranges)
    if n % c:
        raise Illegal(f"{n} elements not divisible into {c} chunks")
    lo_k, hi_k = j * n // c, (j + 1) * n // c
    out, pos = [], 0
    for lo, hi in ranges:
        a, b = max(lo, lo + lo_k - pos), min(hi, lo + hi_k - pos)
        if a < b:
            out.append((a, b))
        pos += hi - lo
    return tuple(out)


def with_axis(reg, ax, ranges):
    return tuple((a, ranges if a == ax else r) for a, r in reg)


def ranges_of(reg, ax):
    return dict(reg)[ax]


def index(ranges):
    """global index array of an interval list"""
    return np.concatenate([np.arange(lo, hi) for lo, hi in ranges]) if ranges else np.zeros(0, dtype=np.int64)


def local_positions(outer, inner):
    """positions, inside a tile holding `outer` (interval list), of the indices of `inner` (a subset)"""
    pos, out = {}, []
    k = 0
    for lo, hi in outer:
        pos[(lo, hi)] = k
        k += hi - lo
    for lo, hi in inner:
        for (a, b), base in pos.items():
            if a <= lo and hi <= b:
                out.append(np.arange(base + lo - a, base + hi - a))
                break
        else:
            raise ValueError(f"{(lo, hi)} not inside {outer}")
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def subset(a, b):
    """region a inside region b"""
    x = intersect(a, b)
    return x is not None and elems(x) == elems(a)


def _runs(tile_ranges, sub_ranges):
    """[(offset in the tile, length, offset in the sub-region)] of a sub-region's intervals inside a tile's"""
    out, sub_off = [], 0
    for lo, hi in sub_ranges:
        t_off = 0
        for a, b in tile_ranges:
            if a <= lo and hi <= b:
                out.append((t_off + lo - a, hi - lo, sub_off))
                break
            t_off += b - a
        else:
            raise ValueError(f"{(lo, hi)} not inside {tile_ranges}")
        sub_off += hi - lo
    return out


def region_copy(tile, sub):
    """The packed shape and copy runs used by runtime.xfer.RegionCopy, without allocating a tensor."""
    shape = tuple(length(rs) for _, rs in sub)
    runs = tuple(tuple(_runs(ranges_of(tile, ax), rs)) for ax, rs in sub)
    identity = all(len(rs) == 1 and rs[0][0] == 0 and rs[0][2] == 0 for rs in runs) and \
        tuple(length(rs) for _, rs in tile) == shape
    return dict(shape=shape, runs=runs, identity=identity)
