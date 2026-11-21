"""Reshard derivation: a pure function of (source layout, destination layout).

Per unit dim the 1-D rule table maps (State, State) -> Prim with its bytes per device and its transpose;
an N-D reshard is a sequence of 1-D steps (reductions first by default; the solver may reorder).
Nothing here is chosen -- realizations (how a Prim is executed) live in mesh/schedule.py / search/.
"""
from __future__ import annotations

from dataclasses import dataclass

from autokernel.mesh.ir import BLOCK, Graph, Illegal, Layout, State

PRIMS = ("identity", "all_gather", "slice", "all_reduce", "reduce_scatter", "all_to_all", "permute",
         "dispatch", "combine", "local_merge")


@dataclass(frozen=True)
class Prim:
    kind: str
    unit: str                         # mesh dim the step acts on
    axis: str = ""                    # all_gather / slice / reduce_scatter: the tensor axis; all_to_all: source axis
    axis2: str = ""                   # all_to_all: destination axis
    dist: str = "block"               # Dist kind of the sharded side (reduce_scatter / all_gather)
    dist2: str = ""                   # permute: destination Dist kind
    merge: str = "sum"                # all_reduce / reduce_scatter / local_merge
    hist: str = ""                    # dispatch / combine: histogram name

    def describe(self):
        if self.kind == "identity":
            return "id"
        if self.kind == "embed":
            return f"embed({self.axis or 'R'})@{self.unit}"
        if self.kind == "all_to_all":
            return f"A2A({self.axis}->{self.axis2})@{self.unit}"
        if self.kind == "permute":
            return f"perm({self.axis}:{self.dist}->{self.dist2})@{self.unit}"
        if self.kind in ("all_reduce", "local_merge"):
            return f"{'AR' if self.kind == 'all_reduce' else 'merge'}({self.merge})@{self.unit}"
        tag = dict(all_gather="AG", slice="slice", reduce_scatter="RS", dispatch="dispatch", combine="combine")[self.kind]
        a = self.axis + ("" if self.dist == "block" else f",{self.dist}")
        return f"{tag}({a})@{self.unit}"


@dataclass(frozen=True)
class Reshard:
    tensor: str
    src: Layout
    dst: Layout
    steps: tuple                      # (Prim, ...)

    @property
    def identity(self):
        """no data moves (identity, free slices and embeds)"""
        return all(p.kind in ("identity", "slice", "embed") for p in self.steps)

    def describe(self):
        s = [p.describe() for p in self.steps if p.kind != "identity"]
        return "+".join(s) if s else "id"


# ----------------------------------------------------------------------------------------------- 1-D rules
def prim_1d(u: str, src: State, dst: State) -> Prim:
    """the 1-D rule table.  Raises Illegal for pairs with no reshard."""
    if src.kind == "P" and dst.kind == "P" and src.merge in ("lse", "max"):
        raise Illegal(f"P({src.merge}) must merge immediately")
    if src == dst:
        return Prim("identity", u)
    if dst.kind == "P" and src.kind == "R":
        # embed: a free view -- the owner contributes its value, the other units zero; only a linear consumer
        # that defers the merge can require this.  A sharded source is not embedded (it would need
        # a zero-padded full-size copy, i.e. an all-gather folded into the later reduction).
        if dst.merge != "sum":
            raise Illegal("embed only into a sum partial")
        return Prim("embed", u)
    if dst.kind == "P" and src.kind == "S":
        raise Illegal("S -> P: no free embedding of a shard")
    # a routed shard holds (token, slot) pairs in routing order: it is reachable only from, and leaves only
    # to, the same axis' block / zigzag shard (dispatch / combine); nothing else has a defined row order
    if dst.kind == "S" and dst.dist.kind == "routed" and not (src.kind == "S" and src.axis == dst.axis and src.dist.kind != "routed"):
        raise Illegal(f"{src} -> routed shard: only a token shard can be dispatched")
    if src.kind == "S" and src.dist.kind == "routed" and not (dst.kind == "S" and dst.axis == src.axis and dst.dist.kind != "routed"):
        raise Illegal(f"routed shard -> {dst}: only a combine back to a token shard")
    if src.kind == "R":
        if dst.kind == "S":
            return Prim("slice", u, dst.axis, dist=dst.dist.kind)
        raise Illegal(f"R -> {dst}")
    if src.kind == "S":
        if dst.kind == "R":
            return Prim("all_gather", u, src.axis, dist=src.dist.kind)
        # S -> S
        if src.axis == dst.axis:
            if src.dist.kind == "routed" and dst.dist.kind != "routed":
                return Prim("combine", u, src.axis, hist=src.dist.arg)
            if dst.dist.kind == "routed" and src.dist.kind != "routed":
                return Prim("dispatch", u, dst.axis, hist=dst.dist.arg)
            return Prim("permute", u, src.axis, dist=src.dist.kind, dist2=dst.dist.kind)
        return Prim("all_to_all", u, src.axis, dst.axis, dist=src.dist.kind, dist2=dst.dist.kind)
    # src partial
    if src.merge in ("lse", "max"):
        if dst.kind == "P":
            raise Illegal(f"P({src.merge}) must merge immediately")
        return Prim("local_merge", u, dst.axis if dst.kind == "S" else "", dist=dst.dist.kind if dst.kind == "S" else "block",
                    merge=src.merge)
    if dst.kind == "R":
        return Prim("all_reduce", u, merge=src.merge)
    if dst.kind == "S":
        return Prim("reduce_scatter", u, dst.axis, dist=dst.dist.kind, merge=src.merge)
    if dst.merge != src.merge:
        raise Illegal("partial merge kinds differ")
    return Prim("identity", u)        # deferred merge (legality is checked at the consumer tiling)


def transpose_prim(p: Prim) -> Prim:
    k = p.kind
    if k in ("identity", "all_reduce", "local_merge"):
        return p
    if k == "embed":                  # the gradient arrives replicated: the owner keeps it (identity) or slices
        return Prim("identity", p.unit) if not p.axis else Prim("slice", p.unit, p.axis, dist=p.dist)
    if k == "all_gather":
        return Prim("reduce_scatter", p.unit, p.axis, dist=p.dist, merge="sum")
    if k == "reduce_scatter":
        return Prim("all_gather", p.unit, p.axis, dist=p.dist)
    if k == "slice":
        return Prim("all_gather", p.unit, p.axis, dist=p.dist)
    if k == "all_to_all":
        return Prim("all_to_all", p.unit, p.axis2, p.axis, dist=p.dist2, dist2=p.dist)
    if k == "permute":
        return Prim("permute", p.unit, p.axis, dist=p.dist2, dist2=p.dist)
    if k == "dispatch":
        return Prim("combine", p.unit, p.axis, hist=p.hist)
    if k == "combine":
        return Prim("dispatch", p.unit, p.axis, hist=p.hist)
    raise KeyError(k)


def prim_bytes(g: Graph, tname: str, p: Prim, local_bytes: int) -> float:
    """bytes moved per device by one step, given the bytes a device holds of the tensor *before* the step
    along the other unit dims (`local_bytes` = full-tensor bytes / shards on other dims)."""
    f = g.mesh.size(p.unit)
    N = local_bytes
    k = p.kind
    if k in ("identity", "slice", "embed"):
        return 0.0
    if k in ("all_gather", "reduce_scatter"):
        return (f - 1) / f * N
    if k == "all_reduce":
        return 2 * (f - 1) / f * N
    if k == "local_merge":
        return 3 * (f - 1) / f * N            # (O, m, l) states exchanged
    if k == "all_to_all":
        return (f - 1) / f ** 2 * N
    if k == "permute":
        if {p.dist, p.dist2} == {"block", "zigzag"}:
            return (f - 1) / f * N / 2
        return (f - 1) / f * N
    if k in ("dispatch", "combine"):
        return (f - 1) / f * N / f            # expected: uniform routing moves the same as an all_to_all
    raise KeyError(k)


# ----------------------------------------------------------------------------------------------- N-D
def reshard(g: Graph, src: Layout, dst: Layout, order=None) -> Reshard:
    """derive the reshard between two layouts of the same tensor.  `order`: unit dims in step order
    (default: reductions first, then all-to-all / permute, then gathers; slices last)."""
    assert src.tensor == dst.tensor and src.level == dst.level
    units = order or g.mesh.names
    steps = []
    for u in units:
        steps.append(prim_1d(u, src.state(u), dst.state(u)))
    if order is None:
        rank = {"all_reduce": 0, "reduce_scatter": 0, "local_merge": 0, "combine": 1, "dispatch": 1,
                "all_to_all": 2, "permute": 2, "all_gather": 3, "identity": 4, "slice": 5, "embed": 5}
        steps.sort(key=lambda p: rank[p.kind])
    return Reshard(src.tensor, src, dst, tuple(steps))


def reshard_bytes(g: Graph, rs: Reshard) -> float:
    """total bytes per device over the steps, tracking how much of the tensor a device holds"""
    full = g.nbytes(rs.tensor)
    held = {u: rs.src.state(u) for u in g.mesh.names}
    total = 0.0
    for p in rs.steps:
        local = full
        for u, st in held.items():
            if st.kind == "S" and u != p.unit:
                local //= g.mesh.size(u)
        total += prim_bytes(g, rs.tensor, p, local)
        held[p.unit] = rs.dst.state(p.unit)
    return total


def transpose(g: Graph, rs: Reshard) -> Reshard:
    """the reshard of the gradient: steps transposed in reverse order"""
    return Reshard(rs.tensor, rs.dst, rs.src, tuple(transpose_prim(p) for p in reversed(rs.steps)))


def equivalent(a: Reshard, b: Reshard) -> bool:
    """same multiset of non-identity steps (order-insensitive)"""
    return sorted((p for p in a.steps if p.kind != "identity"), key=repr) == \
        sorted((p for p in b.steps if p.kind != "identity"), key=repr)
