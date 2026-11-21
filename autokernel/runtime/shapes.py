"""Tile shapes of tensors under mesh layouts (used by the search to price transfers)."""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Layout


def routing_meta(g: Graph):
    """(token axis, slot axis, capacity rows per unit) of a routed graph, or None"""
    meta = getattr(g, "meta", None) or {}
    if "cap_rows" not in meta:
        return None
    return meta.get("token_axis", "s"), meta.get("topk_axis", "tk"), int(meta["cap_rows"])


def local_shape(g: Graph, t: str, lay: Layout):
    """shape of one unit's tile.  A routed token axis holds (token, slot) pairs as rows: the token axis
    becomes the capacity row count and the slot axis (if the tensor has one) folds into it."""
    rm = routing_meta(g)
    routed = any(st.kind == "S" and st.dist.kind == "routed" for _, st in lay.per_unit)
    shp = []
    for a in g.tensors[t].axes:
        n = g.axes[a].size
        if routed and rm is not None:
            if a == rm[0]:
                shp.append(rm[2])
                continue
            if a == rm[1]:
                continue
        for u, st in lay.per_unit:
            if st.kind == "S" and (st.axis == a or (g.axes[a].parts and g.axes[a].parts[0] == st.axis)):
                n //= g.mesh.size(u)
        shp.append(n)
    return tuple(shp)


def axis_dim(g: Graph, t: str, axis: str):
    for i, a in enumerate(g.tensors[t].axes):
        if a == axis or (g.axes[a].parts and g.axes[a].parts[0] == axis):
            return i
    raise KeyError((t, axis))
