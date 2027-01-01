"""Physical tensor tiles shared by lowering and allocation accounting."""
from __future__ import annotations

import math

from autokernel.mesh.ir import Graph, Illegal, Layout, Tiling, layout_of


def routing_meta(g: Graph):
    meta = getattr(g, "meta", None) or {}
    if "cap_rows" not in meta:
        return None
    return meta.get("token_axis", "s"), meta.get("topk_axis", "tk"), int(meta["cap_rows"])


def _routed_pair_rows(g, op):
    """Can the stored expression run on independently packed token/slot rows?"""
    from autokernel.kernel.expr import Concat, Mask, Reduce, Restrict, Tensor, walk
    from autokernel.mesh.semantics import _leaf_axes

    routing = routing_meta(g)
    if routing is None or not op.roots:
        return False
    pair = routing[:2]
    rows = set(pair)
    if any(g.tensors[t].axes[:2] != pair or _leaf_axes(g, t, op)[:2] != pair for t in op.outputs):
        return False
    for node in walk(op.roots.values()):
        if isinstance(node, Tensor):
            tensor = g.tensors.get(node.name)
            if tensor is None:
                return False
            if tensor.dtype.startswith("int") and not rows.intersection(node.axes + tensor.axes):
                continue
            if node.axes[:2] != pair or tensor.axes[:2] != pair:
                return False
        elif isinstance(node, Reduce) and node.axis in rows:
            return False
        elif isinstance(node, Mask) and rows.intersection((node.row_axis, node.col_axis)):
            return False
        elif isinstance(node, Concat) and rows.intersection((node.axis, *(a for a, _ in node.parts))):
            return False
        elif isinstance(node, Restrict) and rows.intersection((node.axis, node.part)):
            return False
    return True


def tile_shape(g: Graph, layout: Layout | Tiling, tensor: str | None = None, expected: bool = False) -> tuple[int, ...]:
    """Storage dimensions of one rank's tile. Routed rows use the declared allocation capacity (expected: the expected
    rows per rank instead, for traffic prices).

    A tiling projects its input/output port first; a layout already includes serial-step and merge-site choices.
    Composite dimensions remain flattened in storage and may be sharded along their leading leaf only.
    This is the one local-size rule (PLAN_redesign 3.2): tile_bytes, leaf_tile_shape and axis_extent derive from it.
    """
    if isinstance(layout, Tiling):
        op = g.op_by_name(layout.op)
        if tensor not in op.inputs + op.outputs:
            raise Illegal(f"{op.name}: {tensor} is not an input or output")
        layout = layout_of(g, tensor, layout, "in" if tensor in op.inputs else "out")
    tensor = tensor or layout.tensor
    if layout.tensor != tensor:
        raise Illegal(f"{tensor}: layout belongs to {layout.tensor}")
    rm = routing_meta(g)
    shards = [(u, st) for u, st in layout.per_unit if st.kind == "S"]
    routed = any(st.dist.kind == "routed" for _, st in shards) and not expected
    if routed and rm is None:
        raise Illegal(f"{tensor}: routed tile has no capacity")
    for _, st in shards:
        if not g.tensor_axis_containing(tensor, st.axis)[1]:
            raise Illegal(f"{tensor}: shard axis {st.axis} is not a leading storage axis")
    shape = []
    for axis in g.tensors[tensor].axes:
        if routed and axis == rm[1]:
            continue
        if routed and axis == rm[0]:
            shape.append(rm[2])
            continue
        factor = math.prod(g.mesh.size(u) for u, st in shards if g.tensor_axis_containing(tensor, st.axis)[0] == axis)
        n = g.axes[axis].size
        if n % factor and not expected:
            raise Illegal(f"{tensor}: axis {axis} ({n}) is not divisible by {factor}")
        shape.append(n // factor)
    return tuple(shape)


def tile_bytes(g: Graph, layout: Layout, expected: bool = False) -> int:
    """bytes of one rank's tile (expected: routed rows at their expected count -- the traffic a transfer moves)"""
    return math.prod(tile_shape(g, layout, expected=expected)) * g.tensors[layout.tensor].esize


def leaf_tile_shape(g: Graph, layout: Layout) -> tuple[int, ...]:
    """one rank's extent per leaf axis (composite axes as their parts; a composite shard splits its leading part)"""
    stored = dict(zip(g.tensors[layout.tensor].axes, tile_shape(g, layout)))
    out = []
    for axis in g.tensors[layout.tensor].axes:
        parts = g.axes[axis].parts or (axis,)
        rest = math.prod(g.axes[p].size for p in parts[1:])
        out.append(stored[axis] // rest)
        out.extend(g.axes[p].size for p in parts[1:])
    return tuple(out)


def axis_extent(g: Graph, op, tiling: Tiling, axis: str) -> int:
    """an op's local extent of one iteration axis under its mesh tiling (routed token / slot pairs flattened into the
    routed row capacity)"""
    if any(d.kind == "routed" for _, _, d in tiling.map):
        routing = routing_meta(g)
        if routing is not None:
            tok, slot, rows = routing
            if any(a == tok and d.kind == "routed" for _, a, d in tiling.map) and axis in (tok, slot):
                return rows if axis == tok else 1
    n = g.axes[axis].size
    factor = math.prod(g.mesh.size(u) for u, a, _ in tiling.map if a == axis)
    if n % factor:
        raise Illegal(f"{op.name}: axis {axis} ({n}) is not divisible by {factor}")
    return n // factor


def axis_dim(g: Graph, tensor: str, axis: str):
    storage, leading = g.tensor_axis_containing(tensor, axis)
    if leading:
        return g.tensors[tensor].axes.index(storage)
    raise KeyError((tensor, axis))


def dense_strides(shape):
    stride, result = 1, []
    for size in reversed(shape):
        result.append(stride)
        stride *= max(1, size)
    return tuple(reversed(result))


def accepts_storage(shape, strides, contract):
    """The generated adapters' physical input contracts, without allocating or evaluating tensor data."""
    dense = all(n == 1 or s == d for n, s, d in zip(shape, strides, dense_strides(shape)))
    if contract[0] == "dense":
        return dense
    if contract[0] == "rows":
        # (a row-group contract, declared by no generator since the skinny skeleton retired): one leading dimension
        # preserved between the row and column groups
        nrow = contract[1]
        if len(shape) <= 1 or len(shape) <= nrow:
            return dense
        return strides[-1] == 1 and all(strides[i] == strides[i + 1] * shape[i + 1]
                                       for i in range(len(shape) - 1) if i != nrow - 1)
    if contract[0] != "view":
        raise ValueError(f"unknown input storage contract {contract}")
    target = contract[1]
    if math.prod(shape) != math.prod(target) or (strides and strides[-1] != 1):
        return False
    if dense or tuple(shape) == tuple(target):
        return True
    # A reshape may split or join contiguous chunks, but cannot join dimensions across a stride gap.
    old = [(n, s) for n, s in zip(shape, strides) if n != 1]
    new = [n for n in target if n != 1]
    j = len(new) - 1
    chunk, base = 1, old[-1][1]
    for i in range(len(old) - 1, -1, -1):
        chunk *= old[i][0]
        if i and old[i - 1][1] == base * chunk:
            continue
        size = 1
        while j >= 0 and size < chunk:
            size *= new[j]
            j -= 1
        if size != chunk:
            return False
        if i:
            chunk, base = 1, old[i - 1][1]
    return j == -1


def sliced_graph(g, x, n):
    """the graph with axis x of size n (a composite x: its leading part shrinks; every composite axis recomputed) -- the
    reference evaluates a slice's ops on it (runtime/lib reshapes operands by the graph's axis sizes)"""
    import copy
    import dataclasses
    import math
    g2 = copy.copy(g)
    g2.__dict__ = {k: v for k, v in g.__dict__.items() if not k.endswith("_memo")}
    g2.axes = dict(g.axes)
    ax = g.axes[x]
    if ax.parts:
        lead, unit = ax.parts[0], ax.size // g.axes[ax.parts[0]].size
        g2.axes[lead] = dataclasses.replace(g.axes[lead], size=n // unit)
    else:
        g2.axes[x] = dataclasses.replace(ax, size=n)
    for a, v in list(g2.axes.items()):                  # (insertion order: a composite after its parts)
        if v.parts:
            g2.axes[a] = dataclasses.replace(v, size=math.prod(g2.axes[q].size for q in v.parts))
    return g2
