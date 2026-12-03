"""Coordinate binding for closed vector regions ending in local stores."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autokernel.kernel.kir import DTYPE_BYTES


class _UnsupportedRegion(Exception):
    pass


@dataclass(frozen=True)
class _Partition(Exception):
    axis: str
    split: int


@dataclass(frozen=True)
class PointwiseTile:
    writes: tuple                # (STORE, value step, contiguous) in statement order
    ranges: tuple
    lane: str
    width: int
    steps: tuple                 # LOAD, LAMPORT, CONST or EW, numbered in dataflow order

    @property
    def elements(self):
        return math.prod(hi - lo for _, lo, hi in self.ranges)


def _shift(coord, delta):
    axis, offset = coord
    return axis, offset + delta


def partition_threads(tiles, threads):
    """Allocate each small, disjoint store partition whole warps in the same CTA."""
    counts = tuple(math.ceil(tile.elements / (32 * tile.width)) * 32 for tile in tiles)
    return counts if len(counts) > 1 and sum(counts) <= threads else ()


def store_tiles(program, group, register_words):
    """Describe all writes of a closed group, or leave it to the ordinary statement emitter."""
    defs = {st.out.name: st for st in group if st.out is not None}
    stores = [st for st in group if st.op == "STORE"]
    lamport = [st for st in group if st.op == "LOAD" and st.attr["mover"] == "lamport"]
    if (not stores or any(st.op not in ("LOAD", "CONST", "EW", "STORE")
                          or st.op == "EW" and (st.attr["fn"] == "mask" or
                                               len(st.args) > 1 and not program.kg.numerics_version
                                               and st.attr["fn"] != "concat")
                          or st.op == "STORE" and st.attr["mover"] != "direct"
                          or st.op == "LOAD" and st.attr["mover"] not in ("direct", "lamport")
                          or st.out is not None and st.out.dtype != "fp32" for st in group)):
        return ()
    if lamport and (program.stages or program.split or len(lamport) != 1
                    or any(st.attr["storage"] != stores[0].attr["storage"] for st in stores)):
        return ()
    groups = [stores] if lamport else [(store,) for store in stores]
    kg = program.kg
    out = []
    try:
        for outputs in groups:
            store = outputs[0]
            axes = tuple(store.attr["storage"])
            if not axes:
                return ()
            pending = [{a: (0, program.ext[a]) for a in axes}]
            while pending:
                box = pending.pop()
                try:
                    steps, results = _bind(program, defs, tuple(s.args[0] for s in outputs), box)
                except _Partition as split:
                    if lamport:
                        return ()     # a peer exchange must visit its complete tile exactly once
                    lo, hi = box[split.axis]
                    pending += [dict(box, **{split.axis: (split.split, hi)}),
                                dict(box, **{split.axis: (lo, split.split)})]
                    if len(pending) + len(out) > register_words:
                        return ()
                    continue
                loads = [data for kind, data in steps if kind in ("LOAD", "LAMPORT")]
                dtype = kg.dtypes.get(store.attr["tensor"], "bf16")
                width = max([16 // DTYPE_BYTES[dtype]]
                            + [16 // DTYPE_BYTES[kg.inputs[t].dtype] for t, _ in loads])
                # Prefer the output's physical innermost axis when tied for vector memory operations.
                best = None
                for lane in reversed(axes):
                    lo, hi = box[lane]
                    if lo % width or (hi - lo) % width:
                        continue
                    vector_store = lane == axes[-1] and kg.axes[lane] % width == 0
                    if point := store.attr.get("point"):
                        vector_store &= point[2] % width == 0
                    vector_loads = tuple(_vectorable(kg, name, coords, lane, box[lane][0], width)
                                         for name, coords in loads)
                    value = (sum(vector_loads) + int(vector_store), hi - lo)
                    if best is None or best[0] < value:
                        best = value, lane, vector_store, vector_loads
                if best is None or best[0][0] == 0:
                    # A narrow tile can still keep a complete scalar expression in its thread.
                    _, lane = max((box[a][1] - box[a][0], a) for a in axes)
                    width = 1
                    best = (0, 0), lane, False, (False,) * len(loads)
                if len(steps) * width > register_words:
                    return ()
                _, lane, vector_store, vector_loads = best
                vector_loads = iter(vector_loads)
                emitted = tuple((op, (*data, next(vector_loads))) if op in ("LOAD", "LAMPORT") else (op, data)
                                for op, data in steps)
                ranges = tuple((a, *box[a]) for a in axes if a != lane) + ((lane, *box[lane]),)
                if lamport:
                    exchanges = [data for op, data in emitted if op == "LAMPORT"]
                    if len(exchanges) != 1 or width != 8 or lane != axes[-1]:
                        return ()
                    name, coords, vector = exchanges[0]
                    threads = 128 * int(program.cta.get("consumer_wgs", 1)) if program.cta is not None else 128
                    if (not vector or kg.inputs[name].dtype != "bf16" or tuple(kg.inputs[name].axes) != axes
                            or any(driver != a or offset for a, (driver, _, offset) in zip(axes, coords, strict=True))
                            or math.prod(program.ext[a] for a in axes) > width * threads
                            or len(steps) * width + 8 * 4 > register_words):
                        return ()
                out.append(PointwiseTile(tuple((s, result, vector_store) for s, result in zip(outputs, results, strict=True)),
                                         ranges, lane, width, emitted))
    except _UnsupportedRegion:
        return ()
    return tuple(out)


def _vectorable(kg, tensor, coords, lane, first, width):
    sizes = [kg.axes[a] for a in kg.inputs[tensor].axes]
    if len(coords) != len(sizes) or not coords or sizes[-1] % width:
        return False
    return (coords[-1][0] == lane and (coords[-1][-1] + first) % width == 0
            and all(driver != lane for driver, _, _ in coords[:-1]))


def _bind(program, defs, roots, box):
    kg = program.kg
    steps, interned = [], {}

    def step(kind, data):
        item = kind, data
        if item not in interned:
            interned[item] = len(steps)
            steps.append(item)
        return interned[item]

    def visit(value, coords):
        st = defs.get(value.name)
        if st is None or not set(value.axes) <= coords.keys() or value.dtype != "fp32":
            raise _UnsupportedRegion
        if st.op == "LOAD":
            axes = st.attr["axes"]
            storage = st.attr.get("storage", axes)
            mapped = []
            for axis, position in zip(axes, storage, strict=True):
                driver, offset = coords[axis]
                # An independently tiled axis must keep its original CTA-relative coordinate.
                if program.ext[axis] != kg.axes[axis] and driver != axis:
                    raise _UnsupportedRegion
                origin = axis if program.ext[axis] != kg.axes[axis] else None
                if axis == st.attr.get("part"):
                    offset += st.attr["offset"]
                lo, hi = box[driver] if driver is not None else (0, 1)
                if lo + offset < 0 or hi + offset > kg.axes[position]:
                    raise _UnsupportedRegion
                mapped.append((driver, origin, offset))
            tensor = st.attr["tensor"]
            if tuple(kg.axes[a] for a in storage) != tuple(kg.axes[a] for a in kg.inputs[tensor].axes):
                raise _UnsupportedRegion
            return step("LAMPORT" if st.attr["mover"] == "lamport" else "LOAD", (tensor, tuple(mapped)))
        if st.op == "CONST":
            return step("CONST", st.attr["value"])
        fn = st.attr["fn"]
        if fn == "restrict":
            axis, part = st.attr["axis"], st.attr["part"]
            if program.ext[axis] != kg.axes[axis] or (part is not None and program.ext[part] != kg.axes[part]):
                raise _UnsupportedRegion
            coord = (None, 0) if part is None else coords[part]
            return visit(st.args[0], dict(coords, **{axis: _shift(coord, st.attr["offset"])}))
        if fn == "concat":
            axis = st.attr["axis"]
            if program.ext[axis] != kg.axes[axis]:
                raise _UnsupportedRegion
            driver, offset = coords[axis]
            lo, hi = box[driver] if driver is not None else (0, 1)
            start = 0
            for part, arg in zip(st.attr["parts"], st.args, strict=True):
                end = start + kg.axes[part]
                if start <= lo + offset < end:
                    if hi + offset > end:
                        raise _Partition(driver, end - offset)
                    return visit(arg, dict(coords, **{part: (driver, offset-start)}))
                start = end
            raise _UnsupportedRegion
        args = tuple(visit(arg, coords) for arg in st.args)
        return step("EW", (fn, args))

    coords = {a: (a, 0) for a in box}
    results = tuple(visit(root, coords) for root in roots)
    return tuple(steps), results
