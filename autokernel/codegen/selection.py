"""CPU instruction selection for KProg. Tile names describe emitted code, not op families."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autokernel.codegen.mma_sync import match as match_mma_sync
from autokernel.codegen.pointwise import store_tiles
from autokernel.codegen.fragment import match as match_fragment
from autokernel.codegen.softmax import match as match_softmax
from autokernel.codegen.softmax import with_tma as with_softmax_tma
from autokernel.codegen.wgmma import match as match_wgmma
from autokernel.codegen.wgmma import match_indexed, with_tma_store
from autokernel.kernel.kir import DTYPE_BYTES, SMEM_BYTES
from autokernel.kernel.tir import TVal
from autokernel.mesh.ir import Unsupported

INLINE_MOVERS = ("direct", "peer")         # LOAD movers a vector region reads in its lane loop
HOIST_VECTORS = 32                          # 16-byte vectors one thread may hold in flight in a hoisted vector loop
CARRY_FLOATS = 64                           # fp32 lanes one thread may keep in registers between vector regions
REG_WORDS = 168                             # 32-bit registers per thread a region chain may hold in data: a hoisted region's
                                            # raw 16-byte loads plus the values and raw loads kept for later regions
                                            # (the rest of the 255 holds addresses and temporaries; above it ptxas spills)
REUSE_ROWS = 8                              # rows of a row reduction unrolled to read an earlier region's raw loads


def hoist_trips(lanes, threads, width, chunks):
    """steps per thread of a vector loop over `lanes` elements whose loads are all issued before the first is
    consumed (0: the loop loads step by step); chunks: 16-byte loads per step"""
    step = threads * width
    trips = lanes // step if lanes % step == 0 else 0
    return trips if trips >= 1 and trips * max(1, chunks) <= HOIST_VECTORS else 0


@dataclass(frozen=True)
class Selection:
    tiles: tuple                   # one tile choice per KProg.all_stmts() entry
    groups: tuple                  # [start, end) statement ranges emitted as one vector region
    registers: tuple               # values covered by vector or MMA register regions
    loads: tuple                   # LOAD statement indices consumed directly by one vector region
    threads: int
    offsets: dict                  # value name -> 4-byte-word offset in the shared arena
    shapes: dict                   # value name -> named-axis tile extents
    arena_words: int
    scratch: int                   # tile scratch bytes before the field scale arrays
    smem: int
    ws_floats: int
    contractions: tuple = ()       # selected T1/T2 whole stages, operand rings and register accumulators
    fragments: tuple = ()          # MMA result and consecutive T3 statements over its register layout
    carried: tuple = ()            # (value, steps, width): a vector region's value read by later regions in registers
    widths: tuple = ()             # (flat index of a vector region's first statement, its lane width) when not the default
    reuse: tuple = ()              # (load, earlier load, steps, width): a vector region's load of the elements an
                                   # earlier region loaded, read from that region's raw 16-byte registers
    aliases: tuple = ()            # (load, earlier load, ((axis, its name in the earlier load), ...)): a materialized load
                                   # of the elements an earlier materialized load holds, read from it (not issued)


def region_domain(group):
    return max((st.out for st in group if st.op == "EW"), key=lambda value: len(value.axes))


def vector_width(group, kg, loads):
    lane = region_domain(group).axes[-1]
    return max([4] + [16 // DTYPE_BYTES[kg.inputs[loads[a.name].attr["tensor"]].dtype]
                      for st in group for a in st.args if a.name in loads and lane in a.axes])


def _load_aliases(program, flat, loads):
    """Materialized LOAD statements of elements an earlier materialized LOAD of the same statement list already holds:
    the same tensor, mover and storage, the axes renamed one-to-one between whole tile axes of equal extent (a
    reduction's bound copy of an axis and the axis).  Such a load reads the earlier value instead of memory -- one
    physical read per element, which a Lamport slot requires.  Returns {load: (earlier TVal, {axis: earlier axis})}."""
    kg = program.kg
    inline = {flat[i].out.name for i in loads}
    out = {}

    def whole(a):
        return program.ext.get(a) == kg.axes.get(a)

    def visit(stmts):
        seen = []
        for st in stmts:
            if st.op == "LOOP":
                s = st.attr["stage"]
                for part in (s.pre, s.body, s.post):
                    visit(part)
                continue
            if st.op != "LOAD" or st.out.name in inline:
                continue
            for first in seen:
                a, b = tuple(first.attr["axes"]), tuple(st.attr["axes"])
                if (first.attr["tensor"] != st.attr["tensor"] or first.attr.get("mover") != st.attr.get("mover")
                        or first.attr.get("part") != st.attr.get("part") or first.attr.get("offset", 0) != st.attr.get("offset", 0)
                        or first.attr.get("storage") != st.attr.get("storage") or len(a) != len(b)):
                    continue
                rename = {y: x for x, y in zip(a, b) if x != y}
                if all(whole(x) and whole(y) and kg.axes[x] == kg.axes[y] for y, x in rename.items()):
                    out[st.out.name] = (first.out, rename)
                    break
            else:
                seen.append(st)
    for s in program.stages:
        for part in (s.pre, s.body, s.post):
            visit(part)
    visit(program.epi)
    return out


def _carry(program, flat, index, groups, loads, shapes, threads):
    """Register placement between vector regions (PLAN_redesign 5.2, value placement): a value one plain vector region
    computes and only later plain regions of the same statement list read -- over the same axes and extents -- stays
    in the producing threads' registers when every region of the chain walks the tile with the same lane width and
    the same unrolled steps (each thread then holds the same elements in every region).  Returns
    ({value: (steps, width)}, {flat index of a region: width}).  The rest of a region's values keep their placement."""
    kg = program.kg
    inline = {flat[i].out.name: flat[i] for i in loads}
    dtypes = {name: kg.inputs[st.attr["tensor"]].dtype for name, st in inline.items()}
    block = {}

    def walk(stmts):
        for st in stmts:
            block[id(st)] = id(stmts)
            if st.op == "LOOP":
                s = st.attr["stage"]
                walk(s.pre)
                walk(s.body)
                walk(s.post)
    for s in program.stages:
        walk(s.pre)
        walk(s.body)
        walk(s.post)
    walk(program.epi)
    plain = [g for g in groups if g[0].op == "EW" and g[-1].op != "RED"]
    owner = {id(st): k for k, g in enumerate(plain) for st in g}
    users = {}
    for st in flat:
        names = [a.name for a in st.args]
        if st.op == "FOLD":
            names += [st.out.name, *st.attr.get("coupled", ())] + ([st.attr["norm"]] if st.attr.get("norm") else [])
        for name in names:
            users.setdefault(name, []).append(st)

    def axes_of(g):
        return region_domain(g).axes

    def default_width(g):
        lane = axes_of(g)[-1]
        return max([4] + [16 // DTYPE_BYTES[dtypes[a.name]] for st in g for a in st.args
                          if a.name in inline and lane in a.axes])

    def chunks(g, width, skip=()):
        lane = axes_of(g)[-1]
        produced = {st.out.name for st in g if st.op == "EW"}
        args = {a.name: a for st in g if st.op == "EW" for a in st.args if a.name not in produced}
        return sum(width // (16 // DTYPE_BYTES[dtypes[a.name]]) for a in args.values()
                   if a.name in inline and a.name not in skip and lane in a.axes)

    component = list(range(len(plain)))

    def find(k):
        while component[k] != k:
            component[k] = component[component[k]]
            k = component[k]
        return k
    carried = {}                                     # value -> producing region
    for k, g in enumerate(plain):
        axes = axes_of(g)
        domain = region_domain(g)
        extents = shapes.get(domain.name)
        for st in g:
            if st.op != "EW" or st.out.axes != axes or extents is None:
                continue
            outside = [u for u in users.get(st.out.name, ()) if owner.get(id(u)) != k]
            if not outside or any(u.op != "EW" or id(u) not in owner for u in outside):
                continue
            readers = {owner[id(u)] for u in outside}
            if any(block[id(plain[c][0])] != block[id(g[0])] or index[id(plain[c][0])] < index[id(g[0])]
                   or axes_of(plain[c]) != axes or shapes[region_domain(plain[c]).name] != extents
                   for c in readers):
                continue
            # tentatively join the chain; its width is the widest default width of its regions
            trial = list(component)
            for c in readers:
                ra, rb = find(c), find(k)
                component[ra] = rb
            members = [j for j in range(len(plain)) if find(j) == find(k)]
            width = max(default_width(plain[j]) for j in members)
            lanes = math.prod(extents.values())
            steps = {hoist_trips(lanes, threads, width, chunks(plain[j], width)) for j in members}
            held = sum(lanes // threads for name, p in list(carried.items()) + [(st.out.name, k)] if find(p) == find(k))
            raw = max(4 * next(iter(steps)) * chunks(plain[j], width) for j in members) if len(steps) == 1 else 0
            if len(steps) != 1 or 0 in steps or held > CARRY_FLOATS or held + raw > REG_WORDS:
                component[:] = trial
                continue
            carried[st.out.name] = k
    out, widths = {}, {}
    for name, k in carried.items():
        members = [j for j in range(len(plain)) if find(j) == find(k)]
        width = max(default_width(plain[j]) for j in members)
        lanes = math.prod(shapes[name].values())
        out[name] = (hoist_trips(lanes, threads, width, chunks(plain[k], width)), width)
        for j in members:
            if width != default_width(plain[j]):
                widths[index[id(plain[j][0])]] = width

    # A vector region whose lane loop loads exactly the elements an earlier region of the same statement list loaded
    # (the same tensor and storage; a row reduction's bound copy of an axis renamed one-to-one to the whole axis of
    # equal extent) reads that region's raw 16-byte loads instead.  Both regions walk the elements with the same
    # threads, width and steps: a plain region's unrolled step `it` covers all its rows, a row reduction's step
    # `row * steps_per_row + it` (its row loop unrolled), and each thread then holds the same elements in both.
    def width_of(g):
        return widths.get(index[id(g[0])]) or default_width(g)

    def same_elements(a, b, rename):
        if a.attr["tensor"] != b.attr["tensor"] or a.attr.get("mover", "direct") != "direct" or \
                b.attr.get("mover", "direct") != "direct" or a.attr.get("part") != b.attr.get("part") or \
                a.attr.get("offset", 0) != b.attr.get("offset", 0):
            return False
        return tuple(rename.get(x, x) for x in a.attr["axes"]) == tuple(b.attr["axes"])

    def region_loads(g):
        """the inline LOAD statements a region's lane loop reads"""
        names = {a.name for s0 in g if s0.op == "EW" for a in s0.args if a.name in inline}
        return [inline[n] for n in sorted(names)]

    def walk_of(g, skip=()):
        """(element axes in walk order, rows, lane extent, width, steps over all rows, raw words it hoists) of a vector
        region, or None when it does not walk its elements in unrolled steps"""
        if g[-1].op == "RED":
            red = g[-1]
            x, o, along = red.args[0], red.out, red.attr["along"]
            ews = [s0 for s0 in g[:-1] if s0.op == "EW"]
            if x.axes[-1] != along or x.axes[:-1] != o.axes or not ews:
                return None
            rows = math.prod(shapes[o.name].values()) if o.axes else 1
            n_lane = shapes[x.name][along]
            width = max([4] + [16 // DTYPE_BYTES[dtypes[s0.out.name]] for s0 in region_loads(g) if along in s0.out.axes])
            c = chunks(g[:-1], width, skip)
            per_row = hoist_trips(n_lane, threads, width, c)
            if not per_row or rows > REUSE_ROWS:
                return None
            return tuple(x.axes), rows, n_lane, width, rows * per_row, 4 * per_row * c
        axes = axes_of(g)
        width = width_of(g)
        domain = shapes[region_domain(g).name]
        lanes = math.prod(domain[a] for a in axes)
        c = chunks(g, width, skip)
        steps = hoist_trips(lanes, threads, width, c)
        if not steps:
            return None
        return tuple(axes), lanes // domain[axes[-1]], domain[axes[-1]], width, steps, 4 * steps * c

    held = sum(steps * width for steps, width in out.values())       # fp32 words per thread already carried
    reuse, sources = {}, {}
    vector = [g for g in groups if g[0].op == "EW"]
    for c in vector:
        for st in region_loads(c):
            mine = walk_of(c, skip={st.out.name})
            if mine is None or mine[0][-1] not in st.out.axes:
                continue
            axes_c, rows, n_lane, width, steps, _ = mine
            for g in vector:
                if g is c or block[id(g[0])] != block[id(c[0])] or index[id(g[0])] > index[id(c[0])]:
                    continue
                theirs = walk_of(g)
                if theirs is None:
                    continue
                axes_g, rows_g, n_lane_g, width_g, steps_g, raw = theirs
                if (len(axes_g) != len(axes_c) or axes_g[:-1] != axes_c[:-1] or (rows_g, n_lane_g, width_g, steps_g)
                        != (rows, n_lane, width, steps)):
                    continue
                lane_c, lane_g = axes_c[-1], axes_g[-1]
                if any(program.ext.get(a) != kg.axes.get(a) for a in {lane_c, lane_g}):
                    continue                     # whole axes only: a bound copy and its axis cover the same elements
                source = next((s0 for s0 in region_loads(g) if same_elements(st, s0, {lane_c: lane_g})), None)
                if source is None or source.out.name in reuse:
                    continue
                words = 0 if source.out.name in sources else steps * width * DTYPE_BYTES[dtypes[source.out.name]] // 4
                if held + words + raw > REG_WORDS:
                    continue
                held += words
                sources[source.out.name] = (steps, width)
                reuse[st.out.name] = (source.out.name, steps, width)
                break
    return out, widths, reuse


def _stages(program):
    def visit(stage):
        yield stage
        for statement in stage.body:
            if statement.op == "LOOP":
                yield from visit(statement.attr["stage"])
    for stage in program.stages:
        yield from visit(stage)


def _last_use(program, groups):
    seq = 0
    defs, uses, loops, positions = {}, {}, [], {}

    def statements(stmts):
        nonlocal seq
        for st in stmts:
            seq += 1
            positions[id(st)] = seq
            if st.out is not None and st.op != "FOLD":
                defs.setdefault(st.out.name, seq)
            for arg in st.args:
                uses.setdefault(arg.name, []).append(seq)
            if st.op == "FOLD":
                uses.setdefault(st.out.name, []).append(seq)
                for name in st.attr.get("coupled", ()):
                    uses.setdefault(name, []).append(seq)
                if st.attr.get("norm"):
                    uses.setdefault(st.attr["norm"], []).append(seq)
            if st.op == "LOOP":
                stage(st.attr["stage"])

    def stage(s):
        nonlocal seq
        seq += 1
        for f in s.fields:
            defs.setdefault(f.name, seq)
        statements(s.pre)
        start = seq
        statements(s.body)
        loops.append((start, seq))
        statements(s.post)

    for s in program.stages:
        stage(s)
        seq += 1
    statements(program.epi)
    last = {}
    for name, us in uses.items():
        d, end = defs.get(name, 0), max(us)
        for a, b in loops:
            if any(a <= u <= b for u in us) and not a <= d <= b:
                end = max(end, b)
        last[name] = end
    for s in _stages(program):
        for f in s.fields:
            last[f.name] = math.inf
    for group in groups:
        end = positions[id(group[-1])]
        for st in group:
            for arg in st.args:
                last[arg.name] = max(last.get(arg.name, 0), end)
    return last


def select(program):
    if program.cluster_m not in (1, 2):
        raise Unsupported(f"unsupported M cluster size {program.cluster_m}")
    flat = list(program.all_stmts())
    index = {id(st): i for i, st in enumerate(flat)}
    if program.indexed is not None:
        indexed = match_indexed(program, index)
        if indexed is None:
            raise Unsupported("indexed axes need a T1 contraction and a matching row store")
        return _allocate(program, flat, index, {}, ["T0"] * len(flat), (), (), (), (indexed,), (), 384)
    if program.merge_site == "kernel":
        if (not program.split or len(program.stages) != 1 or program.stages[0].axis != program.split[0]
                or not program.stages[0].fields):
            raise Unsupported("a separate merge requires one split contract stage")
        for s in _stages(program):
            partial = s.pre + s.body + (s.post if s is not program.stages[0] else [])
            if any(st.op in ("STORE", "SIGNAL") for st in partial):
                raise Unsupported("a split partial stage cannot publish outputs before a separate merge")
        if any(st.op == "LOAD" and st.attr.get("mover") == "lamport" for st in flat):
            raise Unsupported("a separate merge cannot share a Lamport launch epoch")
    elif program.merge_site != "last_arriver":
        raise Unsupported(f"unknown split merge site {program.merge_site}")
    tiles = []
    for statement in flat:
        if statement.op not in {"CONST", "WAIT", "LOAD", "EW", "RED", "MMA", "FOLD", "LOOP", "STORE", "SIGNAL"}:
            raise Unsupported(f"no instruction tile for {statement.op}")
        tiles.append("T0")
    shapes, blocks = {}, {}
    lamport_reads = set()
    sizes = program.kg.axes
    visits = {a: sizes[a] // t for a, t in program.grid}
    if program.split:
        axis, parts = program.split
        visits[axis] = parts

    def collect(stmts, ext, visits):
        for position, st in enumerate(stmts):
            blocks[id(st)] = (stmts, position)
            if st.out is not None and st.op not in ("CONST", "FOLD"):
                shapes.setdefault(st.out.name, {a: ext[a] for a in st.out.axes})
            if st.op == "LOOP":
                collect_stage(st.attr["stage"], ext, visits)
            if st.op in ("LOAD", "STORE"):
                name = st.attr["tensor"]
                load = st.op == "LOAD"
                value = st.out if load else st.args[0]
                boundary = program.kg.inputs[name] if load else None
                axes = tuple(st.attr.get("axes", boundary.axes if load else value.axes))
                storage = tuple(st.attr.get("storage", axes))
                if len(axes) != len(value.axes) or set(axes) != set(value.axes):
                    raise Unsupported(f"{name}: {st.op} axes {axes} do not cover value axes {value.axes}")
                if not load and (len(storage) != len(axes) or set(storage) != set(axes)):
                    raise Unsupported(f"{name}: STORE storage axes {storage} differ from its write axes {axes}")
                if load and tuple(sizes[a] for a in storage) != tuple(sizes[a] for a in boundary.axes):
                    raise Unsupported(f"{name}: read view {storage} does not match boundary storage {boundary.axes}")
                part, offset = st.attr.get("part"), st.attr.get("offset", 0)
                mover = st.attr.get("mover", "direct")
                if load:
                    if len(storage) != len(axes) or any(
                        (not 0 <= offset <= sizes[b] - sizes[a]) if a == part else sizes[a] != sizes[b]
                        for a, b in zip(axes, storage)
                    ):
                        raise Unsupported(f"{name}: read axes {axes} do not fit in storage {storage}")
                    if part is not None:
                        if part not in axes or mover not in ("direct", "staged", "peer"):
                            raise Unsupported(f"{name}: {mover} cannot read this storage slice")
                dtype = boundary.dtype if load else program.kg.dtypes.get(name, "bf16")
                width = 16 // DTYPE_BYTES[dtype]
                if load and mover == "lamport":
                    if (visits is None or dtype != "bf16"
                            or any(n > 1 and a not in axes for a, n in visits.items())
                            or any(ext[a] * visits.get(a, 1) != sizes[a] for a in axes)):
                        raise Unsupported(f"{name}: Lamport slots require one BF16 load per stored element in fixed launch units")
                    lamport_reads.add(name)       # (one physical read: checked after load aliasing, _allocate)
                multicast = mover == ("mc_reduce" if load else "mc_store")
                vector_axis = (axes if load else storage)[-1] if storage else None
                if load:
                    # A peer vector stays within one ownership row.
                    # (a Lamport read moves 16-byte vectors too: general.Emitter.lamport_vectors)
                    vector_mover = mover in ("direct", "staged", "lamport", "peer_sum") or (mover == "peer" and len(axes) > 1)
                else:
                    vector_mover = mover in ("direct", "progress")
                    if "point" in st.attr:
                        vector_mover = vector_mover and st.attr["point"][2] % width == 0
                if (vector_axis is not None and value.axes[-1] == vector_axis
                        and (dtype == "bf16" and set(storage) == set(axes) if multicast else vector_mover)
                        and ext[vector_axis] % width == 0 and sizes[storage[-1]] % width == 0
                        and (part != vector_axis or offset % width == 0)
                        and all(shapes[value.name][a] == ext[a] for a in axes)):
                    tiles[index[id(st)]] = "T4"
                elif multicast:
                    raise Unsupported(f"{name}: multicast requires aligned, contiguous BF16 vectors")
            if st.op == "EW" and st.out.dtype == "fp32" and st.out.axes and st.attr["fn"] not in ("concat", "restrict"):
                lane = st.out.axes[-1]
                if shapes[st.out.name][lane] % 4 == 0 and all(
                        a.dtype == "fp32" and (lane not in a.axes or a.axes[-1] == lane) for a in st.args):
                    tiles[index[id(st)]] = "T4"
            if st.op == "RED":
                x, o, along = st.args[0], st.out, st.attr["along"]
                inner = x.axes[-1]
                if (x.dtype == o.dtype == "fp32" and tuple(a for a in x.axes if a != along) == o.axes
                        and shapes[x.name][inner] % (4 if inner == along else 2) == 0):
                    tiles[index[id(st)]] = "T4"

    def collect_stage(s, ext, visits, merge=False):
        for f in s.fields:
            shapes.setdefault(f.name, {a: ext[a] for a in f.axes})
        collect(s.pre, ext, visits)
        loop_visits = None if visits is None else dict(
            visits, **{s.axis: visits.get(s.axis, 1) * math.ceil(s.extent / s.tile)})
        collect(s.body, dict(ext, **{s.axis: s.tile}), loop_visits)
        collect(s.post, ext, None if merge else visits)

    for s in program.stages:
        merge = program.split is not None and s.axis == program.split[0]
        collect_stage(s, program.ext, visits, merge)
        if merge:
            visits = None  # the last-arriver's unit can differ across ranks after the split
    collect(program.epi, program.ext, visits)
    uses = {}
    for st in flat:
        names = [a.name for a in st.args]
        if st.op == "FOLD":
            names += [st.out.name, *st.attr.get("coupled", ())]
            if st.attr.get("norm"):
                names.append(st.attr["norm"])
        for name in names:
            uses.setdefault(name, set()).add(id(st))
    groups = []

    def inline_load(st):
        """a T4 LOAD a vector region can read in its lane loop (codegen/general.py vector_values)"""
        return (st.op == "LOAD" and tiles[index[id(st)]] == "T4" and st.out.dtype == "fp32"
                and st.attr.get("mover", "direct") in INLINE_MOVERS)

    def regions(stmts):
        i = 0
        while i < len(stmts):
            st = stmts[i]
            if st.op == "LOOP":
                s = st.attr["stage"]
                regions(s.body)
                regions(s.post)
            if st.op != "EW" or tiles[index[id(st)]] != "T4":
                i += 1
                continue
            # the region: same-shape T4 EW statements, with the inline loads between them (read in the lane loop),
            # ending in a row RED or in vector STOREs of its values (written from registers)
            j, end = i + 1, i + 1
            while j < len(stmts):
                nxt = stmts[j]
                if nxt.op == "EW" and tiles[index[id(nxt)]] == "T4" and nxt.out.axes == st.out.axes:
                    j = end = j + 1
                elif inline_load(nxt):
                    j += 1
                else:
                    break
            members = stmts[i:end]
            ids = {id(x) for x in members}
            cut = next((k for k, x in enumerate(members) if x.op == "LOAD" and not uses.get(x.out.name, set()) <= ids), None)
            if cut is not None:                  # a load also read after the region is materialized before it
                members = members[:cut]
                while members[-1].op == "LOAD":
                    members.pop()
            end = i + len(members)
            produced = {x.out.name for x in members if x.op == "EW"}
            if (end < len(stmts) and stmts[end].op == "RED" and tiles[index[id(stmts[end])]] == "T4"
                    and stmts[end].args[0].axes == st.out.axes
                    and stmts[end].attr["along"] == st.out.axes[-1]
                    and stmts[end].args[0].name in produced):
                end += 1
            else:
                while (end < len(stmts) and stmts[end].op == "STORE" and tiles[index[id(stmts[end])]] == "T4"
                       and stmts[end].attr.get("mover", "direct") == "direct"
                       and stmts[end].args[0].name in produced
                       and tuple(stmts[end].attr.get("storage", stmts[end].args[0].axes))[-1] == st.out.axes[-1]):
                    end += 1
            groups.append(tuple(stmts[i:end]))
            i = end

    for s in program.stages:
        regions(s.body)
        regions(s.post)
    epilogue = program.epi
    start = len(epilogue)
    while start and epilogue[start - 1].op in ("LOAD", "CONST", "EW", "STORE"):
        start -= 1
    tail = tuple(epilogue[start:])
    # The earlier parts retain their own storage and synchronization. A local,
    # closed tail may consume their materialized results and write its outputs.
    if (tail and tail[0].op in ("LOAD", "CONST") and any(st.op == "EW" for st in tail)
            and program.cluster_m == 1 and not program.indexed and not program.stages
            and store_tiles(program, tail, REG_WORDS)):
        regions(epilogue[:start])
        groups.append(tail)
    else:
        regions(epilogue)
        if (program.kg.numerics_version and groups and epilogue
                and groups[-1][-1] is epilogue[-1] and epilogue[-1].op == "STORE"):
            group = groups[-1]
            domain = region_domain(group).axes
            claimed = {id(st) for other in groups[:-1] for st in other}
            _, first = blocks[id(group[0])]
            start = first
            while start:
                st = epilogue[start - 1]
                if id(st) in claimed or (st.op != "CONST" and
                        (st.op != "EW" or st.out.dtype != "fp32" or st.attr["fn"] in ("mask", "concat", "restrict")
                         or not set(st.out.axes) <= set(domain[:-1]))):
                    break
                start -= 1
            while start < first and epilogue[start].op == "CONST":
                start += 1
            full = tuple(epilogue[start:])
            ids = {id(st) for st in full}
            if (start < first and first - start <= CARRY_FLOATS
                    and all(uses.get(st.out.name, set()) <= ids for st in epilogue[start:first])):
                groups[-1] = full
    threads = 128 * int(program.cta.get("consumer_wgs", 1)) if program.cta is not None else 128
    pattern = program.cta.get("pattern", "coop") if program.cta is not None else "coop"

    # A stage's pipeline is the deepest operand ring the plan asks for: every ring-carrying cover is tried at that
    # depth, then with shallower rings (down to double buffering), before the next alternative -- a ring that does
    # not fit in shared memory never by itself drops a contraction to the scalar T0 fallback.
    caps = range(max([2] + [s.pipeline for s in _stages(program)]), 1, -1)

    def whole(cap):
        """single-stage T1 (WGMMA) / online-softmax (T2, T6) covers, in preference order"""
        out = []
        if program.cluster_m == 1:
            online = match_softmax(program, flat, shapes, uses, index, threads, cap)
            if online and online.get("online_warp"):
                out.append((online, 32 * online["warps"]))
            elif online:
                from autokernel.codegen import fmha
                from autokernel.codegen.softmax import _match_stage
                # the CUTLASS FMHA collective first: one producer warpgroup beside the two consumer ones
                large = fmha.match(program, flat, _match_stage(program, shapes, uses, index), index)
                if large is not None:
                    out.append((large, 384))
                out += [(with_softmax_tma(online, program, flat, cap), threads), (online, threads)]
        tma = match_wgmma(program, flat, shapes, uses, index, cap)
        if tma is not None:
            out += [(with_tma_store(tma, program, flat), 128 + threads), (tma, 128 + threads)]
        return out

    def staged(cap):
        """per-stage mma.sync contractions (T2) and the thread count they run with"""
        contractions = tuple(c for s in _stages(program)
                             if (c := match_mma_sync(s, program, shapes, uses, index, threads, cap)) is not None)
        nt = threads
        if len(contractions) == len(program.stages) == 1:
            contraction, = contractions
            dots = contraction["dots"]
            if (all(dot["mp"] == 16 for dot in dots)
                    and all(contraction["start"] <= i < contraction["end"]
                            for i, st in enumerate(flat) if st.op == "MMA")):
                # One M fragment: distribute the N fragments among at most one warp per fragment.
                nt = min(threads, 32 * max(dot["np"] // 16 for dot in dots))
                if nt != threads and contraction.get("row_stats"):
                    resized = match_mma_sync(program.stages[0], program, shapes, uses, index, nt, cap)
                    if resized is None:
                        nt = threads
                    else:
                        contractions = (resized,)
        return contractions, nt

    by_cap, tried = {cap: whole(cap) for cap in caps}, []
    for i in range(max(len(v) for v in by_cap.values())):
        for cap in caps:
            if i >= len(by_cap[cap]) or by_cap[cap][i][0] is None or by_cap[cap][i] in tried:
                continue
            tried.append(by_cap[cap][i])
            candidate, nt = by_cap[cap][i]
            covered = set(range(candidate["start"], candidate["end"]))
            if "epilogue" in candidate:
                covered.update(range(*candidate["epilogue"]))
            gs = [g for g in groups if not any(index[id(st)] in covered for st in g)]
            registers, loads = _vector_placement(flat, tiles, gs, uses, blocks, index)
            try:
                return _allocate(program, flat, index, shapes, tiles, gs, registers, loads, (candidate,), (), nt)
            except Unsupported:
                pass
    if pattern == "pingpong":
        raise Unsupported("pingpong requires a fitting persistent T1 tile with a register epilogue")
    if pattern == "coop_pp":
        raise Unsupported("coop_pp requires a fitting T6 tile with two cooperating warpgroups")
    if program.cluster_m > 1:
        raise Unsupported("M clusters require a fitting T1 tile with paired M rows")
    fields = {f.name: f for s in _stages(program) for f in s.fields}
    fragments = []
    for i, st in enumerate(flat):
        if st.op != "MMA" or fragments and i < fragments[-1]["end"]:
            continue
        block, position = blocks[id(st)]
        c = match_fragment(block, position, shapes, fields, uses, index, threads)
        if c is not None:
            fragments.append(c)
    by_cap = {cap: staged(cap) for cap in caps}
    # Covers are selected with their own allocations. No alternative changes KProg geometry or semantics.
    for with_contractions, with_fragments in ((True, True), (True, False), (False, True)):
        tried = []
        for cap in caps if with_contractions else caps[:1]:
            if by_cap[cap] in tried:
                continue
            tried.append(by_cap[cap])
            contractions, contraction_threads = by_cap[cap]
            cs = contractions if with_contractions else ()
            covered = {i for c in cs for i in range(c["start"], c["end"])}
            covered.update(i for c in cs if "epilogue" in c for i in range(*c["epilogue"]))
            fs = tuple(f for f in fragments if with_fragments and not any(i in covered for i in range(f["start"], f["end"])))
            if not cs and not fs:
                continue
            claimed = covered | {i for f in fs for i in range(f["start"], f["end"])}
            gs = [g for g in groups if not any(index[id(st)] in claimed for st in g)]
            registers, loads = _vector_placement(flat, tiles, gs, uses, blocks, index)
            try:
                return _allocate(program, flat, index, shapes, tiles, gs, registers, loads, cs, fs,
                                 contraction_threads if cs else threads)
            except Unsupported:
                pass
    registers, loads = _vector_placement(flat, tiles, groups, uses, blocks, index)
    return _allocate(program, flat, index, shapes, tiles, groups, registers, loads, (), (), threads)


def _vector_placement(flat, tiles, groups, uses, blocks, index):
    registers = set()
    loads = set()
    inline_movers = INLINE_MOVERS
    candidates = {st.out.name: st for st in flat if st.op == "LOAD" and st.out.dtype == "fp32"
                  and st.attr.get("mover", "direct") in inline_movers and tiles[index[id(st)]] == "T4"}
    for group in groups:
        ids = {id(st) for st in group}
        registers.update(st.out.name for st in group if st.op == "EW" and uses.get(st.out.name, set()) <= ids)
        body, first = blocks[id(group[0])]
        for st in group:
            if st.op == "LOAD":                  # inside the region: read in its lane loop (regions() checked uses)
                loads.add(index[id(st)])
                registers.add(st.out.name)
        if group[0].op != "EW":
            continue                             # mapped stores read their external inputs from shared memory
        for name in {a.name for st in group for a in st.args} & candidates.keys():
            load = candidates[name]
            if id(load) in ids:
                continue
            source, start = blocks[id(load)]
            if source is not body or start >= first or not uses[name] <= ids:
                continue
            # Reads can move across pure instructions but must preserve stores and communication events.
            # Broadcasts may be re-read, and are counted at their new site.
            if any(st.op not in ("CONST", "EW", "RED", "MMA") and
                   not (st.op == "LOAD" and st.attr.get("mover", "direct") in inline_movers) for st in body[start + 1:first]):
                continue
            loads.add(index[id(load)])
            registers.add(name)
    return registers, loads


def _walk_slots(program, visit):
    """_allocate's walk of the program: visit(seq, statement, value, ext) at every statement but a loop, whose stage is
    walked instead (value: the output that may take a shared-memory slot, else None), and at every stage field
    (statement None); seq is the position _last_use counts lifetimes in"""
    seq = 0

    def statements(stmts, ext):
        nonlocal seq
        for st in stmts:
            seq += 1
            if st.op == "LOOP":
                stage(st.attr["stage"], ext)
            else:
                visit(seq, st, st.out if st.out is not None and st.op not in ("CONST", "FOLD") else None, ext)

    def stage(s, ext):
        nonlocal seq
        seq += 1
        for f in s.fields:
            visit(seq, None, TVal(f.name, "field", f.axes), ext)
        statements(s.pre, ext)
        statements(s.body, dict(ext, **{s.axis: s.tile}))
        statements(s.post, ext)

    for s in program.stages:
        stage(s, program.ext)
        seq += 1
    statements(program.epi, program.ext)


def _carry_candidates(groups, shapes, threads):
    """the values _carry may keep in registers (a superset): an EW output over its plain region's axes (a region not
    ending in a row reduction) whose region has at most CARRY_FLOATS lanes per thread"""
    out = set()
    for g in groups:
        ews = [st for st in g if st.op == "EW"]
        if g[0].op != "EW" or g[-1].op == "RED" or not ews or g[0].out.name not in shapes:
            continue
        domain = region_domain(g)
        if math.prod(shapes[domain.name].values()) // threads <= CARRY_FLOATS:
            out.update(st.out.name for st in ews if st.out.axes == domain.axes)
    return out


def _shared_floor(program, last, elsewhere):
    """the most shared-memory bytes _allocate's slots hold at once when every value outside `elsewhere` takes one: a
    lower bound of its shared memory when `elsewhere` holds every value it may keep in registers, rings or aliases
    (it never overlaps live slots, and frees a slot no earlier than here).  last None: the largest single slot (a
    weaker bound without the lifetimes)"""
    allocated, live, peak = set(), {}, 0

    def visit(seq, st, value, ext):
        nonlocal peak
        if value is None or value.name in allocated or value.name in elsewhere:
            return
        allocated.add(value.name)
        need = (max(1, math.prod(ext[a] for a in value.axes)) * DTYPE_BYTES[value.dtype] + 15) // 16 * 16
        if last is None:
            peak = max(peak, need)
            return
        for name in [n for n in live if last.get(n, math.inf) < seq]:
            del live[name]
        live[value.name] = need
        peak = max(peak, sum(live.values()))
    _walk_slots(program, visit)
    return peak


def _allocate(program, flat, index, shapes, tiles, groups, registers, loads, contractions, fragments, threads):
    tiles, registers = list(tiles), set(registers)
    ring_values = set()
    for c in contractions:
        warp_online = c.get("online_warp")
        for i in range(c["start"], c["end"]):
            op = flat[i].op
            tiles[i] = "T3" if warp_online and op in ("EW", "RED", "FOLD", "CONST") else c.get("tile", "T2")
            if op == "LOAD":
                ring_values.add(flat[i].out.name)
            elif (op == "MMA" or (c.get("tile") == "T6" or warp_online or c.get("row_stats")) and op in ("EW", "RED")
                  or c.get("prologue") is not None and op == "EW"):
                registers.add(flat[i].out.name)
        if "epilogue" in c:
            registers.update(c["epi_values"])
            for i in range(*c["epilogue"]):
                tiles[i] = "T5"
    for f in fragments:
        registers.update(f["registers"])
        tiles[f["start"]] = "T2"
        for i in range(f["start"] + 1, f["end"]):
            tiles[i] = "T5" if flat[i].op == "STORE" else "T3"
    split_stages = [s for s in program.stages if program.split and s.axis == program.split[0]]
    if len(split_stages) > 1:
        raise Unsupported("one split merge per kernel")
    candidates = _load_aliases(program, flat, loads)
    # the shared memory below is at least the slots of the values no placement keeps elsewhere: a plan far over the
    # budget (a whole-tile state of megabytes) is rejected before the register placement between regions -- by its
    # largest slot, then by its slots live at once
    elsewhere = registers | ring_values | set(candidates) | _carry_candidates(groups, shapes, threads)
    floor = _shared_floor(program, None, elsewhere)
    last = None
    if floor <= SMEM_BYTES:
        last = _last_use(program, list(groups) + [flat[f["start"]:f["end"]] for f in fragments])
        floor = _shared_floor(program, last, elsewhere)
    if floor > SMEM_BYTES:
        raise Unsupported(f"{floor} or more bytes of shared memory > {SMEM_BYTES}")
    carried, widths, reuse = _carry(program, flat, index, groups, loads, shapes, threads)
    registers |= set(carried)
    # materialized loads of elements an earlier materialized load holds read it (values in shared memory only)
    aliases = {name: (src, ren) for name, (src, ren) in candidates.items()
               if not {name, src.name} & (registers | ring_values)}
    lamport = {}
    for st in flat:
        if st.op == "LOAD" and st.attr.get("mover") == "lamport" and st.out.name not in aliases:
            lamport[st.attr["tensor"]] = lamport.get(st.attr["tensor"], 0) + 1
    if any(n > 1 for n in lamport.values()):
        raise Unsupported("Lamport slots require one BF16 load per stored element in fixed launch units")
    for name, (source, _) in aliases.items():         # an alias reads its source: the source lives as long
        last[source.name] = max(last.get(source.name, 0), last.get(name, 0))
    offsets, live, free = {}, {}, []
    top = 0
    scratch = max([0] + [c.get("scratch", c["depth"] * c["stage_bytes"]) for c in contractions]
                  + [f["scratch"] for f in fragments])

    def alloc(value, ext, seq):
        nonlocal top, free
        if value.name in offsets or value.name in registers or value.name in ring_values or value.name in aliases:
            return
        shp = shapes[value.name] = {a: ext[a] for a in value.axes}
        need = (max(1, math.prod(shp.values())) * DTYPE_BYTES[value.dtype] + 15) // 16 * 4
        for name in [n for n in live if last.get(n, math.inf) < seq]:
            free.append(live.pop(name))
        merged = []
        for off, size in sorted(free):
            if merged and merged[-1][0] + merged[-1][1] == off:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((off, size))
        free = merged
        for i, (off, size) in enumerate(free):
            if size >= need:
                offsets[value.name] = off
                free[i] = (off + need, size - need)
                if free[i][1] == 0:
                    free.pop(i)
                break
        else:
            offsets[value.name] = top
            top += need
        live[value.name] = (offsets[value.name], need)

    def visit(seq, st, value, ext):
        nonlocal scratch
        if value is not None:
            alloc(value, ext, seq)
        if st is not None and st.op == "RED" and tiles[index[id(st)]] == "T4":
            cols = 1 if st.args[0].axes[-1] == st.attr["along"] else 64
            scratch = max(scratch, 4 * (threads // 32) * cols)
        if st is not None and st.op == "MMA" and tiles[index[id(st)]] == "T0":
            a, b = st.args
            k = st.attr["k"]
            batch = set(a.axes) & set(b.axes) - {k}
            M = math.prod(shapes[a.name][x] for x in a.axes if x != k and x not in batch)
            N = math.prod(shapes[b.name][x] for x in b.axes if x != k and x not in batch)
            K = shapes[a.name][k]
            mp, np = math.ceil(M / 16) * 16, math.ceil(N / 8) * 8
            kb = min(64, math.ceil(K / 16) * 16)
            scratch = max(scratch, 2 * (mp + np) * kb)
    _walk_slots(program, visit)
    # the operand rings (GMMA data, TMA and cp.async rings) start on a 128-byte boundary: a ring slot off it splits each
    # 128-byte global line of a cp.async copy over two shared segments (twice the L2 sectors, extra shared wavefronts)
    top = math.ceil(top / 32) * 32
    row_scales_in_regs = not program.split and any(c.get("tile") == "T6" or c.get("online_warp") for c in contractions)
    per = max(8, 4 * program.split[1]) if program.split else 8     # a split merge keeps one scale per part
    scale_bytes = 0 if row_scales_in_regs else sum(
        per * math.prod(shapes[f.name].values()) for s in _stages(program) for f in s.fields if f.kind == "max")
    smem = top * 4 + math.ceil((scratch + scale_bytes) / 16) * 16
    static = 4 if split_stages and program.merge_site == "last_arriver" else 0
    if smem + static > SMEM_BYTES:
        raise Unsupported(f"{smem + static} bytes of shared memory > {SMEM_BYTES}")
    ws_floats = 0
    if split_stages:
        n_tiles = math.prod(program.kg.axes[a] // t for a, t in program.grid if a != program.split[0])
        ws_floats = sum(math.prod(shapes[f.name].values()) for f in split_stages[0].fields) * program.split[1] * n_tiles
    spans = tuple(sorted((index[id(g[0])], index[id(g[-1])] + 1) for g in groups))
    return Selection(tuple(tiles), spans, tuple(sorted(registers)), tuple(sorted(loads)), threads, offsets, shapes,
                     top, scratch, smem, ws_floats, contractions, tuple(fragments),
                     tuple(sorted((name, steps, width) for name, (steps, width) in carried.items())),
                     tuple(sorted(widths.items())),
                     tuple(sorted((name, *r) for name, r in reuse.items())),
                     tuple(sorted((name, src.name, tuple(sorted(ren.items()))) for name, (src, ren) in aliases.items())))
