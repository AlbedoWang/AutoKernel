"""CPU instruction selection for KProg. Tile names describe emitted code, not op families."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autokernel.codegen.mma_sync import match as match_mma_sync
from autokernel.codegen.fragment import match as match_fragment
from autokernel.codegen.softmax import match as match_softmax
from autokernel.codegen.softmax import with_tma as with_softmax_tma
from autokernel.codegen.wgmma import match as match_wgmma
from autokernel.codegen.wgmma import match_indexed, with_tma_store
from autokernel.kernel.kir import DTYPE_BYTES, SMEM_BYTES
from autokernel.kernel.tir import TVal
from autokernel.mesh.ir import Unsupported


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


def vector_width(group, kg, loads):
    lane = group[0].out.axes[-1]
    return max([4] + [16 // DTYPE_BYTES[kg.inputs[loads[a.name].attr["tensor"]].dtype]
                      for st in group for a in st.args if a.name in loads and lane in a.axes])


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
    sliced_loads = set()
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
                        if part not in axes or (mover != "direct" and
                                                (mover not in ("staged", "peer") or part == axes[0])):
                            raise Unsupported(f"{name}: {mover} cannot read this storage slice")
                        sliced_loads.add(index[id(st)])
                dtype = boundary.dtype if load else program.kg.dtypes.get(name, "bf16")
                width = 16 // DTYPE_BYTES[dtype]
                if load and mover == "lamport":
                    if (name in lamport_reads or visits is None or dtype != "bf16"
                            or any(n > 1 and a not in axes for a, n in visits.items())
                            or any(ext[a] * visits.get(a, 1) != sizes[a] for a in axes)):
                        raise Unsupported(f"{name}: Lamport slots require one BF16 load per stored element in fixed launch units")
                    lamport_reads.add(name)
                multicast = mover == ("mc_reduce" if load else "mc_store")
                axes_match = set(value.axes) == set(storage) == set(axes) if multicast else value.axes == axes
                vector_axis = (axes if load else storage)[-1] if storage else None
                if (vector_axis is not None and axes_match and value.axes[-1] == vector_axis
                        and (dtype == "bf16" if multicast else
                             mover in (("direct", "staged") if load else ("direct", "progress")))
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
    groups = []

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
            j = i + 1
            while (j < len(stmts) and stmts[j].op == "EW" and tiles[index[id(stmts[j])]] == "T4"
                   and stmts[j].out.axes == st.out.axes):
                j += 1
            if (j < len(stmts) and stmts[j].op == "RED" and tiles[index[id(stmts[j])]] == "T4"
                    and stmts[j].args[0].axes == st.out.axes
                    and stmts[j].attr["along"] == st.out.axes[-1]
                    and stmts[j].args[0].name in {s.out.name for s in stmts[i:j]}):
                j += 1
            groups.append(tuple(stmts[i:j]))
            i = j

    for s in program.stages:
        regions(s.body)
        regions(s.post)
    regions(program.epi)
    uses = {}
    for st in flat:
        names = [a.name for a in st.args]
        if st.op == "FOLD":
            names += [st.out.name, *st.attr.get("coupled", ())]
            if st.attr.get("norm"):
                names.append(st.attr["norm"])
        for name in names:
            uses.setdefault(name, set()).add(id(st))
    threads = 128 * int(program.cta.get("consumer_wgs", 1)) if program.cta is not None else 128
    pattern = program.cta.get("pattern", "coop") if program.cta is not None else "coop"

    def dense_cover(candidate):
        if candidate is None:
            return False
        lo, hi = candidate.get("epilogue", (0, 0))
        return not any(candidate["start"] <= i < candidate["end"] or lo <= i < hi for i in sliced_loads)

    tma = match_wgmma(program, flat, shapes, uses, index)
    candidates = []
    if tma is not None:
        tma_threads = 128 + threads
        candidates = [(with_tma_store(tma, program, flat), tma_threads), (tma, tma_threads)]
    if program.cluster_m == 1:
        online = match_softmax(program, flat, shapes, uses, index, threads)
        if online and online.get("online_warp"):
            candidates.insert(0, (online, 32 * online["warps"]))
        elif online:
            candidates[:0] = [(with_softmax_tma(online, program, flat), threads), (online, threads)]
    for candidate, nt in candidates:
        if not dense_cover(candidate):
            continue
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
    contractions = tuple(c for s in _stages(program)
                         if (c := match_mma_sync(s, program, shapes, uses, index, threads)) is not None)
    contraction_threads = threads
    if len(contractions) == len(program.stages) == 1:
        contraction, = contractions
        dots = contraction["dots"]
        if (all(dot["mp"] == 16 for dot in dots)
                and all(contraction["start"] <= i < contraction["end"]
                        for i, st in enumerate(flat) if st.op == "MMA")):
            # One M fragment: distribute the N fragments among at most one warp per fragment.
            contraction_threads = min(threads, 32 * max(dot["np"] // 16 for dot in dots))
            if contraction_threads != threads and contraction.get("row_stats"):
                resized = match_mma_sync(program.stages[0], program, shapes, uses, index, contraction_threads)
                if resized is None:
                    contraction_threads = threads
                else:
                    contractions = (resized,)
    fields = {f.name: f for s in _stages(program) for f in s.fields}
    fragments = []
    for i, st in enumerate(flat):
        if st.op != "MMA" or fragments and i < fragments[-1]["end"]:
            continue
        block, position = blocks[id(st)]
        c = match_fragment(block, position, shapes, fields, uses, index, threads)
        if c is not None:
            fragments.append(c)
    # Covers are selected with their own allocations. No alternative changes KProg geometry or semantics.
    for cs, fs in ((contractions, fragments), (contractions, ()), ((), fragments)):
        covered = {i for c in cs for i in range(c["start"], c["end"])}
        covered.update(i for c in cs if "epilogue" in c for i in range(*c["epilogue"]))
        fs = tuple(f for f in fs if not any(i in covered for i in range(f["start"], f["end"])))
        if not cs and not fs:
            continue
        claimed = covered | {i for f in fs for i in range(f["start"], f["end"])}
        gs = [g for g in groups if not any(index[id(st)] in claimed for st in g)]
        registers, loads = _vector_placement(flat, tiles, gs, uses, blocks, index)
        try:
            nt = contraction_threads if cs else threads
            return _allocate(program, flat, index, shapes, tiles, gs, registers, loads, cs, fs, nt)
        except Unsupported:
            pass
    registers, loads = _vector_placement(flat, tiles, groups, uses, blocks, index)
    return _allocate(program, flat, index, shapes, tiles, groups, registers, loads, (), (), threads)


def _vector_placement(flat, tiles, groups, uses, blocks, index):
    registers = set()
    loads = set()
    direct = {st.out.name: st for st in flat if st.op == "LOAD" and st.out.dtype == "fp32"
              and st.attr.get("mover", "direct") == "direct" and tiles[index[id(st)]] == "T4"}
    for group in groups:
        ids = {id(st) for st in group}
        registers.update(st.out.name for st in group if st.op == "EW" and uses.get(st.out.name, set()) <= ids)
        body, first = blocks[id(group[0])]
        for name in {a.name for st in group for a in st.args} & direct.keys():
            load = direct[name]
            source, start = blocks[id(load)]
            if source is not body or start >= first or not uses[name] <= ids:
                continue
            # Moving a direct read into the lane loop must not cross a store, another stage, or a
            # communication operation. Broadcasts may be re-read, and are counted at their new site.
            if any(st.op not in ("CONST", "EW", "RED", "MMA") and
                   not (st.op == "LOAD" and st.attr.get("mover", "direct") == "direct") for st in body[start + 1:first]):
                continue
            loads.add(index[id(load)])
            registers.add(name)
    return registers, loads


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
    last = _last_use(program, list(groups) + [flat[f["start"]:f["end"]] for f in fragments])
    offsets, live, free = {}, {}, []
    seq, top = 0, 0
    scratch = max([0] + [c.get("scratch", c["depth"] * c["stage_bytes"]) for c in contractions]
                  + [f["scratch"] for f in fragments])

    def alloc(value, ext):
        nonlocal top, free
        if value.name in offsets or value.name in registers or value.name in ring_values:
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

    def statements(stmts, ext):
        nonlocal seq, scratch
        for st in stmts:
            seq += 1
            if st.op == "LOOP":
                stage(st.attr["stage"], ext)
            elif st.out is not None and st.op not in ("CONST", "FOLD"):
                alloc(st.out, ext)
            if st.op == "RED" and tiles[index[id(st)]] == "T4":
                cols = 1 if st.args[0].axes[-1] == st.attr["along"] else 64
                scratch = max(scratch, 4 * (threads // 32) * cols)
            if st.op == "MMA" and tiles[index[id(st)]] == "T0":
                a, b = st.args
                k = st.attr["k"]
                batch = set(a.axes) & set(b.axes) - {k}
                M = math.prod(shapes[a.name][x] for x in a.axes if x != k and x not in batch)
                N = math.prod(shapes[b.name][x] for x in b.axes if x != k and x not in batch)
                K = shapes[a.name][k]
                mp, np = math.ceil(M / 16) * 16, math.ceil(N / 8) * 8
                kb = min(64, math.ceil(K / 16) * 16)
                scratch = max(scratch, 2 * (mp + np) * kb)

    def stage(s, ext):
        nonlocal seq
        seq += 1
        for f in s.fields:
            alloc(TVal(f.name, "field", f.axes), ext)
        statements(s.pre, ext)
        statements(s.body, dict(ext, **{s.axis: s.tile}))
        statements(s.post, ext)

    for s in program.stages:
        stage(s, program.ext)
        seq += 1
    statements(program.epi, program.ext)
    if any(c.get("tile") in ("T1", "T6") for c in contractions):
        top = math.ceil(top / 32) * 32       # GMMA data and TMA rings start on a 128-byte boundary
    row_scales_in_regs = not program.split and any(c.get("tile") == "T6" or c.get("online_warp") for c in contractions)
    scale_bytes = 0 if row_scales_in_regs else sum(
        8 * math.prod(shapes[f.name].values()) for s in _stages(program) for f in s.fields if f.kind == "max")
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
                     top, scratch, smem, ws_floats, contractions, tuple(fragments))
