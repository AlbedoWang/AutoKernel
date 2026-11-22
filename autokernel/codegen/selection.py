"""CPU instruction selection for KProg. Tile names describe emitted code, not op families."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autokernel.kernel.kir import DTYPE_BYTES, SMEM_BYTES
from autokernel.kernel.tir import TVal
from autokernel.mesh.ir import Unsupported


@dataclass(frozen=True)
class Selection:
    tiles: tuple                   # one tile choice per KProg.all_stmts() entry
    threads: int
    offsets: dict                  # value name -> 4-byte-word offset in the shared arena
    shapes: dict                   # value name -> named-axis tile extents
    arena_words: int
    scratch: int                   # MMA staging bytes before the field scale arrays
    smem: int
    ws_floats: int


def _stages(program):
    def visit(stage):
        yield stage
        for statement in stage.body:
            if statement.op == "LOOP":
                yield from visit(statement.attr["stage"])
    for stage in program.stages:
        yield from visit(stage)


def _last_use(program):
    seq = 0
    defs, uses, loops = {}, {}, []

    def statements(stmts):
        nonlocal seq
        for st in stmts:
            seq += 1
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
    return last


def select(program):
    tiles = []
    for statement in program.all_stmts():
        if statement.op not in {"CONST", "LOAD", "EW", "RED", "MMA", "FOLD", "LOOP", "STORE"}:
            raise Unsupported(f"no instruction tile for {statement.op}")
        tiles.append("T0")
    split_stages = [s for s in program.stages if program.split and s.axis == program.split[0]]
    if len(split_stages) > 1:
        raise Unsupported("one split merge per kernel")
    last = _last_use(program)
    shapes, offsets, live, free = {}, {}, {}, []
    seq, top, scratch = 0, 0, 0

    def alloc(value, ext):
        nonlocal top, free
        if value.name in offsets:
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
            elif st.op not in ("CONST", "STORE", "FOLD"):
                alloc(st.out, ext)
            if st.op == "MMA":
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
        statements(s.body, dict(ext, **{s.axis: s.tile}))
        statements(s.post, ext)

    for s in program.stages:
        stage(s, program.ext)
        seq += 1
    statements(program.epi, program.ext)
    scale_bytes = sum(8 * math.prod(shapes[f.name].values()) for s in _stages(program) for f in s.fields)
    smem = top * 4 + math.ceil((scratch + scale_bytes) / 16) * 16
    if smem > SMEM_BYTES:
        raise Unsupported(f"{smem} bytes of shared memory > {SMEM_BYTES}")
    ws_floats = 0
    if split_stages:
        n_tiles = math.prod(program.kg.axes[a] // t for a, t in program.grid if a != program.split[0])
        ws_floats = sum(math.prod(shapes[f.name].values()) for f in split_stages[0].fields) * program.split[1] * n_tiles
    threads = 128 * int(program.cta.get("consumer_wgs", 1)) if program.cta is not None else 128
    return Selection(tuple(tiles), threads, offsets, shapes, top, scratch, smem, ws_floats)
