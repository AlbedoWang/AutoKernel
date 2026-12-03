"""Work and data-movement statistics of KernelPlan and selected KProg, shared by feasibility and cost.

Every node of the kernel graph is evaluated by every CTA over the CTA's extent of the node's axes
(grid axes: the grid tile; looped / split axes: the CTA's whole looped range; whole axes: the full
extent), so redundant per-tile recomputation (a statistic lacking a grid axis, an A-side prologue
recomputed for every N tile) is counted, not assumed away.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from autokernel.kernel.expr import Binary, Const, Mask, Reduce, Tensor, Unary, axes_of, struct_key, walk
from autokernel.kernel.kir import DTYPE_BYTES, KernelPlan, _dot_operands, _dots, _grid_tile, _split_tile, _tile_extent

from autokernel.paths import arch_dir  # noqa: E402

ARCH_DIR = arch_dir()                   # data/arch: sm90.json + per-machine overlays
_ARCH = {}
SFU_FNS = {"exp": 1, "exp2": 1, "log": 1, "log2": 1, "sqrt": 1, "rsqrt": 1, "inv": 1, "sigmoid": 2, "silu": 2, "tanh": 1,
           "erf": 2, "cos": 1, "sin": 1}


def arch(name="sm90"):
    """the GPU architecture's constants, overlaid with the current machine's measured ones
    (arch/machine_<$AK_MACHINE>.json, when the machine has one)"""
    mach = os.environ.get("AK_MACHINE", "h100x8")
    key = (name, mach)
    if key not in _ARCH:
        a = json.load(open(os.path.join(ARCH_DIR, f"{name}.json")))
        over = os.path.join(ARCH_DIR, f"machine_{mach}.json")
        if os.path.exists(over):
            a = {**a, **json.load(open(over))}
        _ARCH[key] = a
    return _ARCH[key]


@dataclass
class Dot:
    reduce: object
    m_axes: tuple
    n_axes: tuple
    batch_axes: tuple
    k_axis: str
    a_from_regs: bool              # RS-WGMMA: the A operand is produced in registers (computed)
    tile_m: int
    tile_n: int
    tile_k: int
    batch_tile: int
    flops_cta: float               # 2 * per-CTA extents of the dot domain (padded M)
    flops_cta_raw: float
    wg_split: str = None           # which side the consumer warpgroups split: "m" | "n" | None
    inst_n: int = 0                # N of the WGMMA instruction: sibling dots (same A operand, same K loop) are
                                   # issued as one instruction over their concatenated B tiles (<= 256)
    a_shared: bool = False         # a sibling after the first: its A operand is the group's (no extra smem read)


@dataclass
class Operand:
    name: str
    axes: tuple
    esize: int
    residency: str
    tile_elems: int                # one CTA iteration's tile (serial axes at their serial tile)
    cta_elems: int                 # everything one CTA reads of it (serial axes over the CTA's whole range)
    full_elems: int
    loads: int = 1                 # how many stages stream it (a two-pass loop reads its streamed operands twice)
    frac: float = 1.0              # fraction of its looped range actually visited (causal tile skipping)


@dataclass
class KStats:
    P: int                         # CTAs (grid tiles x split parts)
    iters: int                     # serial iterations per CTA (product over serial axes; split: per part)
    grid_counts: dict              # grid axis -> number of tiles (in map order)
    operands: list
    out_bytes: int
    out_tile_elems: int
    dots: list
    ew_ops: float
    sfu_ops: float
    rescale_ops: float
    state_regs: int                # fp32 carried-state registers per consumer thread (approx)
    smem_mainloop: int
    smem_resident: int
    split: int
    ws_bytes: int
    looped: bool
    meta: dict = field(default_factory=dict)


def cta_extent(plan, a):
    """elements of axis a one CTA covers over its whole lifetime (looped axes over their range)"""
    r = plan.roles.get(a, "whole")
    kg = plan.kg
    if r == "grid":
        return _grid_tile(plan.gpu, a)
    if r == "split":
        return _split_tile(plan.gpu, a)
    return kg.axes[a]


def _esize(kg, name):
    bt = kg.inputs.get(name)
    dt = kg.dtypes.get(name, bt.dtype if bt is not None else "bf16")
    return DTYPE_BYTES.get(dt, 2)


def analyze(plan: KernelPlan, arch_name="sm90") -> KStats:
    A = arch(arch_name)
    kg = plan.kg
    gpu = plan.gpu
    cache = {}
    grid = [t for t in gpu.map if t.unit != "p"]
    grid_counts = {t.axis: kg.axes[t.axis] // t.tile for t in grid}
    P = 1
    for n in grid_counts.values():
        P *= n                                            # split axes are grid-mapped: their parts are counted here
    ser = dict(gpu.serial)
    uses = stage_uses(plan)
    stage_iters = []
    for s, ids, names, axes in uses:
        it = 1
        for a in axes:
            if a in ser:
                it *= cta_extent(plan, a) // ser[a]
        stage_iters.append(it)
    iters = sum(stage_iters) if stage_iters else 1
    acc_ids = {a.node.id for c in plan.contracts() for a in c.accs}
    # causal tile skipping: a mask whose row axis is tiled (grid) and whose column axis is looped visits only
    # the column tiles up to the diagonal: on average 1/2 + (row tile)/(2 x rows) of them
    skip = []                                      # (row axis, col axis, fraction)
    for n in kg.nodes():
        if isinstance(n, Mask) and n.row_map[0] == "block" and n.col_map[0] == "block" and n.window is None:
            r_, c_ = n.row_axis, n.col_axis
            if plan.roles.get(r_) == "grid" and plan.roles.get(c_) in ("serial", "split") and kg.axes[r_] == kg.axes[c_]:
                br = _grid_tile(gpu, r_)
                skip.append((r_, c_, min(1.0, 0.5 + br / (2.0 * kg.axes[r_]))))

    def visited(axes):
        f = 1.0
        for r_, c_, fr in skip:
            if c_ in axes:
                f *= fr
        return f
    if skip:
        stage_iters = [max(1, int(round(it * min(fr for _, c_, fr in skip if c_ in axes)))) if any(c_ in axes for _, c_, _ in skip) else it
                       for it, (_, _, _, axes) in zip(stage_iters, uses)]
        iters = sum(stage_iters) if stage_iters else 1

    def evals(nid):
        """how many stage loops evaluate node nid (1 for accumulators, finalize-only and loop-free nodes)"""
        if nid in acc_ids:
            return 1
        return max(1, sum(1 for _, ids, _, _ in uses if nid in ids))
    # ---- operands
    ops = []
    for name, bt in kg.inputs.items():
        es = _esize(kg, name)
        tile = cta = full = 1
        for a in bt.axes:
            tile *= _tile_extent(gpu, plan.roles, kg, a)
            cta *= cta_extent(plan, a)
            full *= kg.axes[a]
        res = plan.residency.get(name)
        loads = sum(1 for _, _, names, axes in uses if name in names and set(bt.axes) & axes)
        ops.append(Operand(name, tuple(bt.axes), es, res.kind if res else "register", tile, cta, full, max(1, loads),
                           visited(set(bt.axes)) if res and res.kind == "streamed" else 1.0))
    out_bytes = 0
    out_tile = 0
    for name, e in kg.roots.items():
        el = 1
        tel = 1
        for a in axes_of(e, cache):
            el *= kg.axes[a]
            tel *= cta_extent(plan, a)
        out_bytes += el * DTYPE_BYTES.get(kg.dtypes.get(name, "bf16"), 2)
        out_tile = max(out_tile, tel)
    # ---- dots (MMA) and elementwise work
    dots = []
    dot_a_keys = []
    dot_prod_ids = set()
    prologue_ops = 0.0
    wg_axis = plan.cta.map[0].axis if plan.cta.map else None
    prefer_m = wg_axis or (grid[0].axis if grid else None)
    pattern = plan.cta.get("pattern", "coop")
    for fs, r in _dots(kg, cache, prefer_m):
        d = _dot_operands(fs, r, cache, prefer_m=prefer_m)
        exA = set(axes_of(d["A"], cache)) - {r.axis}
        exB = set(axes_of(d["B"], cache)) - {r.axis}
        batch = tuple(sorted(exA & exB))
        m_ax = tuple(sorted(exA - exB))
        n_ax = tuple(sorted(exB - exA))
        tm = math.prod(_tile_extent(gpu, plan.roles, kg, a) for a in m_ax) if m_ax else 1
        tn = math.prod(_tile_extent(gpu, plan.roles, kg, a) for a in n_ax) if n_ax else 1
        tk = _tile_extent(gpu, plan.roles, kg, r.axis)
        tb = math.prod(_tile_extent(gpu, plan.roles, kg, a) for a in batch) if batch else 1
        dom = set(exA | exB | {r.axis})
        raw = 2.0 * math.prod(cta_extent(plan, a) for a in dom)
        # every WGMMA issues M = 64 rows per warpgroup: a narrower M tile (per warpgroup) is padded
        split = "m" if wg_axis in m_ax else ("n" if wg_axis in n_ax else None)
        wgs = max(1, int(plan.cta.get("consumer_wgs", 1)))
        m_wg = tm // wgs if (split == "m" and pattern != "pingpong") else tm
        g = A["wgmma"]["m"]
        m_wg_pad = max(g, -(-m_wg // g) * g)
        padded = raw * m_wg_pad / max(1, m_wg)
        a_regs = bool(d["pro_A"]) or not isinstance(d["A"], Tensor)
        k_ev = evals(r.id) * visited(dom)
        dots.append(Dot(r, m_ax, n_ax, batch, r.axis, a_regs, tm, tn, tk, tb, padded * k_ev, raw * k_ev, split))
        dot_a_keys.append((struct_key(d["A"]), r.axis, m_ax, batch, split))
        # the product tree is the MMA; its extra factors are the prologue (one multiply per operand element,
        # recomputed by every CTA that loads the tile)
        dot_prod_ids |= {x.id for x in _mul_spine(r.x)}
        for side, pro in (("A", d["pro_A"]), ("B", d["pro_B"])):
            if pro:
                side_axes = set(axes_of(d[side], cache)) | {r.axis}
                prologue_ops += len(pro) * float(P) * math.prod(cta_extent(plan, a) for a in side_axes)
    groups = {}
    for d, k in zip(dots, dot_a_keys):
        groups.setdefault(k, []).append(d)
    for ds in groups.values():
        n_inst = min(int(A["wgmma"]["n_max"]) if "n_max" in A["wgmma"] else 256, sum(d.tile_n for d in ds))
        for i, d in enumerate(ds):
            d.inst_n = max(d.tile_n, n_inst)
            d.a_shared = i > 0
    ew = prologue_ops
    sfu = 0.0
    dot_reduce_ids = {d.reduce.id for d in dots}
    for n in kg.nodes():
        if isinstance(n, (Tensor, Const)):
            continue
        if n.id in dot_prod_ids:
            continue
        if isinstance(n, Reduce):
            if n.id in dot_reduce_ids:
                continue
            if n.op == "sum" and n.x.id in dot_reduce_ids:
                continue                       # sum over an outer contraction axis of a dot: the MMA accumulates
            dom = axes_of(n.x, cache)
        else:
            dom = axes_of(n, cache)
        cnt = float(P) * math.prod(cta_extent(plan, a) for a in dom) * evals(n.id) * visited(set(dom))
        if isinstance(n, Unary) and n.fn in SFU_FNS:
            sfu += cnt * SFU_FNS[n.fn]
        else:
            ew += cnt
    # online rescale: every coupled field is multiplied by alpha once per serial iteration
    rescale = 0.0
    state_elems = 0
    for (s, _, _, _), it in zip(uses, stage_iters):
        for c in [s.contract] + ([s.inner_contract] if s.inner_contract else []):
            for a in c.accs:
                el = math.prod(_tile_extent(gpu, plan.roles, kg, x) for x in axes_of(a.node, cache)) or 1
                in_mma = a.node.id in dot_reduce_ids or (a.node.op == "sum" and a.node.x.id in dot_reduce_ids)
                if not in_mma:                           # a dot's field is its MMA accumulator (counted there)
                    state_elems += el
                if a.norm is not None:
                    rescale += float(P) * it * el
    threads = A["threads_per_wg"] * max(1, int(plan.cta.get("consumer_wgs", 1)))
    state_regs = -(-state_elems // threads)
    stages = int(gpu.get("stages", 3))
    smem_main = sum(o.tile_elems * o.esize for o in ops if o.residency == "streamed") * stages
    smem_res = sum(o.tile_elems * o.esize for o in ops if o.residency == "smem")
    return KStats(P, iters, grid_counts, ops, out_bytes, out_tile, dots, ew, sfu, rescale, state_regs, smem_main,
                  smem_res, plan.split, plan.ws_bytes, bool(ser), meta=dict(stages=stages))


def analyze_program(program, selection, smem, ws_bytes) -> KStats:
    """Work from the selected statements, including explicit shared intermediates and loop repetitions.

    Unlike graph statistics, this does not assume TMA, WGMMA or causal tile skipping. Pipeline and resource sizes
    come from Selection; counts describe generated operations before compiler optimization.
    """
    from autokernel.kernel.tir import TVal
    from autokernel.codegen.selection import hoist_trips, region_domain, vector_width
    from autokernel.codegen.wgmma import INDEXED_GROUP_LIMIT
    kg = program.kg
    flat = list(program.all_stmts())
    choices = {id(st): tile for st, tile in zip(flat, selection.tiles)}
    groups = {id(flat[start]): flat[start:end] for start, end in selection.groups}
    registers = set(selection.registers)
    inline_loads = {flat[i].out.name: flat[i] for i in selection.loads}
    carried = {name for name, _, _ in getattr(selection, "carried", ())}          # held in registers between regions
    widths = {id(flat[i]): width for i, width in getattr(selection, "widths", ())}
    reused = {r[0] for r in getattr(selection, "reuse", ())}                   # read from an earlier region's loads
    aliased = {r[0] for r in getattr(selection, "aliases", ())}                # read from an earlier load's value
    contractions = {id(flat[c["start"]]): c for c in selection.contractions}
    fused_epilogues = {id(flat[i]) for c in selection.contractions if "epilogue" in c for i in range(*c["epilogue"])}
    fragments = {id(flat[f["start"]]): f for f in selection.fragments}
    if any(tile not in ("T0", "T1", "T2", "T3", "T4", "T5", "T6") for tile in selection.tiles):
        raise ValueError("statistics require a cost rule for each selected instruction tile")
    grid = {a: kg.axes[a] // t for a, t in program.grid}
    indexed = program.indexed
    if indexed is not None:
        selected, = selection.contractions
        for a, t in ((selected["m"], selected["BM"]), (selected["n"], selected["BN"])):
            grid[a] = math.ceil(kg.axes[a] / t)
    P = math.prod(grid.values())
    threads = selection.threads
    rows, operands, dots, fields, shapes, constants = [], [], [], {}, {}, set()
    merge_phase = False
    iters, out_tile, output_bytes, rescale = 0, 0, 0, 0

    def shape(value, ext):
        return shapes.setdefault(value.name, {a: ext[a] for a in value.axes})

    def elements(value, ext):
        return math.prod(shape(value, ext).values())

    def size(value):
        return 0 if value.name in constants else DTYPE_BYTES[value.dtype]

    def record(op, units, repeats, workers, loaded=0, out_bytes=0, smem_bytes=0, mma_flops=0, ew_ops=0, sfu_ops=0, tile="T0"):
        rows.append(dict(tile=tile, op=op, units=units, iters=repeats, workers=min(threads, workers),
                         loaded=loaded, out_bytes=out_bytes, smem_bytes=smem_bytes, mma_flops=mma_flops,
                         ew_ops=ew_ops, sfu_ops=sfu_ops))
        if merge_phase:
            rows[-1]["phase"] = "merge"

    def vector_region(group, ext, units, repeats):
        nonlocal out_tile, output_bytes
        expressions = [s for s in group if s.op == "EW"]
        red = group[-1] if group[-1].op == "RED" else None
        stores = [s for s in group if s.op == "STORE"]
        for s in group:
            if s.out is not None:
                shape(s.out, ext)
            if s.op == "CONST":
                constants.add(s.out.name)
        value = region_domain(group)
        lane, n = value.axes[-1], elements(value, ext)
        width = widths.get(id(group[0])) or vector_width(group, kg, inline_loads)
        produced = {s.out.name for s in expressions}
        args = {a.name: a for s in expressions for a in s.args if a.name not in produced and a.name not in constants}
        shared, loaded, sources, chunks = 0, 0, [], 0
        for a in args.values():
            count = n if lane in a.axes else n // width
            load = inline_loads.get(a.name)
            if a.name in reused:
                continue
            if load is None:
                shared += 0 if a.name in carried else count * size(a)
            else:
                name = load.attr["tensor"]
                axes = tuple(load.attr["axes"])
                es = _esize(kg, name)
                operands.append(Operand(name, axes, es, "streamed" if repeats > 1 else "register", count,
                                        count * repeats, math.prod(kg.axes[a] for a in axes)))
                sources.append((len(operands) - 1, count * es))
                loaded += count * es
                chunks += width // (16 // es) if lane in a.axes else 0
        shared += sum(n * size(s.out) for s in expressions if s.out.name not in registers)
        counts = [n if lane in s.out.axes else n // width for s in expressions]
        ew = sum(c for c, s in zip(counts, expressions) if s.attr["fn"] not in SFU_FNS)
        sfu = sum(c * SFU_FNS.get(s.attr["fn"], 0) for c, s in zip(counts, expressions))
        workers = n // width
        if red:
            nr = elements(red.out, ext)
            shared += nr * (size(red.out) + 8 * (threads // 32))
            ew += n + nr * (5 * threads + 5 * 32)
            workers = threads
        record("RED" if red else "EW", units, repeats, workers, loaded=loaded, smem_bytes=shared, ew_ops=ew, sfu_ops=sfu, tile="T4")
        if sources:
            rows[-1].update(operands=sources, steps=max(1, n // width))
            # a few vectors per thread (per row of a reduction): all of them are loaded before the first is used
            lanes = shape(red.args[0], ext)[red.attr["along"]] if red else n
            trips = hoist_trips(lanes, threads, width, chunks)
            if trips:
                rows[-1]["inflight_steps"] = trips
        for s in stores:                  # written from the region's registers
            es = _esize(kg, s.attr["tensor"])
            out_tile = max(out_tile, n)
            output_bytes += units * repeats * n * es
            record("STORE", units, repeats, n // width, out_bytes=n * es, tile="T4")

    def pointwise_region(group, units, repeats):
        from autokernel.codegen.pointwise import partition_threads, store_tiles
        from autokernel.codegen.selection import REG_WORDS

        nonlocal out_tile, output_bytes
        tiles = store_tiles(program, group, REG_WORDS)
        concurrent = partition_threads(tiles, threads)
        overlap = f"pointwise:{len(rows)}"
        for tile in tiles:
            n = tile.elements
            loaded, ew, sfu = 0, 0, 0
            sources = []
            for op, data in tile.steps:
                if op in ("LOAD", "LAMPORT"):
                    tensor, coords, _ = data
                    port = kg.inputs[tensor]
                    count = n if any(axis == tile.lane for axis, _, _ in coords) else n // tile.width
                    es = _esize(kg, tensor)
                    operands.append(Operand(tensor, port.axes, es, "register", count, count * repeats,
                                            math.prod(kg.axes[a] for a in port.axes)))
                    operand = len(operands) - 1
                    if op == "LAMPORT":
                        record("LOAD", units, repeats, n // tile.width, loaded=count * es, tile="T4")
                        rows[-1].update(operand=operand, steps=n // tile.width, inflight_steps=1, overlap=overlap)
                        concurrent = True
                    else:
                        sources.append((operand, count * es))
                        loaded += count * es
                elif op == "EW":
                    fn = data[0]
                    ew += n * (fn not in SFU_FNS)
                    sfu += n * SFU_FNS.get(fn, 0)
            written = n * sum(_esize(kg, store.attr["tensor"]) for store, _, _ in tile.writes)
            out_tile = max(out_tile, n)
            output_bytes += units * repeats * written
            record("EW", units, repeats, n // tile.width, loaded=loaded,
                   ew_ops=ew, sfu_ops=sfu, out_bytes=written, tile="T4")
            if sources:
                rows[-1].update(operands=sources, steps=n // tile.width, inflight_steps=1)
            if concurrent:
                rows[-1]["overlap"] = overlap

    def fragment_region(f, ext, units, repeats):
        nonlocal rescale, out_tile, output_bytes
        region = flat[f["start"]:f["end"]]
        mma = region[0]
        for st in region:
            if st.out is not None:
                shape(st.out, ext)
        batches = math.prod(ext[a] for a in f["batch"])
        M, N, K, mp, np, kb = (f[key] for key in ("M", "N", "K", "mp", "np", "kb"))
        bp, chunks = math.ceil(N / 16) * 16, math.ceil(K / kb)
        blocks = (mp // 16) * (np // 8)
        workers = min(threads, blocks * 32)
        issued = blocks * chunks * (kb // 16)
        flops = batches * issued * 2 * 16 * 8 * 16
        shared = batches * ((M + N) * K * 4 + chunks * (mp + bp) * kb * 2 + issued * 32 * 8 * 4)
        record("MMA", units, repeats, workers, smem_bytes=shared, mma_flops=flops,
               ew_ops=batches * chunks * (mp + bp) * kb, tile="T2")
        dots.append(Dot(None, f["ma"], f["na"], f["batch"], mma.attr["k"], False, M, N, K, batches,
                        flops * repeats * units / P, 2 * M * N * K * batches * repeats * units / P))
        produced = {mma.out.name: mma.out}
        for st in region[1:]:
            if st.op == "SIGNAL":
                continue
            if st.op == "CONST":
                constants.add(st.out.name)
                continue
            if st.op == "STORE":
                n = elements(st.args[0], ext)
                es = _esize(kg, st.attr["tensor"])
                accumulate = st.attr.get("mover") == "acc"
                out_tile = max(out_tile, n)
                output_bytes += units * repeats * n * es
                record("STORE", units, repeats, workers, loaded=n * es if accumulate else 0,
                       out_bytes=n * es, ew_ops=n if accumulate else 0, tile="T5")
                continue
            n = elements(st.out, ext)
            if st.op == "EW":
                # Row fragments are replicated across the quad and the column tiles so the following
                # matrix expressions can broadcast them without shared-memory traffic.
                count = n if st.out.axes == mma.out.axes else n * 4 * (np // 8)
                reads = sum(size(a) for a in st.args if a.name not in produced)
                fn = st.attr["fn"]
                record("EW", units, repeats, workers, smem_bytes=count * reads,
                       ew_ops=0 if fn in SFU_FNS else count, sfu_ops=count * SFU_FNS.get(fn, 0), tile="T3")
                produced[st.out.name] = st.out
            elif st.op == "RED":
                # Quad reduction of each 16x8 fragment, followed by the same row's column-tile partials.
                shared = batches * blocks * (16 * 4 + 64 * (np // 8) * 4)
                work = batches * (M * N + blocks * (128 + 64 * (np // 8)))
                record("RED", units, repeats, workers, smem_bytes=shared, ew_ops=work, tile="T3")
                produced[st.out.name] = st.out
            elif st.op == "FOLD":
                if st.attr["kind"] == "max":
                    record("FOLD", units, repeats, workers, smem_bytes=12 * n, ew_ops=2 * n, sfu_ops=n, tile="T3")
                    for name in st.attr.get("coupled", ()):
                        nc = elements(fields[name], ext)
                        record("FOLD", units, repeats, nc, smem_bytes=12 * nc, ew_ops=nc, tile="T3")
                        rescale += units * repeats * nc
                else:
                    record("FOLD", units, repeats, workers,
                           smem_bytes=n * (8 + (4 if st.attr.get("norm") else 0)), ew_ops=n, tile="T3")
        for name, v in produced.items():
            if name not in f["registers"]:
                record("EW", units, repeats, workers, smem_bytes=elements(v, ext) * 4, tile="T3")

    def statements(stmts, ext, units, repeats):
        nonlocal out_tile, output_bytes, rescale
        skip = 0
        for st in stmts:
            if skip:
                skip -= 1
                continue
            if id(st) in fused_epilogues:
                continue
            fragment = fragments.get(id(st))
            if fragment:
                fragment_region(fragment, ext, units, repeats)
                skip = fragment["end"] - fragment["start"] - 1
                continue
            group = groups.get(id(st))
            if group:
                if group[0].op == "EW":
                    vector_region(group, ext, units, repeats)
                else:
                    pointwise_region(group, units, repeats)
                skip = len(group) - 1
                continue
            tile = choices[id(st)]
            if tile not in ("T0", "T4"):
                raise ValueError(f"missing statistics for {choices[id(st)]}")
            if st.op == "LOOP":
                stage(st.attr["stage"], ext, units, repeats)
                continue
            if st.op in ("WAIT", "SIGNAL"):
                # The edge program prices the dependency. These statements move no tensor elements.
                continue
            if st.op == "CONST":
                constants.add(st.out.name)
                continue
            if st.op == "STORE":
                n = math.prod(ext[a] for a in st.attr["axes"])
                out_tile = max(out_tile, n)
                es = _esize(kg, st.attr["tensor"])
                output_bytes += units * repeats * n * es
                width = 16 // es if tile == "T4" else 1
                mover = st.attr.get("mover")
                accumulate = mover == "acc"
                # Multicast traffic is charged by the mesh boundary hook.
                record("STORE", units, repeats, n // width, out_bytes=0 if mover == "mc_store" else n * es,
                       loaded=n * es if accumulate else 0,
                       smem_bytes=n * size(st.args[0]), ew_ops=n if accumulate else 0, tile=tile)
                continue
            v = st.out
            n = elements(v, ext)
            if st.op == "LOAD":
                if v.name in inline_loads or v.name in aliased:
                    continue                  # (read in a vector region's lane loop / from an earlier load's value)
                name = st.attr["tensor"]
                axes = tuple(st.attr.get("axes", kg.inputs[name].axes))
                es = _esize(kg, name)
                operands.append(Operand(name, axes, es, "streamed" if repeats > 1 else "smem", n,
                                        n * repeats, math.prod(kg.axes[a] for a in axes)))
                width = 16 // es if tile == "T4" else 1
                loaded = 0 if st.attr.get("mover") == "mc_reduce" else n * es
                record("LOAD", units, repeats, n // width, loaded=loaded, smem_bytes=n * size(v), tile=tile)
                rows[-1].update(operand=len(operands) - 1, steps=max(1, n // width))
            elif st.op == "EW":
                if tile == "T4":
                    vector_region((st,), ext, units, repeats)
                    continue
                fn = st.attr["fn"]
                reads = size(st.args[0]) if fn in ("concat", "restrict") else sum(size(a) for a in st.args)
                record("EW", units, repeats, n, smem_bytes=n * (size(v) + reads),
                       ew_ops=0 if fn in SFU_FNS or fn in ("concat", "restrict") else n,
                       sfu_ops=n * SFU_FNS.get(fn, 0), tile=tile)
            elif st.op == "RED":
                x = st.args[0]
                k = shape(x, ext)[st.attr["along"]]
                if tile == "T4" and x.axes[-1] != st.attr["along"]:
                    warps = threads // 32
                    partials = math.ceil(n / 64) * warps * 64 * 4 + n * warps * 4
                    workers = max(min(64, n), min(32, math.ceil(n / 2)) * min(warps, k))
                    record("RED", units, repeats, workers, smem_bytes=n * (k * size(x) + size(v)) + partials,
                           ew_ops=n * (k + warps - 1), tile=tile)
                elif tile == "T4":
                    # Every warp reduces its partial with five shuffle steps; the first warp combines
                    # the shared partials with five more. Rows reuse the same CTA and scratch.
                    record("RED", units, repeats, threads, smem_bytes=n * (k * size(x) + size(v) + 8 * (threads // 32)),
                           ew_ops=n * (k + 5 * threads + 5 * 32), tile=tile)
                else:
                    record("RED", units, repeats, n, smem_bytes=n * (k * size(x) + size(v)), ew_ops=n * k)
            elif st.op == "MMA":
                a, b = st.args
                k_axis = st.attr["k"]
                batch = tuple(x for x in v.axes if x in a.axes and x in b.axes)
                ma = tuple(x for x in a.axes if x != k_axis and x not in batch)
                na = tuple(x for x in b.axes if x != k_axis and x not in batch)
                sa, sb = shape(a, ext), shape(b, ext)
                M, N, K = math.prod(sa[x] for x in ma), math.prod(sb[x] for x in na), sa[k_axis]
                batches = math.prod(ext[x] for x in batch)
                mp, np = math.ceil(M / 16) * 16, math.ceil(N / 8) * 8
                kb = min(64, math.ceil(K / 16) * 16)
                chunks = math.ceil(K / kb)
                issued = (mp // 16) * (np // 8) * chunks * (kb // 16)
                flops = batches * issued * 2 * 16 * 8 * 16
                # The emitter re-stages bf16 operands, loads six 32-bit words per lane for each MMA,
                # and reads/writes its shared fp32 accumulator after every K block.
                shared = batches * (M * K * size(a) + N * K * size(b) + chunks * (mp + np) * kb * 2
                                    + issued * 32 * 6 * 4 + M * N * (4 + chunks * 8))
                record("MMA", units, repeats, (mp // 16) * (np // 8) * 32, smem_bytes=shared,
                       mma_flops=flops, ew_ops=batches * ((M + N) * K + chunks * M * N))
                dots.append(Dot(None, ma, na, batch, k_axis, False, M, N, K, batches,
                                flops * repeats * units / P, 2 * M * N * K * batches * repeats * units / P))
            elif st.op == "FOLD":
                if st.attr["kind"] == "max":
                    record("FOLD", units, repeats, n, smem_bytes=n * (size(v) * 2 + size(st.args[0]) + 4),
                           ew_ops=2 * n, sfu_ops=n)
                    for name in st.attr["coupled"]:
                        c = fields[name]
                        nc = elements(c, ext)
                        record("FOLD", units, repeats, nc, smem_bytes=nc * (size(c) * 2 + 4), ew_ops=nc)
                        rescale += units * repeats * nc
                else:
                    norm = fields.get(st.attr.get("norm"))
                    record("FOLD", units, repeats, n,
                           smem_bytes=n * (size(v) * 2 + size(st.args[0]) + (size(norm) if norm else 0)), ew_ops=n)
            else:
                raise ValueError(f"missing T0 statistics for {st.op}")

    def contraction(s, c, ext, units, repeats, count):
        nonlocal out_tile, output_bytes
        tile = c.get("tile", "T2")
        batches = math.prod(ext[a] for a in c["batch"])
        loaded, shared, flops, workers, sources = 0, 0, 0, 0, []
        for layout in c["loads"]:
            load = flat[layout["load"]]
            name, axes = load.attr["tensor"], tuple(load.attr["axes"])
            n = layout["rows"] * layout["cols"]
            fetched = n // layout.get("multicast", 1)
            full = math.prod(kg.axes[a] for a in axes)
            if indexed is not None and indexed.axis in axes:
                alignment = c["BK"] if c["along_k"] else c["BM"]
                padded = math.ceil(kg.axes[indexed.axis] / alignment) * alignment
                full = full // kg.axes[indexed.axis] * padded * kg.axes[indexed.group]
            logical_axes = load.out.axes if indexed is not None else axes
            operands.append(Operand(name, logical_axes, 2, "streamed", fetched, fetched * count * batches * repeats, full))
            ring_bytes = 2 * (n if tile == "T1" else layout["rp"] * layout["cp"])
            if layout.get("peer"):
                record("LOAD", units, repeats * batches * count, 32 if tile == "T1" else threads,
                       loaded=2 * fetched, smem_bytes=ring_bytes, tile=tile)
                rows[-1].update(operand=len(operands) - 1, tma=False)
                continue
            sources.append((len(operands) - 1, fetched * 2))
            loaded += fetched * 2
            shared += ring_bytes
        for stat in c.get("row_stats", ()):
            fold = flat[stat["fold"]]
            nrows = c["dots"][0]["M"]
            n = nrows * s.tile
            fns = [flat[i].attr["fn"] for i in stat["stmts"] if flat[i].op == "EW"]
            record("RED", units, repeats * batches * count, n,
                   smem_bytes=2 * n * len(stat["inputs"]),
                   ew_ops=n * (1 + sum(fn not in SFU_FNS for fn in fns)),
                   sfu_ops=n * sum(SFU_FNS.get(fn, 0) for fn in fns), tile=tile)
            record("FOLD", units, repeats * batches, 32 * nrows, smem_bytes=8 * nrows,
                   ew_ops=nrows * (5 * 32 + 1), tile=tile)
            fields.setdefault(fold.out.name, fold.out)
        pre = c.get("prologue")
        if pre is not None:
            main = next(layout for layout in c["loads"] if flat[layout["load"]].out.name == pre["primary"])
            n = main["rows"] * main["cols"]
            fns = [flat[i].attr["fn"] for i in pre["stmts"] if flat[i].op == "EW"]
            record("EW", units, repeats * batches * count, n, smem_bytes=2 * n * (len(pre["inputs"]) + 1),
                   ew_ops=n * sum(fn not in SFU_FNS for fn in fns),
                   sfu_ops=n * sum(SFU_FNS.get(fn, 0) for fn in fns), tile=tile)
        for i, d in enumerate(c["dots"]):
            if tile == "T1":
                work = 2 * d["M"] * d["N"] * s.tile
                # Each 64-row WGMMA group consumes A and the full B slab from shared memory.
                shared += 2 * ((d["M"] if i == 0 else 0) + d["N"] * (d["M"] // 64)) * s.tile
                workers = 128 * c.get("wgs", 2)
            else:
                issued = (d["mp"] // 16) * (d["np"] // 16) * (s.tile // 16)
                work = issued * 2 * 16 * 16 * 16
                # Each 16x16 output tile reads four A and four B words per lane, then issues two MMAs.
                shared += issued * 32 * 8 * 4
                workers = max(workers, (d["mp"] // 16) * (d["np"] // 16) * 32)
            flops += work
            raw = 2 * d["M"] * d["N"] * s.tile * batches * count * repeats * units / P
            batch_axes = c["batch"]
            if indexed is not None:
                batch_axes = (indexed.group,)
                raw = 2 * math.prod(kg.axes[a] for a in (c["m"], c["n"], c["k"], indexed.group)) / P
            dots.append(Dot(None, d["ma"], d["na"], batch_axes, s.axis, False, d["M"], d["N"], s.tile, batches,
                            work * batches * count * repeats * units / P, raw))
        record("MMA", units, repeats * batches * count, workers, loaded=loaded, smem_bytes=shared,
               mma_flops=flops, tile=tile)
        rows[-1].update(operands=sources, pipeline=c["depth"], loop_iters=count)
        if tile == "T1":
            rows[-1].update(compute_threads=workers, inst_n=sum(d["N"] for d in c["dots"]))
        elif tile == "T2":
            # Each 16 x 16 output tile is two accumulator chains (two m16n8k16 MMAs per 16-deep step); a warp holds
            # its share of the tiles' chains, and every K tile adds tile / 16 dependent MMAs to each chain.
            warps = threads // 32
            chains = [2 * math.ceil((d["mp"] // 16) * (d["np"] // 16) / warps) for d in c["dots"]]
            rows[-1]["mma_dependencies"] = tuple((n * (s.tile // 16), n) for n in chains)
        for d in c["dots"]:
            fold = flat[d["fold"]]
            n = d["M"] * d["N"] * batches
            # Initial carried values enter registers once; final values leave once, including R-CONCAT state.
            if indexed is None:  # indexed T1 starts with zero registers and stores the fragment directly
                record("FOLD", units, repeats, workers if tile == "T1" else (d["mp"] // 16) * (d["np"] // 16) * 32,
                       smem_bytes=0 if fold.out.name in registers else 8 * n, ew_ops=n if tile == "T1" else 0, tile=tile)
                if tile == "T1":
                    rows[-1]["compute_threads"] = workers
            fields.setdefault(fold.out.name, fold.out)
        if "epilogue" in c:
            produced = {flat[d["fold"]].out.name for d in c["dots"]}
            for i in range(*c["epilogue"]):
                st = flat[i]
                if st.op == "SIGNAL":
                    continue
                if st.op == "CONST":
                    constants.add(st.out.name)
                elif st.op == "EW":
                    n = elements(st.out, ext)
                    reads = sum(size(a) for a in st.args if a.name not in produced)
                    fn = st.attr["fn"]
                    record("EW", units, repeats, workers, smem_bytes=n * reads,
                           ew_ops=0 if fn in SFU_FNS else n, sfu_ops=n * SFU_FNS.get(fn, 0), tile="T5")
                    if tile == "T1":
                        rows[-1]["compute_threads"] = workers
                    produced.add(st.out.name)
                else:
                    n = elements(st.args[0], ext)
                    es = _esize(kg, st.attr["tensor"])
                    accumulate = st.attr.get("mover") == "acc"
                    tma = i == c.get("tma_store")
                    out_tile = max(out_tile, n)
                    index_bytes = 0
                    if indexed is not None:
                        n = math.prod(kg.axes[a] for a in st.args[0].axes) / units
                        index_bytes = 2 * n if st.attr["mover"] == "indexed" else 0
                    output_bytes += units * repeats * n * es
                    record("STORE", units, repeats, workers, loaded=(n * es if accumulate else 0) + index_bytes,
                           out_bytes=n * es, ew_ops=n if accumulate else 0, tile="T5", smem_bytes=2 * n * es if tma else 0)
                    if tile == "T1":
                        rows[-1]["compute_threads"] = workers
                    if tma:
                        rows[-1]["tma"] = True

    def online(s, c, ext, units, repeats):
        nonlocal rescale
        M, K, D, N = (c[n] for n in ("M", "K", "D", "N"))
        warps = c.get("warps", 0)
        mp = 16 if warps else M
        tile, fold_tile = ("T2", "T3") if warps else ("T6", "T6")
        count = s.extent // s.tile
        trip = repeats * count
        first = len(rows)
        if c.get("fmha") and c.get("causal"):
            # the FMHA collective visits a causal query tile's key tiles up to its diagonal only
            nq, bq = kg.axes[c["row"]] // c["BQ"], c["BQ"]
            visited = sum(min(count, -(-(i + 1) * bq // s.tile)) for i in range(nq))
            trip = trip * visited / (nq * count)
        q, k, v = (flat[i] for i in c["loads"])
        tma = "tma_loads" in c or bool(c.get("fmha"))
        kv_operands = []
        for st, n, it in ((q, M * D * (warps or 1), repeats), (k, K * D, trip), (v, N * K, trip)):
            name, axes = st.attr["tensor"], tuple(st.attr["axes"])
            storage = ("regs" if warps else "smem") if st is q else "streamed"
            operands.append(Operand(name, axes, 2, storage, n, n * it,
                                    math.prod(kg.axes[a] for a in axes)))
            if (tma or warps) and st is not q:
                kv_operands.append((len(operands) - 1, 2 * n))
                continue
            record("LOAD", units, it, n, loaded=2 * n, smem_bytes=0 if warps else 2 * n, tile=tile)
            rows[-1]["operand"] = len(operands) - 1
            if tma:
                rows[-1]["tma"] = True
        if tma or warps:
            nbytes = c["stage_bytes"]
            record("LOAD", units, trip, 1 if tma else threads, loaded=nbytes, smem_bytes=nbytes, tile=tile)
            rows[-1].update(tma=tma, pipeline=c["depth"], loop_iters=count, operands=kv_operands)
        for n, k, n_axis, k_axis, a_reg in ((K, D, c["rk"], c["rd"], False), (N, K, c["col"], c["rk"], True)):
            work = 2 * mp * n * k
            shared = 2 * n * k if warps else 2 * (c["wgs"] * n + (0 if a_reg else M)) * k
            workers = 128 if c.get("order_bytes") else 256 if c.get("fmha") else threads
            record("MMA", units, trip, workers, smem_bytes=shared, mma_flops=work, tile=tile)
            if c.get("order_bytes") or c.get("fmha"):
                rows[-1]["compute_threads"] = workers
            rows[-1]["inst_n"] = n
            dots.append(Dot(None, (c["row"],), (n_axis,), c["batch"], k_axis, a_reg or bool(warps), M, n, k, 1,
                            work * trip * units / P, 2 * M * n * k * trip * units / P))
        fns = [flat[i].attr["fn"] for i in (*c["scores"], *c["probs"]) if flat[i].op == "EW"]
        ew = mp * K * sum(fn not in SFU_FNS for fn in fns)
        sfu = mp * K * sum(SFU_FNS.get(fn, 0) for fn in fns)
        row_fields = {flat[c[n]].out.name for n in ("max", "den")} if "max" in c else set()
        if row_fields:
            # Each row is replicated on the four lanes sharing its accumulator slots.
            slots = 4 * mp * (warps or 1)
            values = mp * N * (warps or 1)
            ew += 3 * mp * K + 9 * slots + 2 * values
            sfu += slots
            rescale += units * trip * (slots + values)
        record("FOLD" if row_fields else "EW", units, trip, threads, ew_ops=ew, sfu_ops=sfu, tile=fold_tile)
        nfields = sum(elements(fields[f.name], ext) for f in s.fields)
        seeded = {st.out.name for st in s.pre}
        reads = sum(elements(fields[f.name], ext) * (4 if f.name in row_fields else 1)
                    for f in s.fields if f.name in seeded)
        merge_elems = warps * M * N
        ring_words = warps * 16 * (N + len(row_fields)) + merge_elems
        # A coupled merge also reads the maximum twice and the denominator once per output element.
        if row_fields:
            ring_words += 3 * merge_elems
            rescale += units * repeats * 2 * merge_elems
        record("FOLD", units, repeats, threads, smem_bytes=4 * (nfields + reads + ring_words),
               ew_ops=(5 if row_fields else 1) * merge_elems, sfu_ops=merge_elems if row_fields else 0, tile=fold_tile)
        if c.get("fmha"):
            # warp-specialized: the producer warpgroup's TMA loads, one consumer warpgroup's MMAs and the other's
            # softmax run concurrently (kernel/cost.py combines an overlap group's rows by resource, not in sequence)
            for r in rows[first:]:
                r["overlap"] = "fmha"

    def stage(s, ext, units, repeats, split=False):
        nonlocal iters, rescale, merge_phase
        selected = contractions.get(id(s.body[0])) if s.body else None
        online_stage = selected is not None and (selected.get("tile") == "T6" or selected.get("online_warp"))
        seeded = {st.out.name for st in s.pre}
        for f in s.fields:
            v = fields[f.name] = TVal(f.name, "field", f.axes)
            if not online_stage and f.name not in registers and f.name not in seeded:
                n = elements(v, ext)
                record("FOLD", units, repeats, n, smem_bytes=4 * n)
        statements(s.pre, ext, units, repeats)
        count = math.ceil(s.extent / s.tile) if indexed is not None else s.extent // s.tile
        iters += repeats * count
        if online_stage:
            online(s, selected, ext, units, repeats)
        elif selected:
            contraction(s, selected, ext, units, repeats, count)
        else:
            statements(s.body, dict(ext, **{s.axis: s.tile}), units, repeats * count)
        if split:
            parts = program.split[1]
            total = sum(elements(fields[f.name], ext) for f in s.fields)
            record("STORE", units, repeats, total, out_bytes=4 * total, smem_bytes=4 * total)
            if program.merge_site == "kernel":
                merge_phase = True
            else:
                record("SIGNAL", units, repeats, 1, loaded=4, out_bytes=4)
            units //= parts
            record("LOAD", units, repeats, total, loaded=4 * total, smem_bytes=4 * total)
            for f in s.fields:
                n = elements(fields[f.name], ext)
                maximum, coupled = f.kind == "max", bool(f.norm)
                record("FOLD", units, repeats * (parts - 1), n, loaded=4 * n,
                       smem_bytes=n * (16 if maximum or coupled else 8),
                       ew_ops=n * (3 if maximum or coupled else 1), sfu_ops=2 * n if maximum else 0)
                # the n-ary merge (codegen/general.py combine_split) reads every part independently: a max field in
                # two dependent rounds (the global max, then each part's scale), a sum in one -- not a chain per part
                rows[-1]["levels"] = repeats * (2 if maximum else 1)
                if coupled:
                    rescale += units * repeats * (parts - 1) * n * 2
            if program.merge_site == "last_arriver":
                record("SIGNAL", units, repeats, 1, out_bytes=4)
        statements(s.post, ext, units, repeats)
        return units

    for index in {point[0] for point in kg.point_stores.values()}:
        record("LOAD", P, 1, 1, loaded=_esize(kg, index), ew_ops=1)
    units = P
    for s in program.stages:
        units = stage(s, program.ext, units, 1, bool(program.split and s.axis == program.split[0]))
    statements(program.epi, program.ext, units, 1)

    def total(key):
        return sum(r[key] * r["units"] * r["iters"] for r in rows)
    static = 4 if program.split and program.merge_site == "last_arriver" else 0
    if indexed is not None:
        static += 8 * INDEXED_GROUP_LIMIT
    spatial_grid = {a: n for a, n in grid.items() if not program.split or a != program.split[0]}
    return KStats(P, max(1, iters), spatial_grid, operands, output_bytes, out_tile, dots, total("ew_ops") - rescale,
                  total("sfu_ops"), rescale, 0, smem, static, program.split[1] if program.split else 1, ws_bytes,
                  bool(program.stages), meta=dict(stages=1, threads=threads, tiles=rows,
                                                 persistent=program.persistent or indexed is not None,
                                                 gm=program.gm if indexed is None else 1,
                                                 merge_site=program.merge_site, cluster_m=program.cluster_m,
                                                 regs=max([40 + (10 if dots else 0)] + [c["regs"] for c in selection.contractions]
                                                          + [f["regs"] for f in selection.fragments])))


def stage_uses(plan):
    """per stage: (stage, ids of the nodes its loop evaluates, names of the tensors it reads, its loop axes).
    A stage evaluates the operand subgraphs of its accumulators down to other accumulators (state of the
    same stage, or final values of earlier stages)."""
    from autokernel.kernel.expr import children
    acc_ids = {a.node.id for c in plan.contracts() for a in c.accs}
    out = []
    for s in plan.stages:
        ids, names = set(), set()
        for c in [s.contract] + ([s.inner_contract] if s.inner_contract else []):
            for a in c.accs:
                stack = [a.node.x]
                while stack:
                    x = stack.pop()
                    if x.id in ids or x.id in acc_ids:
                        continue
                    ids.add(x.id)
                    if isinstance(x, Tensor):
                        names.add(x.name)
                    stack += children(x)
        axes = {s.axis} | ({s.inner_axis} if s.inner_axis else set())
        out.append((s, ids, names, axes))
    return out


def _mul_spine(e):
    """the multiply nodes forming the product tree of a dot operand (not the factors themselves)"""
    out = []
    stack = [e]
    while stack:
        x = stack.pop()
        if isinstance(x, Binary) and x.op == "mul":
            out.append(x)
            stack += [x.a, x.b]
    return out
