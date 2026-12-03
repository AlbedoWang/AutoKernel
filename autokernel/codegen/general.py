"""The general generator: CUDA source for any tile program (kernel/tir.py), so that every
legal KernelPlan has an executable kernel, preserving its statements' named-axis semantics.

The engine (correctness first; no performance work yet):
  * one unit per (grid tile, split part), with the selected number of consumer warpgroups; a persistent CTA walks
    units with a grid stride. Tile values use typed shared arrays (fp32 arithmetic, native-width integer indices);
  * T0 statements are cooperative loops over their output elements followed by __syncthreads(): LOAD (global -> smem,
    any dtype), CONST (a literal), EW (named-axis broadcast; masks from global positions), RED (one axis), FOLD (the
    fold printer of codegen/fold.py), STORE (smem -> global);
  * T4 uses native 16-byte global movers, groups contiguous fp32 EW statements into vector regions, keeps
    eligible direct inputs and internal results in registers, and reduces rows or columns through shared partials;
  * T2 covers direct bf16 sum stages with cp.async rings, swizzled ldmatrix reads and register accumulators;
  * T1 uses a TMA producer warpgroup and two cooperative WGMMA consumer warpgroups for matrix stages;
  * T3 keeps an MMA result and consecutive EW/row-RED/FOLD expressions in the warp fragment layout;
  * T5 writes register results through the common output movers, publishing progress after all batches finish;
  * T0 MMA: per batch index and K block of 64, bf16 copies of A (M x K) and B (N x K) are staged and every warp runs
    mma.sync.m16n8k16 on its 16 x 8 output tiles, accumulating into the fp32 result (fragments loaded from smem);
  * split: each part writes its fields to the workspace, the last part to arrive (atomic counter, reset by it) merges
    the others with the printed merge and runs the finalize and the epilogue;
  * runtime position bases (p.base[2 * i], p.base[2 * i + 1]: row / column of the i-th mask) shift mask positions
    (mesh-level offsets of a context-parallel unit).
"""
from __future__ import annotations

import hashlib
import math
import re
import os
from dataclasses import replace

from autokernel.codegen.fold import fold_sum_stmt, g_fn, max_expr, scale_expr
from autokernel.codegen.mma_sync import HELPERS as MMA_SYNC_HELPERS, emit_stage as emit_mma_sync
from autokernel.codegen.fragment import emit as emit_fragment
from autokernel.codegen import fmha, softmax, wgmma
from autokernel.codegen.pointwise import partition_threads, store_tiles
from autokernel.codegen.selection import REG_WORDS, hoist_trips, region_domain, select, vector_width
from autokernel.kernel.kir import DTYPE_BYTES
from autokernel.kernel.tir import KProg, TStage, TStmt
from autokernel.mesh.ir import Unsupported

from autokernel.codegen.locations import GEN
NT = 128
KB = 64                                 # K block of the staged MMA operands
DT = {"bf16": "__nv_bfloat16", "fp16": "__half", "fp32": "float", "int32": "int", "int64": "long long"}


class EngineError(ValueError):
    pass


# exp and the logistic forms use the SFU intrinsics the hand-written generators use (relative error ~1e-6, far below the
# bf16 rounding of every stored value; G1 checks each kernel against fp64): the libm forms cost several times the
# instructions on the hot path of normalizations, gated activations and online softmax
UNARY_C = {
    "exp": "__expf({0})", "exp2": "exp2f({0})", "log": "logf({0})", "log2": "log2f({0})", "sqrt": "sqrtf({0})",
    "rsqrt": "rsqrtf({0})", "inv": "(1.0f / ({0}))", "neg": "(-({0}))",
    "sigmoid": "__fdividef(1.0f, 1.0f + __expf(-({0})))",
    "silu": "__fdividef(({0}), 1.0f + __expf(-({0})))", "tanh": "tanhf({0})",
    "cast_fp32": "(float)({0})", "cast_bf16": "__bfloat162float(__float2bfloat16_rn({0}))",
    "cast_fp16": "__half2float(__float2half_rn({0}))",
    "relu": "fmaxf(({0}), 0.0f)", "erf": "erff({0})", "cos": "cosf({0})", "sin": "sinf({0})",
}
BINARY_C = {"add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})", "div": "({0} / {1})",
            "eq": "(({0}) == ({1}) ? 1.0f : 0.0f)"}
ROUNDED_BINARY_C = {"add": "__fadd_rn({0}, {1})", "sub": "__fsub_rn({0}, {1})", "mul": "__fmul_rn({0}, {1})"}


def _scale_delta(old, new):
    """Store the shared log-domain difference for fields that use different exponential bases."""
    return f"(isinf({old}) && ({old}) < 0 ? -INFINITY : ({old}) - ({new}))"


class _Ctx:
    def __init__(self, chunk, loopvar):
        self.chunk = dict(chunk)        # axis -> elements per iteration
        self.loopvar = dict(loopvar)    # axis -> C variable holding the chunk's first global index


def _bind_io(program, storage, src_modes, dst_modes):
    """Translate existing caller bindings into per-read/per-write KProg attributes before selection."""
    def statements(stmts):
        out = []
        for st in stmts:
            if st.op == "LOOP":
                out.append(replace(st, attr=dict(st.attr, stage=stage(st.attr["stage"]))))
            elif st.op in ("LOAD", "STORE"):
                at = dict(st.attr)
                name = at["tensor"]
                modes = src_modes if st.op == "LOAD" else dst_modes
                mover = (modes or {}).get(name, at.get("mover", "direct"))
                at["mover"] = "direct" if mover == "local" else mover
                supported = ({"direct", "staged", "peer", "peer_sum", "peer_axis", "lamport", "mc_reduce"} if st.op == "LOAD"
                             else {"direct", "push", "acc", "progress", "mc_store"})
                if st.op == "STORE" and program.indexed is not None:
                    supported.add("indexed")
                if at["mover"] not in supported:
                    raise EngineError(f"{name}: unsupported {st.op} mover {at['mover']}")
                if st.op == "LOAD":
                    at.setdefault("axes", program.kg.inputs[name].axes)
                    if at["mover"] == "peer" and (not at["axes"] or at["axes"][0] not in st.out.axes):
                        raise EngineError(f"{name}: peer read requires its storage row axis")
                    if at["mover"] == "staged":
                        if not at["axes"]:
                            raise EngineError(f"{name}: staged read requires a row axis")
                        row = at["axes"][0]
                        wait = dict(tensor=name, axis=row, event="copy")
                        if at.get("part") == row:
                            wait.update(part=row, offset=at.get("offset", 0))
                        out.append(TStmt("WAIT", None, attr=wait))
                else:
                    at["storage"] = tuple((storage or {}).get(name, at.get("storage", at["axes"])))
                out.append(replace(st, attr=at))
                if st.op == "STORE" and at["mover"] in ("push", "progress"):
                    if not at["storage"]:
                        raise EngineError(f"{name}: progress signal requires a row axis")
                    out.append(TStmt("SIGNAL", None, attr=dict(tensor=name, storage=at["storage"],
                                                              mover=at["mover"], event="progress")))
            else:
                out.append(st)
        return out

    def stage(s):
        return replace(s, pre=statements(s.pre), body=statements(s.body), post=statements(s.post))
    return replace(program, stages=[stage(s) for s in program.stages], epi=statements(program.epi))


class Emitter:
    def __init__(self, P: KProg, name: str, storage=None, src_modes=None, dst_modes=None, rotate=()):
        """storage: output name -> its storage axis order (default: the root's axes in kernel-graph order).
        src_modes / dst_modes: tensor -> "local" | "staged" | "peer" (inputs) /
        "local" | "push" | "acc" (outputs); staged / peer / push address rows of the tensor's leading storage axis by
        block owner (runtime: block rows, chunks, my index and the group size in the AkSrc / AkDst records)"""
        P = _bind_io(P, storage, src_modes, dst_modes)
        if P.indexed is not None:
            raise EngineError("indexed contractions require the packed-row launch binding")
        self.P, self.name = P, name
        try:
            self.selection = select(P)
        except Unsupported as error:
            raise EngineError(str(error)) from error
        self.tiles = {id(st): tile for st, tile in zip(P.all_stmts(), self.selection.tiles)}
        flat = list(P.all_stmts())
        self.contractions = {id(flat[c["start"]]): c for c in self.selection.contractions}
        self.wgmma = next((c for c in self.selection.contractions if c.get("tile") == "T1"), None)
        self.online = next((c for c in self.selection.contractions if c.get("tile") == "T6"), None)
        self.cutlass = self.wgmma is not None or self.online
        self.tma_maps = wgmma.map_count(self.wgmma)
        if self.online is not None:
            self.tma_maps += len(self.online.get("tma_loads", ()))
        self.fused_epilogues = {id(flat[i]) for c in self.selection.contractions if "epilogue" in c
                               for i in range(*c["epilogue"])}
        self.fragments = {id(flat[f["start"]]): f for f in self.selection.fragments}
        self.groups = {id(flat[start]): flat[start:end] for start, end in self.selection.groups}
        self.registers = set(self.selection.registers)
        self.inline_loads = {flat[i].out.name: flat[i] for i in self.selection.loads}
        self.carried = {name: (steps, width) for name, steps, width in self.selection.carried}
        self.widths = {id(flat[i]): width for i, width in self.selection.widths}
        self.reuse = {name: source for name, source, _, _ in self.selection.reuse}
        self.raw_held = {source: (steps, width) for _, source, steps, width in self.selection.reuse}
        self.held_row = None            # a row reduction's steps per row while it is emitted (held-register index)
        values = {st.out.name: st.out for st in flat if st.out is not None}
        self.aliases = {name: (values[src], dict(ren)) for name, src, ren in self.selection.aliases}
        self.storage, self.src_modes, self.dst_modes = {}, {}, {}
        self.progress_tiles = {}
        for st in flat:
            if st.op not in ("LOAD", "STORE"):
                continue
            name, mode = st.attr["tensor"], st.attr["mover"]
            if st.op == "STORE":
                self.storage[name] = st.attr["storage"]
            modes = self.src_modes if st.op == "LOAD" else self.dst_modes
            if mode != "direct":
                if name in modes and modes[name] != mode:
                    raise EngineError(f"{name}: incompatible adapter records for {modes[name]} and {mode}")
                modes[name] = mode
        self.nt = self.selection.threads
        self.nw = self.nt // 32
        self.inputs = list(P.kg.inputs)
        self.rotate = set(rotate)
        self.staged_rotation, self.rotation_alignment = {}, 1
        if P.raster == "rotated":
            for st in flat:
                if st.op == "LOAD" and st.attr["mover"] == "staged":
                    axis = st.attr["axes"][0]
                    if axis not in rotate:
                        offset = st.attr.get("offset", 0) if st.attr.get("part") == axis else None
                        self.staged_rotation.setdefault(axis, (self.inputs.index(st.attr["tensor"]), offset))
                    self.rotate.add(axis)
        if self.rotate and "lamport" in self.src_modes.values():
            raise EngineError("Lamport slots require the same tile order on every rank")
        self.kg = kg = P.kg
        self.sizes = dict(kg.axes)
        self.off = self.selection.offsets
        self.shape = self.selection.shapes
        self.consts = {}                # const TVal name -> literal
        self.reg_refs = {}              # references within the selected vector tile's lane loop
        self.loop_rel = {}              # axis -> (C offset of the current serial chunk within its loop, chunk size)
        self.top = self.selection.arena_words
        self.scratch = self.selection.scratch
        self.smem = self.selection.smem
        self.ws_floats = self.selection.ws_floats
        self.lines = []
        self.outputs = [st.attr["tensor"] for st in P.all_stmts() if st.op == "STORE"]
        self.nmask = 0
        self.position_regions = []      # (logical axis, base slot, interval count)
        self.lamport = set()            # inputs read through the Lamport exchange (slot chosen once per launch)
        self.lamport_late = set()       # one-round exchanges can advance their launch counter after their last use
        self.split_axis = P.split[0] if P.split else None

    # ------------------------------------------------------------------------------------------- layout
    def ext(self, a, ctx):
        return ctx.chunk.get(a, self.P.ext[a])

    def n(self, v):
        return max(1, math.prod(self.shape[v.name].values()))

    def strides(self, v):
        st, acc = {}, 1
        for a in reversed(v.axes):
            st[a] = acc
            acc *= self.shape[v.name][a]
        return st

    def _peer_address(self, operand, row, stride, rest, dtype, ind, suffix=""):
        gr, sr, ow = (name + suffix for name in ("gr", "sr", "ow"))
        self.emit(f"const long long {gr} = {row}; const AkSrc& {sr} = p.src[{operand}];", ind)
        self.emit(f"const int {ow} = (int)({gr} / {sr}.blk);", ind)
        return f"reinterpret_cast<const {dtype}*>({sr}.peer[{ow}]) + ({gr} - {ow} * {sr}.blk) * {stride}LL + {rest}"

    def offset_var(self, a, ctx):
        """C expression of the global index of the context's first element along axis a"""
        if a in ctx.loopvar:
            return ctx.loopvar[a]
        return f"o_{a}"

    def rotation(self, axis, tile):
        """Visit the tile containing the staged input's first owned row first."""
        source = self.staged_rotation.get(axis)
        if source is not None:
            operand, offset = source
            start = f"p.src[{operand}].blk * p.src[{operand}].self"
            if offset is not None:
                start = f"({start} - {offset}LL)"
                start = f"({start} >= 0 && {start} < {self.sizes[axis]}LL ? {start} : 0LL)"
            return f"(({start} / {tile}) * {tile})"
        self.rotation_alignment = math.lcm(self.rotation_alignment, tile)
        return "p.rot"

    # ------------------------------------------------------------------------------------------- code helpers
    def emit(self, s, ind=1):
        self.lines.append("  " * ind + s)

    def sync(self, ind=1):
        self.emit("__syncthreads();", ind)

    def elem_loop(self, axes, shp, ind, body, var="i"):
        """for every element of a tile with `axes` (extents shp): coordinates c_<axis> in scope"""
        n = max(1, math.prod(shp[a] for a in axes))
        self.emit(f"for (int {var} = threadIdx.x; {var} < {n}; {var} += {self.nt}) {{", ind)
        self.emit(f"int r_ = {var};", ind + 1)
        for a in reversed(axes):
            self.emit(f"const int c_{a} = r_ % {shp[a]}; r_ /= {shp[a]};", ind + 1)
        self.emit("(void)r_;", ind + 1)
        body(ind + 1)
        self.emit("}", ind)

    def ref(self, v, coord=None):
        """C expression reading value v at the current coordinates (c_<axis>, or coord overrides)"""
        if coord is None and v.name in self.reg_refs:
            return self.reg_refs[v.name]
        if v.name in self.aliases:                # a load of elements an earlier load holds: read it, axes renamed
            source, rename = self.aliases[v.name]
            return self.ref(source, {rename.get(a, a): (coord or {}).get(a, "c_" + a) for a in v.axes})
        if v.name in self.consts:
            return self.lit(self.consts[v.name])
        st = self.strides(v)

        def at(a):
            base = (coord or {}).get(a, "c_" + a)
            loop = self.loop_rel.get(a)
            # a value materialized outside a serial loop over a (wider than the loop's chunk) is read at the
            # chunk's offset within it: c_<a> is chunk-local
            if loop is not None and self.shape[v.name].get(a, 0) > loop[1]:
                return f"({loop[0]} + {base})"
            return base
        idx = " + ".join(f"{at(a)} * {st[a]}" for a in v.axes) or "0"
        return self.linear_ref(v, idx)

    def linear_ref(self, v, index):
        if v.dtype == "fp32":
            return f"S[{self.off[v.name]} + {index}]"
        return f"(({DT[v.dtype]}*)(S + {self.off[v.name]}))[{index}]"

    def lit(self, x):
        if x == float("inf"):
            return "INFINITY"
        if x == float("-inf"):
            return "(-INFINITY)"
        return f"{float(x)!r}f"

    # ------------------------------------------------------------------------------------------- statements
    def _t0_chain(self, stmts, k):
        """The run of T0 EW statements from stmts[k] that one element loop computes with no barrier between them: one
        output domain (axes and extents, so each thread holds the same elements in every statement), every read of a
        value the run writes at that domain (the element the same thread wrote), and no write to shared memory that
        a thread of the run reads at another element (a broadcast read)."""
        def eligible(st):
            o = st.out
            return (self.tiles[id(st)] == "T0" and st.op == "EW" and st.attr.get("fn") != "mask"
                    and id(st) not in self.groups and id(st) not in self.fused_epilogues
                    and not self.fragments.get(id(st)) and o.name in self.off and o.name not in self.reg_refs
                    and o.name not in self.aliases and o.name not in self.consts)

        def domain(v):
            return {a: self.shape[v.name][a] for a in v.axes}

        def slot(v):
            return self.off[v.name], self.off[v.name] + -(-self.n(v) * DTYPE_BYTES[v.dtype] // 4)

        def overlaps(s, t):
            return s[0] < t[1] and t[0] < s[1]
        first = stmts[k]
        if not eligible(first):
            return [first]
        axes, dom = first.out.axes, domain(first.out)
        run, written, broadcast, slots = [], set(), [], []
        for st in stmts[k:]:
            if not eligible(st) or st.out.axes != axes or domain(st.out) != dom:
                break
            reads = []
            for a in st.args:
                same = a.name not in self.consts and set(a.axes) == set(axes) and domain(a) == dom
                if a.name in written and not same:
                    break
                if not same and a.name in self.off and a.name not in self.reg_refs and a.name not in self.aliases:
                    reads.append(slot(a))
            else:
                out = slot(st.out)
                if any(overlaps(out, t) for t in broadcast + reads) or any(
                        overlaps(r, t) for r in reads for t in slots):
                    break
                run.append(st)
                written.add(st.out.name)
                slots.append(out)
                broadcast += reads
                continue
            break
        return run or [first]

    def stmts(self, stmts, ctx, ind):
        skip = 0
        for k, st in enumerate(stmts):
            if skip:
                skip -= 1
                continue
            if id(st) in self.fused_epilogues:
                continue
            fragment = self.fragments.get(id(st))
            if fragment:
                self.s_MMA(st, ctx, ind, fragment)
                skip = fragment["end"] - fragment["start"] - 1
                continue
            group = self.groups.get(id(st))
            if group:
                if group[0].op == "EW":
                    self.vector_ew(group, ctx, ind)
                    if group[-1].op != "RED" and self.region_shares(group):
                        self.sync(ind)
                else:
                    self.pointwise_stores(group, ctx, ind)
                skip = len(group) - 1
                continue
            if self.tiles[id(st)] not in ("T0", "T4") or (self.tiles[id(st)] == "T4" and st.op not in ("LOAD", "EW", "RED", "STORE")):
                raise EngineError(f"no emitter for instruction tile {self.tiles[id(st)]}")
            run = self._t0_chain(stmts, k) if self.tiles[id(st)] == "T0" and st.op == "EW" else [st]
            if len(run) > 1:
                bodies = [self.ew_body(s, ctx) for s in run]
                self.elem_loop(st.out.axes, self.shape[st.out.name], ind, lambda j: [body(j) for body in bodies])
                self.sync(ind)
                skip = len(run) - 1
                continue
            getattr(self, "s_" + st.op)(st, ctx, ind)

    def s_CONST(self, st, ctx, ind):
        self.consts[st.out.name] = st.attr["value"]

    def pointwise_stores(self, group, ctx, ind):
        tiles = store_tiles(self.P, group, REG_WORDS)
        partitions = partition_threads(tiles, self.nt)
        offset = 0
        for k, tile in enumerate(tiles):
            width, lane = tile.width, tile.lane
            if partitions:
                end = offset + partitions[k]
                self.emit(f"if (threadIdx.x >= {offset} && threadIdx.x < {end}) {{", ind)
                self.emit(f"const int i = (threadIdx.x - {offset}) * {width};", ind + 1)
                self.emit(f"if (i < {tile.elements}) {{", ind + 1)
                offset = end
                ind += 1
            else:
                self.emit(f"for (int i = threadIdx.x * {width}; i < {tile.elements}; i += {self.nt * width}) {{", ind)
            self.emit("int r_ = i;", ind + 1)
            for axis, lo, hi in reversed(tile.ranges):
                name = "base_lane" if axis == lane else f"c_{axis}"
                self.emit(f"const int {name} = r_ % {hi - lo} + {lo}; r_ /= {hi - lo};", ind + 1)

            def coordinate(driver, offset, v=""):
                base = "0" if driver is None else f"(base_lane{v})" if driver == lane else f"c_{driver}"
                return f"({base} + ({offset}))"

            refs = {}
            exchange = None
            incoming = sorted(enumerate(tile.steps), key=lambda entry: entry[1][0] != "LAMPORT")
            for index, (op, data) in incoming:
                name = f"x_{index}"
                if op == "CONST":
                    refs[index] = self.lit(data)
                    continue
                if op not in ("LOAD", "LAMPORT"):
                    continue
                tensor, coords, vector = data
                boundary = self.kg.inputs[tensor]
                src = f"reinterpret_cast<const {DT[boundary.dtype]}*>(p.in[{self.inputs.index(tensor)}])"

                def address(v=""):
                    stride = 1
                    terms = []
                    for physical, (driver, origin, delta) in reversed(tuple(zip(boundary.axes, coords, strict=True))):
                        base = f"{self.offset_var(origin, ctx)} + " if origin is not None else ""
                        terms.append(f"((long long)({base}{coordinate(driver, delta, v)})) * {stride}LL")
                        stride *= self.sizes[physical]
                    return " + ".join(terms) or "0"

                if vector:
                    native = 16 // DTYPE_BYTES[boundary.dtype]
                    self.emit(f"const auto* src_{index} = {src} + ({address()});", ind + 1)
                    self.emit(f"uint4 {name}[{width // native}];", ind + 1)
                    for chunk in range(width // native):
                        self.emit(f"{name}[{chunk}] = ak_ld16(src_{index} + {chunk * native});", ind + 1)
                    if op == "LAMPORT":
                        i = self.inputs.index(tensor)
                        self.lamport.add(i)
                        self.lamport_late.add(i)
                        self.emit(f"const AkSrc& sr = p.src[{i}]; const long long slot = lam_slot_{i}, N = sr.blk;", ind + 1)
                        self.emit(f"const long long gi = {address()}; unsigned short* box_ = (unsigned short*)sr.flags;", ind + 1)
                        self.lamport_publish(f"{name}[0]", ind + 1)
                        exchange = name
                        refs[index] = "s_[v]"
                        continue
                    refs[index] = (f"ak_ld(reinterpret_cast<const {DT[boundary.dtype]}*>(&{name}[v / {native}]),"
                                   f" v % {native})")
                    continue
                if any(driver == lane for driver, _, _ in coords):
                    self.emit(f"float {name}[{width}];", ind + 1)
                    self.emit("#pragma unroll", ind + 1)
                    self.emit(f"for (int w = 0; w < {width}; ++w) {name}[w] = ak_ld({src}, {address(' + w')});", ind + 1)
                    refs[index] = f"{name}[v]"
                else:
                    self.emit(f"const float {name} = ak_ld({src}, {address()});", ind + 1)
                    refs[index] = name

            if exchange:
                self.lamport_receive(f"{exchange}[0]", ind + 1, late_rearm=True)
            for si, _ in enumerate(tile.writes):
                self.emit(f"float result_{si}[{width}];", ind + 1)
            self.emit("#pragma unroll", ind + 1)
            self.emit(f"for (int v = 0; v < {width}; ++v) {{", ind + 1)
            for index, (op, data) in enumerate(tile.steps):
                if op == "EW":
                    fn, args = data
                    formula = BINARY_C[fn] if len(args) == 2 else UNARY_C[fn]
                    if self.kg.numerics_version:
                        formula = ROUNDED_BINARY_C.get(fn, formula)
                    expr = formula.format(*(refs[arg] for arg in args))
                    refs[index] = f"x_{index}"
                    self.emit(f"const float {refs[index]} = {expr};", ind + 2)
            for si, (_, result, _) in enumerate(tile.writes):
                self.emit(f"result_{si}[v] = {refs[result]};", ind + 2)
            self.emit("}", ind + 1)
            for si, (store, _, contiguous) in enumerate(tile.writes):
                if contiguous:
                    self.vector_store(store, f"result_{si}", width, lane, ctx, ind + 1)
                else:
                    tensor = store.attr["tensor"]
                    dtype = self.kg.dtypes.get(tensor, "bf16")
                    dst = f"reinterpret_cast<{DT[dtype]}*>(p.out[{self.outputs.index(tensor)}])"
                    self.emit("#pragma unroll", ind + 1)
                    self.emit(f"for (int w = 0; w < {width}; ++w) {{", ind + 1)
                    self.emit(f"const int c_{lane} = base_lane + w;", ind + 2)
                    self.emit(f"ak_st({dst}, {self._store_index(store, ctx)}, result_{si}[w]);", ind + 2)
                    self.emit("}", ind + 1)
            if exchange:
                # A peer cannot use slot n+2 until it has received our contribution for n+1.
                self.lamport_rearm(ind + 1)
            self.emit("}", ind)
            if partitions:
                ind -= 1
                self.emit("}", ind)

    def _global_index(self, st, ctx, lane=None, *, omit=None):
        """Address an I/O statement using its logical coordinates and physical storage strides."""
        axes = st.attr["axes"]
        storage = st.attr.get("storage", axes)
        indices = axes if st.op == "LOAD" else storage
        terms, stride = [], 1
        for axis, physical in zip(reversed(indices), reversed(storage)):
            coord = "base_lane" if axis == lane else f"c_{axis}"
            if axis != omit:
                terms.append(f"(long long)({self._physical_coordinate(st, axis, ctx, coord)}) * {stride}LL")
            stride *= self.sizes[physical]
        return " + ".join(reversed(terms)) or "0"

    def _store_index(self, st, ctx, lane=None):
        flat = self._global_index(st, ctx, lane=lane)
        if "point" not in st.attr:
            return flat
        index, axis, inner = st.attr["point"]
        slot = f"ak_slot_{self.inputs.index(index)}"
        extent = self.sizes[axis]
        return f"((({flat}) / {inner}LL) * {extent}LL + {slot}) * {inner}LL + ({flat}) % {inner}LL"

    def _physical_coordinate(self, st, axis, ctx, coord=None):
        index = self.offset_var(axis, ctx)
        if coord is not None:
            index += f" + {coord}"
        if axis == st.attr.get("part") and (offset := st.attr.get("offset", 0)):
            index += f" + {offset}"
        return index

    def _peer_read_address(self, st, ctx, dtype, ind, *, lane=None, suffix=""):
        axes = st.attr["axes"]
        row = axes[0]
        stride = math.prod(self.sizes[a] for a in st.attr.get("storage", axes)[1:])
        origin = self._physical_coordinate(st, row, ctx, f"c_{row}")
        rest = self._global_index(st, ctx, lane=lane, omit=row)
        return self._peer_address(self.inputs.index(st.attr["tensor"]), origin, stride, rest, dtype, ind, suffix)

    def vector_io(self, st, ctx, ind):
        """The 16-byte mover; convert native-width values after loading or before storing."""
        load = st.op == "LOAD"
        name = st.attr["tensor"]
        value = st.out if load else st.args[0]
        dtype = self.kg.inputs[name].dtype if load else self.kg.dtypes.get(name, "bf16")
        dt, width = DT[dtype], 16 // DTYPE_BYTES[dtype]
        index = self.inputs.index(name) if load else self.outputs.index(name)
        ptr = f"p.in[{index}]" if load else f"p.out[{index}]"
        mover = st.attr["mover"]
        self.emit(f"for (int i = threadIdx.x * {width}; i < {self.n(value)}; i += {self.nt * width}) {{", ind)
        self.emit("int r_ = i;", ind + 1)
        for a in reversed(value.axes):
            n = self.shape[value.name][a]
            self.emit(f"const int c_{a} = r_ % {n}; r_ /= {n};", ind + 1)
        if mover != "peer":
            addr = self._global_index(st, ctx) if load else self._store_index(st, ctx)
            self.emit(f"const long long gi = {addr};", ind + 1)
        if load:
            read = "ak::multimem_load_bf16x8" if mover == "mc_reduce" else "ak_ld16"
            address = (self._peer_read_address(st, ctx, dt, ind + 1) if mover == "peer"
                       else f"reinterpret_cast<const {dt}*>({ptr}) + gi")
            self.emit(f"const uint4 q = {read}({address});", ind + 1)
            self.emit("#pragma unroll", ind + 1)
            self.emit(f"for (int v = 0; v < {width}; ++v) {self.linear_ref(value, 'i + v')} = ak_ld(reinterpret_cast<const {dt}*>(&q), v);", ind + 1)
        else:
            self.emit("uint4 q;", ind + 1)
            self.emit("#pragma unroll", ind + 1)
            self.emit(f"for (int v = 0; v < {width}; ++v) ak_st(reinterpret_cast<{dt}*>(&q), v, {self.linear_ref(value, 'i + v')});", ind + 1)
            write = "ak::multimem_store16" if mover == "mc_store" else "ak_st16"
            self.emit(f"{write}(reinterpret_cast<{dt}*>({ptr}) + gi, q);", ind + 1)
        self.emit("}", ind)
        if mover == "mc_store":
            # the multicast stores reach every rank before the step's barrier: each thread orders its own (proxy), the
            # CTA barrier gathers them, one system-scope fence covers them all (cumulativity) -- a fence per thread
            # waited out the NVLink round trip 128 times per CTA (c3 M128: 247 us for an 19 us kernel)
            self.emit("ak::fence_proxy_alias(); __syncthreads(); if (threadIdx.x == 0) ak::fence_acq_rel_sys();", ind)

    def s_LOAD(self, st, ctx, ind):
        if st.out.name in self.inline_loads or st.out.name in self.aliases:
            return
        o = st.out
        name = st.attr["tensor"]
        bt = self.kg.inputs[name]
        axes = st.attr.get("axes", bt.axes)
        storage = st.attr.get("storage", axes)
        i = self.inputs.index(name)
        gst, acc = {}, 1
        for a, physical in zip(reversed(axes), reversed(storage)):
            gst[a] = acc
            acc *= self.sizes[physical]
        dt = DT[bt.dtype if bt.dtype in DT else "bf16"]
        mode = st.attr["mover"]
        row = axes[0] if axes else None
        if mode == "lamport":
            # one-shot Lamport all-reduce of a partial input (the 3-slot protocol): every element of my partial is
            # pushed into every peer's slot (bf16, -0.0 = empty), the peers' are polled in mine (bounded, ERR), summed;
            # the slot two ahead is re-armed.  src: flags -> my slot buffer [3][n][N], peer -> the peers' buffers,
            # epoch -> per-CTA call counters (slot = count mod 3, advanced once per launch), blk -> N, n, self
            gidx = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes) or "0"
            self.lamport.add(i)
            if self.tiles[id(st)] == "T4":
                self.lamport_vectors(st, i, gidx, ind)
                return

            def body(j):
                self.emit(f"const AkSrc& sr = p.src[{i}]; const long long gi = {gidx}; const long long N = sr.blk;", j)
                self.emit(f"const float own = ak_ld(({dt}*)p.in[{i}], gi);", j)
                self.emit("__nv_bfloat16 bb = __float2bfloat16(own); unsigned short bits = *(unsigned short*)&bb;", j)
                self.emit("if (bits == 0x8000u) bits = 0;", j)
                self.emit(f"const long long slot = lam_slot_{i};", j)
                self.emit("for (int pj = 0; pj < sr.n; ++pj) if (pj != sr.self)", j)
                self.emit("  ((volatile unsigned short*)sr.peer[pj])[(slot * sr.n + sr.self) * N + gi] = bits;", j)
                self.emit("float acc_ = own;", j)
                self.emit("for (int pj = 0; pj < sr.n; ++pj) if (pj != sr.self) {", j)
                self.emit("  const volatile unsigned short* q = (const volatile unsigned short*)sr.flags + (slot * sr.n + pj) * N + gi;", j)
                self.emit("  unsigned short v; long long c_ = 0;", j)
                self.emit("  while ((v = *q) == 0x8000u) { if (p.err && *(volatile unsigned*)p.err) break;", j)
                self.emit("    if (++c_ > (1LL << 26)) { if (p.err) atomicExch(p.err, 0x10000000u); break; } }", j)
                self.emit("  unsigned short vv = v; __nv_bfloat16 bv = *(__nv_bfloat16*)&vv; acc_ += __bfloat162float(bv); }", j)
                self.emit("for (int pj = 0; pj < sr.n; ++pj)", j)
                self.emit("  ((unsigned short*)sr.flags)[(((slot + 2) % 3) * sr.n + pj) * N + gi] = 0x8000u;", j)
                self.emit(f"{self.ref(o)} = acc_;", j)
            self.elem_loop(o.axes, self.shape[o.name], ind, body)
            self.sync(ind)
            return
        if self.tiles[id(st)] == "T4" and mode != "peer_sum":       # (a remote-read sum has its own vector form below)
            self.vector_io(st, ctx, ind)
            self.sync(ind)
            return
        if mode == "peer_axis":
            # every rank's copy, the leading (peer) axis selecting the rank (kernel/lower_ops._peer_fold: an lse-coupled
            # partial and its statistic merged inside this kernel); the other axes address the rank's local tensor
            pa = axes[0]
            rest = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes[1:]) or "0"
            pidx = f"({self.offset_var(pa, ctx)} + c_{pa})" if pa in o.axes else f"({self.offset_var(pa, ctx)})"

            def body(j):
                self.emit(f"const AkSrc& sr = p.src[{i}];", j)
                self.emit(f"{self.ref(o)} = ak_ld(({dt}*)sr.peer[{pidx}], {rest});", j)
            self.elem_loop(o.axes, self.shape[o.name], ind, body)
            self.sync(ind)
            return
        if mode == "peer_sum":
            # a partial input summed over the group's copies (a fused all-reduce: the remote-read hook)
            gidx = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes) or "0"
            if self.tiles[id(st)] == "T4" and bt.dtype == "bf16":
                self.peer_sum_vectors(st, i, gidx, ind)
                return

            def body(j):
                self.emit(f"const AkSrc& sr = p.src[{i}]; {DT[o.dtype]} acc_ = 0;", j)
                self.emit(f"for (int pj = 0; pj < sr.n; ++pj) acc_ += ak_ld(({dt}*)sr.peer[pj], {gidx});", j)
                self.emit(f"{self.ref(o)} = acc_;", j)
            self.elem_loop(o.axes, self.shape[o.name], ind, body)
            self.sync(ind)
            return
        if mode == "peer" and row is not None and row in o.axes:
            def body(j):
                address = self._peer_read_address(st, ctx, dt, j)
                self.emit(f"{self.ref(o)} = ak_ld({address}, 0);", j)
        else:
            gidx = self._global_index(st, ctx)

            def body(j):
                self.emit(f"{self.ref(o)} = ak_ld(({dt}*)p.in[{i}], {gidx});", j)
        self.elem_loop(o.axes, self.shape[o.name], ind, body)
        self.sync(ind)

    def lamport_vectors(self, st, i, gidx, ind):
        """The Lamport exchange of a partial input in 16-byte vectors (the 3-slot protocol): every
        vector of my partial this CTA reads is pushed into every peer's slot first (one exchange latency per launch),
        then each vector's sources are read together, the ones still holding the sentinel (-0.0) re-read until all have
        arrived (bounded: ERR), the slot two launches ahead re-armed, and the vector summed in rank order (every rank
        sums alike: the replicated result is the same on every rank).  The sum is materialized as the fp32 value."""
        o = st.out
        lane = o.axes[-1]
        shp = self.shape[o.name]
        n = math.prod(shp[a] for a in o.axes)
        one_round = n // 8 <= self.nt and not self.P.stages and not self.P.split
        if one_round:
            self.lamport_late.add(i)

        def coords(j):
            self.emit("int r_ = v_ * 8;", j)
            for a in reversed(o.axes):
                self.emit(f"const int c_{a} = r_ % {shp[a]}; r_ /= {shp[a]};", j)
            self.emit("(void)r_;", j)
        self.emit("{", ind)
        b = ind + 1
        self.emit(f"const AkSrc& sr = p.src[{i}]; const long long N = sr.blk; const long long slot = lam_slot_{i};", b)
        self.emit("const __nv_bfloat16* own_ = reinterpret_cast<const __nv_bfloat16*>(p.in[%d]);" % i, b)
        self.emit("unsigned short* box_ = (unsigned short*)sr.flags;", b)
        self.emit(f"for (int v_ = threadIdx.x; v_ < {n // 8}; v_ += {self.nt}) {{", b)
        coords(b + 1)
        self.emit(f"const long long gi = {gidx};", b + 1)
        self.emit("const uint4 own_q = ak_ld16(own_ + gi);", b + 1)
        self.lamport_publish("own_q", b + 1)
        if not one_round:
            # Multi-round tiles still publish every vector before any poll.
            self.emit("}", b)
            self.emit(f"for (int v_ = threadIdx.x; v_ < {n // 8}; v_ += {self.nt}) {{", b)
            coords(b + 1)
            self.emit(f"const long long gi = {gidx};", b + 1)
        self.lamport_receive("own_q" if one_round else "ak_ld16(own_ + gi)", b + 1)
        for v in range(8):
            self.emit(f"{self.ref(o, {lane: f'(c_{lane} + {v})'})} = s_[{v}];", b + 1)
        self.emit("}", b)
        self.emit("}", ind)
        self.sync(ind)

    def lamport_publish(self, own, ind):
        """Send a vector with the -0 sentinel stripped from its wire representation."""
        self.emit(f"uint4 q = {own}; unsigned* w_ = reinterpret_cast<unsigned*>(&q);", ind)
        self.emit("#pragma unroll", ind)
        self.emit("for (int k = 0; k < 4; ++k) {", ind)
        self.emit("  if ((w_[k] & 0xffffu) == 0x8000u) w_[k] &= 0xffff0000u;", ind)
        self.emit("  if ((w_[k] >> 16) == 0x8000u) w_[k] &= 0x0000ffffu;", ind)
        self.emit("}", ind)
        self.emit("for (int pj = 0; pj < sr.n; ++pj) if (pj != sr.self)", ind)
        self.emit("  ak_st16((__nv_bfloat16*)sr.peer[pj] + (slot * sr.n + sr.self) * N + gi, q);", ind)

    def lamport_receive(self, own, ind, *, late_rearm=False):
        """Poll the same 3 slots, re-arm the safe slot and keep rank-order sums in registers (one vector per rank of
        the mesh)."""
        W = self.kg.world
        self.emit(f"uint4 q_[{W}];", ind)
        self.emit("#pragma unroll", ind)
        self.emit(f"for (int pj = 0; pj < {W}; ++pj) if (pj < sr.n)", ind)
        self.emit(f"  q_[pj] = pj == sr.self ? {own} : ak_ldv16(box_ + (slot * sr.n + pj) * N + gi);", ind)
        self.emit("for (long long c_ = 0; ; ++c_) {", ind)
        self.emit("bool hole = false;", ind + 1)
        self.emit("#pragma unroll", ind + 1)
        self.emit(f"for (int pj = 0; pj < {W}; ++pj) if (pj < sr.n && pj != sr.self && ak_lam_hole(q_[pj])) {{", ind + 1)
        if late_rearm:
            self.emit("  q_[pj] = ak_ldv16(box_ + (slot * sr.n + pj) * N + gi);", ind + 1)
            self.emit("  hole |= ak_lam_hole(q_[pj]); }", ind + 1)
        else:
            self.emit("  hole = true; q_[pj] = ak_ldv16(box_ + (slot * sr.n + pj) * N + gi); }", ind + 1)
        self.emit("if (!hole) break;", ind + 1)
        self.emit("if ((c_ & 1023) == 0 && p.err && *(volatile unsigned*)p.err) break;", ind + 1)
        self.emit("if (c_ > (1LL << 26)) { if (p.err) atomicExch(p.err, 0x10000000u); break; }", ind + 1)
        self.emit("}", ind)
        if not late_rearm:
            self.lamport_rearm(ind)
        self.emit("float s_[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};", ind)
        self.emit("#pragma unroll", ind)
        self.emit(f"for (int pj = 0; pj < {W}; ++pj) if (pj < sr.n) {{", ind)
        self.emit("  const __nv_bfloat16* h_ = reinterpret_cast<const __nv_bfloat16*>(&q_[pj]);", ind)
        self.emit("  #pragma unroll", ind)
        self.emit("  for (int k = 0; k < 8; ++k) s_[k] += __bfloat162float(h_[k]); }", ind)

    def lamport_rearm(self, ind):
        self.emit("for (int pj = 0; pj < sr.n; ++pj) if (pj != sr.self)", ind)
        self.emit("  ak_st16((__nv_bfloat16*)box_ + (((slot + 2) % 3) * sr.n + pj) * N + gi, "
                  "make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u));", ind)

    def peer_sum_vectors(self, st, i, gidx, ind):
        """A partial input summed over the group's copies in 16-byte vectors: every copy's vector read together, summed
        in rank order (the same order on every rank: a replicated result), materialized as the fp32 value."""
        o = st.out
        lane = o.axes[-1]
        shp = self.shape[o.name]
        n = math.prod(shp[a] for a in o.axes)
        LW = self.kg.world
        self.emit("{", ind)
        b = ind + 1
        self.emit(f"const AkSrc& sr = p.src[{i}];", b)
        self.emit(f"for (int v_ = threadIdx.x; v_ < {n // 8}; v_ += {self.nt}) {{", b)
        self.emit("int r_ = v_ * 8;", b + 1)
        for a in reversed(o.axes):
            self.emit(f"const int c_{a} = r_ % {shp[a]}; r_ /= {shp[a]};", b + 1)
        self.emit("(void)r_;", b + 1)
        self.emit(f"const long long gi = {gidx};", b + 1)
        self.emit(f"uint4 q_[{LW}];", b + 1)
        self.emit("#pragma unroll", b + 1)
        self.emit(f"for (int pj = 0; pj < {LW}; ++pj) if (pj < sr.n) q_[pj] = ak_ld16((const __nv_bfloat16*)sr.peer[pj] + gi);", b + 1)
        self.emit("float s_[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};", b + 1)
        self.emit("#pragma unroll", b + 1)
        self.emit(f"for (int pj = 0; pj < {LW}; ++pj) if (pj < sr.n) {{", b + 1)
        self.emit("  const __nv_bfloat16* h_ = reinterpret_cast<const __nv_bfloat16*>(&q_[pj]);", b + 1)
        self.emit("  #pragma unroll", b + 1)
        self.emit("  for (int k = 0; k < 8; ++k) s_[k] += __bfloat162float(h_[k]); }", b + 1)
        for v in range(8):
            self.emit(f"{self.ref(o, {lane: f'(c_{lane} + {v})'})} = s_[{v}];", b + 1)
        self.emit("}", b)
        self.emit("}", ind)
        self.sync(ind)

    def wait_copy(self, st, ctx, ind):
        if st.attr["event"] != "copy":
            raise EngineError(f"unknown input event {st.attr['event']}")
        i = self.inputs.index(st.attr["tensor"])
        row = st.attr["axis"]
        r0 = self._physical_coordinate(st, row, ctx)
        self.emit("{", ind)
        self.emit(f"const AkSrc& sr = p.src[{i}];", ind + 1)
        self.emit(f"for (long long r = {r0}; r < {r0} + {self.ext(row, ctx)}; ) {{", ind + 1)
        self.emit("const int ow = (int)(r / sr.blk); const long long pt = (r - ow * sr.blk) * sr.chunks / sr.blk;", ind + 2)
        self.emit("if (ow != sr.self) { const int slot = sr.pad ? (ow < sr.self ? ow : ow - 1) : (ow - sr.self + sr.n) % sr.n - 1;", ind + 2)
        self.emit("  ak_spin_ge(sr.flags + slot * sr.chunks + pt, *sr.epoch, p.err); }", ind + 2)
        self.emit("r = ow * sr.blk + (pt + 1) * sr.blk / sr.chunks;", ind + 2)
        self.emit("}", ind + 1)
        self.emit("}", ind)

    def s_WAIT(self, st, ctx, ind):
        self.emit("if (threadIdx.x == 0) {", ind)
        self.wait_copy(st, ctx, ind + 1)
        self.emit("}", ind)
        self.sync(ind)

    def s_EW(self, st, ctx, ind):
        if self.tiles[id(st)] == "T4":
            self.vector_ew((st,), ctx, ind)
        else:
            self.elem_loop(st.out.axes, self.shape[st.out.name], ind, self.ew_body(st, ctx))
        self.sync(ind)

    def ew_body(self, st, ctx):
        o = st.out
        fn = st.attr["fn"]
        if fn == "mask":
            mi = self.nmask
            self.nmask += 1
            r, c = st.attr["row"], st.attr["col"]

            def pos(a, mp, slot):
                g = f"({self.offset_var(a, ctx)} + c_{a})"
                if mp[0] == "block":
                    return f"({g} + {int(mp[1])}LL + p.base[{slot}])"
                if mp[0] == "regions":
                    count = int(mp[1])
                    base = 2 * self.nmask
                    self.nmask += count
                    self.position_regions.append((a, base, count))
                    delta = f"p.base[{base + 2 * count - 1}]"
                    for i in range(count - 2, -1, -1):
                        at = base + 2 * i
                        delta = f"({g} < p.base[{at}] ? p.base[{at + 1}] : {delta})"
                    return f"({g} + {delta})"
                C, W, dev = int(mp[1]), int(mp[2]), int(mp[3])
                return f"(({g}) < {C} ? {dev * C}LL + ({g}) : {(2 * W - 1 - dev) * C}LL + ({g}) - {C}) + p.base[{slot}]"
            win = st.attr.get("window")

            def body(j):
                self.emit(f"const long long pr = {pos(r, st.attr['row_map'], 2 * mi)}, pc = {pos(c, st.attr['col_map'], 2 * mi + 1)};", j)
                cond = "pr >= pc" + (f" && pr - pc < {int(win)}" if win is not None else "")
                self.emit(f"{self.ref(o)} = ({cond}) ? {self.ref(st.args[0])} : (-INFINITY);", j)
        elif fn == "concat":
            axis, parts = st.attr["axis"], st.attr["parts"]

            def body(j):
                index = f"({self.offset_var(axis, ctx)} + c_{axis})"
                off, value = 0, ("0LL" if o.dtype == "int64" else "0" if o.dtype == "int32" else "0.f")
                pieces = []
                for part, arg in zip(parts, st.args):
                    size = self.kg.axes[part]
                    pieces.append((off, off + size, self.ref(arg, {part: f"({index} - {off})"})))
                    off += size
                for start, end, ref in reversed(pieces):
                    value = f"({index} >= {start} && {index} < {end} ? {ref} : {value})"
                self.emit(f"{self.ref(o)} = {value};", j)
        elif fn == "restrict":
            axis, part, offset = st.attr["axis"], st.attr["part"], st.attr["offset"]

            def body(j):
                # (part None: a point read, the one index offset of the axis)
                index = f"{offset}" if part is None else f"({self.offset_var(part, ctx)} + c_{part} + {offset})"
                self.emit(f"{self.ref(o)} = {self.ref(st.args[0], {axis: index})};", j)
        elif fn in BINARY_C:
            binary = BINARY_C[fn]
            if self.kg.numerics_version and o.dtype == "fp32":
                # Preserve each declared rounding point through CUDA instruction selection.
                binary = ROUNDED_BINARY_C.get(fn, binary)

            def body(j):
                self.emit(f"{self.ref(o)} = {binary.format(self.ref(st.args[0]), self.ref(st.args[1]))};", j)
        else:
            def body(j):
                self.emit(f"{self.ref(o)} = {UNARY_C[fn].format(self.ref(st.args[0]))};", j)
        return body

    def vector_ew(self, group, ctx, ind):
        """A vector region keeps intermediate expressions in registers, optionally ending in a row reduce or in
        vector stores of its values.  When each thread's share of the tile is a few vectors (selection.hoist_trips),
        all of its loads are issued before any is consumed (the register-resident form of the ew row kernel)."""
        if group[-1].op == "RED":
            self.row_reduce(group[-1], ctx, ind, group[:-1])
            return
        self.consts.update({st.out.name: st.attr["value"] for st in group if st.op == "CONST"})
        lane, width, _, _ = self._vector_args(group)
        o = region_domain(group)
        n, step = self.n(o), self.nt * width
        trips = self._hoist(group, n)

        def coordinates(j):
            self.emit("int r_ = i;", j)
            for a in reversed(o.axes):
                coord = "base_lane" if a == lane else f"c_{a}"
                self.emit(f"const int {coord} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", j)
        if trips:
            self.emit("{", ind)
            self.hoisted_decls(group, trips, ind + 1)
            for phase in ("load", "compute"):
                self.emit("#pragma unroll", ind + 1)
                self.emit(f"for (int it = 0; it < {trips}; ++it) {{", ind + 1)
                self.emit(f"const int i = (threadIdx.x + it * {self.nt}) * {width};", ind + 2)
                coordinates(ind + 2)
                if phase == "load":
                    self.vector_loads(group, ctx, ind + 2, "it")
                else:
                    self.vector_values(group, ctx, ind + 2, slot="it")
                self.emit("}", ind + 1)
            self.emit("}", ind)
            return
        self.emit(f"for (int i = threadIdx.x * {width}; i < {n}; i += {step}) {{", ind)
        coordinates(ind + 1)
        self.vector_values(group, ctx, ind + 1)
        self.emit("}", ind)

    def carried_name(self, name):
        return "CR_" + re.sub(r"\W", "_", name)

    def held_index(self, slot):
        """a region's step in the held registers: a plain region's unrolled step covers all its rows, a row
        reduction's step is row * steps_per_row + it"""
        return f"row * {self.held_row} + {slot}" if self.held_row else slot

    def region_shares(self, group):
        """whether a vector region exchanges data with other threads through shared memory, or stores (the barrier
        after it orders those accesses; a region reading only its inline loads and registers and writing registers
        needs none)"""
        produced = {st.out.name for st in group if st.op == "EW"}
        if any(st.op == "STORE" for st in group) or any(n in self.off for n in produced):
            return True
        return any(a.name in self.off for st in group if st.op == "EW" for a in st.args
                   if a.name not in produced and a.name not in self.inline_loads and a.name not in self.carried)

    def _hoist(self, group, lanes):
        """hoisted steps per thread of the region's vector loop over `lanes` elements (0: step by step)"""
        lane, width, _, args = self._vector_args(group)
        chunks = sum(width // (16 // DTYPE_BYTES[self.kg.inputs[self.inline_loads[a.name].attr["tensor"]].dtype])
                     for a in args.values() if a.name in self.inline_loads and a.name not in self.reuse and lane in a.axes)
        return hoist_trips(lanes, self.nt, width, chunks)

    def _vector_args(self, group):
        """(lane, width, EW statements, {name: TVal} read by the lane loop) of a vector region"""
        ews = [st for st in group if st.op == "EW"]
        lane = region_domain(group).axes[-1]
        width = self.widths.get(id(group[0])) or vector_width(group, self.kg, self.inline_loads)
        produced = {st.out.name for st in ews}
        args = {a.name: a for st in ews for a in st.args if a.name not in produced and a.name not in self.consts}
        return lane, width, ews, args

    def _inline_source(self, i, a, lane, ctx, ind):
        """src_<i>: the inline load's address at the current coordinates; (C type, values per 16 bytes)"""
        load = self.inline_loads[a.name]
        name = load.attr["tensor"]
        dtype = self.kg.inputs[name].dtype
        dt, nv = DT[dtype], 16 // DTYPE_BYTES[dtype]
        if load.attr["mover"] == "peer":
            address = self._peer_read_address(load, ctx, dt, ind, lane=lane, suffix=f"_{i}")
        else:
            offset = self._global_index(load, ctx, lane=lane)
            address = f"reinterpret_cast<const {dt}*>(p.in[{self.inputs.index(name)}]) + {offset}"
        self.emit(f"const {dt}* src_{i} = {address};", ind)
        return dt, nv

    def hoisted_decls(self, group, trips, ind):
        """registers holding every unrolled step's raw vector loads (HQ_<arg>[step][16-byte chunk])"""
        lane, width, _, args = self._vector_args(group)
        for i, a in enumerate(args.values()):
            if a.name in self.inline_loads and a.name not in self.reuse and lane in a.axes:
                nv = 16 // DTYPE_BYTES[self.kg.inputs[self.inline_loads[a.name].attr["tensor"]].dtype]
                self.emit(f"uint4 HQ_{i}[{trips}][{width // nv}];", ind)

    def vector_loads(self, group, ctx, ind, slot):
        """issue one unrolled step's vector loads into the hoisted registers"""
        lane, width, _, args = self._vector_args(group)
        for i, a in enumerate(args.values()):
            if a.name in self.inline_loads and a.name not in self.reuse and lane in a.axes:
                _, nv = self._inline_source(i, a, lane, ctx, ind)
                for u in range(width // nv):
                    self.emit(f"HQ_{i}[{slot}][{u}] = ak_ld16(src_{i} + {u * nv});", ind)
                    if a.name in self.raw_held:          # a later region reads these elements again
                        self.emit(f"{self.carried_name(a.name)}[{self.held_index(slot)}][{u}] = HQ_{i}[{slot}][{u}];", ind)

    def vector_values(self, group, ctx, ind, consume=None, slot=None):
        """Print the common lane expressions with vector inputs and scalar broadcasts loaded once.  slot: the
        unrolled step whose vector loads were hoisted (vector_loads); the region's STOREs write from registers."""
        lane, width, ews, args = self._vector_args(group)
        refs = {}
        for i, a in enumerate(args.values()):
            load = self.inline_loads.get(a.name)
            if lane in a.axes:
                self.emit(f"float4 arg_{i}[{width // 4}];", ind)
                refs[a.name] = f"reinterpret_cast<const float*>(arg_{i})[v]"
            if load is not None:
                if lane not in a.axes:
                    self._inline_source(i, a, lane, ctx, ind)
                    self.emit(f"const float arg_{i} = ak_ld(src_{i}, 0);", ind)
                    refs[a.name] = f"arg_{i}"
                    continue
                if a.name in self.reuse:                 # an earlier region's raw loads of these elements
                    if slot is None:
                        raise EngineError(f"{a.name}: reused loads read outside their unrolled lane mapping")
                    dt = DT[self.kg.inputs[load.attr["tensor"]].dtype]
                    nv = 16 // DTYPE_BYTES[self.kg.inputs[load.attr["tensor"]].dtype]
                    held = f"{self.carried_name(self.reuse[a.name])}[{self.held_index(slot)}]"
                    chunk = lambda u, held=held, nv=nv: f"{held}[u / {nv}]"      # noqa: E731
                elif slot is None:
                    dt, nv = self._inline_source(i, a, lane, ctx, ind)
                    chunk = lambda u, i=i: f"ak_ld16(src_{i} + u)"      # noqa: E731
                else:
                    dt = DT[self.kg.inputs[load.attr["tensor"]].dtype]
                    nv = 16 // DTYPE_BYTES[self.kg.inputs[load.attr["tensor"]].dtype]
                    chunk = lambda u, i=i, nv=nv: f"HQ_{i}[{slot}][u / {nv}]"      # noqa: E731
                self.emit("#pragma unroll", ind)
                self.emit(f"for (int u = 0; u < {width}; u += {nv}) {{", ind)
                self.emit(f"const uint4 q = {chunk(0)};", ind + 1)
                self.emit("#pragma unroll", ind + 1)
                self.emit(f"for (int v = 0; v < {nv}; ++v) reinterpret_cast<float*>(arg_{i})[u + v] = ak_ld(reinterpret_cast<const {dt}*>(&q), v);", ind + 1)
                self.emit("}", ind)
            elif a.name in self.carried:             # an earlier region's value, held by this thread in registers
                if slot is None or self.carried[a.name][1] != width:
                    raise EngineError(f"{a.name}: carried registers read outside their unrolled lane mapping")
                for u in range(width // 4):
                    self.emit(f"arg_{i}[{u}] = {self.carried_name(a.name)}[{slot}][{u}];", ind)
            elif lane in a.axes:
                for u in range(width // 4):
                    ref = self.ref(a, {lane: f"(base_lane + {u * 4})"})
                    self.emit(f"arg_{i}[{u}] = *reinterpret_cast<const float4*>(&{ref});", ind)
            else:
                self.emit(f"const float arg_{i} = {self.ref(a)};", ind)
                refs[a.name] = f"arg_{i}"
        results, scalar, vector = {}, [], []
        for i, st in enumerate(ews):
            if lane in st.out.axes:
                self.emit(f"float4 result_{i}[{width // 4}];", ind)
                refs[st.out.name] = f"reinterpret_cast<float*>(result_{i})[v]"
                vector.append(st)
            else:
                self.emit(f"float result_{i};", ind)
                refs[st.out.name] = f"result_{i}"
                scalar.append(st)
            results[st.out.name] = f"result_{i}"
        previous, self.reg_refs = self.reg_refs, refs
        for st in scalar:
            self.ew_body(st, ctx)(ind)
        self.emit("#pragma unroll", ind)
        self.emit(f"for (int v = 0; v < {width}; ++v) {{", ind)
        self.emit(f"const int c_{lane} = base_lane + v;", ind + 1)
        for st in vector:
            self.emit("{", ind + 1)
            self.ew_body(st, ctx)(ind + 2)
            self.emit("}", ind + 1)
        if consume is not None:
            consume(ind + 1)
        self.reg_refs = previous
        self.emit("}", ind)
        for i, st in enumerate(ews):
            if st.out.name in self.carried:
                if slot is None or self.carried[st.out.name][1] != width:
                    raise EngineError(f"{st.out.name}: carried registers written outside their unrolled lane mapping")
                for u in range(width // 4):
                    self.emit(f"{self.carried_name(st.out.name)}[{slot}][{u}] = result_{i}[{u}];", ind)
            elif st.out.name not in self.registers:
                for u in range(width // 4):
                    ref = self.ref(st.out, {lane: f"(base_lane + {u * 4})"})
                    self.emit(f"*reinterpret_cast<float4*>(&{ref}) = result_{i}[{u}];", ind)
        for st in group:
            if st.op == "STORE":
                self.vector_store(st, results[st.args[0].name], width, lane, ctx, ind)

    def vector_store(self, st, result, width, lane, ctx, ind):
        """a region's STORE: its lane vector written from registers (16-byte stores when the width allows)"""
        name = st.attr["tensor"]
        dtype = self.kg.dtypes.get(name, "bf16")
        dt, nv = DT[dtype], 16 // DTYPE_BYTES[dtype]
        self.emit(f"{{ {dt}* dst = reinterpret_cast<{dt}*>(p.out[{self.outputs.index(name)}]) + "
                  f"{self._store_index(st, ctx, lane=lane)};", ind)
        values = f"reinterpret_cast<const float*>({result})"
        if width % nv == 0:
            for u in range(0, width, nv):
                self.emit("{ uint4 q;", ind + 1)
                self.emit("#pragma unroll", ind + 2)
                self.emit(f"for (int v = 0; v < {nv}; ++v) ak_st(reinterpret_cast<{dt}*>(&q), v, {values}[{u} + v]);", ind + 2)
                self.emit(f"ak_st16(dst + {u}, q); }}", ind + 2)
        else:
            self.emit("#pragma unroll", ind + 1)
            self.emit(f"for (int v = 0; v < {width}; ++v) ak_st(dst, v, {values}[v]);", ind + 1)
        self.emit("}", ind)

    def s_RED(self, st, ctx, ind):
        o = st.out
        (x,) = st.args
        a = st.attr["along"]
        n = self.shape[x.name][a]
        mx = st.attr["op"] == "max"
        if self.tiles[id(st)] == "T4":
            if x.axes[-1] == a:
                self.row_reduce(st, ctx, ind)
            else:
                self.column_reduce(st, ind)
            return

        def body(j):
            self.emit(f"float acc = {'(-INFINITY)' if mx else '0.f'};", j)
            self.emit(f"for (int c_{a} = 0; c_{a} < {n}; ++c_{a}) {{ const float x_ = {self.ref(x)}; "
                      f"acc = {'fmaxf(acc, x_)' if mx else 'acc + x_'}; }}", j)
            self.emit(f"{self.ref(o)} = acc;", j)
        self.elem_loop(o.axes, self.shape[o.name], ind, body)
        self.sync(ind)

    def column_reduce(self, st, ind):
        """The EW column tile: two contiguous columns per lane, warps split the reduction axis."""
        o, x = st.out, st.args[0]
        axis = st.attr["along"]
        n = self.shape[x.name][axis]
        maximum = st.attr["op"] == "max"
        init = "(-INFINITY)" if maximum else "0.f"

        def combine(a, b):
            return f"fmaxf({a}, {b})" if maximum else f"({a} + {b})"
        self.emit(f"for (int c0 = 0; c0 < {self.n(o)}; c0 += 64) {{", ind)
        self.emit("const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;", ind + 1)
        self.emit("const int col = c0 + lane * 2;", ind + 1)
        self.emit(f"float a0 = {init}, a1 = {init};", ind + 1)
        self.emit(f"if (col < {self.n(o)}) {{", ind + 1)
        self.emit("int r_ = col;", ind + 2)
        for a in reversed(o.axes):
            self.emit(f"const int c_{a} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", ind + 2)
        self.emit(f"for (int c_{axis} = warp; c_{axis} < {n}; c_{axis} += {self.nw}) {{", ind + 2)
        self.emit(f"const float2 q = *reinterpret_cast<const float2*>(&{self.ref(x)});", ind + 3)
        self.emit(f"a0 = {combine('a0', 'q.x')}; a1 = {combine('a1', 'q.y')};", ind + 3)
        self.emit("}", ind + 2)
        self.emit("}", ind + 1)
        self.emit("float* red_s = reinterpret_cast<float*>(SX);", ind + 1)
        self.emit("red_s[warp * 64 + lane * 2] = a0; red_s[warp * 64 + lane * 2 + 1] = a1;", ind + 1)
        self.sync(ind + 1)
        self.emit(f"for (int col_ = threadIdx.x; col_ < 64 && c0 + col_ < {self.n(o)}; col_ += {self.nt}) {{", ind + 1)
        self.emit("float acc = red_s[col_];", ind + 2)
        self.emit(f"for (int w = 1; w < {self.nw}; ++w) acc = {combine('acc', 'red_s[w * 64 + col_]')};", ind + 2)
        self.emit(f"{self.linear_ref(o, 'c0 + col_')} = acc;", ind + 2)
        self.emit("}", ind + 1)
        self.sync(ind + 1)
        self.emit("}", ind)

    def row_reduce(self, st, ctx, ind, expressions=()):
        """The EW row tile's shuffle/shared reduction, over one contiguous KProg value row."""
        o, x = st.out, st.args[0]
        n = self.shape[x.name][st.attr["along"]]
        width = vector_width(expressions, self.kg, self.inline_loads) if expressions else 4
        maximum = st.attr["op"] == "max"
        init = "(-INFINITY)" if maximum else "0.f"

        def combine(a, b):
            return f"fmaxf({a}, {b})" if maximum else f"({a} + {b})"
        held = any(a.name in self.reuse or a.name in self.raw_held for e in expressions if e.op == "EW" for a in e.args)
        trips = self._hoist(expressions, n) if expressions else 0
        if not held and not trips and self.n(o) > 1 and n <= 32 * width * 4:
            self._warp_row_reduce(o, x, n, width, init, combine, ctx, ind, expressions)
            return
        if held:
            self.emit("#pragma unroll", ind)         # the held registers are indexed by row
        self.emit(f"for (int row = 0; row < {self.n(o)}; ++row) {{", ind)
        if expressions:
            self.emit("int r_ = row;", ind + 1)
            for a in reversed(o.axes):
                self.emit(f"const int c_{a} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", ind + 1)
        self.emit(f"float acc = {init};", ind + 1)
        step = self.nt * width
        if trips:
            # the row's share of each thread is a few vectors: every load is issued before the first is consumed
            self.held_row = trips
            self.emit("{", ind + 1)
            self.hoisted_decls(expressions, trips, ind + 2)
            for phase in ("load", "compute"):
                self.emit("#pragma unroll", ind + 2)
                self.emit(f"for (int it = 0; it < {trips}; ++it) {{", ind + 2)
                self.emit(f"const int base_lane = (threadIdx.x + it * {self.nt}) * {width};", ind + 3)
                if phase == "load":
                    self.vector_loads(expressions, ctx, ind + 3, "it")
                else:
                    self.vector_values(expressions, ctx, ind + 3,
                                       lambda j: self.emit(f"acc = {combine('acc', self.ref(x))};", j), slot="it")
                self.emit("}", ind + 2)
            self.emit("}", ind + 1)
            self.held_row = None
        else:
            self.emit(f"for (int k = threadIdx.x * {width}; k < {n}; k += {step}) {{", ind + 1)
            if expressions:
                self.emit("const int base_lane = k;", ind + 2)
                self.vector_values(expressions, ctx, ind + 2, lambda j: self.emit(f"acc = {combine('acc', self.ref(x))};", j))
            else:
                ref = self.linear_ref(x, f"row * {n} + k")
                self.emit(f"const float4 q = *reinterpret_cast<const float4*>(&{ref});", ind + 2)
                for c in "xyzw":
                    self.emit(f"acc = {combine('acc', f'q.{c}')};", ind + 2)
            self.emit("}", ind + 1)
        self.emit(f"for (int d = 16; d > 0; d >>= 1) acc = {combine('acc', '__shfl_xor_sync(0xffffffff, acc, d)')};", ind + 1)
        self.emit("float* red_s = reinterpret_cast<float*>(SX);", ind + 1)
        self.emit("if ((threadIdx.x & 31) == 0) red_s[threadIdx.x >> 5] = acc;", ind + 1)
        self.sync(ind + 1)
        self.emit(f"acc = threadIdx.x < {self.nw} ? red_s[threadIdx.x] : {init};", ind + 1)
        self.emit("if (threadIdx.x < 32) {", ind + 1)
        self.emit(f"for (int d = 16; d > 0; d >>= 1) acc = {combine('acc', '__shfl_xor_sync(0xffffffff, acc, d)')};", ind + 2)
        self.emit("}", ind + 1)
        self.emit(f"if (threadIdx.x == 0) {self.linear_ref(o, 'row')} = acc;", ind + 1)
        self.sync(ind + 1)
        self.emit("}", ind)

    def _warp_row_reduce(self, o, x, n, width, init, combine, ctx, ind, expressions):
        """Rows of at most four vector steps per lane: one warp per row (a grid stride over the rows), reduced by
        shuffles alone, one barrier after all rows -- the block-wide form leaves all but n / width threads idle and
        takes two barriers per row"""
        self.emit("{", ind)
        self.emit("const int wl_ = threadIdx.x & 31, ww_ = threadIdx.x >> 5;", ind + 1)
        self.emit(f"for (int row = ww_; row < {self.n(o)}; row += {self.nw}) {{", ind + 1)
        if expressions:
            self.emit("int r_ = row;", ind + 2)
            for a in reversed(o.axes):
                self.emit(f"const int c_{a} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", ind + 2)
        self.emit(f"float acc = {init};", ind + 2)
        self.emit(f"for (int k = wl_ * {width}; k < {n}; k += {32 * width}) {{", ind + 2)
        if expressions:
            self.emit("const int base_lane = k;", ind + 3)
            self.vector_values(expressions, ctx, ind + 3, lambda j: self.emit(f"acc = {combine('acc', self.ref(x))};", j))
        else:
            ref = self.linear_ref(x, f"row * {n} + k")
            self.emit(f"const float4 q = *reinterpret_cast<const float4*>(&{ref});", ind + 3)
            for c in "xyzw":
                self.emit(f"acc = {combine('acc', f'q.{c}')};", ind + 3)
        self.emit("}", ind + 2)
        self.emit(f"for (int d = 16; d > 0; d >>= 1) acc = {combine('acc', '__shfl_xor_sync(0xffffffff, acc, d)')};", ind + 2)
        self.emit(f"if (wl_ == 0) {self.linear_ref(o, 'row')} = acc;", ind + 2)
        self.emit("}", ind + 1)
        self.emit("}", ind)
        self.sync(ind)

    def s_MMA(self, st, ctx, ind, fragment=None):
        o = st.out
        A, B = st.args
        k = st.attr["k"]
        batch = [a for a in o.axes if a in A.axes and a in B.axes]
        Ma = [a for a in A.axes if a != k and a not in batch]
        Na = [a for a in B.axes if a != k and a not in batch]
        sa, sb = self.shape[A.name], self.shape[B.name]
        so = self.shape[o.name]
        M = math.prod(sa[a] for a in Ma) if Ma else 1
        N = math.prod(sb[a] for a in Na) if Na else 1
        K = sa[k]
        Mp, Np = (M + 15) // 16 * 16, (N + 7) // 8 * 8
        Bp = (N + 15) // 16 * 16 if fragment else Np
        Kb = min(KB, (K + 15) // 16 * 16)
        nb = math.prod(so[a] for a in batch) if batch else 1

        def decompose(axes, shp, var, ind2):
            self.emit(f"int r2_ = {var};", ind2)
            for a in reversed(axes):
                self.emit(f"const int c_{a} = r2_ % {shp[a]}; r2_ /= {shp[a]};", ind2)
            self.emit("(void)r2_;", ind2)
        # zero the result
        if not fragment:
            self.elem_loop(o.axes, so, ind, lambda j: self.emit(f"{self.ref(o)} = 0.f;", j))
        self.emit(f"for (int bi = 0; bi < {nb}; ++bi) {{", ind)
        decompose(batch, so, "bi", ind + 1)
        if fragment:
            self.emit(f"float FR_{o.name}[{fragment['slots']}][4];", ind + 1)
            self.emit("#pragma unroll", ind + 1)
            self.emit(f"for (int j = 0; j < {fragment['slots']}; ++j) "
                      f"FR_{o.name}[j][0] = FR_{o.name}[j][1] = FR_{o.name}[j][2] = FR_{o.name}[j][3] = 0.f;", ind + 1)
        self.emit(f"for (int k0 = 0; k0 < {K}; k0 += {Kb}) {{", ind + 1)
        j = ind + 2
        # stage A (M x Kb, bf16, row-major) and B (N x Kb) with zero padding
        self.emit("__nv_bfloat16* As = (__nv_bfloat16*)SX; __nv_bfloat16* Bs = As + " + f"{Mp * Kb};", j)
        self.emit(f"for (int e = threadIdx.x; e < {Mp * Kb}; e += {self.nt}) {{", j)
        self.emit(f"const int m = e / {Kb}, kk = e % {Kb}; float v = 0.f;", j + 1)
        self.emit(f"if (m < {M} && k0 + kk < {K}) {{", j + 1)
        decompose(Ma, sa, "m", j + 2)
        self.emit(f"const int c_{k} = k0 + kk; v = {self.ref(A)};", j + 2)
        self.emit("}", j + 1)
        self.emit("As[e] = __float2bfloat16(v);", j + 1)
        self.emit("}", j)
        self.emit(f"for (int e = threadIdx.x; e < {Bp * Kb}; e += {self.nt}) {{", j)
        self.emit(f"const int n = e / {Kb}, kk = e % {Kb}; float v = 0.f;", j + 1)
        self.emit(f"if (n < {N} && k0 + kk < {K}) {{", j + 1)
        decompose(Na, sb, "n", j + 2)
        self.emit(f"const int c_{k} = k0 + kk; v = {self.ref(B)};", j + 2)
        self.emit("}", j + 1)
        self.emit("Bs[e] = __float2bfloat16(v);", j + 1)
        self.emit("}", j)
        self.sync(j)
        # warps over 16 x 8 output tiles
        mt, nt = Mp // 16, Np // 8
        if fragment:
            self.emit("#pragma unroll", j)
            self.emit(f"for (int slot = 0; slot < {fragment['slots']}; ++slot) {{", j)
            self.emit(f"const int t = threadIdx.x / 32 + slot * {self.nw}; if (t >= {mt * nt}) continue;", j + 1)
        else:
            self.emit(f"for (int t = threadIdx.x / 32; t < {mt * nt}; t += {self.nw}) {{", j)
        self.emit(f"const int m0 = (t / {nt}) * 16, n0 = (t % {nt}) * 8;", j + 1)
        self.emit("const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;", j + 1)
        self.emit(f"float* d = FR_{o.name}[slot];" if fragment else "float d[4] = {0.f, 0.f, 0.f, 0.f};", j + 1)
        self.emit(f"for (int kq = 0; kq < {Kb}; kq += 16) {{", j + 1)
        if fragment:
            self.emit("uint32_t af[4], bf[4];", j + 2)
            self.emit(f"ak_ldm4<false>(af, As + (m0 + (lane & 7) + (((lane >> 3) & 1) << 3)) * {Kb} + kq + (lane >> 4) * 8);", j + 2)
            self.emit(f"ak_ldm4<false>(bf, Bs + (n0 / 16 * 16 + (lane & 7) + ((lane >> 4) << 3)) * {Kb} + kq + ((lane >> 3) & 1) * 8);", j + 2)
            self.emit("ak_mma(d, af, bf[(n0 & 8) ? 2 : 0], bf[(n0 & 8) ? 3 : 1]);", j + 2)
        else:
            self.emit(f"const uint32_t a0 = *(const uint32_t*)&As[(m0 + gid) * {Kb} + kq + tig * 2];", j + 2)
            self.emit(f"const uint32_t a1 = *(const uint32_t*)&As[(m0 + gid + 8) * {Kb} + kq + tig * 2];", j + 2)
            self.emit(f"const uint32_t a2 = *(const uint32_t*)&As[(m0 + gid) * {Kb} + kq + tig * 2 + 8];", j + 2)
            self.emit(f"const uint32_t a3 = *(const uint32_t*)&As[(m0 + gid + 8) * {Kb} + kq + tig * 2 + 8];", j + 2)
            self.emit(f"const uint32_t b0 = *(const uint32_t*)&Bs[(n0 + gid) * {Kb} + kq + tig * 2];", j + 2)
            self.emit(f"const uint32_t b1 = *(const uint32_t*)&Bs[(n0 + gid) * {Kb} + kq + tig * 2 + 8];", j + 2)
            self.emit("asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                      "{%8,%9}, {%0,%1,%2,%3};\\n\" : \"+f\"(d[0]), \"+f\"(d[1]), \"+f\"(d[2]), \"+f\"(d[3]) : "
                      "\"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));", j + 2)
        self.emit("}", j + 1)
        if not fragment:
            self.emit("for (int q = 0; q < 4; ++q) {", j + 1)
            self.emit("const int m = m0 + gid + (q >= 2 ? 8 : 0), n = n0 + tig * 2 + (q & 1);", j + 2)
            self.emit(f"if (m < {M} && n < {N}) {{", j + 2)
            decompose(Ma, sa, "m", j + 3)
            self.emit("{", j + 3)
            decompose(Na, sb, "n", j + 4)
            self.emit(f"{self.ref(o)} += d[q];", j + 4)
            self.emit("}", j + 3)
            self.emit("}", j + 2)
            self.emit("}", j + 1)
        self.emit("}", j)
        self.sync(j)
        self.emit("}", ind + 1)
        if fragment:
            region = list(self.P.all_stmts())[fragment["start"]:fragment["end"]]
            emit_fragment(self, fragment, region, ctx, ind + 1)
        self.emit("}", ind)
        if fragment:
            for output in region:
                if output.op == "SIGNAL":
                    self.s_SIGNAL(output, ctx, ind)

    def s_FOLD(self, st, ctx, ind):
        o = st.out                                         # the field (allocated with its stage)
        (v,) = st.args
        if st.attr["kind"] == "max":
            bases = {self.field_g[name] for name in st.attr.get("coupled", ())}
            mixed = len(bases) > 1
            scale = _scale_delta("mo", "mn") if mixed else scale_expr("mo", "mn", next(iter(bases), "exp"))
            sc = f"SC_{o.name}"

            def body(j):
                self.emit(f"const float mo = {self.ref(o)}, mn = fmaxf(mo, {self.ref(v)});", j)
                self.emit(f"{sc}[i] = {scale}; {self.ref(o)} = mn;", j)
            self.emit(f"float* {sc} = (float*)(SX + {self.scratch_scale(o)});", ind)
            self.elem_loop(o.axes, self.shape[o.name], ind, body)
            self.sync(ind)
            self.rescale_fields(st, ind, mixed=mixed)
        else:
            nrm = st.attr.get("norm")

            def body(j):
                if nrm:
                    self.emit(fold_sum_stmt(self.ref(o), self.ref(v), norm=self.ref(self.field_val[nrm])), j)
                else:
                    self.emit(fold_sum_stmt(self.ref(o), self.ref(v)), j)
            self.elem_loop(o.axes, self.shape[o.name], ind, body)
            self.sync(ind)

    def rescale_fields(self, st, ind, fixed=(), *, mixed=False):
        o = st.out
        mst = self.strides(o)
        proj = " + ".join(f"c_{a} * {mst[a]}" for a in o.axes) or "0"
        for name in st.attr.get("coupled", ()):
            cv = self.field_val[name]
            axes = tuple(a for a in cv.axes if a not in fixed)
            scale = f"SC_{o.name}[{proj}]"
            if mixed:
                scale = f"{g_fn(self.field_g[name])}({scale})"
            self.elem_loop(axes, self.shape[cv.name], ind,
                           lambda j, cv=cv, scale=scale: self.emit(f"{self.ref(cv)} *= {scale};", j))
        if st.attr.get("coupled"):
            self.sync(ind)

    def scratch_scale(self, o):
        """byte offset in the scratch area of a max field's scale array (after the MMA staging area)"""
        return f"SCALE_OFF_{o.name}"

    def s_LOOP(self, st, ctx, ind):
        self.stage(st.attr["stage"], ctx, ind, finalize=True)

    def s_STORE(self, st, ctx, ind):
        body = self.store_body(st, ctx)
        if self.tiles[id(st)] == "T4":
            self.vector_io(st, ctx, ind)
        else:
            axes = st.attr["axes"]
            # consecutive threads take consecutive elements of the output's storage (coalesced stores) unless the value
            # is a register reference bound to the value's own element order; a value read by coordinates (shared
            # memory) takes any order
            order = axes if st.args[0].name in self.reg_refs else [a for a in st.attr["storage"] if a in axes]
            self.elem_loop(order, {a: self.ext(a, ctx) for a in axes}, ind, body)
        if st.attr["mover"] not in ("push", "progress"):
            self.sync(ind)

    def store_body(self, st, ctx):
        """One output element, shared by cooperative and register-fragment stores."""
        (v,) = st.args
        name = st.attr["tensor"]
        axes = st.attr["axes"]
        i = self.outputs.index(name)
        dt = DT[self.kg.dtypes.get(name, "bf16") if self.kg.dtypes.get(name, "bf16") in DT else "bf16"]
        gst, acc = {}, 1
        sto = st.attr["storage"]
        if set(sto) != set(axes):
            raise EngineError(f"{name}: storage axes {sto} vs value axes {axes}")
        for a in reversed(sto):
            gst[a] = acc
            acc *= self.sizes[a]
        mode = st.attr["mover"]
        if mode == "push":
            row = sto[0]
            rest = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes if a != row) or "0"

            def body(j):
                self.emit(f"const long long gr = {self.offset_var(row, ctx)} + c_{row}; const AkDst& ds = p.dst[{i}];", j)
                self.emit("const int ow = (int)(gr / ds.blk); const long long lr = gr - ow * ds.blk;", j)
                self.emit(f"{dt}* base = ow == ds.self ? ({dt}*)p.out[{i}] : ({dt}*)ds.peer[ow] + "
                          f"(long long)((ds.self - ow + ds.n) % ds.n - 1) * ds.blk * {gst[row]}LL;", j)
                self.emit(f"ak_st(base, lr * {gst[row]}LL + {rest}, {self.ref(v)});", j)
        else:
            gidx = (self._store_index(st, ctx) if "point" in st.attr else
                    " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes) or "0")
            fn = "ak_acc" if mode == "acc" else "ak_st"

            def body(j):
                self.emit(f"{fn}(({dt}*)p.out[{i}], {gidx}, {self.ref(v)});", j)
        return body

    def s_SIGNAL(self, st, ctx, ind, barrier="__syncthreads();", leader="threadIdx.x == 0"):
        """Publish a tile only after every batch and every participating thread has stored its elements."""
        if st.attr["event"] != "progress":
            raise EngineError(f"unknown output event {st.attr['event']}")
        mode = st.attr["mover"]
        i = self.outputs.index(st.attr["tensor"])
        row = st.attr["storage"][0]
        r0 = self.offset_var(row, ctx)
        rows = self.ext(row, ctx)
        if mode == "push":
            # every row block the tile wrote: one release-add on its owner's progress word (my slot there)
            self.emit(f"__threadfence_system(); {barrier}", ind)
            self.emit(f"if ({leader}) {{", ind)
            self.emit(f"const AkDst& ds = p.dst[{i}];", ind + 1)
            self.emit(f"for (long long r = {r0}; r < {r0} + {rows}; r = (r / ds.blk + 1) * ds.blk) {{", ind + 1)
            self.emit("const int ow = (int)(r / ds.blk);", ind + 2)
            self.emit("if (ow == ds.self) ak_red_add_release(ds.prog, 1u);", ind + 2)
            self.emit("else ak_red_add_release(ds.peer_prog[ow] + ((ds.self - ow + ds.n) % ds.n - 1), 1u);", ind + 2)
            self.emit("}", ind + 1)
            self.emit("}", ind)
        elif mode == "progress":
            storage = st.attr["storage"]
            if any(a not in storage and a != self.split_axis and t < self.sizes[a] for a, t in self.P.grid):
                raise EngineError(f"{st.attr['tensor']}: progress output has duplicate writers along a grid axis")
            self.progress_tiles[st.attr["tensor"]] = tuple((a, self.ext(a, ctx)) for a in storage)
            # A CE task copies a block to its owner once its count reaches the block's tiles.
            self.emit(f"__threadfence(); {barrier}", ind)
            self.emit(f"if ({leader}) {{", ind)
            self.emit(f"const AkDst& ds = p.dst[{i}];", ind + 1)
            self.emit(f"for (long long r = {r0}; r < {r0} + {rows}; r = (r / ds.blk + 1) * ds.blk) "
                      "ak_red_add_release(ds.prog + r / ds.blk, 1u);", ind + 1)
            self.emit("}", ind)
        else:
            raise EngineError(f"progress signal cannot use {mode} mover")
        self.emit(barrier, ind)

    # ------------------------------------------------------------------------------------------- stages
    def stage(self, S: TStage, outer: _Ctx, ind, finalize=True, split=False):
        contraction = self.contractions.get(id(S.body[0])) if S.body else None
        warp_online = contraction is not None and contraction.get("online_warp")
        online = warp_online or (contraction is not None and contraction.get("tile") == "T6")
        seeded = {st.out.name for st in S.pre}
        # a T2 contraction starts its register accumulators at the field's initial value itself (codegen/mma_sync.py):
        # the field's shared copy is written only at the stage's end
        flat = list(self.P.all_stmts())
        in_registers = ({flat[d["fold"]].out.name for d in contraction["dots"]}
                        if contraction is not None and contraction.get("tile", "T2") == "T2" and not online else set())
        for f in S.fields:
            if online or f.name in self.registers or f.name in seeded or f.name in in_registers:
                continue
            fv = self.field_val[f.name]
            self.elem_loop(fv.axes, self.shape[fv.name], ind, lambda j, fv=fv, f=f: self.emit(f"{self.ref(fv)} = {self.lit(f.init)};", j))
        self.sync(ind)
        self.stmts(S.pre, outer, ind)
        q = f"q_{S.axis}"
        start = self.offset_var(S.axis, outer) if S.axis in outer.chunk else (f"o_{S.axis}" if split else "0LL")
        if contraction:
            emit_stage = (softmax.emit_warp_stage if warp_online else fmha.emit_stage if contraction.get("fmha") else
                          {"T1": wgmma.emit_stage, "T2": emit_mma_sync, "T6": softmax.emit_stage}[contraction.get("tile", "T2")])
            emit_stage(self, contraction, S, outer, start, ind)
            if finalize:
                self.stmts(S.post, outer, ind)
            return
        if S.axis in self.rotate:
            # rotated tile order: iteration it covers [start + (it + rot) mod extent, ...)
            self.emit(f"for (long long it_{S.axis} = 0; it_{S.axis} < {S.extent}; it_{S.axis} += {S.tile}) {{", ind)
            rot = self.rotation(S.axis, S.tile)
            self.emit(f"const long long {q} = {start} + (it_{S.axis} + {rot}) % {S.extent};", ind + 1)
        else:
            self.emit(f"for (long long {q} = {start}; {q} < {start} + {S.extent}; {q} += {S.tile}) {{", ind)
        body = _Ctx(dict(outer.chunk, **{S.axis: S.tile}), dict(outer.loopvar, **{S.axis: q}))
        previous = self.loop_rel.get(S.axis)
        self.loop_rel[S.axis] = (f"(int)({q} - ({start}))", S.tile)
        self.stmts(S.body, body, ind + 1)
        if previous is None:
            del self.loop_rel[S.axis]
        else:
            self.loop_rel[S.axis] = previous
        self.emit("}", ind)
        if finalize:
            self.stmts(S.post, outer, ind)

    def split_layout(self, S):
        foff, tot = {}, 0
        for f in S.fields:
            foff[f.name] = tot
            tot += self.n(self.field_val[f.name])
        return foff, tot

    def write_split(self, S, layout, ind):
        foff, tot = layout
        parts = self.P.split[1]
        self.emit(f"float* W = p.ws + ((long long)tile_id * {parts} + part) * {tot};", ind)
        for f in S.fields:
            fv = self.field_val[f.name]
            self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) "
                      f"W[{foff[f.name]} + e] = {self.linear_ref(fv, 'e')};", ind)
    def arrive_split(self, ind):
        parts = self.P.split[1]
        self.emit("__threadfence(); __syncthreads();", ind)
        self.emit("__shared__ int is_last;", ind)
        self.emit("if (threadIdx.x == 0) {", ind)
        self.emit("unsigned old;", ind + 1)
        self.emit('asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"'
                  ' : "=r"(old) : "l"(p.cnt + tile_id) : "memory");', ind + 1)
        self.emit(f"is_last = (old == {parts - 1});", ind + 1)
        self.emit("}", ind)
        self.sync(ind)
        self.emit("if (!is_last) return;", ind)

    def combine_split(self, S, layout, ind):
        """Fold the P parts' fields (every part, this one included, wrote them to the workspace) in one pass per
        field kind: a max field's global max and each part's scale first, then every coupled / plain sum over all
        parts -- the parts' loads are independent (no part-by-part chain of loads and barriers); the summation order
        is fixed (part 0 .. P-1, bitwise reproducible whichever part arrives last)"""
        foff, tot = layout
        parts = self.P.split[1]
        # the last arriver reads the other parts' fields after thread 0's acquire (atom.acq_rel.gpu) and the CTA
        # barrier: L2 loads (ld.global.cg), not volatile ones, so the compiler batches them
        last = self.P.merge_site == "last_arriver"

        def part(pp, off):
            return f"__ldcg(W_ + {pp} * {tot} + {off})" if last else f"W_[{pp} * {tot} + {off}]"
        self.emit("{", ind)
        j = ind + 1
        self.emit(f"const float* W_ = p.ws + (long long)tile_id * {parts} * {tot};", j)
        for f in S.fields:
            if f.kind not in ("max", "sum"):
                fv = self.field_val[f.name]
                self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) "
                          f"{self.linear_ref(fv, 'e')} = {part(0, f'{foff[f.name]} + e')};", j)
        coupled_sums = []
        for f in S.fields:
            if f.kind != "max":
                continue
            fv = self.field_val[f.name]
            n = self.n(fv)
            coupled = [h for h in S.fields if h.norm == f.name]
            bases = {h.g for h in coupled}
            mixed = len(bases) > 1
            SC = f"SC_{fv.name}"                                  # per part: its scale (or log-domain delta)
            self.emit(f"float* {SC} = (float*)(SX + SCALE_OFF_{fv.name});", j)
            self.emit(f"for (int e = threadIdx.x; e < {n}; e += {self.nt}) {{", j)
            self.emit("float m = -INFINITY;", j + 1)
            self.emit("#pragma unroll", j + 1)
            self.emit(f"for (int pp = 0; pp < {parts}; ++pp) m = {max_expr('m', part('pp', f'{foff[f.name]} + e'))};", j + 1)
            self.emit("#pragma unroll", j + 1)
            self.emit(f"for (int pp = 0; pp < {parts}; ++pp) {{", j + 1)
            self.emit(f"const float v = {part('pp', f'{foff[f.name]} + e')};", j + 2)
            scale = _scale_delta("v", "m") if mixed else scale_expr("v", "m", next(iter(bases), "exp"))
            self.emit(f"{SC}[pp * {n} + e] = {scale};", j + 2)
            self.emit("}", j + 1)
            self.emit(f"{self.linear_ref(fv, 'e')} = m;", j + 1)
            self.emit("}", j)
            coupled_sums += [(h, fv, SC, n, mixed) for h in coupled]
        if coupled_sums:
            self.sync(j)
        for h, fv, SC, n, mixed in coupled_sums:
            hv = self.field_val[h.name]
            mst = self.strides(fv)
            proj = " + ".join(f"c_{a} * {mst[a]}" for a in fv.axes) or "0"

            def body(i, hv=hv, h=h, SC=SC, n=n, mixed=mixed, proj=proj):
                hst = self.strides(hv)
                lin = " + ".join(f"c_{a} * {hst[a]}" for a in hv.axes) or "0"
                sc = f"{SC}[pp * {n} + {proj}]"
                if mixed:
                    sc = f"{g_fn(h.g)}({sc})"
                self.emit(f"{{ float a_ = 0.f; for (int pp = 0; pp < {parts}; ++pp) "
                          f"a_ += {part('pp', f'{foff[h.name]} + {lin}')} * {sc}; {self.linear_ref(hv, lin)} = a_; }}", i)
            self.elem_loop(hv.axes, self.shape[hv.name], j, body)
        for f in S.fields:
            if f.kind == "sum" and not f.norm:
                fv = self.field_val[f.name]
                self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) {{ float a_ = 0.f; "
                          f"for (int pp = 0; pp < {parts}; ++pp) a_ += {part('pp', f'{foff[f.name]} + e')}; "
                          f"{self.linear_ref(fv, 'e')} = a_; }}", j)
        self.sync(j)
        self.emit("}", ind)

    # ------------------------------------------------------------------------------------------- program
    def source(self):
        P, kg = self.P, self.kg
        from autokernel.kernel.tir import TVal
        self.field_val = {}
        self.field_g = {}
        max_fields = set()

        def collect(stages):
            for S in stages:
                for f in S.fields:
                    self.field_val[f.name] = TVal(f.name, "field", f.axes)
                    if f.norm:
                        self.field_g[f.name] = f.g
                    if f.kind == "max":
                        max_fields.add(f.name)
                for st in S.body:
                    if st.op == "LOOP":
                        collect([st.attr["stage"]])
        collect(P.stages)
        grid = [(a, t) for a, t in P.grid if a != self.split_axis]
        ntile = [self.sizes[a] // t for a, t in grid]
        self.n_tiles = math.prod(ntile) if ntile else 1
        parts = P.split[1] if P.split else 1
        self.grid_units = self.n_tiles * parts
        separate = P.merge_site == "kernel"
        # the T1 stage runs the CTA's units itself (pingpong, or a persistent cooperative whole-kernel stage)
        pingpong = self.wgmma is not None and (self.wgmma.get("pingpong", False) or self.wgmma.get("units", False))
        cluster_axis = self.wgmma.get("cluster_axis") if self.wgmma else None
        cm = P.cluster_m
        if cluster_axis is not None:
            cluster_index = next(i for i, (a, _) in enumerate(grid) if a == cluster_axis)
            ntile[cluster_index] //= cm
        self.cnt_words = self.n_tiles if P.split and not separate else 0
        body = []
        self.lines = body
        top = _Ctx({}, {})
        self.emit("int u = u_arg;")
        for index in dict.fromkeys(p[0] for p in kg.point_stores.values()):
            i = self.inputs.index(index)
            self.emit(f"const long long ak_slot_{i} = *reinterpret_cast<const long long*>(p.in[{i}]);")
            for axis in dict.fromkeys(axis for slot, axis, _ in kg.point_stores.values() if slot == index):
                self.emit(f"if (static_cast<unsigned long long>(ak_slot_{i}) >= {self.sizes[axis]}ULL) asm volatile(\"trap;\");")
        if "mc_reduce" in self.src_modes.values():
            self.emit("ak::fence_proxy_alias();")
        self.emit("const int tile_id = u % " + str(self.n_tiles) + ";")
        self.emit(f"const int part = u / {self.n_tiles}; (void)part;")
        raster_id = f"tile_id / {cm}" if cluster_axis is not None else "tile_id"
        grouped = P.gm > 1 and len(grid) >= 2
        if grouped:
            nm, nn = ntile[:2]
            self.emit(f"const int raster = ({raster_id}) % {nm * nn}; int t_ = ({raster_id}) / {nm * nn};")
            self.emit(f"const int first_m = (raster / {P.gm * nn}) * {P.gm};")
            self.emit(f"const int group_m = min({P.gm}, {nm} - first_m), within = raster % {P.gm * nn};")
            self.emit("const int tile_m = first_m + within % group_m, tile_n = within / group_m;")
        else:
            self.emit(f"int t_ = {raster_id};")
        for index in reversed(range(len(grid))):
            (a, t), n = grid[index], ntile[index]
            coord = ("tile_m" if index == 0 else "tile_n") if grouped and index < 2 else f"(t_ % {n})"
            if a == cluster_axis:
                coord = f"({coord} * {cm} + u % {cm})"
            origin = f"(long long){coord} * {t}"
            if a in self.rotate:
                origin = f"({origin} + {self.rotation(a, t)}) % {self.sizes[a]}"
            self.emit(f"const long long o_{a} = {origin};")
            if not grouped or index >= 2:
                self.emit(f"t_ /= {n};")
        for a in self.P.kg.order:
            if a not in dict(grid):
                v = f"(long long)part * {P.ext[a]}" if a == self.split_axis else "0LL"
                self.emit(f"const long long o_{a} = {v}; (void)o_{a};")
        lam_at = len(self.lines)
        merge_body = body.copy() if separate else None
        n_split = sum(1 for S in P.stages if P.split is not None and S.axis == self.split_axis)
        if n_split > 1:
            # merge_split ends with "the parts that arrive early return": a second stage over the split axis would run in
            # the last part only (and its workspace / flags / declarations would collide with the first merge's)
            raise EngineError(f"{n_split} stages over the split axis {self.split_axis}: one split merge per kernel")
        if pingpong:
            coordinates = tuple(body)
            body.clear()
            wgmma.emit_stage(self, self.wgmma, P.stages[0], top, "0LL", 1, coordinates)
        else:
            for S in P.stages:
                is_split = P.split is not None and S.axis == self.split_axis
                self.stage(S, top, 1, finalize=not is_split, split=is_split)
                if is_split:
                    layout = self.split_layout(S)
                    self.write_split(S, layout, 1)
                    if separate:
                        self.lines = merge_body
                    else:
                        self.arrive_split(1)
                    self.combine_split(S, layout, 1)
                    if not separate:
                        self.emit("if (threadIdx.x == 0) p.cnt[tile_id] = 0u;", 1)
                    self.stmts(S.post, top, 1)
            self.stmts(P.epi, top, 1)
        if self.lamport:
            pre = [line for i in sorted(self.lamport) for line in (
                f"  const unsigned lam_epoch_{i} = ((const unsigned*)p.src[{i}].epoch)[4 + u_arg];",
                f"  const long long lam_slot_{i} = (long long)(lam_epoch_{i} % 3u);")]
            early = self.lamport - self.lamport_late
            if early:
                pre.append("  __syncthreads();")
                pre.extend(f"  if (threadIdx.x == 0) atomicAdd((unsigned*)p.src[{i}].epoch + 4 + u_arg, 1u);"
                           for i in sorted(early))
            self.lines[lam_at:lam_at] = pre
            if self.lamport_late:
                # Every warp must finish reading the old slot before thread zero can advance it.
                if self.lines[-1] != "  __syncthreads();":
                    self.sync()
                for i in sorted(self.lamport_late):
                    self.emit(f"if (threadIdx.x == 0) ((unsigned*)p.src[{i}].epoch)[4 + u_arg] = lam_epoch_{i} + 1u;")
        # scale arrays of the max fields after the MMA staging area
        scale_defs = []
        off = self.scratch
        per = max(8, 4 * P.split[1]) if P.split else 8     # a split merge keeps one scale per part (combine_split)
        for name in sorted(max_fields):
            fv = self.field_val[name]
            if name in self.shape:
                scale_defs.append(f"#define SCALE_OFF_{name} {off}")
                off += per * self.n(fv)
        smem = self.smem
        ni, no = len(self.inputs), len(self.outputs)
        alignment = self.rotation_alignment
        bind_tma = f"if (p.rot % {alignment}) return (int)cudaErrorInvalidValue;" if alignment > 1 else ""
        if self.wgmma is not None:
            bind_tma += " " + wgmma.bind(self.wgmma, self)
        online_maps = len(self.online.get("tma_loads", ())) if self.online else 0
        if online_maps:
            bind_tma += " " + softmax.bind(self.online, self.inputs)
        large = self.online is not None and self.online.get("fmha")
        if large:
            bind_tma += " " + fmha.bind(self.online, self)
        tma_output = self.wgmma is not None and "tma_store" in self.wgmma
        shared = f"""  extern __shared__ __align__(128) float S[];
  unsigned char* SX = (unsigned char*)(S + {self.top});
  (void)SX;
""" + "".join(f"  float4 {self.carried_name(name)}[{steps}][{width // 4}];\n" for name, (steps, width) in self.carried.items()) \
           + "".join(f"  uint4 {self.carried_name(name)}[{steps}][{width * DTYPE_BYTES[self.kg.inputs[self.inline_loads[name].attr['tensor']].dtype] // 16}];\n"
                     for name, (steps, width) in self.raw_held.items())
        head = f"""#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
{'#include "ak_tma_mainloop.cuh"' if self.wgmma is not None else ''}
{'#include "ak_online_softmax.cuh"' if self.online and not large else ''}
{'#include "ak_fmha_tile.cuh"' if large else ''}
{fmha.declarations(self.online) if large else ''}
{'#include "ak_rt.cuh"' if "mc_reduce" in self.src_modes.values() or "mc_store" in self.dst_modes.values() else ''}
{wgmma.declarations(self.wgmma) if self.wgmma is not None else ''}
{chr(10).join(scale_defs)}
struct AkSrc {{ const unsigned* flags; const unsigned* epoch; const void* const* peer; long long blk; int chunks, self, n, pad; }};
struct AkDst {{ void* const* peer; unsigned* prog; unsigned* const* peer_prog; long long blk; int self, n, pad0, pad1; }};
struct AkP {{ const void* in[{max(1, ni)}]; void* out[{max(1, no)}]; float* ws; unsigned* cnt; long long base[{max(2, 2 * self.nmask)}];
             AkSrc src[{max(1, ni)}]; AkDst dst[{max(1, no)}]; unsigned* err; long long rot;
             {'AkT1::Params tma;' if self.wgmma is not None else ''} {'alignas(64) CUtensorMap tma_out;' if tma_output else ''}
             {'AkFmha::Params fmha;' if large else ''}
             {f'alignas(64) CUtensorMap tma_online[{online_maps}];' if online_maps else ''} }};
{parameter_source(ni, no, max(2, 2 * self.nmask), bind_tma)}
__device__ __forceinline__ unsigned ak_ld_acquire(const unsigned* p) {{
  unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }}
__device__ __forceinline__ void ak_spin_ge(const unsigned* p, unsigned target, unsigned* err) {{
  long long n = 0;                                     // bounded: a missing arrival sets the ERR word instead of hanging
  while (ak_ld_acquire(p) < target) {{
    if (err && *(volatile unsigned*)err) return;
    if (++n > (1LL << 26)) {{ if (err) atomicExch(err, 0x80000000u | (unsigned)(((unsigned long long)p >> 2) & 0xffffu)); return; }}
    __nanosleep(64);
  }}
}}
__device__ __forceinline__ void ak_red_add_release(unsigned* p, unsigned v) {{
  asm volatile("red.release.sys.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }}
__device__ __forceinline__ uint4 ak_ldv16(const void* q) {{
  uint4 v; asm volatile("ld.volatile.global.v4.u32 {{%0,%1,%2,%3}}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
  return v; }}
__device__ __forceinline__ bool ak_lam_hole(uint4 v) {{
  const unsigned* w = reinterpret_cast<const unsigned*>(&v); bool h = false;
  for (int i = 0; i < 4; ++i) h |= ((w[i] & 0xffffu) == 0x8000u) || ((w[i] >> 16) == 0x8000u);
  return h; }}
template <class T> __device__ __forceinline__ uint4 ak_ld16(const T* p) {{
  if (((uintptr_t)p & 15u) == 0) return *reinterpret_cast<const uint4*>(p);
  uint4 q; T* lanes = reinterpret_cast<T*>(&q);
  #pragma unroll
  for (int v = 0; v < 16 / sizeof(T); ++v) lanes[v] = p[v];
  return q;
}}
template <class T> __device__ __forceinline__ void ak_st16(T* p, uint4 q) {{
  if (((uintptr_t)p & 15u) == 0) *reinterpret_cast<uint4*>(p) = q;
  else {{
    const T* lanes = reinterpret_cast<const T*>(&q);
    #pragma unroll
    for (int v = 0; v < 16 / sizeof(T); ++v) p[v] = lanes[v];
  }}
}}
__device__ __forceinline__ float ak_ld(const __nv_bfloat16* p, long long i) {{ return __bfloat162float(p[i]); }}
__device__ __forceinline__ float ak_ld(const __half* p, long long i) {{ return __half2float(p[i]); }}
__device__ __forceinline__ float ak_ld(const float* p, long long i) {{ return p[i]; }}
__device__ __forceinline__ int ak_ld(const int* p, long long i) {{ return p[i]; }}
__device__ __forceinline__ long long ak_ld(const long long* p, long long i) {{ return p[i]; }}
template <class T> __device__ __forceinline__ void ak_st(int* p, long long i, T v) {{ p[i] = (int)v; }}
template <class T> __device__ __forceinline__ void ak_st(long long* p, long long i, T v) {{ p[i] = (long long)v; }}
__device__ __forceinline__ void ak_st(__nv_bfloat16* p, long long i, float v) {{ p[i] = __float2bfloat16(v); }}
__device__ __forceinline__ void ak_st(__half* p, long long i, float v) {{ p[i] = __float2half(v); }}
__device__ __forceinline__ void ak_st(float* p, long long i, float v) {{ p[i] = v; }}
__device__ __forceinline__ void ak_acc(__nv_bfloat16* p, long long i, float v) {{ p[i] = __float2bfloat16(__bfloat162float(p[i]) + v); }}
__device__ __forceinline__ void ak_acc(__half* p, long long i, float v) {{ p[i] = __float2half(__half2float(p[i]) + v); }}
__device__ __forceinline__ void ak_acc(float* p, long long i, float v) {{ p[i] += v; }}
{MMA_SYNC_HELPERS if self.contractions or self.fragments else ''}

#ifndef AK_BODY_QUAL
#define AK_BODY_QUAL __forceinline__   // a standalone kernel inlines its unit body (parameters stay in constant space)
#endif
__device__ AK_BODY_QUAL void body(const AkP& p, int u_arg) {{
{shared}
"""
        scheduler = "body(p, blockIdx.x);"
        if P.persistent and not pingpong:
            scheduler = f"for (int u = blockIdx.x; u < {self.grid_units}; u += gridDim.x) {{ body(p, u); __syncthreads(); }}"
        if cm > 1:
            main_launch = f"""grid -= grid % {cm};
  if (grid < {cm}) return (int)cudaErrorInvalidConfiguration;
  cudaLaunchAttribute cluster{{}};
  cluster.id = cudaLaunchAttributeClusterDimension;
  cluster.val.clusterDim.x = {cm};
  cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
  cudaLaunchConfig_t config{{}};
  config.gridDim = dim3(grid, 1, 1);
  config.blockDim = dim3({self.nt}, 1, 1);
  config.dynamicSmemBytes = {smem};
  config.stream = (cudaStream_t)stream;
  config.attrs = &cluster;
  config.numAttrs = 1;
  rc = (int)cudaLaunchKernelEx(&config, {self.name}, p);
  if (rc) return rc;"""
        else:
            main_launch = f"{self.name}<<<grid, {self.nt}, {smem}, (cudaStream_t)stream>>>(p);"
        fill = ""
        if P.persistent and cm == 1 and not {"staged", "lamport"} & set(self.src_modes.values()):
            # a persistent kernel without in-kernel waits fills the device's residency: `grid` programs per resident
            # CTA slot of an SM (the host passes the SM count, runtime/interp.py Interpreter._sms); one that spins
            # on data other streams deliver keeps one CTA per SM (kernel/cost.py _program_time models both)
            fill = (f"{{ int occ = 0; rc = (int)cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, {self.name}, {self.nt}, "
                    f"{smem}); if (rc) return rc; if (occ > 1) grid = grid * occ < {self.grid_units} ? grid * occ : "
                    f"{self.grid_units}; }}")
        merge_source, merge_attr, merge_launch = "", "", ""
        if separate:
            merge_name = f"{self.name}_merge"
            merge_source = (f"__global__ void __launch_bounds__({self.nt}) {merge_name}(const __grid_constant__ AkP p) {{\n"
                            f"{shared}  const int u_arg = blockIdx.x;\n" + "\n".join(merge_body) + "\n}\n")
            merge_attr = (f"rc = (int)cudaFuncSetAttribute({merge_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});"
                          " if (rc) return rc;")
            merge_launch = (f"rc = (int)cudaGetLastError(); if (rc) return rc;\n"
                            f"  {merge_name}<<<{self.n_tiles}, {self.nt}, {smem}, (cudaStream_t)stream>>>(p);")
        tail = f"""}}

extern "C" __global__ void __launch_bounds__({self.nt}) {self.name}(const __grid_constant__ AkP p) {{
  {scheduler}
}}
{merge_source}

static int ak_dev_ready_{self.name}[64];
extern "C" __attribute__((visibility("default"))) int {self.name}_launch(const unsigned long long* ptrs, const long long* base, int nbase,
                                                                          int grid, unsigned long long stream) {{
  AkP p;
  int rc = ak_make_params(p, ptrs, base, nbase);
  if (rc) return rc;
  int dev = 0; cudaGetDevice(&dev);
  if (!ak_dev_ready_{self.name}[dev]) {{
    rc = (int)cudaFuncSetAttribute({self.name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
    if (rc) return rc;
    {merge_attr}
    ak_dev_ready_{self.name}[dev] = 1;
  }}
  {f'if (grid < 1 || grid > {self.grid_units}) return (int)cudaErrorInvalidConfiguration;' if P.persistent else f'grid = {self.grid_units};'}
  {fill}
  {main_launch}
  {merge_launch}
  return (int)cudaGetLastError();
}}
extern "C" __attribute__((visibility("default"))) int {self.name}_info(int* smem, int* grid, long long* ws_floats, int* cnt) {{
  *smem = {smem}; *grid = {self.grid_units}; *ws_floats = {self.ws_floats}LL; *cnt = {self.cnt_words}; return 0;
}}
"""
        return head + "\n".join(body) + "\n" + tail


N_SRC_WORDS, N_DST_WORDS = 7, 6


def parameter_source(ni, no, nbase, extra=""):
    """The host constructor shared by standalone launchers and persistent-program parameter binding."""
    return f"""static int ak_make_params(AkP& p, const unsigned long long* ptrs, const long long* base, int nbase) {{
  p = AkP{{}};
  for (int i = 0; i < {ni}; ++i) p.in[i] = (const void*)ptrs[i];
  for (int i = 0; i < {no}; ++i) p.out[i] = (void*)ptrs[{ni} + i];
  p.ws = (float*)ptrs[{ni + no}]; p.cnt = (unsigned*)ptrs[{ni + no + 1}];
  const unsigned long long* a = ptrs + {ni + no + 2};
  for (int i = 0; i < {ni}; ++i, a += {N_SRC_WORDS}) {{
    p.src[i].flags = (const unsigned*)a[0]; p.src[i].epoch = (const unsigned*)a[1];
    p.src[i].peer = (const void* const*)a[2]; p.src[i].blk = (long long)a[3];
    p.src[i].chunks = (int)a[4]; p.src[i].self = (int)a[5];
    p.src[i].n = (int)(a[6] & 0xffffffffULL); p.src[i].pad = (int)(a[6] >> 32);
  }}
  for (int i = 0; i < {no}; ++i, a += {N_DST_WORDS}) {{
    p.dst[i].peer = (void* const*)a[0]; p.dst[i].prog = (unsigned*)a[1];
    p.dst[i].peer_prog = (unsigned* const*)a[2]; p.dst[i].blk = (long long)a[3];
    p.dst[i].self = (int)a[4]; p.dst[i].n = (int)a[5];
  }}
  p.err = (unsigned*)a[0]; p.rot = (long long)a[1];
  for (int i = 0; i < {nbase}; ++i) p.base[i] = (base && i < nbase) ? base[i] : 0;
  {extra}
  return 0;
}}
"""


def engine_source(P: KProg, name: str, storage=None, src_modes=None, dst_modes=None, rotate=()):
    em = Emitter(P, name, storage, src_modes, dst_modes, rotate)
    src = em.source()
    return src, em


def adapter_words(inputs, outputs, src=None, dst=None, err=0, rot=0):
    """the pointer-table tail after (inputs, outputs, ws, cnt): per input (flags, epoch, peer table, block rows, chunks,
    my index, group size), per output (peer table, my progress words, peer progress table, block rows, my index,
    group size), then the ERR word.  src / dst: tensor -> dict of those fields (absent: local)"""
    out = []
    for n in inputs:
        r = (src or {}).get(n, {})
        out += [r.get("flags", 0), r.get("epoch", 0), r.get("peer", 0), r.get("blk", 1), r.get("chunks", 1), r.get("self", 0),
                r.get("n", 1) | (int(r.get("sorted_slots", 0)) << 32)]
    for n in outputs:
        r = (dst or {}).get(n, {})
        out += [r.get("peer", 0), r.get("prog", 0), r.get("peer_prog", 0), r.get("blk", 1), r.get("self", 0), r.get("n", 1)]
    return out + [err, rot]


def general_spec(plan, storage=None, src_modes=None, dst_modes=None):
    """the general engine's record of a KernelPlan: generated source + binding order (export / interpreter);
    raises Illegal / EngineError when the plan has no tile program or does not fit"""
    from autokernel.kernel.lower_plan import lower_plan
    return program_spec(lower_plan(plan), storage, src_modes, dst_modes)


SINGLE_SOURCE = True     # program_spec: emit the source once and substitute the kernel name (tests switch it off)


def _names_hold(P, storage, src_modes, dst_modes, text):
    """whether any tensor or axis name the program or its port records can bring into the source contains text"""
    names = set(P.kg.axes) | set(P.kg.inputs) | set(getattr(P.kg, "outputs", {}) or {}) | set(getattr(P.kg, "stats", {}) or {})
    for d in (storage or {}, src_modes or {}, dst_modes or {}):
        names |= set(d)
        for v in d.values():
            names |= {x for x in (v if isinstance(v, (list, tuple)) else [v]) if isinstance(x, str)}
    return any(text in n for n in names)


def program_spec(P, storage=None, src_modes=None, dst_modes=None):
    if P.indexed is not None:
        return _indexed_program_spec(_bind_io(P, storage, src_modes, dst_modes))
    src0, em = engine_source(P, "ak_g", storage, src_modes, dst_modes)
    fn = "akg_" + hashlib.sha1(src0.encode()).hexdigest()[:12]
    if SINGLE_SOURCE and not _names_hold(P, storage, src_modes, dst_modes, "ak_g"):
        # the name enters the source only through the templates' {name}: the placeholder's source with the name
        # substituted is the source emitted under that name (a tensor or axis name containing the placeholder: emit again)
        src = src0.replace("ak_g", fn)
    else:
        src, em = engine_source(P, fn, storage, src_modes, dst_modes)
    P = em.P
    spec = dict(kind="general", fn=fn, src=src, inputs=list(em.inputs), outputs=list(em.outputs), smem=em.smem,
                threads=em.nt, raster=P.raster, gm=P.gm, rotate=sorted(em.rotate),
                grid=em.grid_units, persistent=P.persistent, ws_floats=em.ws_floats, cnt=em.cnt_words, nbase=max(2, 2 * em.nmask),
                src_modes=dict(em.src_modes), dst_modes=dict(em.dst_modes), tiles=[list(t) for t in P.grid],
                storage={o: list(em.storage.get(o, ())) for o in em.outputs},
                geom=dict(sizes=dict(P.kg.axes), order=list(P.kg.order), split=list(P.split) if P.split else None,
                          ext=dict(P.ext), in_axes={t: list(bt.axes) for t, bt in P.kg.inputs.items()},
                          out_axes={st.attr["tensor"]: list(st.attr["axes"]) for st in P.all_stmts() if st.op == "STORE"},
                          n_tiles=em.n_tiles, units=em.grid_units))
    from dataclasses import asdict
    from autokernel.kernel.kstats import analyze_program
    if P.split:
        spec["merge_site"] = P.merge_site
    if P.cluster_m > 1:
        spec["cluster_m"] = P.cluster_m
    spec["selection"] = asdict(em.selection)
    spec["stats"] = asdict(analyze_program(P, em.selection, em.smem, 4 * em.ws_floats))
    if P.kg.point_stores:
        spec["point_stores"] = dict(P.kg.point_stores)
    if em.position_regions:
        spec["position_regions"] = tuple(em.position_regions)
    progress_outputs = {n for n, mode in spec["dst_modes"].items() if mode == "progress"}
    if progress_outputs != em.progress_tiles.keys():
        raise EngineError("progress output has no emitted completion signal")
    if em.progress_tiles:
        spec["contracts"] = {n: asdict(replace(progress_contract(spec, n), tiles=tiles))
                             for n, tiles in em.progress_tiles.items()}
    return spec


def _indexed_program_spec(P):
    from dataclasses import asdict

    from autokernel.kernel.kstats import analyze_program

    kg = P.kg
    routing = kg.grouped
    if not routing:
        raise EngineError("indexed contractions require a packed-row routing binding")
    selection = select(P)
    tile, = selection.contractions
    along_k = tile["along_k"]
    spec = dict(kind="grouped", case=routing["case"], mode=int(along_k),
                idx=routing["idx"], out=tile["out"], E=routing["E"], E_loc=routing["E_loc"],
                rows_e=kg.axes[P.indexed.axis], has_tk=dict(routing["has_tk"]), expr="a", fields=[],
                a_mmajor=along_k, b_kmajor=tile["b_kmajor"], indexed=True, STAGES=tile["depth"],
                BM=tile["BM"], BN=tile["BN"], BK=tile["BK"], N=kg.axes[tile["n"]],
                smem=selection.smem, selection=asdict(selection),
                stats=asdict(analyze_program(P, selection, selection.smem, 0)))
    if along_k:
        spec.update(A=tile["A"], B=tile["B"], M=kg.axes[tile["m"]])
    else:
        spec.update(X=tile["A"], W=tile["B"], K=kg.axes[tile["k"]])
    spec["align"] = tile["BK"] if along_k else max(tile["BM"], tile["BK"])
    spec["src"] = wgmma.indexed_source(spec)
    return spec


def compile_spec(spec):
    """Compile a frozen general-engine leaf and load its launch entry."""
    import ctypes

    from autokernel.codegen.build import compile_so

    os.makedirs(GEN, exist_ok=True)
    fn = spec["fn"]
    path = os.path.join(GEN, f"{fn}.cu")
    if not os.path.exists(path):
        with open(path, "w") as out:
            out.write(spec["src"])
    contractions = spec.get("selection", {}).get("contractions", ())
    cutlass = any(c.get("tile") in ("T1", "T6") for c in contractions)
    extra = ()
    if any(c.get("fmha") for c in contractions):        # the FMHA collective's headers (CUTLASS examples/88_hopper_fmha)
        extra = (f"-I{os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rt', 'fmha88')}",)
    library = ctypes.CDLL(compile_so(path, cutlass=cutlass, extra=extra))
    launch = getattr(library, f"{fn}_launch")
    grid = launch_takes_grid(spec)
    # the whole list at once: ctypes builds its converters when argtypes is assigned (appending to the stored list
    # later leaves grid and stream to the default int conversion -- a stream handle above 4 GB arrived truncated)
    launch.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_longlong), ctypes.c_int,
                       *((ctypes.c_int,) if grid else ()), ctypes.c_ulonglong]
    launch.restype = ctypes.c_int
    return dict(L=library, launch=launch, tabs={}, grid=grid)


def launch_takes_grid(spec):
    """whether the record's emitted launcher takes the grid (its signature, not a spec key: saved records of older
    generators take it only when persistent)"""
    import re
    m = re.search(rf"{re.escape(spec['fn'])}_launch\(([^)]*)\)", spec["src"])
    return m is not None and re.search(r"\bint grid\b", m.group(1)) is not None


def progress_contract(spec, out):
    """The emitted output hook's storage and tile geometry; old saved specs acquire the same contract once."""
    from autokernel.mesh.frag import KernelContract
    from autokernel.mesh.ir import Illegal
    if spec.get("kind") != "general" or spec.get("dst_modes", {}).get(out) != "progress":
        raise Illegal(f"{out}: generated producer has no progress hook")
    if out in spec.get("contracts", {}):
        c = spec["contracts"][out]
        return KernelContract(c["impl"], tuple(c["storage"]), c["hook"], c["row_tile"], c["col_tile"],
                              tuple(tuple(t) for t in c["tiles"]), tuple(c["shape"]))
    storage = tuple(spec["storage"][out])
    return KernelContract("gen", storage, "progress", tiles=tuple(tuple(t) for t in spec["tiles"]),
                          shape=tuple(spec["geom"]["sizes"][a] for a in storage))


def tiles_per_block(spec, out, block_rows, sizes, *, block=0):
    """Count the output tiles that intersect a particular receiver's row interval."""
    tiles = dict((a, t) for a, t in spec["tiles"])
    sto = spec["storage"][out]
    row = sto[0]
    tile = tiles.get(row, sizes[row])
    lo, hi = block * block_rows, (block + 1) * block_rows
    n = (hi - 1) // tile - lo // tile + 1
    for a in sto[1:]:
        if a in tiles:
            n *= sizes[a] // tiles[a]
    return n


class WarpKernel:
    """compiled general-engine kernel of a tile program; __call__(ins, outs, stream) with torch tensors contiguous in
    the kernel graph's storage orders (inputs: BoundaryTensor.axes; outputs: the root's axes in graph order)"""

    def __init__(self, P: KProg, name=None, storage=None, src_modes=None, dst_modes=None, rotate=()):
        import ctypes

        from autokernel.codegen.build import compile_so
        src0, _ = engine_source(P, "ak_g", storage, src_modes, dst_modes, rotate)
        key = hashlib.sha1(src0.encode()).hexdigest()[:12]
        self.name = name or f"akg_{key}"
        src, em = engine_source(P, self.name, storage, src_modes, dst_modes, rotate)
        os.makedirs(GEN, exist_ok=True)
        path = os.path.join(GEN, f"{self.name}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        self.so = compile_so(path, cutlass=em.cutlass)
        L = ctypes.CDLL(self.so)
        self.fl = getattr(L, f"{self.name}_launch")
        self.fl.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_longlong), ctypes.c_int, ctypes.c_int,
                           ctypes.c_ulonglong]
        self.fl.restype = ctypes.c_int
        self.L, self.ct, self.em, self.P = L, ctypes, em, P
        self.inputs, self.outputs = em.inputs, em.outputs
        self.ws = {}

    def __call__(self, ins: dict, outs: dict, stream=0, base=None, src=None, dst=None, err=0, rot=0):
        import torch
        dev = next(iter(outs.values())).device
        ws = self.ws.get(dev)
        if ws is None:
            ws = self.ws[dev] = (torch.zeros(max(1, self.em.ws_floats), dtype=torch.float32, device=dev),
                                 torch.zeros(self.em.cnt_words, dtype=torch.int32, device=dev) if self.em.cnt_words else None)
        ptrs = [ins[n].data_ptr() for n in self.inputs] + [outs[n].data_ptr() for n in self.outputs]
        ptrs += [ws[0].data_ptr(), 0 if ws[1] is None else ws[1].data_ptr()]
        ptrs += adapter_words(self.inputs, self.outputs, src, dst, err, rot)
        arr = (self.ct.c_ulonglong * len(ptrs))(*ptrs)
        b = list(base or [])
        barr = (self.ct.c_longlong * max(1, len(b)))(*(b or [0]))
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        grid = min(self.em.grid_units, sms) if self.P.persistent else self.em.grid_units
        rc = self.fl(arr, barr, len(b), grid, stream)
        if rc != 0:
            raise RuntimeError(f"{self.name}: launch returned {rc}")
