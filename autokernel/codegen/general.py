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
import os
from dataclasses import replace

from autokernel.codegen.fold import fold_sum_stmt, g_fn, max_expr, merge_max_stmts, merge_sum_stmt, scale_expr
from autokernel.codegen.mma_sync import HELPERS as MMA_SYNC_HELPERS, emit_stage as emit_mma_sync
from autokernel.codegen.fragment import emit as emit_fragment
from autokernel.codegen import softmax, wgmma
from autokernel.codegen.selection import select, vector_width
from autokernel.kernel.kir import DTYPE_BYTES
from autokernel.kernel.tir import KProg, TStage, TStmt
from autokernel.mesh.ir import Unsupported

from autokernel.codegen.locations import GEN
NT = 128
KB = 64                                 # K block of the staged MMA operands
DT = {"bf16": "__nv_bfloat16", "fp16": "__half", "fp32": "float", "int32": "int", "int64": "long long"}


class EngineError(ValueError):
    pass


UNARY_C = {
    "exp": "expf({0})", "exp2": "exp2f({0})", "log": "logf({0})", "log2": "log2f({0})", "sqrt": "sqrtf({0})",
    "rsqrt": "rsqrtf({0})", "inv": "(1.0f / ({0}))", "neg": "(-({0}))", "sigmoid": "(1.0f / (1.0f + expf(-({0}))))",
    "silu": "(({0}) / (1.0f + expf(-({0}))))", "tanh": "tanhf({0})",
}
BINARY_C = {"add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})", "div": "({0} / {1})",
            "eq": "(({0}) == ({1}) ? 1.0f : 0.0f)"}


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
        self.top = self.selection.arena_words
        self.scratch = self.selection.scratch
        self.smem = self.selection.smem
        self.ws_floats = self.selection.ws_floats
        self.lines = []
        self.outputs = [st.attr["tensor"] for st in P.all_stmts() if st.op == "STORE"]
        self.nmask = 0
        self.position_regions = []      # (logical axis, base slot, interval count)
        self.lamport = set()            # inputs read through the Lamport exchange (slot chosen once per launch)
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
        if v.name in self.consts:
            return self.lit(self.consts[v.name])
        st = self.strides(v)
        idx = " + ".join(f"{(coord or {}).get(a, 'c_' + a)} * {st[a]}" for a in v.axes) or "0"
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
    def stmts(self, stmts, ctx, ind):
        skip = 0
        for st in stmts:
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
                self.vector_ew(group, ctx, ind)
                if group[-1].op != "RED":
                    self.sync(ind)
                skip = len(group) - 1
                continue
            if self.tiles[id(st)] not in ("T0", "T4") or (self.tiles[id(st)] == "T4" and st.op not in ("LOAD", "EW", "RED", "STORE")):
                raise EngineError(f"no emitter for instruction tile {self.tiles[id(st)]}")
            getattr(self, "s_" + st.op)(st, ctx, ind)

    def s_CONST(self, st, ctx, ind):
        self.consts[st.out.name] = st.attr["value"]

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
            self.emit(f"const long long gi = {self._global_index(st, ctx)};", ind + 1)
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
            self.emit("ak::fence_proxy_alias(); ak::fence_acq_rel_sys();", ind)

    def s_LOAD(self, st, ctx, ind):
        if st.out.name in self.inline_loads:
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
            # one-shot Lamport all-reduce of a partial input (ew.py's 3-slot protocol): every element of my partial is
            # pushed into every peer's slot (bf16, -0.0 = empty), the peers' are polled in mine (bounded, ERR), summed;
            # the slot two ahead is re-armed.  src: flags -> my slot buffer [3][n][N], peer -> the peers' buffers,
            # epoch -> per-CTA call counters (slot = count mod 3, advanced once per launch), blk -> N, n, self
            gidx = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes) or "0"
            self.lamport.add(i)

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
        if self.tiles[id(st)] == "T4":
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
                index = f"({self.offset_var(part, ctx)} + c_{part} + {offset})"
                self.emit(f"{self.ref(o)} = {self.ref(st.args[0], {axis: index})};", j)
        elif fn in BINARY_C:
            def body(j):
                self.emit(f"{self.ref(o)} = {BINARY_C[fn].format(self.ref(st.args[0]), self.ref(st.args[1]))};", j)
        else:
            def body(j):
                self.emit(f"{self.ref(o)} = {UNARY_C[fn].format(self.ref(st.args[0]))};", j)
        return body

    def vector_ew(self, group, ctx, ind):
        """A vector region keeps intermediate expressions in registers, optionally ending in a row reduce."""
        if group[-1].op == "RED":
            self.row_reduce(group[-1], ctx, ind, group[:-1])
            return
        o = group[0].out
        lane = o.axes[-1]
        width = vector_width(group, self.kg, self.inline_loads)
        self.emit(f"for (int i = threadIdx.x * {width}; i < {self.n(o)}; i += {self.nt * width}) {{", ind)
        self.emit("int r_ = i;", ind + 1)
        for a in reversed(o.axes):
            coord = "base_lane" if a == lane else f"c_{a}"
            self.emit(f"const int {coord} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", ind + 1)
        self.vector_values(group, ctx, ind + 1)
        self.emit("}", ind)

    def vector_values(self, group, ctx, ind, consume=None):
        """Print the common lane expressions with vector inputs and scalar broadcasts loaded once."""
        lane = group[0].out.axes[-1]
        width = vector_width(group, self.kg, self.inline_loads)
        produced = {st.out.name for st in group}
        args = {a.name: a for st in group for a in st.args if a.name not in produced and a.name not in self.consts}
        refs = {}
        for i, a in enumerate(args.values()):
            load = self.inline_loads.get(a.name)
            if lane in a.axes:
                self.emit(f"float4 arg_{i}[{width // 4}];", ind)
                refs[a.name] = f"reinterpret_cast<const float*>(arg_{i})[v]"
            if load is not None:
                name = load.attr["tensor"]
                dtype = self.kg.inputs[name].dtype
                dt, nv = DT[dtype], 16 // DTYPE_BYTES[dtype]
                if load.attr["mover"] == "peer":
                    address = self._peer_read_address(load, ctx, dt, ind, lane=lane, suffix=f"_{i}")
                else:
                    offset = self._global_index(load, ctx, lane=lane)
                    address = f"reinterpret_cast<const {dt}*>(p.in[{self.inputs.index(name)}]) + {offset}"
                self.emit(f"const {dt}* src_{i} = {address};", ind)
                if lane in a.axes:
                    self.emit("#pragma unroll", ind)
                    self.emit(f"for (int u = 0; u < {width}; u += {nv}) {{", ind)
                    self.emit(f"const uint4 q = ak_ld16(src_{i} + u);", ind + 1)
                    self.emit("#pragma unroll", ind + 1)
                    self.emit(f"for (int v = 0; v < {nv}; ++v) reinterpret_cast<float*>(arg_{i})[u + v] = ak_ld(reinterpret_cast<const {dt}*>(&q), v);", ind + 1)
                    self.emit("}", ind)
                else:
                    self.emit(f"const float arg_{i} = ak_ld(src_{i}, 0);", ind)
                    refs[a.name] = f"arg_{i}"
            elif lane in a.axes:
                for u in range(width // 4):
                    ref = self.ref(a, {lane: f"(base_lane + {u * 4})"})
                    self.emit(f"arg_{i}[{u}] = *reinterpret_cast<const float4*>(&{ref});", ind)
            else:
                self.emit(f"const float arg_{i} = {self.ref(a)};", ind)
                refs[a.name] = f"arg_{i}"
        for i, st in enumerate(group):
            self.emit(f"float4 result_{i}[{width // 4}];", ind)
            refs[st.out.name] = f"reinterpret_cast<float*>(result_{i})[v]"
        bodies = [self.ew_body(st, ctx) for st in group]
        self.emit("#pragma unroll", ind)
        self.emit(f"for (int v = 0; v < {width}; ++v) {{", ind)
        self.emit(f"const int c_{lane} = base_lane + v;", ind + 1)
        previous, self.reg_refs = self.reg_refs, refs
        for body in bodies:
            self.emit("{", ind + 1)
            body(ind + 2)
            self.emit("}", ind + 1)
        if consume is not None:
            consume(ind + 1)
        self.reg_refs = previous
        self.emit("}", ind)
        for i, st in enumerate(group):
            if st.out.name not in self.registers:
                for u in range(width // 4):
                    ref = self.ref(st.out, {lane: f"(base_lane + {u * 4})"})
                    self.emit(f"*reinterpret_cast<float4*>(&{ref}) = result_{i}[{u}];", ind)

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
        self.emit(f"for (int row = 0; row < {self.n(o)}; ++row) {{", ind)
        if expressions:
            self.emit("int r_ = row;", ind + 1)
            for a in reversed(o.axes):
                self.emit(f"const int c_{a} = r_ % {self.shape[o.name][a]}; r_ /= {self.shape[o.name][a]};", ind + 1)
        self.emit(f"float acc = {init};", ind + 1)
        self.emit(f"for (int k = threadIdx.x * {width}; k < {n}; k += {self.nt * width}) {{", ind + 1)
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
            self.elem_loop(axes, {a: self.ext(a, ctx) for a in axes}, ind, body)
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
            gidx = " + ".join(f"(long long)({self.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in axes) or "0"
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
        for f in S.fields:
            if online or f.name in self.registers or f.name in seeded:
                continue
            fv = self.field_val[f.name]
            self.elem_loop(fv.axes, self.shape[fv.name], ind, lambda j, fv=fv, f=f: self.emit(f"{self.ref(fv)} = {self.lit(f.init)};", j))
        self.sync(ind)
        self.stmts(S.pre, outer, ind)
        q = f"q_{S.axis}"
        start = self.offset_var(S.axis, outer) if S.axis in outer.chunk else (f"o_{S.axis}" if split else "0LL")
        if contraction:
            emit_stage = (softmax.emit_warp_stage if warp_online else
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
        self.stmts(S.body, body, ind + 1)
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
        foff, tot = layout
        parts = self.P.split[1]
        qualifier = "volatile " if self.P.merge_site == "last_arriver" else ""
        # a fixed merge order whichever part arrives last (bitwise reproducible): start from part 0's fields, fold in
        # parts 1 .. P-1 (every part, this one included, wrote its fields to the workspace)
        self.emit(f"{{ const {qualifier}float* W0 = p.ws + (long long)tile_id * {parts} * {tot};", ind)
        for f in S.fields:
            fv = self.field_val[f.name]
            self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) "
                      f"{self.linear_ref(fv, 'e')} = W0[{foff[f.name]} + e];",
                      ind + 1)
        self.emit("}", ind)
        self.sync(ind)
        self.emit(f"for (int pp = 1; pp < {parts}; ++pp) {{", ind)
        self.emit(f"const {qualifier}float* R = p.ws + ((long long)tile_id * {parts} + pp) * {tot};", ind + 1)
        for f in S.fields:
            if f.kind == "max":
                fv = self.field_val[f.name]
                coupled = [h for h in S.fields if h.norm == f.name]
                bases = {h.g for h in coupled}
                mixed = len(bases) > 1
                SL, SR = f"SL_{fv.name}", f"SR_{fv.name}"            # per max field (several: no name clash)
                self.emit(f"float* {SL} = (float*)(SX + SCALE_OFF_{fv.name}); float* {SR} = {SL} + {self.n(fv)};", ind + 1)
                self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) {{", ind + 1)
                self.emit("float sl, sr;", ind + 2)
                left, right = self.linear_ref(fv, "e"), f"R[{foff[f.name]} + e]"
                if mixed:
                    self.emit(f"const float m = {max_expr(left, right)};", ind + 2)
                    self.emit(f"sl = {_scale_delta(left, 'm')}; sr = {_scale_delta(right, 'm')}; {left} = m;", ind + 2)
                else:
                    for ln in merge_max_stmts(left, right, "sl", "sr", next(iter(bases), "exp")):
                        self.emit(ln, ind + 2)
                self.emit(f"{SL}[e] = sl; {SR}[e] = sr;", ind + 2)
                self.emit("}", ind + 1)
                self.sync(ind + 1)
                mst = self.strides(fv)
                for h in coupled:
                    hv = self.field_val[h.name]
                    proj = " + ".join(f"c_{a} * {mst[a]}" for a in fv.axes) or "0"
                    sl, sr = f"{SL}[{proj}]", f"{SR}[{proj}]"
                    if mixed:
                        sl, sr = (f"{g_fn(h.g)}({s})" for s in (sl, sr))

                    def body(j, hv=hv, h=h, sl=sl, sr=sr):
                        hst = self.strides(hv)
                        lin = " + ".join(f"c_{a} * {hst[a]}" for a in hv.axes) or "0"
                        self.emit(merge_sum_stmt(self.linear_ref(hv, lin), f"R[{foff[h.name]} + {lin}]", sl, sr), j)
                    self.elem_loop(hv.axes, self.shape[hv.name], ind + 1, body)
                self.sync(ind + 1)
        for f in S.fields:
            if f.kind == "sum" and not f.norm:
                fv = self.field_val[f.name]
                self.emit(f"for (int e = threadIdx.x; e < {self.n(fv)}; e += {self.nt}) "
                          f"{merge_sum_stmt(self.linear_ref(fv, 'e'), f'R[{foff[f.name]} + e]')}", ind + 1)
        self.sync(ind + 1)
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
        pingpong = self.wgmma is not None and self.wgmma.get("pingpong", False)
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
            pre = []
            for i in sorted(self.lamport):
                pre.append(f"  const long long lam_slot_{i} = (long long)(((const unsigned*)p.src[{i}].epoch)[4 + u_arg] % 3u);")
            pre.append("  __syncthreads();")
            pre += [f"  if (threadIdx.x == 0) atomicAdd((unsigned*)p.src[{i}].epoch + 4 + u_arg, 1u);" for i in sorted(self.lamport)]
            self.lines[lam_at:lam_at] = pre
        # scale arrays of the max fields after the MMA staging area
        scale_defs = []
        off = self.scratch
        for name in sorted(max_fields):
            fv = self.field_val[name]
            if name in self.shape:
                scale_defs.append(f"#define SCALE_OFF_{name} {off}")
                off += 8 * self.n(fv)
        smem = self.smem
        ni, no = len(self.inputs), len(self.outputs)
        alignment = self.rotation_alignment
        bind_tma = f"if (p.rot % {alignment}) return (int)cudaErrorInvalidValue;" if alignment > 1 else ""
        if self.wgmma is not None:
            bind_tma += " " + wgmma.bind(self.wgmma, self)
        online_maps = len(self.online.get("tma_loads", ())) if self.online else 0
        if online_maps:
            bind_tma += " " + softmax.bind(self.online, self.inputs)
        tma_output = self.wgmma is not None and "tma_store" in self.wgmma
        shared = f"""  extern __shared__ __align__({128 if self.cutlass else 16}) float S[];
  unsigned char* SX = (unsigned char*)(S + {self.top});
  (void)SX;
"""
        head = f"""#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
{'#include "ak_tma_mainloop.cuh"' if self.wgmma is not None else ''}
{'#include "ak_online_softmax.cuh"' if self.online else ''}
{'#include "ak_rt.cuh"' if "mc_reduce" in self.src_modes.values() or "mc_store" in self.dst_modes.values() else ''}
{wgmma.declarations(self.wgmma) if self.wgmma is not None else ''}
{chr(10).join(scale_defs)}
struct AkSrc {{ const unsigned* flags; const unsigned* epoch; const void* const* peer; long long blk; int chunks, self, n, pad; }};
struct AkDst {{ void* const* peer; unsigned* prog; unsigned* const* peer_prog; long long blk; int self, n, pad0, pad1; }};
struct AkP {{ const void* in[{max(1, ni)}]; void* out[{max(1, no)}]; float* ws; unsigned* cnt; long long base[{max(2, 2 * self.nmask)}];
             AkSrc src[{max(1, ni)}]; AkDst dst[{max(1, no)}]; unsigned* err; long long rot;
             {'AkT1::Params tma;' if self.wgmma is not None else ''} {'alignas(64) CUtensorMap tma_out;' if tma_output else ''}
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

__device__ __noinline__ void body(const AkP& p, int u_arg) {{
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


def program_spec(P, storage=None, src_modes=None, dst_modes=None):
    if P.indexed is not None:
        return _indexed_program_spec(_bind_io(P, storage, src_modes, dst_modes))
    src0, em = engine_source(P, "ak_g", storage, src_modes, dst_modes)
    fn = "akg_" + hashlib.sha1(src0.encode()).hexdigest()[:12]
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
    cutlass = any(c.get("tile") in ("T1", "T6") for c in spec.get("selection", {}).get("contractions", ()))
    library = ctypes.CDLL(compile_so(path, cutlass=cutlass))
    launch = getattr(library, f"{fn}_launch")
    launch.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
    if "persistent" in spec:
        launch.argtypes.append(ctypes.c_int)
    launch.argtypes.append(ctypes.c_ulonglong)
    launch.restype = ctypes.c_int
    return dict(L=library, launch=launch, tabs={})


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
        reserve = int(os.environ.get("AK_WAIT_RESERVE", "0")) if any(m in ("staged", "lamport") for m in self.em.src_modes.values()) else 0
        grid = min(self.em.grid_units, max(1, sms - reserve)) if self.P.persistent else self.em.grid_units
        rc = self.fl(arr, barr, len(b), grid, stream)
        if rc != 0:
            raise RuntimeError(f"{self.name}: launch returned {rc}")
