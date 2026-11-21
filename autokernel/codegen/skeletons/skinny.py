"""Code generation for skinny contraction plans on sm90 (decode regime: the row side of every contraction has <= 16
rows, whole in the CTA) -- the plans the search picks for decode-step projections and MLPs, including the fused forms
it derives: a normalization folded into the projection (the k-only factor g[e] becomes an A-side prologue, sum_e x^2
a row statistic accumulated in the same streaming loop -- an R0 monoid over the serial axis -- and rsqrt(...) an R1
factor pulled out to the epilogue), sibling contractions sharing A (gated MLP: two accumulators, one epilogue
silu(gate) * up), and split-K (fp32 partial accumulators + statistics, folded by the derived merge which then applies
the epilogue).

Everything structural comes from the plan / the expression: the A / B operand roles, the prologue, the statistics,
the epilogue expression, BN (grid tile of the column axes), BK (serial tile of the contraction axis), the split S,
the pipeline depth.  The control structure (cp.async ring of the per-stage A / B / k-field tiles with XOR-swizzled
16-B chunks, mma.sync m16n8k16 with rows padded to 16, warps splitting the BN columns) is the skeleton."""
from __future__ import annotations

import hashlib
import math
import os

from autokernel.codegen.skeletons.gemm import UNARY, _flt
from autokernel.kernel.expr import Binary, Const, Reduce, Tensor, Unary, axes_of, mul_factors, walk

from autokernel.codegen.locations import GEN
MAX_ROWS = 16
SMEM_CAP = 200 * 1024


class SkinnyError(ValueError):
    pass


def _strides(axes, sizes):
    st, acc = {}, 1
    for a in reversed(axes):
        st[a] = acc
        acc *= sizes[a]
    return st


def _index(group, var, sizes):
    """{axis: C index expression} of the flattened index `var` over the axis group (outer -> inner)"""
    out, inner = {}, 1
    for i, a in enumerate(reversed(group)):
        e = var if inner == 1 else f"({var} / {inner})"
        out[a] = e if i == len(group) - 1 else f"({e} % {sizes[a]})"
        inner *= sizes[a]
    return out


def _offset(axes, st, idx):
    terms = [f"(long long){idx[a]} * {st[a]}LL" for a in axes if a in idx]
    return " + ".join(terms) if terms else "0LL"


def skinny_spec(plan, storage_axes):
    """plan -> spec dict (raises SkinnyError for plans outside this skeleton).  storage_axes: {output name: storage
    axis order (leaf axes)}"""
    kg = plan.kg
    cache = {}
    sizes = dict(kg.axes)
    from autokernel.kernel.kir import _dots
    dots = _dots(kg, cache)
    if not 1 <= len(dots) <= 2:
        raise SkinnyError(f"{len(dots)} contractions")
    kax = dots[0][1].axis
    if any(r.axis != kax for _, r in dots):
        raise SkinnyError("contractions over different axes")
    gmap = {t.axis: t.tile for t in plan.gpu.map}
    if plan.cta.map:
        raise SkinnyError("cta-level split")

    def rows_of(t):
        return tuple(a for a in t.axes if a != kax)
    per = []
    for _, r in dots:
        fs = mul_factors(r.x)
        tens = [f for f in fs if isinstance(f, Tensor) and kax in f.axes and len(f.axes) > 1]
        ids = {t.id for t in tens}
        rest = [f for f in fs if f.id not in ids]
        if len(tens) != 2:
            raise SkinnyError("a contraction of two streamed tensors")
        cand = [t for t in tens if all(a not in gmap for a in rows_of(t)) and math.prod(sizes[a] for a in rows_of(t)) <= MAX_ROWS]
        if not cand:
            raise SkinnyError("no operand with <= 16 rows whole in the CTA")
        cand.sort(key=lambda t: math.prod(sizes[a] for a in rows_of(t)))
        At = cand[0]
        Bt = tens[1] if tens[0].id == At.id else tens[0]
        ma, na = rows_of(At), rows_of(Bt)
        if tuple(At.axes) != ma + (kax,):
            raise SkinnyError(f"A {At.name}{At.axes} is not [rows..., k]")
        if tuple(Bt.axes) == (kax,) + na:
            blay = "kn"
        elif tuple(Bt.axes) == na + (kax,):
            blay = "nk"
        else:
            raise SkinnyError(f"B {Bt.name}{Bt.axes} is not [k, cols...] nor [cols..., k]")
        pro, pulled = [], []
        for f in rest:
            ax = set(axes_of(f, cache))
            if kax in ax:
                if ax != {kax} and ax != set(ma) | {kax}:
                    raise SkinnyError(f"prologue factor over {sorted(ax)}")
                pro.append(f)
            elif ax <= set(ma):
                pulled.append(f)
            else:
                raise SkinnyError(f"factor over {sorted(ax)}")
        per.append(dict(r=r, A=At, B=Bt, ma=ma, na=na, blay=blay, pro=pro, pulled=pulled))
    p0 = per[0]
    for q in per[1:]:
        if q["A"].name != p0["A"].name or q["ma"] != p0["ma"] or q["na"] != p0["na"]:
            raise SkinnyError("sibling contractions must share A and the row / column axes")
    ma, na, Aname = p0["ma"], p0["na"], p0["A"].name
    M = math.prod(sizes[a] for a in ma)
    N = math.prod(sizes[a] for a in na)
    K = sizes[kax]
    dot_ids = {q["r"].id: i for i, q in enumerate(per)}

    # k-only tensors (prologue / statistics operands, streamed per stage) and the row statistics: sums over the
    # contraction axis of an expression of A's elements -- accumulated in the same loop
    kf, af, stats = [], [], []

    def kleaf(t):
        if t.name == Aname and tuple(t.axes) == tuple(p0["A"].axes):
            return "v"
        if tuple(t.axes) == tuple(p0["A"].axes):          # another [rows, k] operand of the prologue (streamed like A)
            if t.name not in af:
                af.append(t.name)
            return f"av{af.index(t.name)}"
        if tuple(t.axes) == (kax,):
            if t.name not in kf:
                kf.append(t.name)
            return f"kv{kf.index(t.name)}"
        raise SkinnyError(f"{t.name}{t.axes} in a prologue / statistic")

    def kprint(e):
        if isinstance(e, Const):
            return _flt(e.value)
        if isinstance(e, Tensor):
            return kleaf(e)
        if isinstance(e, Binary):
            if e.op == "div":
                return f"__fdividef({kprint(e.a)}, {kprint(e.b)})"
            op = {"add": "+", "sub": "-", "mul": "*"}.get(e.op)
            if op is None:
                raise SkinnyError(f"binary {e.op}")
            return f"({kprint(e.a)} {op} {kprint(e.b)})"
        if isinstance(e, Unary) and e.fn in UNARY:
            return UNARY[e.fn].format(kprint(e.x))
        raise SkinnyError(f"{type(e).__name__} in a prologue / statistic")
    pros = []
    for q in per:
        s_ = "v"
        for f in q["pro"]:
            s_ = f"({s_} * {kprint(f)})"
        pros.append(s_)
    if len(set(pros)) != 1:
        raise SkinnyError("sibling contractions with different prologues")
    stat_ids = {}
    for n in kg.nodes():
        if isinstance(n, Reduce) and n.id not in dot_ids:
            if n.axis != kax or n.op != "sum":
                raise SkinnyError(f"reduction {n.op} over {n.axis}")
            stat_ids[n.id] = len(stats)
            stats.append(kprint(n.x))

    # epilogue: every output root over (rows x cols), dots -> pulled factors x accumulators, statistics -> st
    fields = []
    ridx = _index(ma, "er", sizes)
    cidx = _index(na, "ec", sizes)

    def eprint(e):
        if e.id in dot_ids:
            i = dot_ids[e.id]
            f = " * ".join(eprint(x) for x in per[i]["pulled"])
            return f"(a{i} * {f})" if f else f"a{i}"
        if e.id in stat_ids:
            return f"st{stat_ids[e.id]}"
        if isinstance(e, Const):
            return _flt(e.value)
        if isinstance(e, Tensor):
            if not set(e.axes) <= set(ma) | set(na) or e.name not in kg.inputs:
                raise SkinnyError(f"epilogue tensor {e.name}{e.axes}")
            if e.name not in [f[0] for f in fields]:
                st = _strides(tuple(kg.inputs[e.name].axes), sizes)
                off = _offset(tuple(kg.inputs[e.name].axes), st, {**ridx, **cidx})
                dt = kg.inputs[e.name].dtype
                fields.append((e.name, "float" if dt in ("fp32", "float32") else "__nv_bfloat16", off,
                               math.prod(sizes[a] for a in kg.inputs[e.name].axes)))
            i = [f[0] for f in fields].index(e.name)
            ld = f"reinterpret_cast<const {fields[i][1]}*>(p.F[{i}])[{fields[i][2]}]"
            return ld if fields[i][1] == "float" else f"__bfloat162float({ld})"
        if isinstance(e, Binary):
            if e.op == "div":
                return f"__fdividef({eprint(e.a)}, {eprint(e.b)})"
            op = {"add": "+", "sub": "-", "mul": "*"}.get(e.op)
            if op is None:
                raise SkinnyError(f"binary {e.op}")
            return f"({eprint(e.a)} {op} {eprint(e.b)})"
        if isinstance(e, Unary) and e.fn in UNARY:
            return UNARY[e.fn].format(eprint(e.x))
        raise SkinnyError(f"{type(e).__name__} in the epilogue")
    outs = []
    for name, e in list(kg.outputs.items()) + list(kg.stats.items()):
        if set(axes_of(e, cache)) != set(ma) | set(na):
            raise SkinnyError(f"output {name} is not over rows x cols")
        sax = tuple(storage_axes.get(name) or ())
        if set(sax) != set(ma) | set(na):
            raise SkinnyError(f"output {name} storage {sax}")
        st = _strides(sax, sizes)
        dt = kg.dtypes.get(name, "bf16")
        outs.append(dict(name=name, axes=list(sax), expr=eprint(e), off=_offset(sax, st, {**ridx, **cidx}), ctype="float" if dt in ("fp32", "float32")
                         else "__nv_bfloat16"))
    # tiles from the plan
    ser = dict(plan.gpu.serial)
    if kax not in ser:
        raise SkinnyError("the contraction axis must be a serial (streamed) loop")
    BK = int(ser[kax])
    S = int(plan.split) if plan.split > 1 else 1
    if S > 1 and kax not in gmap:
        raise SkinnyError("split over another axis")
    tiles = [gmap.get(a, sizes[a]) for a in na]
    seen_partial = False
    for a, t in zip(reversed(na), reversed(tiles)):
        if seen_partial and t != 1:
            raise SkinnyError("column tile is not a contiguous block")
        if t < sizes[a]:
            seen_partial = True
    BN = math.prod(tiles)
    if BN not in (16, 32, 64, 128, 256) or BK not in (32, 64, 128) or N % BN or K % (S * BK) or N % 8:
        raise SkinnyError(f"tiles BN={BN} BK={BK} S={S} (N={N} K={K})")
    stages = max(2, min(int(plan.gpu.get("stages", 3)), 6))
    NW = max(1, min(4 * int(plan.cta.get("consumer_wgs", 1)), BN // 16))
    nd = len(per)
    ji = -(-(16 * (BK // 8)) // (NW * 32))
    stage_b = (1 + len(af)) * 16 * BK * 2 + nd * BK * BN * 2 + len(kf) * ji * NW * 32 * 16
    if stages * stage_b > SMEM_CAP:
        raise SkinnyError(f"shared memory {stages * stage_b}")
    return dict(kind="skinny", A=Aname, Bs=[q["B"].name for q in per], blay=[q["blay"] for q in per], kfields=kf, afields=af,
                fields=[list(f) for f in fields], outs=outs, pro=pros[0], stats=stats, M=M, N=N, K=K, BN=BN, BK=BK,
                S=S, STAGES=stages, NW=NW, smem=stages * stage_b, kax=kax, ma=list(ma), na=list(na), persistent=bool(plan.persistent))


def ws_floats(sp):
    """fp32 partial accumulators [ND][S][M][N] + per-(column block, split) statistics [NST][NB][S][M] + NB arrival
    counters (ints, zero at allocation, reset by the last arriver)"""
    if sp["S"] == 1:
        return 0
    nb = sp["N"] // sp["BN"]
    return len(sp["Bs"]) * sp["S"] * sp["M"] * sp["N"] + len(sp["stats"]) * nb * sp["S"] * sp["M"] + nb


def skinny_source(sp, name):
    M, N, K, BN, BK, ST, NW, S = sp["M"], sp["N"], sp["K"], sp["BN"], sp["BK"], sp["STAGES"], sp["NW"], sp["S"]
    ND, NKF, NST, NAF = len(sp["Bs"]), len(sp["kfields"]), len(sp["stats"]), len(sp.get("afields", []))
    uniq = "aksk_" + hashlib.sha1(repr(sorted((k, str(v)) for k, v in sp.items())).encode()).hexdigest()[:10]
    has_pro = sp["pro"] != "v"
    # ---- loads of one stage (tile q of this CTA's stream)
    loads = []
    for d, lay in enumerate(sp["blay"]):
        if lay == "kn":
            loads.append(f"""    for (int i = tid; i < BK * (BN / 8); i += NW * 32) {{
      const int row = i / (BN / 8), ch = i % (BN / 8);
      cp16(s32(st + B_OFF{d} + swz<BN / 8>(row, ch)), p.B[{d}] + (kb + row) * p.ldB[{d}] + n0 + ch * 8);
    }}""")
        else:
            loads.append(f"""    for (int i = tid; i < BN * (BK / 8); i += NW * 32) {{
      const int row = i / (BK / 8), ch = i % (BK / 8);
      cp16(s32(st + B_OFF{d} + swz<BK / 8>(row, ch)), p.B[{d}] + (n0 + row) * p.ldB[{d}] + kb + ch * 8);
    }}""")
    mmas = []
    for d, lay in enumerate(sp["blay"]):
        if lay == "kn":
            mmas.append(f"""        {{
          const int kr = kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), ch = nl / 8 + (lane >> 4);
          uint32_t b0, b1, b2, b3;
          ldm4t(b0, b1, b2, b3, s32(st + B_OFF{d} + swz<BN / 8>(kr, ch)));
          mma(acc[{d}][2 * j], af, b0, b1);
          mma(acc[{d}][2 * j + 1], af, b2, b3);
        }}""")
        else:
            mmas.append(f"""        {{
          const int nr = nl + (lane & 7) + ((lane >> 4) << 3), ch = kk * 2 + ((lane >> 3) & 1);
          uint32_t b0, b1, b2, b3;
          ldm4(b0, b1, b2, b3, s32(st + B_OFF{d} + swz<BK / 8>(nr, ch)));
          mma(acc[{d}][2 * j], af, b0, b1);
          mma(acc[{d}][2 * j + 1], af, b2, b3);
        }}""")
    # prologue of a landed tile by the threads that copied it: every thread transforms exactly the A (and A-shaped)
    # 16-B chunks its own cp.async wrote (visible to it after its wait_group) -- no extra barrier; k-only operands are
    # read from global (tiny, cached); row statistics accumulate in registers and are reduced once per unit
    pp = []
    for j in range(NAF):
        pp.append(f"        const uint4 qf{j} = *reinterpret_cast<const uint4*>(stw + AF_OFF + {j} * A_B + swz<BK / 8>(row, ch)); "
                  f"const __nv_bfloat16* afp{j} = reinterpret_cast<const __nv_bfloat16*>(&qf{j});")
    for j in range(NKF):
        pp.append(f"        const uint4 qk{j} = *reinterpret_cast<const uint4*>(stw + KF_OFF + (({j} * JI + jj) * NW * 32 + tid) * 16); "
                  f"const __nv_bfloat16* kfp{j} = reinterpret_cast<const __nv_bfloat16*>(&qk{j});")
    pro_loads = "\n".join(pp)
    elem = "".join(f" const float kv{j} = __bfloat162float(kfp{j}[e]);" for j in range(NKF)) + \
        "".join(f" const float av{j} = __bfloat162float(afp{j}[e]);" for j in range(NAF))
    stat_acc = "".join(f" sreg[jj][{j}] += {s_};" for j, s_ in enumerate(sp["stats"]))
    outs_code = []
    for i, o in enumerate(sp["outs"]):
        cv = "__float2bfloat16(val)" if o["ctype"] != "float" else "val"
        outs_code.append(f"{{ const float val = {o['expr']}; reinterpret_cast<{o['ctype']}*>(p.O[{i}])[{o['off']}] = {cv}; }}")
    outs_code = " ".join(outs_code)
    st_direct = "".join(f" const float st{j} = sst[{j} * 16 + er];" for j in range(NST))
    a_direct = "".join(f" const float a{d} = acc[{d}][n][e];" for d in range(ND))
    st_merge = "".join(f" float st{j} = 0.f; for (int s = 0; s < S; ++s) st{j} += __ldcg(wst + ((long long)({j} * NB + nb) * S + s) * M + er);"
                       for j in range(NST))
    a_merge = "".join(f" float a{d} = 0.f; for (int s = 0; s < S; ++s) a{d} += __ldcg(p.ws + ((long long)({d} * S + s) * M + er) * N + ec);"
                      for d in range(ND))
    return f"""// generated by autokernel/codegen/skeletons/skinny.py
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace {uniq} {{
constexpr int M = {M}, BN = {BN}, BK = {BK}, ST = {ST}, NW = {NW}, WN = BN / NW, NTW = WN / 8, ND = {ND}, NKF = {NKF}, NST = {NST}, S = {S};
constexpr int NAF = {NAF}, PERSISTENT = {1 if sp.get("persistent") else 0};
constexpr long long N = {N}LL, K = {K}LL, KC = K / S;
constexpr int NB = (int)(N / BN), UNITS = NB * S, NTILES = (int)(KC / BK);
constexpr int A_B = 16 * BK * 2, B_B = BK * BN * 2, KF_B = (BK * 2 + 127) / 128 * 128;
constexpr int AF_OFF = A_B, B_OFF0 = A_B * (1 + NAF), B_OFF1 = B_OFF0 + B_B, KF_OFF = B_OFF0 + ND * B_B;
constexpr int JI = (16 * (BK / 8) + NW * 32 - 1) / (NW * 32);   // A chunks per thread
// k-only operands: every thread stages (cp.async, same ring) the 16-B chunks its own prologue needs, in private slots
constexpr int STAGE_B = KF_OFF + NKF * JI * NW * 32 * 16;
constexpr int SCR_OFF = ST * STAGE_B;                    // statistics + arrival flag, outside the pipeline buffers
constexpr int SMEM = SCR_OFF + (NST * 16 + 4) * 4;
constexpr long long WS_ST = (long long)ND * S * M * N, WS_CNT = WS_ST + (long long)NST * NB * S * M;
static int g_nprog = UNITS;
static_assert(WN % 16 == 0, "columns per warp");
struct P {{
  const __nv_bfloat16* A; const __nv_bfloat16* B[2]; const __nv_bfloat16* KF[4]; const __nv_bfloat16* AF[4]; const void* F[8]; void* O[4];
  float* ws;
  long long ldA, ldB[2], ldAF[4];                         // runtime leading dims (strided views read in place)
}};
__device__ __forceinline__ uint32_t s32(const void* q) {{ return (uint32_t)__cvta_generic_to_shared(q); }}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok = true) {{
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
}}
__device__ __forceinline__ void commit() {{ asm volatile("cp.async.commit_group;\\n" ::); }}
template <int NN> __device__ __forceinline__ void wait_group() {{ asm volatile("cp.async.wait_group %0;\\n" :: "n"(NN)); }}
__device__ __forceinline__ void ldm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {{
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0,%1,%2,%3}}, [%4];\\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}}
__device__ __forceinline__ void ldm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr) {{
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0,%1,%2,%3}}, [%4];\\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {{
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}}
__device__ __forceinline__ uint32_t pack(float lo, float hi) {{
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}}
__device__ __forceinline__ float2 unpack(uint32_t u) {{ return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u)); }}
// a row of CH 16-B chunks, chunk index XOR-swizzled by the row (ldmatrix over 8 rows is bank-conflict free)
template <int CH> __device__ __forceinline__ uint32_t swz(int row, int ch) {{
  constexpr int MK = (CH < 8 ? CH : 8) - 1;
  return (uint32_t)(row * (CH * 16) + ((ch ^ (row & MK)) * 16));
}}

// one stream of (unit, k-tile) pairs per CTA (units = (column block, split), strided over a persistent grid): the
// cp.async ring runs across unit boundaries; a unit's epilogue runs when its last tile has been consumed.  A split
// unit writes fp32 partials; the last of the S units of a column block to arrive folds them (derived merge, R0 sums)
// and applies the epilogue.
__global__ void __launch_bounds__(NW * 32) main_kernel(const __grid_constant__ P p) {{
  extern __shared__ __align__(128) uint8_t smem[];
  float* sst = reinterpret_cast<float*>(smem + SCR_OFF);
  int* sflag = reinterpret_cast<int*>(sst + NST * 16);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int G = gridDim.x;
  const int my_units = (UNITS - (int)blockIdx.x + G - 1) / G;
  const int total = my_units * NTILES;
  auto load = [&](int q, int slot) {{
    const int u = (int)blockIdx.x + (q / NTILES) * G, t = q % NTILES;
    const long long n0 = (long long)(u % NB) * BN, kb = (long long)(u / NB) * KC + (long long)t * BK;
    uint8_t* st = smem + slot * STAGE_B;
    for (int i = tid; i < 16 * (BK / 8); i += NW * 32) {{
      const int row = i / (BK / 8), ch = i % (BK / 8);
      const bool ok = row < M;
      cp16(s32(st + swz<BK / 8>(row, ch)), p.A + (long long)(ok ? row : 0) * p.ldA + kb + ch * 8, ok);
#pragma unroll
      for (int j = 0; j < NAF; ++j)
        cp16(s32(st + AF_OFF + j * A_B + swz<BK / 8>(row, ch)), p.AF[j] + (long long)(ok ? row : 0) * p.ldAF[j] + kb + ch * 8, ok);
    }}
#pragma unroll
    for (int jj = 0; jj < JI; ++jj) {{
      const int i = tid + jj * NW * 32;
      if (i < 16 * (BK / 8))
#pragma unroll
        for (int j = 0; j < NKF; ++j)
          cp16(s32(st + KF_OFF + ((j * JI + jj) * NW * 32 + tid) * 16), p.KF[j] + kb + (i % (BK / 8)) * 8);
    }}
{chr(10).join(loads)}
  }};
  float acc[ND][NTW][4];
#pragma unroll
  for (int d = 0; d < ND; ++d)
#pragma unroll
    for (int n = 0; n < NTW; ++n) acc[d][n][0] = acc[d][n][1] = acc[d][n][2] = acc[d][n][3] = 0.f;
  if (tid < NST * 16) sst[tid] = 0.f;                    // row statistics of a unit (reduced from registers at its end)
  float sreg[JI][NST > 0 ? NST : 1];
#pragma unroll
  for (int jj = 0; jj < JI; ++jj)
#pragma unroll
    for (int j = 0; j < (NST > 0 ? NST : 1); ++j) sreg[jj][j] = 0.f;
  auto prologue = [&](int qq) {{
    if ({1 if (has_pro or NST) else 0}) {{
      const int u = (int)blockIdx.x + (qq / NTILES) * G, t = qq % NTILES;
      (void)u; (void)t;
      uint8_t* stw = smem + (qq % ST) * STAGE_B;
#pragma unroll
      for (int jj = 0; jj < JI; ++jj) {{
        const int i = tid + jj * NW * 32;
        if (i >= 16 * (BK / 8)) break;
        const int row = i / (BK / 8), ch = i % (BK / 8);
        uint4* pa = reinterpret_cast<uint4*>(stw + swz<BK / 8>(row, ch));
        uint4 qa = *pa;
        __nv_bfloat16* va = reinterpret_cast<__nv_bfloat16*>(&qa);
{pro_loads}
#pragma unroll
        for (int e = 0; e < 8; ++e) {{
          const float v = __bfloat162float(va[e]);{elem}
          (void)v;
          if ({1 if NST else 0} && row < M) {{{stat_acc} }}
          if ({1 if has_pro else 0}) va[e] = __float2bfloat16({sp['pro']});
        }}
        if ({1 if has_pro else 0}) *pa = qa;
      }}
    }}
  }};
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {{
    if (s < total) load(s, s);
    commit();
  }}
  if (total > 0) {{ wait_group<ST - 2>(); prologue(0); }}
  for (int q = 0; q < total; ++q) {{
    wait_group<ST - 2>();
    __syncthreads();
    {{
      const int tn = q + ST - 1;
      if (tn < total) load(tn, tn % ST);
      commit();
    }}
    const uint8_t* st = smem + (q % ST) * STAGE_B;
#pragma unroll
    for (int kk = 0; kk < BK / 16; ++kk) {{
      uint32_t af[4];
      {{
        const int row = (lane & 7) + (((lane >> 3) & 1) << 3), ch = kk * 2 + (lane >> 4);
        ldm4(af[0], af[1], af[2], af[3], s32(st + swz<BK / 8>(row, ch)));
      }}
#pragma unroll
      for (int j = 0; j < NTW / 2; ++j) {{
        const int nl = warp * WN + j * 16;
{chr(10).join(mmas)}
      }}
    }}
    if (q % NTILES == NTILES - 1) {{                       // last tile of a unit: its epilogue
      const int u = (int)blockIdx.x + (q / NTILES) * G, nb = u % NB, sk = u / NB;
      const long long n0 = (long long)nb * BN;
      (void)sk;
      if (NST > 0) {{                                      // row statistics: registers -> shared memory, once per unit
#pragma unroll
        for (int jj = 0; jj < JI; ++jj) {{
          const int i = tid + jj * NW * 32, row = i / (BK / 8);
          if (i < 16 * (BK / 8) && row < M)
#pragma unroll
            for (int j = 0; j < (NST > 0 ? NST : 1); ++j) atomicAdd(sst + j * 16 + row, sreg[jj][j]);
#pragma unroll
          for (int j = 0; j < (NST > 0 ? NST : 1); ++j) sreg[jj][j] = 0.f;
        }}
        __syncthreads();
      }}
      if (S == 1) {{
#pragma unroll
        for (int n = 0; n < NTW; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {{
            const int er = g + ((e >> 1) << 3);
            const long long ec = n0 + warp * WN + n * 8 + 2 * c + (e & 1);
            if (er < M) {{{st_direct}{a_direct} {outs_code} }}
          }}
      }} else {{
        float* wst = p.ws + WS_ST;
        int* cnt = reinterpret_cast<int*>(p.ws + WS_CNT);
#pragma unroll
        for (int n = 0; n < NTW; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) {{
            const int er = g + ((e >> 1) << 3);
            const long long ec = n0 + warp * WN + n * 8 + 2 * c + (e & 1);
            if (er < M)
#pragma unroll
              for (int d = 0; d < ND; ++d) p.ws[((long long)(d * S + sk) * M + er) * N + ec] = acc[d][n][e];
          }}
        if (NST > 0 && tid < 16 && tid < M)
#pragma unroll
          for (int j = 0; j < (NST > 0 ? NST : 1); ++j) wst[((long long)(j * NB + nb) * S + sk) * M + tid] = sst[j * 16 + tid];
        __threadfence();                                   // this thread's partial writes before the arrival
        __syncthreads();
        if (tid == 0) {{
          __threadfence();
          *sflag = atomicAdd(cnt + nb, 1) == S - 1;
        }}
        __syncthreads();
        if (*sflag) {{                                     // last arriver: fold the S partials, epilogue
          __threadfence();
          for (int i = tid; i < M * BN; i += NW * 32) {{
            const int er = i / BN;
            const long long ec = n0 + i % BN;
            {st_merge}{a_merge}
            {outs_code}
          }}
          if (tid == 0) cnt[nb] = 0;
        }}
      }}
#pragma unroll
      for (int d = 0; d < ND; ++d)
#pragma unroll
        for (int n = 0; n < NTW; ++n) acc[d][n][0] = acc[d][n][1] = acc[d][n][2] = acc[d][n][3] = 0.f;
      __syncthreads();                                     // scratch / flag reuse
      if (tid < NST * 16) sst[tid] = 0.f;
    }}
    if ({1 if (has_pro or NST) else 0} && q + 1 < total) {{
      wait_group<ST - 2>();                                // this thread's copies of tile q + 1 have landed
      prologue(q + 1);
    }}
  }}
  wait_group<0>();
}}
}}  // namespace {uniq}

extern "C" __attribute__((visibility("default"))) int {name}_set_device(int dev) {{
  using namespace {uniq};
  cudaSetDevice(dev);
  int rc = (int)cudaFuncSetAttribute(main_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  int occ = 0, sms = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, main_kernel, NW * 32, SMEM);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (PERSISTENT && occ > 0) g_nprog = (occ * sms < UNITS) ? occ * sms : UNITS;
  return rc;
}}
// ptrs: A, B[ND], KF[NKF], AF[NAF], F[fields], O[outs], ws
extern "C" __attribute__((visibility("default"))) int {name}_launch(const unsigned long long* ptrs, const long long* lds,
    unsigned long long stream) {{
  using namespace {uniq};
  P p{{}};
  int j = 0;
  p.A = reinterpret_cast<const __nv_bfloat16*>(ptrs[j++]);
  for (int d = 0; d < ND; ++d) p.B[d] = reinterpret_cast<const __nv_bfloat16*>(ptrs[j++]);
  for (int d = 0; d < NKF; ++d) p.KF[d] = reinterpret_cast<const __nv_bfloat16*>(ptrs[j++]);
  for (int d = 0; d < NAF; ++d) p.AF[d] = reinterpret_cast<const __nv_bfloat16*>(ptrs[j++]);
  for (int d = 0; d < {len(sp['fields'])}; ++d) p.F[d] = reinterpret_cast<const void*>(ptrs[j++]);
  for (int d = 0; d < {len(sp['outs'])}; ++d) p.O[d] = reinterpret_cast<void*>(ptrs[j++]);
  p.ws = reinterpret_cast<float*>(ptrs[j++]);
  p.ldA = lds[0];
  for (int d = 0; d < ND; ++d) p.ldB[d] = lds[1 + d];
  for (int d = 0; d < NAF; ++d) p.ldAF[d] = lds[1 + ND + d];
  main_kernel<<<PERSISTENT ? g_nprog : UNITS, NW * 32, SMEM, reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return (int)cudaGetLastError();
}}
"""


def _rows2d(x, nrow, cols):
    """(tensor, leading dim) reading x as a [rows, cols] matrix with unit-stride columns: the first nrow axes are the
    rows (collapsible: nested strides), the rest the columns (contiguous); otherwise a contiguous copy"""
    if x.dim() <= 1 or x.dim() <= nrow:          # a flat buffer: the contiguous [rows, cols] matrix
        return x.contiguous(), cols
    st, sh = x.stride(), x.shape
    ok = True
    for i in range(nrow, x.dim() - 1):          # column axes contiguous among themselves
        ok &= st[i] == st[i + 1] * sh[i + 1]
    ok &= x.dim() == nrow or st[-1] == 1
    for i in range(0, nrow - 1):                # row axes nested
        ok &= st[i] == st[i + 1] * sh[i + 1]
    if not ok:
        x = x.contiguous()
        st = x.stride()
    ld = st[nrow - 1] if nrow >= 1 else cols
    return x, int(ld)


class SkinnyKernel:
    def __init__(self, sp):
        import ctypes

        from autokernel.codegen.build import compile_so
        body = {k: v for k, v in sp.items() if k not in ("A", "Bs", "kfields", "afields", "case", "pred_us", "chosen", "kg")}
        body["outs"] = [{k: v for k, v in o.items() if k not in ("name", "axes")} for o in sp["outs"]]
        body["fields"] = [f[1:] for f in sp["fields"]]
        self.name = "sk_" + hashlib.sha1(repr(sorted((k, str(v)) for k, v in body.items())).encode()).hexdigest()[:10]
        src = skinny_source(sp, self.name)
        os.makedirs(GEN, exist_ok=True)
        path = os.path.join(GEN, f"{self.name}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        self.so = compile_so(path)
        L = ctypes.CDLL(self.so)
        self.fl = getattr(L, f"{self.name}_launch")
        self.fl.argtypes = [ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_longlong), ctypes.c_ulonglong]
        self.fl.restype = ctypes.c_int
        self.fs = getattr(L, f"{self.name}_set_device")
        self.fs.argtypes = [ctypes.c_int]
        self.L, self.sp, self.ws, self.ct, self.arrs = L, sp, {}, ctypes, {}

    def set_device(self, d):
        rc = self.fs(d)
        if rc != 0:
            raise RuntimeError(f"skinny set_device returned {rc}")
        return rc

    def __call__(self, A, Bs, kfs, afs, fields, outs, stream=0, ws_key=None, ws=None):
        """tensors in spec order (contiguous in their kernel-graph axis order); ws_key: one workspace (partials +
        arrival counters) per call site, unless the caller binds a zero-initialized workspace through ws."""
        import torch
        wsp = 0
        n = ws_floats(self.sp)
        if n:
            if ws is None:
                key = (A.device, ws_key)
                ws = self.ws.get(key)
                if ws is None:
                    ws = self.ws[key] = torch.zeros(n, dtype=torch.float32, device=A.device)
            wsp = ws.data_ptr()
        sp = self.sp
        A, ldA = _rows2d(A, len(sp["ma"]), sp["K"])
        Bv = [_rows2d(b, 1, sp["N"]) if lay == "kn" else _rows2d(b, len(sp["na"]), sp["K"]) for b, lay in zip(Bs, sp["blay"])]
        Bs, ldB = [b for b, _ in Bv], [ld for _, ld in Bv]
        AFv = [_rows2d(a, len(sp["ma"]), sp["K"]) for a in afs]
        afs, ldAF = [a for a, _ in AFv], [ld for _, ld in AFv]
        kfs = [k.contiguous() for k in kfs]
        fields = [f.contiguous() for f in fields]
        lds = tuple([ldA] + ldB + ldAF)
        ptrs = tuple([A.data_ptr()] + [b.data_ptr() for b in Bs] + [k.data_ptr() for k in kfs] + [a.data_ptr() for a in afs] +
                     [f.data_ptr() for f in fields] +
                     [o.data_ptr() for o in outs] + [wsp])
        arr = self.arrs.get((ptrs, lds))
        if arr is None:
            arr = self.arrs[(ptrs, lds)] = ((self.ct.c_ulonglong * len(ptrs))(*ptrs), (self.ct.c_longlong * len(lds))(*lds))
        rc = self.fl(arr[0], arr[1], stream)
        if rc != 0:
            raise RuntimeError(f"skinny launch returned {rc}")


__all__ = ["SkinnyError", "SkinnyKernel", "skinny_source", "skinny_spec", "walk", "ws_floats"]
