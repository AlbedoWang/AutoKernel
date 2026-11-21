"""Code generation for GEMM-class kernel plans on sm90: one dot (A [M,K] row-major, B [K,N]
row-major, M / N / K each a contiguous group of the operands' axes) plus an elementwise epilogue chain on the fp32
accumulator.  The skeleton (codegen/skel/ak_gemm_sm90.cuh) holds the control structure; this module emits the
plan-specific parts: tile / pipeline constants, the epilogue functor printed from the plan's expression, hook
switches, and an extern "C" launcher.  Compiled and cached by codegen/build.py."""
from __future__ import annotations

import os

from autokernel.kernel.expr import Binary, Const, Reduce, Tensor, Unary, axes_of, walk

from autokernel.codegen.locations import GEN, SKEL

HK = dict(staged_wait=1, ptr_select=2, count_progress=4, push_owner=8)

UNARY = {
    "exp": "__expf({})", "exp2": "exp2f({})", "log": "__logf({})", "log2": "log2f({})", "sqrt": "sqrtf({})",
    "rsqrt": "rsqrtf({})", "inv": "__fdividef(1.0f, {})", "neg": "(-({}))", "sigmoid": "__fdividef(1.0f, 1.0f + __expf(-({})))",
    "silu": "__fdividef(({0}), 1.0f + __expf(-({0})))", "tanh": "tanhf({})",
}


def _flt(v):
    """a C++ float literal (always with a decimal point or exponent; infinities as macros)"""
    import math as _m
    v = float(v)
    if _m.isinf(v):
        return "INFINITY" if v > 0 else "(-INFINITY)"
    if _m.isnan(v):
        return "NAN"
    s = f"{v:.9g}"
    if not any(c in s for c in ".eE"):
        s += ".0"
    return s + "f"


class EpilogueError(ValueError):
    pass


def epilogue(root, dot, row_axes, col_axes, inputs, dtypes, accs=None, fields=None):
    """C++ expression of `root` with the dot (and any sum over the dot's other contraction axes) replaced by the
    accumulator `a`; Tensor leaves become loads at (r, c).  Returns (expr, fields [(name, ctype, index_kind)]).
    accs: {dot reduce node: accumulator name} for several accumulators (dual-B); fields: shared field list"""
    accmap = {}
    for d, nm in (accs or {dot: "a"}).items():
        accmap[d.id] = nm
        for n in walk(root):                   # sums enclosing the dot (K split over several axes)
            if isinstance(n, Reduce) and n.op == "sum" and n.x.id in accmap:
                accmap[n.id] = accmap[n.x.id]
    acc_ids = set(accmap)
    fields = [] if fields is None else fields
    memo = {}
    for i, (nm0, _, _) in enumerate(fields):
        memo[nm0] = None
    rows, cols = tuple(row_axes), tuple(col_axes)

    def leaf(t):
        if memo.get(t.name):
            return memo[t.name]
        if t.name in memo:                     # a field shared with an earlier output of the same kernel
            i = next(j for j, f in enumerate(fields) if f[0] == t.name)
            ctype, kind = fields[i][1], fields[i][2]
            idx = {"row": "r", "col": "c", "rc": f"(long long)r * ld{i} + c", "scalar": "0"}[kind]
            ld_ = f"t{i}[{idx}]"
            memo[t.name] = ld_ if ctype == "float" else f"__bfloat162float({ld_})"
            return memo[t.name]
        ax = tuple(t.axes)
        if ax == rows:
            kind, idx = "row", "r"
        elif ax == cols:
            kind, idx = "col", "c"
        elif ax == rows + cols:
            kind, idx = "rc", "(long long)r * ld{i} + c"
        elif not ax:
            kind, idx = "scalar", "0"
        else:
            raise EpilogueError(f"epilogue tensor {t.name}{ax} not indexable by rows {rows} / cols {cols}")
        i = len(fields)
        ctype = "float" if dtypes.get(t.name, "bf16") in ("fp32", "float32") else "__nv_bfloat16"
        fields.append((t.name, ctype, kind))
        load = f"t{i}[{idx.format(i=i)}]"
        s = load if ctype == "float" else f"__bfloat162float({load})"
        memo[t.name] = s
        return s

    def rec(e):
        if e.id in acc_ids:
            return accmap[e.id]
        if isinstance(e, Const):
            return _flt(e.value)
        if isinstance(e, Tensor):
            return leaf(e)
        if isinstance(e, Binary):
            if e.op == "div":
                return f"__fdividef({rec(e.a)}, {rec(e.b)})"
            op = {"add": "+", "sub": "-", "mul": "*"}.get(e.op)
            if op is None:
                raise EpilogueError(f"binary {e.op}")
            return f"({rec(e.a)} {op} {rec(e.b)})"
        if isinstance(e, Unary):
            if e.fn not in UNARY:
                raise EpilogueError(f"unary {e.fn}")
            return UNARY[e.fn].format(rec(e.x))
        raise EpilogueError(f"{type(e).__name__} in the epilogue (only the dot may reduce)")
    return rec(root), fields


def epi_struct(expr="a", fields=()):
    """scalar functor + a pair version for two adjacent columns (c, c+1) whose row-col tensors are read as one
    bf16x2 / float2 load"""
    decl = "".join(f"  const {ct}* t{i}; long long ld{i};\n" for i, (_, ct, _) in enumerate(fields))
    pre, e0, e1 = [], expr, expr
    for i, (_, ct, kind) in enumerate(fields):
        if kind != "rc":
            continue
        idx = f"(long long)r * ld{i} + c"
        if ct == "float":
            pre.append(f"const float2 q{i} = *reinterpret_cast<const float2*>(t{i} + {idx});")
            l0, l1 = f"q{i}.x", f"q{i}.y"
            src = f"t{i}[{idx}]"
        else:
            pre.append(f"const float2 q{i} = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(t{i} + {idx}));")
            l0, l1 = f"q{i}.x", f"q{i}.y"
            src = f"__bfloat162float(t{i}[{idx}])"
        e0 = e0.replace(src, l0)
        e1 = e1.replace(src, l1)
    e1 = e1.replace("[r]", "[r]")
    # in the second lane, column-indexed loads move to c + 1 and the accumulator is a1
    e1 = _second_lane(e1, fields)
    pair = ("  __device__ __forceinline__ void pair(float a0, float a1, int r, int c, float& o0, float& o1) const {\n"
            "    (void)r; (void)c;\n" + "".join(f"    {x}\n" for x in pre) +
            "    { const float a = a0; o0 = " + e0 + "; }\n"
            "    { const float a = a1; o1 = " + e1 + "; }\n  }\n")
    return ("struct Epi {\n" + decl +
            "  __device__ __forceinline__ float operator()(float a, int r, int c) const { (void)r; (void)c; return " + expr + "; }\n" +
            pair + "};\n")


def _second_lane(e, fields):
    """column-indexed (non row-col) loads of lane 1 read column c + 1"""
    for i, (_, ct, kind) in enumerate(fields):
        if kind == "col":
            e = e.replace(f"t{i}[c]", f"t{i}[c + 1]")
    return e


def dual_struct(exprs, fields):
    """DUAL epilogue: out(k, a0, a1, r, c) for every exported output k (a0 = X B1, a1 = X B2)"""
    decl = "".join(f"  const {ct}* t{i}; long long ld{i};\n" for i, (_, ct, _) in enumerate(fields))
    cases = "".join(f"      case {k}: return {e};\n" for k, e in enumerate(exprs))
    return ("struct Epi {\n" + decl + f"  static constexpr int kOuts = {len(exprs)};\n"
            "  __device__ __forceinline__ float out(int k, float a0, float a1, int r, int c) const {\n"
            "    (void)r; (void)c; (void)a0; (void)a1;\n    switch (k) {\n" + cases + "      default: return 0.0f;\n    }\n  }\n};\n")


def gemm_source(BM=128, BN=256, BK=64, STAGES=4, hooks=0, expr="a", fields=(), b_kmajor=False, cluster_m=1, epi_tma=False,
                dual_exprs=None):
    if dual_exprs:
        return _dual_source(BM, BN, BK, STAGES, dual_exprs, fields, cluster_m)
    n = len(fields)
    setf = "".join(f"  e.t{i} = reinterpret_cast<const {ct}*>(eptr[{i}]); e.ld{i} = eld[{i}];\n" for i, (_, ct, _) in enumerate(fields))
    import hashlib
    uniq = "akgen_" + hashlib.sha1(f"{BM}{BN}{BK}{STAGES}{hooks}{expr}{fields}{b_kmajor}{cluster_m}{epi_tma}".encode()).hexdigest()[:10]
    return f"""// generated by autokernel/codegen/skeletons/gemm.py
#include "ak_gemm_sm90.cuh"
// a namespace unique to this source: kernels of different generated libraries never share a mangled name
namespace {uniq} {{
{epi_struct(expr, fields)}
using C = akg::Cfg<{BM}, {BN}, {BK}, {STAGES}, {"true" if b_kmajor else "false"}, {cluster_m}, {"true" if epi_tma else "false"}>;
constexpr int HOOKS = {hooks};
}}
using namespace {uniq};
#define AK_API extern "C" __attribute__((visibility("default")))
extern "C" {{
__attribute__((visibility("default"))) int ak_set_device(int d) {{ return (int)cudaSetDevice(d); }}
__attribute__((visibility("default"))) int ak_smem() {{ return C::kSmem; }}
__attribute__((visibility("default"))) int ak_launch(unsigned long long A, unsigned long long A_peer, unsigned long long B, unsigned long long out, int M, int N, int K,
              long long ldo, const unsigned long long* eptr, const long long* eld, unsigned long long flags, unsigned long long epoch,
              unsigned long long err, int rank, int world, int t_per_block, int ch_t, unsigned long long prog,
              unsigned long long push_dst, unsigned long long push_prog, int gm, int rot, int grid, unsigned long long stream,
              int split, unsigned long long ws) {{
  Epi e{{}};
  (void)eptr; (void)eld;
{setf}  auto p = akg::make_params<C, Epi>(reinterpret_cast<const void*>(A), A_peer ? reinterpret_cast<const void*>(A_peer) : nullptr,
                                     reinterpret_cast<const void*>(B), M, N, K, reinterpret_cast<void*>(out), ldo, e);
  p.gm = gm; p.rot = rot;
  p.flags = reinterpret_cast<const int*>(flags); p.epoch = reinterpret_cast<const int*>(epoch); p.err = reinterpret_cast<int*>(err);
  p.rank = rank; p.world = world; p.t_per_block = t_per_block; p.ch_t = ch_t;
  p.prog = reinterpret_cast<int*>(prog);
  p.push_dst = reinterpret_cast<const long long*>(push_dst); p.push_prog = reinterpret_cast<const long long*>(push_prog);
  p.split = split > 1 ? split : 1; p.ws = reinterpret_cast<float*>(ws);
  int rc = akg::launch<C, Epi, HOOKS>(p, grid, reinterpret_cast<cudaStream_t>(stream));
  if (rc || p.split == 1) return rc;
  const long long n2 = (long long)M * N / 2;
  const int mg = (int)((n2 + 255) / 256 < 132 * 8 ? (n2 + 255) / 256 : 132 * 8);
  akg::ak_splitk_merge_kernel<Epi><<<mg, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(p.ws, p.out, ldo, M, N, p.split, e);
  return (int)cudaGetLastError();
}}
__attribute__((visibility("default"))) int ak_rs_add(unsigned long long own, unsigned long long recv, unsigned long long out, unsigned long long flags, unsigned long long epoch,
              unsigned long long err, int Mloc, int N, int rank, int world, long long limit, unsigned long long own_prog, int grid,
              unsigned long long stream) {{
  akg::ak_rs_add_kernel<{BM}, {BN}><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(own), reinterpret_cast<const __nv_bfloat16*>(recv), reinterpret_cast<__nv_bfloat16*>(out),
      reinterpret_cast<const int*>(flags), reinterpret_cast<const int*>(epoch), reinterpret_cast<int*>(err), Mloc, N, rank, world, limit,
      reinterpret_cast<const int*>(own_prog));
  return (int)cudaGetLastError();
}}
__attribute__((visibility("default"))) int ak_prog_copy(unsigned long long src, unsigned long long dst, unsigned long long prog, unsigned long long epoch, unsigned long long err,
                 int M, int N, long long limit, int grid, unsigned long long stream) {{
  akg::ak_prog_copy_kernel<{BM}, {BN}><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(src), reinterpret_cast<__nv_bfloat16*>(dst), reinterpret_cast<const int*>(prog),
      reinterpret_cast<const int*>(epoch), reinterpret_cast<int*>(err), M, N, limit);
  return (int)cudaGetLastError();
}}
}}
/* epilogue fields: {n} */
"""


def build(BM=128, BN=256, BK=64, STAGES=4, hooks=0, expr="a", fields=(), name=None, b_kmajor=False, cluster_m=1, epi_tma=False):
    """compile (cached) and return (ctypes lib, .so path)"""
    import ctypes
    import hashlib

    from autokernel.codegen.build import compile_so
    src = gemm_source(BM, BN, BK, STAGES, hooks, expr, fields, b_kmajor, cluster_m, epi_tma)
    os.makedirs(GEN, exist_ok=True)
    key = hashlib.sha1(src.encode()).hexdigest()[:12]
    path = os.path.join(GEN, f"{name or 'gemm'}_{BM}x{BN}x{BK}s{STAGES}h{hooks}{'k' if b_kmajor else ''}c{cluster_m}{'t' if epi_tma else ''}_{key}.cu")
    if not os.path.exists(path):
        open(path, "w").write(src)
    so = compile_so(path, cutlass=True, extra=(f"-I{SKEL}",))
    L = ctypes.CDLL(so)
    U, I, LL = ctypes.c_ulonglong, ctypes.c_int, ctypes.c_longlong
    L.ak_launch.argtypes = [U, U, U, U, I, I, I, LL, ctypes.POINTER(U), ctypes.POINTER(LL), U, U, U, I, I, I, I, U, U, U, I, I, I, U, I, U]
    L.ak_launch.restype = I
    L.ak_set_device.argtypes = [I]
    L.ak_rs_add.argtypes = [U, U, U, U, U, U, I, I, I, I, LL, U, I, U]
    L.ak_rs_add.restype = I
    L.ak_prog_copy.argtypes = [U, U, U, U, U, I, I, LL, I, U]
    L.ak_prog_copy.restype = I
    L.ak_smem.restype = I
    return L, so


def _cache_key(sp):
    """Identity of the compiled GEMM object used by the plan interpreter."""
    return (sp["BM"], sp["BN"], sp["BK"], sp["STAGES"], sp["expr"], tuple(tuple(f) for f in sp["fields"]),
            sp["b_kmajor"], int(sp.get("hooks", 0) or 0))


class GemmKernel:
    """a compiled generated kernel plus its launch helper (torch tensors in, no allocation)"""

    def __init__(self, BM=128, BN=256, BK=64, STAGES=4, hooks=0, expr="a", fields=(), name=None, b_kmajor=False, cluster_m=1,
                 epi_tma=False):
        import ctypes
        self.cfg = (BM, BN, BK, STAGES, hooks)
        self.cluster_m = cluster_m
        self.fields = list(fields)
        self.L, self.so = build(BM, BN, BK, STAGES, hooks, expr, fields, name, b_kmajor, cluster_m, epi_tma)
        self.ct = ctypes

    def set_device(self, d):
        return self.L.ak_set_device(d)

    def __call__(self, A, B, out, M, N, K, ldo=None, epi=(), A_peer=None, grid=None, sms=132, gm=8, rot=0, stream=0,
                 flags=0, epoch=0, err=0, rank=0, world=1, t_per_block=1, ch_t=1, prog=0, push_dst=0, push_prog=0, split=1, ws=None):
        ct = self.ct
        n = max(1, len(epi))
        ptrs = (ct.c_ulonglong * n)(*[t.data_ptr() for t, _ in epi] or [0])
        lds = (ct.c_longlong * n)(*[ld for _, ld in epi] or [0])
        BM, BN = self.cfg[0], self.cfg[1]
        tiles = -(-M // BM) * -(-N // BN)
        if self.cluster_m > 1:
            tiles = -(-M // (BM * self.cluster_m)) * -(-N // BN) * self.cluster_m
            sms = (sms // self.cluster_m) * self.cluster_m
        tiles *= max(1, split)
        wsp = 0
        if split > 1:
            if ws is None:
                import torch
                key = (M, N, split, A.device)
                self._ws = getattr(self, "_ws", {})
                if key not in self._ws:
                    self._ws[key] = torch.empty(split * M * N, dtype=torch.float32, device=A.device)
                ws = self._ws[key]
            wsp = ws.data_ptr()
        rc = self.L.ak_launch(A.data_ptr(), A_peer.data_ptr() if A_peer is not None else 0, B.data_ptr(), out.data_ptr(), M, N, K,
                              ldo or N, ptrs, lds, flags, epoch, err, rank, world, t_per_block, ch_t, prog, push_dst, push_prog,
                              gm, rot, grid or min(tiles, sms), stream, max(1, split), wsp)
        if rc != 0:
            raise RuntimeError(f"ak_launch returned {rc}")


# ----------------------------------------------------------------------------------------------- plan -> spec
class SpecError(ValueError):
    pass


def spec_from_plan(plan, out_axes=None):
    """GEMM-class kernel plan -> launch spec: operands A [M, K] (row-major over the M then K axis groups), B
    [K, N] (or [N, K] = K-major), flattened sizes, the printed epilogue, tile parameters.  Raises SpecError for
    plans outside this skeleton (prologue chains, several dots, extra reductions, transposed A)."""
    from autokernel.kernel.kir import _dot_operands, _dots
    kg = plan.kg
    cache = {}
    dots = _dots(kg, cache)
    if len(dots) != 1:
        raise SpecError(f"{len(dots)} dots")
    fs, r = dots[0]
    d = _dot_operands(fs, r, cache)
    if d["pro_A"] or d["pro_B"] or not isinstance(d["A"], Tensor) or not isinstance(d["B"], Tensor):
        raise SpecError("prologue chain (needs the register-A mainloop)")
    roots = list(kg.outputs.items()) + list(kg.stats.items())
    if len(roots) != 1:
        raise SpecError(f"{len(roots)} roots")
    oname, root = roots[0]
    kax = [r.axis]
    for n in walk(root):
        if isinstance(n, Reduce) and n.op == "sum" and n.x.id == r.id:
            kax.append(n.axis)
    # operand roles follow the output's storage order: A holds the output's leading (row) axes.  (The plan's
    # role choice -- which side the warpgroups split -- is a CTA-level detail this skeleton fixes to M.)
    A, B = d["A"], d["B"]
    kset = set(kax)
    oax = tuple(out_axes) if out_axes else tuple(a for a in kg.order if a in set(axes_of(root, cache)))
    if oax and oax[0] not in A.axes and oax[0] in B.axes:
        A, B = B, A
    Aax, Bax = tuple(A.axes), tuple(B.axes)
    m_axes = tuple(a for a in Aax if a not in kset)
    k_axes = tuple(a for a in Aax if a in kset)
    if Aax != m_axes + k_axes:
        raise SpecError(f"A {A.name}{Aax} is not [M..., K...]")
    n_axes = tuple(a for a in Bax if a not in kset)
    if Bax == k_axes + n_axes:
        b_kmajor = False
    elif Bax == n_axes + k_axes:
        b_kmajor = True
    else:
        raise SpecError(f"B {B.name}{Bax} is not [K..., N...] nor [N..., K...]")
    if set(axes_of(root, cache)) != set(m_axes) | set(n_axes):
        raise SpecError("output axes differ from M x N")
    if oax and oax != m_axes + n_axes:
        raise SpecError(f"output {oname}{oax} is not [M..., N...] = {m_axes + n_axes}")
    import math as _m
    M = _m.prod(kg.axes[a] for a in m_axes)
    N = _m.prod(kg.axes[a] for a in n_axes)
    K = _m.prod(kg.axes[a] for a in k_axes)
    expr, fields = epilogue(root, r, m_axes, n_axes, kg.inputs, {**{n: bt.dtype for n, bt in kg.inputs.items()}, **kg.dtypes})
    gmap = {t.axis: t.tile for t in plan.gpu.map}
    ser = dict(plan.gpu.serial)

    def tile(axes, src):
        t = 1
        for a in axes:
            t *= src.get(a, kg.axes[a]) if (a in src or plan.roles.get(a) == "whole") else kg.axes[a]
        return t
    BM, BN = tile(m_axes, gmap), tile(n_axes, gmap)
    BK = 1
    for a in k_axes:
        BK *= ser.get(a, kg.axes[a])
    return dict(A=A.name, B=B.name, out=oname, M=M, N=N, K=K, b_kmajor=b_kmajor, expr=expr, fields=fields, split=int(plan.split),
                m_axes=m_axes, n_axes=n_axes, k_axes=k_axes, BM=BM, BN=BN, BK=BK, STAGES=int(plan.gpu.get("stages", 4)),
                gm=int(plan.gpu.get("gm", 1) or 1))


def _dual_source(BM, BN, BK, STAGES, exprs, fields, cluster_m=1, hooks=0):
    import hashlib
    uniq = "akdual_" + hashlib.sha1(f"{BM}{BN}{BK}{STAGES}{exprs}{fields}{cluster_m}{hooks}".encode()).hexdigest()[:10]
    setf = "".join(f"  e.t{i} = reinterpret_cast<const {ct}*>(eptr[{i}]); e.ld{i} = eld[{i}];\n" for i, (_, ct, _) in enumerate(fields))
    return f"""// generated by autokernel/codegen/skeletons/gemm.py (dual-B sibling contractions)
#include "ak_gemm_sm90.cuh"
namespace {uniq} {{
{dual_struct(exprs, fields)}
using C = akg::Cfg<{BM}, {BN}, {BK}, {STAGES}, false, {cluster_m}, false, true>;
}}
using namespace {uniq};
extern "C" {{
__attribute__((visibility("default"))) int ak_set_device(int d) {{ return (int)cudaSetDevice(d); }}
__attribute__((visibility("default"))) int ak_smem() {{ return C::kSmem; }}
__attribute__((visibility("default"))) int ak_launch_dual(unsigned long long A, unsigned long long B1, unsigned long long B2,
    const unsigned long long* outs, const long long* ldos, int M, int N, int K, const unsigned long long* eptr, const long long* eld,
    int gm, int grid, unsigned long long stream, unsigned long long flags, unsigned long long epoch, unsigned long long err, int rank,
    int world, int t_per_block, int ch_t, int rot) {{
  Epi e{{}};
  (void)eptr; (void)eld;
{setf}  auto p = akg::make_params_dual<C, Epi>(reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B1),
                                          reinterpret_cast<const void*>(B2), M, N, K, e);
  for (int k = 0; k < Epi::kOuts; ++k) {{ p.outs[k] = reinterpret_cast<__nv_bfloat16*>(outs[k]); p.ldos[k] = ldos[k]; }}
  p.gm = gm; p.rot = rot;
  p.flags = reinterpret_cast<const int*>(flags); p.epoch = reinterpret_cast<const int*>(epoch); p.err = reinterpret_cast<int*>(err);
  p.rank = rank; p.world = world; p.t_per_block = t_per_block; p.ch_t = ch_t;
  return akg::launch<C, Epi, {hooks}>(p, grid, reinterpret_cast<cudaStream_t>(stream));
}}
}}
"""


class DualGemmKernel:
    """compiled dual-B kernel: outs[k] = expr_k(A B1, A B2, epilogue tensors)"""

    def __init__(self, BM, BN, BK, STAGES, exprs, fields=(), cluster_m=1, hooks=0):
        import ctypes
        import hashlib

        from autokernel.codegen.build import compile_so
        src = _dual_source(BM, BN, BK, STAGES, list(exprs), list(fields), cluster_m, hooks)
        os.makedirs(GEN, exist_ok=True)
        path = os.path.join(GEN, f"dual_{BM}x{BN}x{BK}s{STAGES}c{cluster_m}_{hashlib.sha1(src.encode()).hexdigest()[:12]}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        self.so = compile_so(path, cutlass=True, extra=(f"-I{SKEL}",))
        L = ctypes.CDLL(self.so)
        U, I, LL = ctypes.c_ulonglong, ctypes.c_int, ctypes.c_longlong
        L.ak_launch_dual.argtypes = [U, U, U, ctypes.POINTER(U), ctypes.POINTER(LL), I, I, I, ctypes.POINTER(U), ctypes.POINTER(LL), I, I, U,
                                     U, U, U, I, I, I, I, I]
        L.ak_launch_dual.restype = I
        L.ak_set_device.argtypes = [I]
        self.L, self.ct, self.cfg, self.nout = L, ctypes, (BM, BN, BK, STAGES), len(exprs)
        self.cluster_m = cluster_m

    def set_device(self, d):
        return self.L.ak_set_device(d)

    def __call__(self, A, B1, B2, outs, M, N, K, epi=(), gm=8, stream=0, sms=132, flags=0, epoch=0, err=0, rank=0, world=1,
                 t_per_block=1, ch_t=1, rot=0):
        ct = self.ct
        BM, BN = self.cfg[0], self.cfg[1]
        tiles = -(-M // BM) * -(-N // (BN // 2))
        op = (ct.c_ulonglong * 4)(*([o.data_ptr() for o in outs] + [0] * (4 - len(outs))))
        ol = (ct.c_longlong * 4)(*([o.stride(0) if o.dim() > 1 else N for o in outs] + [0] * (4 - len(outs))))
        n = max(1, len(epi))
        ptrs = (ct.c_ulonglong * n)(*[t.data_ptr() for t, _ in epi] or [0])
        lds = (ct.c_longlong * n)(*[ld for _, ld in epi] or [0])
        rc = self.L.ak_launch_dual(A.data_ptr(), B1.data_ptr(), B2.data_ptr(), op, ol, M, N, K, ptrs, lds, gm, min(tiles, sms), stream,
                                   flags, epoch, err, rank, world, t_per_block, ch_t, rot)
        if rc != 0:
            raise RuntimeError(f"ak_launch_dual returned {rc}")


def dual_spec_from_plan(plan, out_axes):
    """two sibling contractions (same A operand and contraction, B1 / B2 of one shape, N-contiguous) whose exported
    outputs are elementwise in the two accumulators -> dual-B spec.  out_axes: {output: storage axis order}"""
    from autokernel.kernel.expr import struct_key
    from autokernel.kernel.kir import _dot_operands, _dots
    kg = plan.kg
    cache = {}
    dots = _dots(kg, cache)
    if len(dots) != 2:
        raise SpecError(f"{len(dots)} dots")
    ops_ = []
    for fs, r in dots:
        d = _dot_operands(fs, r, cache)
        if d["pro_A"] or d["pro_B"] or not isinstance(d["A"], Tensor) or not isinstance(d["B"], Tensor):
            raise SpecError("prologue")
        ops_.append((d["A"], d["B"], r))
    (A1, B1, r1), (A2, B2, r2) = ops_
    if A1.name != A2.name and struct_key(A1) != struct_key(A2):
        # operand roles are free: the shared operand is the A side
        if B1.name == B2.name:
            (A1, B1), (A2, B2) = (B1, A1), (B2, A2)
        elif A1.name == B2.name:
            A2, B2 = B2, A2
        elif B1.name == A2.name:
            A1, B1 = B1, A1
        else:
            raise SpecError("no shared operand")
    if r1.axis != r2.axis or tuple(B1.axes) != tuple(B2.axes):
        raise SpecError("different contractions")
    kax = r1.axis
    m_axes = tuple(a for a in A1.axes if a != kax)
    n_axes = tuple(a for a in B1.axes if a != kax)
    if tuple(A1.axes) != m_axes + (kax,) or tuple(B1.axes) != (kax,) + n_axes:
        raise SpecError("operand storage is not [M, K] x [K, N]")
    roots = list(kg.outputs.items()) + list(kg.stats.items())
    exprs, fields, outs = [], [], []
    dtypes = {**{n: bt.dtype for n, bt in kg.inputs.items()}, **kg.dtypes}
    for name, e in roots:
        oax = tuple(out_axes.get(name) or ())
        if oax != m_axes + n_axes:
            raise SpecError(f"output {name}{oax} is not [M..., N...]")
        ex, fields = epilogue(e, r1, m_axes, n_axes, kg.inputs, dtypes, accs={r1: "a0", r2: "a1"}, fields=fields)
        exprs.append(ex)
        outs.append(name)
    import math as _m
    M = _m.prod(kg.axes[a] for a in m_axes)
    N = _m.prod(kg.axes[a] for a in n_axes)
    K = kg.axes[kax]
    gmap = {t.axis: t.tile for t in plan.gpu.map}
    ser = dict(plan.gpu.serial)
    BM = _m.prod(gmap.get(a, kg.axes[a]) for a in m_axes)
    BNo = _m.prod(gmap.get(a, kg.axes[a]) for a in n_axes)
    return dict(kind="dual", A=A1.name, B1=B1.name, B2=B2.name, outs=outs, exprs=exprs, fields=[list(f) for f in fields],
                M=M, N=N, K=K, BM=BM, BN=2 * BNo, BK=ser.get(kax, 64), STAGES=int(plan.gpu.get("stages", 4)),
                gm=int(plan.gpu.get("gm", 8) or 8))
