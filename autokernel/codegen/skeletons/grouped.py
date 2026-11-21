"""Code generation for grouped (MoE expert) contraction plans on sm90.  The kernel graph
(lower_ops.lower_grouped) is a batched contraction over the local experts with a ragged row axis; this module
extracts the launch spec from a plan (expert axis = grid batch axis, row / column tiles, serial K tile, stages),
prints the kernel source around skel/ak_grouped.cuh, and runs a kernel task:

  1. routing -> group table (`grouping`): pair rows sorted by local expert, every group padded to the tile
     alignment, cumulative padded ends, real counts and the inverse permutation (torch ops, no host sync: CUDA-graph
     safe; recomputed every step from the routing)
  2. scatter of the pair rows into the expert-sorted workspace (input / input-gradient: the activation rows;
     weight gradient: both operands, padding rows zeroed)
  3. the grouped kernel: forward / input gradient store each valid row straight to its pair row (inverse
     permutation); the weight gradient writes [experts, a, b]
Operand semantics follow the library leaf (runtime/lib.grouped_einsum: token rows broadcast to their slots, routed
rows as they are, pads carry expert 0 and are zero rows)."""
from __future__ import annotations

import hashlib
import math
import os

from autokernel.codegen.skeletons.gemm import GEN, SKEL, epi_struct

MODE_ROWS, MODE_DW = 0, 1
# one-pass operand gather (ak_gather_rows) + per-step cached group table and sorted operands, instead of torch's
# pair-row materialization + zero + index_copy per task (W3 H100: task 640 -> 486 us forward, 822 -> 515 weight
# gradient, same error); AK_GROUPED_GATHER=0 restores the torch scatter
GATHER = os.environ.get("AK_GROUPED_GATHER", "1") != "0"


class GroupedError(ValueError):
    pass


def grouped_spec(plan):
    """kernel plan of a grouped kernel graph -> launch spec (raises GroupedError outside the skeleton)"""
    kg = plan.kg
    gm = getattr(kg, "grouped", None)
    if not gm:
        raise GroupedError("not a grouped kernel graph")
    if plan.split > 1:
        raise GroupedError("split")
    if plan.cta.get("pattern") not in ("coop", "coop_pp") or int(plan.cta.get("consumer_wgs", 1)) != 2:
        raise GroupedError("needs two cooperating consumer warpgroups")
    if plan.prologue:
        raise GroupedError("prologue")
    gmap = {t.axis: t.tile for t in plan.gpu.map}
    ser = dict(plan.gpu.serial)
    ex, R = gm["ex"], "r"
    if gmap.get(ex) != 1:
        raise GroupedError("the expert axis must be a grid (batch) axis of tile 1")
    if gm["case"] == "dw":
        m_ax, n_ax, k_ax = gm["a_ax"], gm["b_ax"], R
    else:
        m_ax, n_ax, k_ax = R, gm["n_ax"], gm["k_ax"]
    def tile(a, src):                                  # a grid / serial tile, or the whole axis in the CTA
        if a in src:
            return src[a]
        if plan.roles.get(a) == "whole":
            return kg.axes[a]
        raise GroupedError(f"roles: {m_ax} / {n_ax} grid, {k_ax} serial expected")
    BM, BN, BK = tile(m_ax, gmap), tile(n_ax, gmap), tile(k_ax, ser)
    if BM not in (128, 256) or BN not in (64, 128, 256) or BK not in (32, 64, 128):
        raise GroupedError(f"tile {BM}x{BN}x{BK}")
    sp = dict(kind="grouped", case=gm["case"], mode=MODE_DW if gm["case"] == "dw" else MODE_ROWS, BM=BM, BN=BN, BK=BK,
              STAGES=int(plan.gpu.get("stages", 4)), idx=gm["idx"], out=gm["out"], E=gm["E"], E_loc=gm["E_loc"],
              rows_e=kg.axes[R], has_tk=dict(gm["has_tk"]), expr="a", fields=[])
    if gm["case"] == "dw":
        sp.update(A=gm["A"], B=gm["B"], M=kg.axes[m_ax], N=kg.axes[n_ax], a_mmajor=True, b_kmajor=False)
        feats = (sp["M"], sp["N"])
    else:
        sp.update(X=gm["X"], W=gm["W"], K=kg.axes[k_ax], N=kg.axes[n_ax], a_mmajor=False, b_kmajor=bool(gm["b_kmajor"]))
        feats = (sp["K"], sp["N"])
    if any(f % 8 for f in feats):
        raise GroupedError("feature sizes must be multiples of 8 (16-byte TMA rows)")
    sp["align"] = max(BM, BK) if sp["mode"] == MODE_ROWS else BK
    return sp


def source(sp):
    uniq = "akgrp_" + hashlib.sha1(repr(sorted((k, str(v)) for k, v in sp.items() if k in
                                                (*CFG_KEYS, "expr", "fields"))).encode()).hexdigest()[:10]
    fields = [tuple(f) for f in sp.get("fields", [])]
    setf = "".join(f"  e.t{i} = reinterpret_cast<const {ct}*>(eptr[{i}]); e.ld{i} = eld[{i}];\n" for i, (_, ct, _) in enumerate(fields))
    b = lambda v: "true" if v else "false"  # noqa: E731
    gdef = "#define AK_GROUPED_GATHER_RT\n" if GATHER else ""
    gfun = ("""__attribute__((visibility("default"))) int ak_gather_rows(unsigned long long X, long long ldx, unsigned long long src,
    unsigned long long out, long long rows, int K, int sms, unsigned long long stream) {
  return akg::gather_rows(reinterpret_cast<const void*>(X), ldx, reinterpret_cast<const long long*>(src), reinterpret_cast<void*>(out),
                          rows, K, sms, reinterpret_cast<cudaStream_t>(stream));
}
""" if GATHER else "")
    return f"""// generated by autokernel/codegen/skeletons/grouped.py
{gdef}#include "ak_grouped.cuh"
namespace {uniq} {{
{epi_struct(sp.get("expr", "a"), fields)}
using C = akg::GCfg<{sp["BM"]}, {sp["BN"]}, {sp["BK"]}, {sp["STAGES"]}, {b(sp["a_mmajor"])}, {b(sp["b_kmajor"])}>;
constexpr int MODE = {sp["mode"]};
}}
using namespace {uniq};
extern "C" {{
__attribute__((visibility("default"))) int ak_set_device(int d) {{ return (int)cudaSetDevice(d); }}
__attribute__((visibility("default"))) int ak_smem() {{ return C::kSmem; }}
__attribute__((visibility("default"))) int ak_grouped_launch(unsigned long long A, unsigned long long B, unsigned long long out, int M, int N,
    int K, int L, int G, unsigned long long ends, unsigned long long cnt, unsigned long long inv, long long ldo, long long bstride,
    const unsigned long long* eptr, const long long* eld, int grid, unsigned long long stream) {{
  if (G > akg::GMAX) return -2;
  Epi e{{}};
  (void)eptr; (void)eld;
{setf}  auto p = akg::make_gparams<C, Epi>(reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), M, N, K, L,
                                     reinterpret_cast<void*>(out), ldo, e);
  p.G = G;
  p.ends = reinterpret_cast<const int*>(ends);
  p.cnt = reinterpret_cast<const int*>(cnt);
  p.inv = reinterpret_cast<const int*>(inv);
  p.bstride = bstride;
  return akg::launch_grouped<C, Epi, MODE>(p, grid, reinterpret_cast<cudaStream_t>(stream));
}}
{gfun}}}
"""


CFG_KEYS = ("BM", "BN", "BK", "STAGES", "a_mmajor", "b_kmajor", "mode")


class GroupedKernel:
    """compiled grouped kernel (one per configuration + epilogue)"""

    def __init__(self, sp):
        import ctypes

        from autokernel.codegen.build import compile_so
        src = source(sp)
        os.makedirs(GEN, exist_ok=True)
        key = hashlib.sha1(src.encode()).hexdigest()[:12]
        path = os.path.join(GEN, f"grouped_m{sp['mode']}_{sp['BM']}x{sp['BN']}x{sp['BK']}s{sp['STAGES']}_{key}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        self.so = compile_so(path, cutlass=True, extra=(f"-I{SKEL}",))
        L = ctypes.CDLL(self.so)
        U, I, LL = ctypes.c_ulonglong, ctypes.c_int, ctypes.c_longlong
        L.ak_grouped_launch.argtypes = [U, U, U, I, I, I, I, I, U, U, U, LL, LL, ctypes.POINTER(U), ctypes.POINTER(LL), I, U]
        L.ak_grouped_launch.restype = I
        L.ak_set_device.argtypes = [I]
        if GATHER:
            L.ak_gather_rows.argtypes = [U, LL, U, U, LL, I, I, U]
            L.ak_gather_rows.restype = I
        self.L, self.ct, self.sp = L, ctypes, dict(sp)

    def gather(self, X, src, out, stream, sms=132):
        """out[r] = X[src[r]], zero rows where src < 0 (X: 2-D, unit-stride rows)"""
        rc = self.L.ak_gather_rows(X.data_ptr(), X.stride(0), src.data_ptr(), out.data_ptr(), out.shape[0], out.shape[1], sms, stream)
        if rc != 0:
            raise RuntimeError(f"ak_gather_rows returned {rc}")

    def set_device(self, d):
        return self.L.ak_set_device(d)

    def launch(self, A, B, out, M, N, K, L, G, ends, cnt, inv, ldo, bstride, stream, sms=132):
        ct = self.ct
        sp = self.sp
        units = -(-M // sp["BM"]) * -(-N // sp["BN"]) * (G if sp["mode"] == MODE_DW else 1)
        ptrs = (ct.c_ulonglong * 1)(0)
        lds = (ct.c_longlong * 1)(0)
        rc = self.L.ak_grouped_launch(A.data_ptr(), B.data_ptr(), out.data_ptr(), M, N, K, L, G, ends.data_ptr(), cnt.data_ptr(),
                                      inv.data_ptr() if inv is not None else 0, ldo, bstride, ptrs, lds, max(1, min(units, sms)), stream)
        if rc != 0:
            raise RuntimeError(f"ak_grouped_launch returned {rc}")


def grouping(eid, G, rows_max, align):
    """pair rows -> expert-sorted rows with every group padded to `align`: (pos [n] sorted row of each pair, ends [G]
    int32 cumulative padded ends, cnt [G] int32 real rows, inv [rows_max] int32 pair of each sorted row or -1)"""
    import torch
    dev = eid.device
    n = eid.numel()
    order = torch.argsort(eid, stable=True)
    cnt = torch.zeros(G, dtype=torch.long, device=dev).scatter_add_(0, eid, torch.ones_like(eid))
    cnt_pad = (cnt + align - 1) // align * align
    start = torch.cumsum(cnt, 0) - cnt
    start_pad = torch.cumsum(cnt_pad, 0) - cnt_pad
    se = eid[order]
    pos_sorted = torch.arange(n, device=dev) - start[se] + start_pad[se]
    pos = torch.empty_like(pos_sorted)
    pos[order] = pos_sorted
    ends = (start_pad + cnt_pad).to(torch.int32)
    inv = torch.full((rows_max,), -1, dtype=torch.int32, device=dev)
    inv[pos] = torch.arange(n, dtype=torch.int32, device=dev)
    return pos, ends, cnt.to(torch.int32), inv


def _rows2d(X, idx, has_tk):
    """(2-D unit-stride row view of an operand, pair -> row divisor): token rows [s, f] broadcast over the topk slots
    are read as row p // topk, pair rows ([s, tk, f] or routed [rows, f]) as row p -- never materialized"""
    if idx.dim() == 1:                                             # (same forms as runtime/lib._pair_rows)
        X2, div = X.reshape(X.shape[0], -1), 1
    elif has_tk:
        X2, div = X.reshape(X.shape[0] * X.shape[1], -1), 1
    else:
        X2, div = X.reshape(X.shape[0], -1), idx.shape[-1]
    if X2.stride(1) != 1 or X2.stride(0) % 8:
        X2 = X2.contiguous()
    return X2, div


def _run_gather(sp, kern, bufs, ws, stream):
    """the task with the step-cached group table (lib._GROUP_CACHE: reset by the interpreter every step, keyed by the
    stream) and every operand gathered once per (step, stream, tensor) by ak_gather_rows (padding rows zero, so the
    same sorted operand serves the forward, input-gradient and weight-gradient tasks of a step)"""
    import torch

    from autokernel.runtime import lib as L4
    idx = bufs[sp["idx"]]
    n = idx.numel()
    out = bufs[sp["out"]]
    G = out.shape[0] if sp["mode"] == MODE_DW else bufs[sp["W"]].shape[0]
    align = sp["align"]
    rows_max = n + align * G
    key = ("akgrp", stream, idx.data_ptr(), n, G, sp["E"], rows_max, align)
    tab = L4._GROUP_CACHE.get(key)
    if tab is None:
        le = L4._local_eid(idx.reshape(-1).long(), G, sp["E"])
        pos, ends, cnt, inv = grouping(le, G, rows_max, align)
        tab = L4._GROUP_CACHE[key] = dict(ends=ends, cnt=cnt, inv=inv, src={})

    def sorted_rows(name, has_tk):
        X2, div = _rows2d(bufs[name], idx, has_tk)
        k2 = key + ("rows", name, X2.data_ptr(), div)
        r = L4._GROUP_CACHE.get(k2)
        if r is None:
            src = tab["src"].get(div)
            if src is None:
                inv = tab["inv"].long()
                src = tab["src"][div] = torch.where(inv >= 0, inv // div, torch.full_like(inv, -1))
            r = ws(name, (rows_max, X2.shape[1]))
            kern.gather(X2, src, r, stream)
            L4._GROUP_CACHE[k2] = r
        return r
    if sp["mode"] == MODE_DW:
        As = sorted_rows(sp["A"], sp["has_tk"][sp["A"]])
        Bs = sorted_rows(sp["B"], sp["has_tk"][sp["B"]])
        M, N = As.shape[1], Bs.shape[1]
        kern.launch(As, Bs, out.reshape(G, M, N), M, N, rows_max, 1, G, tab["ends"], tab["cnt"], None, N, M * N, stream)
    else:
        W = bufs[sp["W"]]
        Xs = sorted_rows(sp["X"], sp["has_tk"][sp["X"]])
        N = W.shape[2] if not sp["b_kmajor"] else W.shape[1]
        kern.launch(Xs, W, out.reshape(n, N), rows_max, N, Xs.shape[1], G, G, tab["ends"], tab["cnt"], tab["inv"], N, 0, stream)
    return out


def drop_sorted_rows():
    """forget the step-cached sorted operands but keep the group tables (measurement: the table is one per step and
    routing, shared by every grouped task of the step as in the library leaf; each task pays its operand gather)"""
    from autokernel.runtime import lib as L4
    for k in [k for k in L4._GROUP_CACHE if isinstance(k, tuple) and len(k) > 8 and k[0] == "akgrp" and k[8] == "rows"]:
        del L4._GROUP_CACHE[k]


def run(sp, kern, bufs, ws, stream):
    """one grouped kernel task: bufs {tensor name: torch tensor} (the op's actual operands and output buffer, local
    layouts), ws(name, shape) -> a persistent bf16 workspace of the task"""
    if GATHER:
        return _run_gather(sp, kern, bufs, ws, stream)
    from autokernel.runtime import lib as L4  # operand conventions of the library leaf
    idx = bufs[sp["idx"]]
    eid = idx.reshape(-1).long()
    n = eid.numel()
    out = bufs[sp["out"]]
    if sp["mode"] == MODE_DW:
        G = out.shape[0]
        A = L4._pair_rows(bufs[sp["A"]], idx, sp["has_tk"][sp["A"]])
        B = L4._pair_rows(bufs[sp["B"]], idx, sp["has_tk"][sp["B"]])
    else:
        W = bufs[sp["W"]]
        G = W.shape[0]
        X = L4._pair_rows(bufs[sp["X"]], idx, sp["has_tk"][sp["X"]])
    le = L4._local_eid(eid, G, sp["E"])
    align = sp["align"]
    rows_max = n + align * G
    pos, ends, cnt, inv = grouping(le, G, rows_max, align)
    if sp["mode"] == MODE_DW:
        As = ws("A", (rows_max, A.shape[1]))
        Bs = ws("B", (rows_max, B.shape[1]))
        As.zero_().index_copy_(0, pos, A)                          # padding rows enter the contraction: zero
        Bs.zero_().index_copy_(0, pos, B)
        M, N = A.shape[1], B.shape[1]
        o3 = out.reshape(G, M, N)
        kern.launch(As, Bs, o3, M, N, rows_max, 1, G, ends, cnt, None, N, M * N, stream)
    else:
        K = X.shape[1]
        N = W.shape[2] if not sp["b_kmajor"] else W.shape[1]
        Xs = ws("A", (rows_max, K))
        Xs.index_copy_(0, pos, X)                                  # padding rows are computed and never stored
        o2 = out.reshape(n, N)
        kern.launch(Xs, W, o2, rows_max, N, K, G, G, ends, cnt, inv, N, 0, stream)
    return out


def reference(sp, bufs):
    """fp32 torch evaluation of the task (gates): per local expert, the pairs routed to it"""
    import torch

    from autokernel.runtime import lib as L4
    idx = bufs[sp["idx"]]
    eid = idx.reshape(-1).long()
    if sp["mode"] == MODE_DW:
        G = bufs[sp["out"]].shape[0]
        A = L4._pair_rows(bufs[sp["A"]], idx, sp["has_tk"][sp["A"]]).float()
        B = L4._pair_rows(bufs[sp["B"]], idx, sp["has_tk"][sp["B"]]).float()
        le = L4._local_eid(eid, G, sp["E"])
        return torch.stack([A[le == g].t() @ B[le == g] for g in range(G)])
    W = bufs[sp["W"]].float()
    G = W.shape[0]
    X = L4._pair_rows(bufs[sp["X"]], idx, sp["has_tk"][sp["X"]]).float()
    le = L4._local_eid(eid, G, sp["E"])
    N = W.shape[2] if not sp["b_kmajor"] else W.shape[1]
    Y = torch.zeros(X.shape[0], N, device=X.device)
    for g in range(G):
        sel = le == g
        Wg = W[g] if not sp["b_kmajor"] else W[g].t()
        Y[sel] = X[sel] @ Wg
    return Y


def analytic_rows(sp):
    """expected sorted rows of the planned routing (uniform): for measurement inputs"""
    return int(math.ceil(sp["rows_e"] / sp["align"]) * sp["align"]) * sp["E_loc"]


def synthetic(sp, routing="uniform", seed=0, device="cuda"):
    """one task's operands at the plan's sizes as routed rows (1-D index of local expert ids): uniform routing
    (measurement: rows_e rows per expert) or random ragged groups with one empty expert (gates).  Returns
    (spec for these operands, {name: tensor}, workspace factory)."""
    import torch
    G = sp["E_loc"]
    n = sp["rows_e"] * G
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if routing == "uniform":
        eid = torch.arange(n) % G
    else:
        w = torch.rand(G, generator=gen) + 0.05
        if G > 1:
            w[G // 2] = 0.0                                        # an expert without rows
        eid = torch.multinomial(w, n, replacement=True, generator=gen)
    sp2 = dict(sp, E=G, has_tk={k: False for k in sp["has_tk"]})
    rnd = lambda *s, scale=1.0: (torch.randn(*s, generator=gen) * scale).to(device, torch.bfloat16)  # noqa: E731
    bufs = {sp["idx"]: eid.to(torch.int32).to(device)}
    if sp["mode"] == MODE_DW:
        bufs[sp["A"]] = rnd(n, sp["M"])
        bufs[sp["B"]] = rnd(n, sp["N"], scale=n ** -0.5)
        bufs[sp["out"]] = torch.empty(G, sp["M"], sp["N"], dtype=torch.bfloat16, device=device)
    else:
        K, N = sp["K"], sp["N"]
        bufs[sp["X"]] = rnd(n, K)
        bufs[sp["W"]] = rnd(G, N, K, scale=K ** -0.5) if sp["b_kmajor"] else rnd(G, K, N, scale=K ** -0.5)
        bufs[sp["out"]] = torch.empty(n, N, dtype=torch.bfloat16, device=device)
    wsd = {}

    def ws(name, shape):
        if name not in wsd or tuple(wsd[name].shape) != tuple(shape):
            wsd[name] = torch.empty(shape, dtype=torch.bfloat16, device=device)
        return wsd[name]
    return sp2, bufs, ws
