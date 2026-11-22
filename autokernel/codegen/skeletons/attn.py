"""Code generation for attention-class kernel plans on sm90: a plan whose kernel graph has two
MMA contractions joined by the online-softmax contract (the search derives it -- also from primitive ops) runs on
the warp-specialized TMA / WGMMA FMHA mainloop of CUTLASS's Hopper example (Q resident, K / V streamed, S = Q K^T
in SS-WGMMA, P V in RS-WGMMA, the (m, l, acc) carry rescaled per K tile), with a custom epilogue (strided, optional LSE
statistic).  This module extracts the spec from the plan -- operand roles from the two contractions, the softmax
scale from the score expression, causality from the mask node -- verifies on a tiny instance that the plan's
expression *is* softmax attention with that scale and mask, and emits the instantiation + an extern "C" launcher."""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np

from autokernel.kernel.expr import Binary, Const, Mask, Reduce, Tensor, Unary, axes_of, walk

from autokernel.codegen.locations import GEN, SKEL


class AttnError(ValueError):
    pass


def _tensors(e):
    return [n for n in walk([e]) if isinstance(n, Tensor)]


def attn_roles(plan, storage_axes):
    """operand roles of a softmax-attention kernel graph: Q / K / V / O / L tensors, query / key / head-dim axes, head
    axes (several when composite, e.g. kv head x batch), scale, causality; plus per-role (row, head...) strides of the
    storage layouts.  Raises AttnError when the graph is not softmax attention."""
    from autokernel.kernel.kir import _dots
    kg = plan.kg
    cache = {}
    dots = _dots(kg, cache)
    if len(dots) != 2:
        raise AttnError(f"{len(dots)} contractions")
    # the template has one head dim for q.k and p.v: a bound copy of an output axis (kernel/lower_ops' _fold_<i>,
    # KernelGraph.origins) is read as the axis it copies
    c = lambda a: kg.origins.get(a, a)       # noqa: E731
    roots = list(kg.outputs.items()) + list(kg.stats.items())
    reds = [n for n in kg.nodes() if isinstance(n, Reduce)]
    maxes = [n for n in reds if n.op == "max"]
    sigs = [n for n in kg.nodes() if isinstance(n, Unary) and n.fn == "sigmoid"]
    if len(maxes) == 1:
        kax = maxes[0].axis
    elif not maxes and len(sigs) == 1:
        # a sigmoid attention: the key axis is the second contraction's (the one not in the output)
        out_ax = set(axes_of(roots[0][1], cache))
        ks = [r for _, r in dots if c(r.axis) not in out_ax]
        if len(ks) != 1:
            raise AttnError("cannot identify the key contraction")
        kax = ks[0].axis
    else:
        raise AttnError("no single row max (not a softmax) and no single sigmoid")
    (f1, r1), (f2, r2) = dots
    if r1.axis == kax:
        (f1, r1), (f2, r2) = (f2, r2), (f1, r1)
    if r2.axis != kax:
        raise AttnError("the second contraction is not over the key axis")
    dax = c(r1.axis)
    t1 = [t for f in f1 for t in _tensors(f)]
    names1 = {t.name: t for t in t1}
    Kt = [t for t in names1.values() if kax in t.axes]
    Qt = [t for t in names1.values() if kax not in t.axes and dax in map(c, t.axes)]
    Vt = [t for f in f2 if isinstance(f, Tensor) for t in [f] if kax in t.axes and t.name not in names1]
    if len(Kt) != 1 or len(Qt) != 1 or len(Vt) != 1:
        raise AttnError("cannot identify Q / K / V")
    Q, K, V = Qt[0], Kt[0], Vt[0]
    qa, ka, va = (tuple(map(c, t.axes)) for t in (Q, K, V))
    if set(qa) - {dax} - set(ka) and len(set(qa) - {dax} - set(ka)) != 1:
        raise AttnError("Q must have exactly one query axis")
    qax = next(a for a in qa if a not in ka)
    heads = [a for a in qa if a in ka and a != dax]
    if set(ka) != set(va) or set(heads) - set(va):
        raise AttnError("head axes must be shared by Q, K, V")
    # softmax scale: the constant multiplying the score contraction (1.0 if none)
    scale = 1.0
    for n in kg.nodes():
        if isinstance(n, Binary) and n.op == "mul":
            if n.a.id == r1.id and isinstance(n.b, Const):
                scale = float(n.b.value)
            elif n.b.id == r1.id and isinstance(n.a, Const):
                scale = float(n.a.value)
    # the variant between the scaled scores and the normalization: a soft-cap c tanh(s / c), a sigmoid (+ bias)
    cap, norm, bias = None, "softmax" if maxes else "sigmoid", 0.0
    tanhs = [n for n in kg.nodes() if isinstance(n, Unary) and n.fn == "tanh"]
    if len(tanhs) > 1:
        raise AttnError("several tanh nodes")
    if tanhs:
        # cap * tanh(dots * c1): the inner constant is scale / cap, the outer factor is the cap (rewrites may have folded
        # the softmax scale into the inner constant, so both come from here)
        T = tanhs[0]
        x = T.x
        if not (isinstance(x, Binary) and x.op == "mul" and (isinstance(x.a, Const) or isinstance(x.b, Const))
                and r1.id in (x.a.id, x.b.id)):
            raise AttnError("tanh of something other than the scaled scores")
        c1 = float(x.b.value if isinstance(x.b, Const) else x.a.value)
        outer = [n for n in kg.nodes() if isinstance(n, Binary) and n.op == "mul" and T.id in (n.a.id, n.b.id)
                 and (isinstance(n.a, Const) or isinstance(n.b, Const))]
        if len(outer) != 1:
            raise AttnError("no single cap factor around the tanh")
        cap = float(outer[0].a.value if isinstance(outer[0].a, Const) else outer[0].b.value)
        scale = c1 * cap
    if norm == "sigmoid":
        x = sigs[0].x
        if isinstance(x, Binary) and x.op == "add" and (isinstance(x.a, Const) or isinstance(x.b, Const)):
            bias = float(x.b.value if isinstance(x.b, Const) else x.a.value)
    masks = [n for n in kg.nodes() if isinstance(n, Mask)]
    if len(masks) > 1:
        raise AttnError("several masks")
    causal = False
    if masks:
        mk = masks[0]
        if mk.window is not None or (mk.row_axis, mk.col_axis) != (qax, kax):
            raise AttnError("only a plain causal mask over (query, key)")
        causal = True
    outs = {}
    for name, e in roots:
        ax = set(map(c, axes_of(e, cache)))
        if ax == {qax, dax} | set(heads):
            outs["O"] = name
        elif ax == {qax} | set(heads):
            outs["L"] = name
        else:
            raise AttnError(f"output {name} is neither O nor the LSE statistic")
    if "O" not in outs:
        raise AttnError("no attention output")
    sizes = dict(kg.axes)
    D = sizes[dax]
    if D not in (64, 128):
        raise AttnError(f"head dim {D}")
    def storage(name):
        # inputs: the kernel graph's boundary tensors carry the storage order with per-op axis renames applied
        return tuple(map(c, kg.inputs[name].axes if name in kg.inputs else storage_axes[name]))

    def strides(name):
        ax = storage(name)
        st, acc = {}, 1
        for a in reversed(ax):
            st[a] = acc
            acc *= sizes[a]
        return st
    for name in (Q.name, K.name, V.name, outs["O"]):
        ax = storage(name)
        if ax[-1] != dax:
            raise AttnError(f"{name}: head dim must be contiguous")
    H = 1
    for a in heads:
        H *= sizes[a]
    sp = dict(Q=Q.name, K=K.name, V=V.name, O=outs["O"], L=outs.get("L"), qax=qax, kax=kax, dax=dax, heads=list(heads),
              hax=heads[0] if len(heads) == 1 else None, Sq=sizes[qax], Sk=sizes[kax], H=H, D=D, scale=scale, causal=causal)
    if cap is not None or norm != "softmax":                 # (the softmax form keeps its spec unchanged: kernel identities)
        sp.update(softcap=cap, norm=norm, sigmoid_bias=bias)
    roles = [("Q", qax), ("K", kax), ("V", kax), ("O", qax)] + ([("L", qax)] if sp["L"] else [])
    sp["head_stride"] = {}
    for role, row in roles:
        st = strides(sp[role])
        sp[f"d{role}"] = [st[row]] + [st[a] for a in heads]
        # the head axes flatten to one index when they are nested in this order in storage (outer = inner x size)
        flat = all(st[heads[i]] == st[heads[i + 1]] * sizes[heads[i + 1]] for i in range(len(heads) - 1))
        sp["head_stride"][role] = st[heads[-1]] if (heads and flat) else (0 if not heads else None)
    return sp


def attn_spec(plan, storage_axes):
    """plan -> spec dict.  storage_axes: {tensor name: storage axis order} for Q, K, V, O, L (from the graph)"""
    if plan.split > 1:
        raise AttnError("split-KV attention (decode) is generated by the decode path, not this skeleton")
    sp = attn_roles(plan, storage_axes)
    if sp.get("softcap") or sp.get("norm", "softmax") != "softmax":
        raise AttnError("the prefill skeleton (CUTLASS FMHA) emits softmax attention only")
    if len(sp["heads"]) > 1:
        raise AttnError("one head axis shared by Q, K, V (no GQA here)")
    sp.pop("heads")
    sp.pop("head_stride")
    for role in ("Q", "K", "V", "O", "L"):
        if f"d{role}" in sp and len(sp[f"d{role}"]) == 1:
            sp[f"d{role}"] = sp[f"d{role}"] + [0]
    kg, kax = plan.kg, sp["kax"]
    gmap = {t.axis: t.tile for t in plan.gpu.map}
    ser = dict(plan.gpu.serial)
    sp["BN"] = 128 if ser.get(kax, 128) >= 128 else 64
    sp["pingpong"] = plan.cta.get("pattern") == "pingpong"
    sp["persistent"] = bool(plan.persistent) or sp["pingpong"]
    sp["BQ"] = 128
    del gmap
    _semantic_check(kg, sp)
    return sp


def _semantic_check(kg, sp, seed=0):
    """the plan's expression equals softmax attention with the extracted roles / scale / mask (fp64, tiny sizes)"""
    from autokernel.kernel.refeval import evaluate
    rng = np.random.default_rng(seed)
    small = {a: min(n, 8) for a, n in kg.axes.items()}
    small[sp["qax"]] = small[sp["kax"]] = min(kg.axes[sp["qax"]], kg.axes[sp["kax"]], 8)
    env = {n: rng.standard_normal(tuple(small[a] for a in bt.axes)) for n, bt in kg.inputs.items()}
    order = list(kg.order)
    roots = dict(list(kg.outputs.items()) + list(kg.stats.items()))
    q = env[sp["Q"]]
    qa = [a for a in kg.inputs[sp["Q"]].axes]
    ka = [a for a in kg.inputs[sp["K"]].axes]
    va = [a for a in kg.inputs[sp["V"]].axes]
    hax = sp["hax"]

    def to(x, axes, want):
        return np.transpose(x, [axes.index(a) for a in want])
    hq = list(sp.get("heads") or ([hax] if hax else []))
    nq, nk, nd = small[sp["qax"]], small[sp["kax"]], small[sp["dax"]]
    Qn = to(q, qa, hq + [sp["qax"], sp["dax"]]).reshape(-1, nq, nd)
    Kn = to(env[sp["K"]], ka, hq + [sp["kax"], sp["dax"]]).reshape(-1, nk, nd)
    Vn = to(env[sp["V"]], va, hq + [sp["kax"], sp["dax"]]).reshape(-1, nk, nd)
    s = np.einsum("hqd,hkd->hqk", Qn, Kn) * sp["scale"]
    if sp.get("softcap"):
        s = sp["softcap"] * np.tanh(s / sp["softcap"])
    if sp["causal"]:
        nq, nk = s.shape[1], s.shape[2]
        s = np.where(np.arange(nk)[None, :] <= np.arange(nq)[:, None], s, -np.inf)
    if sp.get("norm", "softmax") == "sigmoid":
        O = np.einsum("hqk,hkd->hqd", 1.0 / (1.0 + np.exp(-(s + sp.get("sigmoid_bias", 0.0)))), Vn)
        Lse = None
    else:
        m = s.max(-1, keepdims=True)
        p = np.exp(s - m)
        l = p.sum(-1, keepdims=True)
        O = np.einsum("hqk,hkd->hqd", p, Vn) / l
        Lse = (m + np.log(l))[..., 0]

    def got(name, want_axes):
        from autokernel.kernel.refeval import result
        v = result(roots[name], env, order, sizes=small)
        present = [a for a in order if a in want_axes]
        return np.transpose(np.asarray(v).reshape([small[a] for a in present]), [present.index(a) for a in want_axes])
    go = got(sp["O"], hq + [sp["qax"], sp["dax"]]).reshape(-1, nq, nd)
    if not np.allclose(go, O, rtol=1e-9, atol=1e-9):
        raise AttnError("the plan's expression is not the attention variant with the extracted scale / cap / mask")
    if sp["L"] and Lse is not None:
        gl = got(sp["L"], hq + [sp["qax"]]).reshape(-1, nq)
        if not np.allclose(gl, Lse, rtol=1e-9, atol=1e-9):
            raise AttnError("the statistic is not the log-sum-exp")
    del evaluate


def attn_source(sp):
    uniq = "akattn_" + hashlib.sha1(repr(sorted((k, str(v)) for k, v in sp.items())).encode()).hexdigest()[:10]
    fusion = "cutlass::fmha::collective::CausalFusion" if sp["causal"] else "cutlass::fmha::collective::DefaultFusion"
    opts = ""
    if sp["pingpong"]:
        opts = ", cutlass::fmha::kernel::Option<cutlass::fmha::kernel::Tag::kIsPersistent, cute::true_type>, " \
               "cutlass::fmha::kernel::Option<cutlass::fmha::kernel::Tag::kLoadsQSeparately, cute::true_type>"
    elif sp["persistent"]:
        opts = ", cutlass::fmha::kernel::Option<cutlass::fmha::kernel::Tag::kIsPersistent, cute::true_type>"
    sched = "cutlass::fmha::kernel::PersistentTileScheduler" if (sp["persistent"] or sp["pingpong"]) else \
        "cutlass::fmha::kernel::IndividualTileScheduler"
    return f"""// generated by autokernel/codegen/skeletons/attn.py
#include "cutlass/cutlass.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/device_kernel.h"
#include "collective/fmha_fusion.hpp"
#include "collective/fmha_collective_tma_warpspecialized.hpp"
#include "kernel/fmha_kernel_tma_warpspecialized.hpp"
#include "kernel/fmha_tile_scheduler.hpp"
#include "kernel/fmha_options.hpp"
#include "ak_fmha_epilogue.cuh"
namespace {uniq} {{
using namespace cute;
using Element = cutlass::bfloat16_t;
using TileShape = Shape<Int<{sp['BQ']}>, Int<{sp['BN']}>, Int<{sp['D']}>>;
using StrideQKVO = cute::tuple<int, _1, cute::tuple<int, int>>;     // (seq, head dim, (batch, head))
using Mainloop = cutlass::fmha::collective::FmhaMainloopTmaWarpSpecialized<Element, float, float, TileShape, StrideQKVO, StrideQKVO,
    StrideQKVO, {fusion}{opts}>;
using Epilogue = akfmha::FmhaFwdEpilogueStrided<Element, float, typename Mainloop::TileShapePV>;
using Kernel = cutlass::fmha::kernel::FmhaKernelTmaWarpSpecialized<Mainloop, Epilogue, {sched}{opts}>;
}}
using namespace {uniq};
extern "C" __attribute__((visibility("default"))) int ak_set_device(int d) {{ return (int)cudaSetDevice(d); }}
extern "C" __attribute__((visibility("default"))) int ak_smem() {{ return Kernel::SharedStorageSize; }}
extern "C" __attribute__((visibility("default"))) int ak_launch(unsigned long long q, unsigned long long k, unsigned long long v,
    unsigned long long o, unsigned long long lse, int B, int H, int Sq, int Sk, int D, const long long* st, float scale, int sms,
    unsigned long long stream) {{
  // st: [q_seq, q_head, k_seq, k_head, v_seq, v_head, o_seq, o_head, lse_seq, lse_head, batch strides x 5]
  StrideQKVO dQ = make_stride((int)st[0], _1{{}}, make_stride((int)st[10], (int)st[1]));
  StrideQKVO dK = make_stride((int)st[2], _1{{}}, make_stride((int)st[11], (int)st[3]));
  StrideQKVO dV = make_stride((int)st[4], _1{{}}, make_stride((int)st[12], (int)st[5]));
  StrideQKVO dO = make_stride((int)st[6], _1{{}}, make_stride((int)st[13], (int)st[7]));
  cute::tuple<int, cute::tuple<int, int>> dL = make_stride((int)st[8], make_stride((int)st[14], (int)st[9]));
  cutlass::KernelHardwareInfo hw;
  cudaGetDevice(&hw.device_id);
  hw.sm_count = sms;
  typename Kernel::Arguments args{{
      typename Kernel::ProblemShape{{B, H, Sq, Sk, D}},
      {{reinterpret_cast<const Element*>(q), dQ, reinterpret_cast<const Element*>(k), dK, reinterpret_cast<const Element*>(v), dV}},
      {{reinterpret_cast<Element*>(o), dO, reinterpret_cast<float*>(lse), dL}},
      hw}};
  auto p = Kernel::to_underlying_arguments(args, nullptr);
  p.mainloop.scale_softmax = scale;
  p.mainloop.scale_softmax_log2 = scale * 1.4426950408889634f;
  static bool init = false;
  if (!init) {{
    cudaFuncSetAttribute(cutlass::device_kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SharedStorageSize);
    init = true;
  }}
  cutlass::device_kernel<Kernel><<<Kernel::get_grid_shape(p), Kernel::get_block_shape(), Kernel::SharedStorageSize,
                                   reinterpret_cast<cudaStream_t>(stream)>>>(p);
  return (int)cudaGetLastError();
}}
"""


class AttnKernel:
    def __init__(self, sp):
        import ctypes

        from autokernel.codegen.build import compile_so, find_cutlass
        src = attn_source(sp)
        os.makedirs(GEN, exist_ok=True)
        key = hashlib.sha1(src.encode()).hexdigest()[:12]
        path = os.path.join(GEN, f"attn_{key}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        cl = find_cutlass()
        fmha = os.path.join(os.path.dirname(cl), "examples", "88_hopper_fmha")
        self.so = compile_so(path, cutlass=True, extra=(f"-I{SKEL}", f"-I{fmha}"))
        L = ctypes.CDLL(self.so)
        U, I, LL = ctypes.c_ulonglong, ctypes.c_int, ctypes.c_longlong
        L.ak_launch.argtypes = [U, U, U, U, U, I, I, I, I, I, ctypes.POINTER(LL), ctypes.c_float, I, U]
        L.ak_launch.restype = I
        L.ak_set_device.argtypes = [I]
        self.L, self.sp, self.ct = L, sp, ctypes

    def set_device(self, d):
        return self.L.ak_set_device(d)

    def __call__(self, q, k, v, o, lse=None, stream=0, sms=132):
        sp = self.sp
        st = list(sp["dQ"]) + list(sp["dK"]) + list(sp["dV"]) + list(sp["dO"]) + list(sp.get("dL") or [0, 0]) + [0] * 5
        arr = (self.ct.c_longlong * 15)(*st)
        rc = self.L.ak_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), lse.data_ptr() if lse is not None else 0,
                              1, sp["H"], sp["Sq"], sp["Sk"], sp["D"], arr, float(sp["scale"]), sms, stream)
        if rc != 0:
            raise RuntimeError(f"attention launch returned {rc}")


__all__ = ["AttnError", "AttnKernel", "attn_spec", "attn_source", "math"]
