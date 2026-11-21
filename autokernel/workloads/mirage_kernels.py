"""Mirage's six benchmarks (Wu et al., OSDI'25: GQA, QKNorm, RMSNorm, LoRA, GatedMLP, nTrans) as kernel graphs, each with
the plan matching the µGraph structure the paper reports for it -- the grid mapping and the for-loop axis of its graph-defined
kernel -- so that the point is in our space and executable by the general generator.
Decode-regime shapes (a few rows), as in the paper.

  benchmark  computation                                            µGraph kernel (grid / for-loop)
  RMSNorm    Y = (X / rms(X)) * g  @ W                              grid n, loop over the hidden e (sum x^2 alongside X.W)
  GatedMLP   silu(X W1) * (X W2)                                    grid n, loop over e, two accumulators
  LoRA       X W + (X A) B                                          grid n, loop over e (X.W and X.A), (XA) B after the loop
  GQA        softmax(q k^T / sqrt d) v, q heads grouped per kv head grid (kv head, key split), loop over keys, merged splits
  QKNorm     attention of rms-normalized q and k                    grid (head), loop over keys, k normalized per chunk
  nTrans     y = norm(x + a * (norm(h) - x)),  norm(v) = v / ||v||   grid rows, hidden whole
"""
from __future__ import annotations

import math

from autokernel.kernel.expr import Const, Mask, Tensor, Unary, exp, inv, log, rmax, rsqrt, rsum
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling

EPS = 1e-6


def _kg(name, sizes, order, ins, outs, stats=None, dtypes=None):
    return KernelGraph(name, dict(sizes), list(order),
                       {n: BoundaryTensor(n, a, (dtypes or {}).get(n, "bf16")) for n, a in ins.items()},
                       outs, dict(stats or {}), dict(dtypes or {}))


def _plan(kg, grid, serial=(), relaxed=False):
    return derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1), relaxed=relaxed)


def rmsnorm(m=8, e=1024, n=1024):
    X, Gm, W = Tensor("X", ("m", "e")), Tensor("G", ("e",)), Tensor("W", ("e", "n"))
    r = rsqrt(rsum("e", X * X) * Const(1.0 / e) + Const(EPS))
    Y = rsum("e", X * Gm * W) * r
    kg = _kg("mirage_rmsnorm", {"m": m, "e": e, "n": n}, ["m", "e", "n"], {"X": ("m", "e"), "G": ("e",), "W": ("e", "n")}, {"Y": Y})
    return kg, _plan(kg, (("n", 64),), (("e", 64),))


def gated_mlp(m=8, e=1024, f=1024):
    X, W1, W2 = Tensor("X", ("m", "e")), Tensor("W1", ("e", "f")), Tensor("W2", ("e", "f"))
    Y = Unary("silu", rsum("e", X * W1)) * rsum("e", X * W2)
    kg = _kg("mirage_gated_mlp", {"m": m, "e": e, "f": f}, ["m", "e", "f"], {"X": ("m", "e"), "W1": ("e", "f"), "W2": ("e", "f")}, {"Y": Y})
    return kg, _plan(kg, (("f", 64),), (("e", 64),))


def lora(m=8, e=1024, n=1024, r=16):
    X, W, A, B = Tensor("X", ("m", "e")), Tensor("W", ("e", "n")), Tensor("A", ("e", "r")), Tensor("B", ("r", "n"))
    Y = rsum("e", X * W) + rsum("r", rsum("e", X * A) * B)
    kg = _kg("mirage_lora", {"m": m, "e": e, "n": n, "r": r}, ["m", "e", "n", "r"],
             {"X": ("m", "e"), "W": ("e", "n"), "A": ("e", "r"), "B": ("r", "n")}, {"Y": Y})
    return kg, _plan(kg, (("n", 64),), (("e", 64),))


def gqa(g=2, rq=4, k=4096, d=64, split=8):
    """decode: rq query heads per kv head (the rows of a kv head's tile), keys split across the grid"""
    q, K, V = Tensor("Q", ("g", "s", "d")), Tensor("K", ("g", "k", "d")), Tensor("V", ("g", "k", "d"))
    sc = rsum("d", q * K) * Const(1.0 / math.sqrt(d))
    M = rmax("k", sc)
    p = exp(sc - M)
    l = rsum("k", p)
    O = rsum("k", p * V) * inv(l)
    kg = _kg("mirage_gqa", {"g": g, "s": rq, "d": d, "k": k}, ["g", "s", "d", "k"],
             {"Q": ("g", "s", "d"), "K": ("g", "k", "d"), "V": ("g", "k", "d")}, {"O": O}, {"L": M + log(l)}, {"L": "fp32"})
    return kg, _plan(kg, (("g", 1), ("k", k // split)), (("k", 64),))


def qknorm(h=4, s=64, k=512, d=64):
    q, K, V = Tensor("Q", ("h", "s", "d")), Tensor("K", ("h", "k", "d")), Tensor("V", ("h", "k", "d"))
    qn = q * rsqrt(rsum("d", q * q) * Const(1.0 / d) + Const(EPS))
    kn = K * rsqrt(rsum("d", K * K) * Const(1.0 / d) + Const(EPS))
    sc = rsum("d", qn * kn) * Const(1.0 / math.sqrt(d))
    M = rmax("k", sc)
    p = exp(sc - M)
    O = rsum("k", p * V) * inv(rsum("k", p))
    kg = _kg("mirage_qknorm", {"h": h, "s": s, "d": d, "k": k}, ["h", "s", "d", "k"],
             {"Q": ("h", "s", "d"), "K": ("h", "k", "d"), "V": ("h", "k", "d")}, {"O": O})
    return kg, _plan(kg, (("h", 1), ("s", 32)), (("k", 32),))


def ntrans(m=16, e=1024, alpha=0.05):
    X, Hh = Tensor("X", ("m", "e")), Tensor("H", ("m", "e"))

    def norm(v):
        return v * rsqrt(rsum("e", v * v) + Const(EPS))
    Y = norm(X + Const(alpha) * (norm(Hh) - X))
    kg = _kg("mirage_ntrans", {"m": m, "e": e}, ["m", "e"], {"X": ("m", "e"), "H": ("m", "e")}, {"Y": Y})
    return kg, _plan(kg, (("m", 4),))


BENCHMARKS = {"rmsnorm": rmsnorm, "gated_mlp": gated_mlp, "lora": lora, "gqa": gqa, "qknorm": qknorm, "ntrans": ntrans}


def cases():
    return {n: f() for n, f in BENCHMARKS.items()}
