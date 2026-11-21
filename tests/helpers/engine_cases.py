"""the golden plans of the general engine's tests (CPU: lower + emit; GPU: G1 in tests/gpu/test_engine.py)"""
from autokernel.kernel.expr import Tensor, Unary, rmax, rsum
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling
from autokernel.kernel.lower_ops import lower
from tests.helpers import kernel_graphs as G


def _kg(g):
    return lower(g, [o.name for o in g.ops], G.no_tiling(g))


def _plan(kg, grid, serial=()):
    return derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1))


def cases(big=False):
    """name -> KernelPlan"""
    s = 4 if big else 1
    out = {}
    kg = _kg(G.attention_graph(s=64 * s, k=128 * s, h=2, d=64))
    out["flash"] = _plan(kg, (("s", 64), ("h", 1)), (("k", 64),))
    kg = _kg(G.attention_graph(s=128 * s, k=128 * s, h=2, d=64, causal=True))
    out["flash_causal"] = _plan(kg, (("s", 64), ("h", 1)), (("k", 32),))
    kg = _kg(G.attention_graph(s=8, k=1024 * s, h=4, d=64))
    out["split_kv"] = _plan(kg, (("h", 1), ("k", 256 * s)), (("k", 64),))
    kg = _kg(G.norm_gemm_graph(m=64 * s, e=512, n=64 * s))
    out["norm_gemm"] = _plan(kg, (("m", 32), ("n", 64)), (("e", 64),))
    kg = _kg(G.gated_mlp_graph(m=64 * s, e=512, f=64 * s))
    out["gated_mlp"] = _plan(kg, (("m", 32), ("f", 32)), (("e", 64),))
    S_, V_ = Tensor("S", ("m", "k")), Tensor("V", ("k", "n"))
    kg = KernelGraph("twopass", {"m": 64, "k": 256, "n": 32}, ["m", "k", "n"],
                     {"S": BoundaryTensor("S", ("m", "k")), "V": BoundaryTensor("V", ("k", "n"))},
                     {"O": rsum("k", Unary("tanh", S_ - rmax("k", S_)) * V_)})
    out["two_pass"] = _plan(kg, (("m", 16), ("n", 32)), (("k", 64),))
    X, W, A, B = Tensor("X", ("m", "k")), Tensor("W", ("k", "n")), Tensor("A", ("k", "r")), Tensor("B", ("r", "n"))
    ins = {"X": ("m", "k"), "W": ("k", "n"), "A": ("k", "r"), "B": ("r", "n")}
    kg = KernelGraph("lora", {"m": 64, "k": 256, "n": 64, "r": 16}, ["m", "k", "n", "r"],
                     {n: BoundaryTensor(n, a) for n, a in ins.items()}, {"Y": rsum("k", X * W) + rsum("r", rsum("k", X * A) * B)})
    out["lora"] = _plan(kg, (("m", 32), ("n", 32)), (("k", 64),))
    # vocab-parallel cross entropy row (C6's [lse, pick, ce] window): int32 labels / vocab ids, the vocab split in 4
    Lg, Lb, Vi = Tensor("logits", ("m", "v")), Tensor("labels", ("m",)), Tensor("vid", ("v",))
    from autokernel.kernel.expr import Binary, log
    kg_ce = KernelGraph("ce_pick", {"m": 64, "v": 4096}, ["m", "v"],
                     {"logits": BoundaryTensor("logits", ("m", "v")), "labels": BoundaryTensor("labels", ("m",), "int32"),
                      "vid": BoundaryTensor("vid", ("v",), "int32")},
                     {"loss": (rmax("v", Lg) + log(rsum("v", Unary("exp", Lg - rmax("v", Lg))))) - rsum("v", Lg * Binary("eq", Lb, Vi))},
                     dtypes={"loss": "fp32", "labels": "int32", "vid": "int32"})
    out["ce_pick_split"] = _plan(kg_ce, (("m", 16), ("v", 1024)), (("v", 64),))
    # R-CONCAT: the rank axis looped too: (x.a).b folds into the accumulator of x.w
    out["lora_concat"] = _plan(kg, (("m", 32), ("n", 32)), (("k", 64), ("r", 8)))
    X, W1, W2, W3 = Tensor("X", ("m", "a")), Tensor("W1", ("a", "b")), Tensor("W2", ("b", "c")), Tensor("W3", ("c", "n"))
    ins = {"X": ("m", "a"), "W1": ("a", "b"), "W2": ("b", "c"), "W3": ("c", "n")}
    kg = KernelGraph("chain3", {"m": 64, "a": 128, "b": 64, "c": 64, "n": 32}, ["m", "a", "b", "c", "n"],
                     {n: BoundaryTensor(n, a) for n, a in ins.items()},
                     {"Z": rsum("c", rsum("b", rsum("a", X * W1) * W2) * W3)})
    out["chain3"] = _plan(kg, (("m", 16),), (("a", 32),))
    # relaxed plans: attention backward as one kernel; a concat loop with a computed B operand
    from autokernel.mesh.autodiff import backward
    g = G.attention_graph(s=64, k=64, h=2, d=32, causal=True)
    backward(g)
    bwd = next(o for o in g.ops if o.kind == "attention_bwd")
    kg = lower(g, [bwd.name], G.no_tiling(g))
    out["attn_bwd"] = derive(kg, gpu_tiling(kg.key, grid=(("h", 1),), serial=(("s", 16),)), cta_tiling(kg.key, consumer_wgs=1),
                             relaxed=True)
    X, W = Tensor("X", ("m", "k")), Tensor("W", ("k", "n"))
    kg = KernelGraph("concat", {"m": 64, "k": 128, "n": 128}, ["m", "k", "n"],
                     {"X": BoundaryTensor("X", ("m", "k")), "W": BoundaryTensor("W", ("k", "n"))},
                     {"Y": rsum("k", X * Unary("exp", W))})
    out["concat_bpro"] = derive(kg, gpu_tiling(kg.key, grid=(("m", 32),), serial=(("n", 32),)), cta_tiling(kg.key, consumer_wgs=1),
                                relaxed=True)
    return out
