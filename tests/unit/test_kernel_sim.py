"""The numpy simulator executing a derived KernelPlan (tile loops, carried state, split merge,
pulled finalize factors, causal masks) matches the fp64 reference of the kernel graph."""

import numpy as np

from tests.helpers import kernel_graphs as G  # noqa: E402
from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.refeval import random_env, rel_err  # noqa: E402
from autokernel.kernel.sim import reference, simulate  # noqa: E402


def _kg(g):
    return lower(g, [o.name for o in g.ops], G.no_tiling(g))


def _env(kg, seed=0, stress=False):
    return random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes), seed, stress)


def _check(plan, kg, seed=0, stress=False, tol=1e-9):
    env = _env(kg, seed, stress)
    out = simulate(plan, env)
    ref = reference(kg, env)
    for name in ref:
        e = rel_err(out[name], ref[name])
        assert e <= tol, f"{name}: rel err {e:.2e} ({plan.describe()})"


def test_flash_attention_tiles_match_reference():
    kg = _kg(G.attention_graph(s=64, k=128, h=2, d=16))
    gpu = gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),))
    plan = derive(kg, gpu, cta_tiling(kg.key))
    _check(plan, kg)
    _check(plan, kg, seed=1, stress=True)        # large logits: online rescale must stay exact


def test_causal_attention_tiles_match_reference():
    kg = _kg(G.attention_graph(s=64, k=64, h=2, d=16, causal=True))
    gpu = gpu_tiling(kg.key, grid=(("s", 16), ("h", 1)), serial=(("k", 16),))
    plan = derive(kg, gpu, cta_tiling(kg.key))
    _check(plan, kg)


def test_split_kv_merge_matches_reference():
    kg = _kg(G.attention_graph(s=8, k=256, h=4, d=16))
    gpu = gpu_tiling(kg.key, grid=(("h", 1), ("k", 64)), serial=(("k", 16),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    assert plan.split == 4
    _check(plan, kg)
    _check(plan, kg, seed=2, stress=True)


def test_deferred_norm_gemm_matches_reference():
    kg = _kg(G.norm_gemm_graph(m=64, e=256, n=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("e", 64),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    _check(plan, kg)
    _check(plan, kg, seed=3, stress=True)


def test_gated_mlp_matches_reference():
    kg = _kg(G.gated_mlp_graph(m=64, e=256, f=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("f", 32)), serial=(("e", 64),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    _check(plan, kg)


def test_two_pass_kernel_matches_reference():
    from autokernel.kernel.expr import Tensor, Unary, rmax, rsum
    from autokernel.kernel.kir import BoundaryTensor, KernelGraph
    S = Tensor("S", ("m", "k"))
    V = Tensor("V", ("k", "n"))
    O = rsum("k", Unary("tanh", S - rmax("k", S)) * V)
    kg = KernelGraph("nd", {"m": 32, "k": 128, "n": 32}, ["m", "k", "n"],
                     {"S": BoundaryTensor("S", ("m", "k")), "V": BoundaryTensor("V", ("k", "n"))}, {"O": O})
    plan = derive(kg, gpu_tiling(kg.key, grid=(("m", 16), ("n", 16)), serial=(("k", 32),)), cta_tiling(kg.key, consumer_wgs=1))
    assert len(plan.stages) == 2
    _check(plan, kg)


def test_scaled_gemm_role_swap_matches_reference():
    kg = _kg(G.scaled_gemm_graph(m=64, k=128, n=64))
    plan = derive(kg, gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("k", 32),)), cta_tiling(kg.key, consumer_wgs=1))
    _check(plan, kg)


def test_plain_gemm_and_whole_axes():
    kg = _kg(G.gemm_graph(m=64, k=64, n=32))
    # whole contraction (no loop) and a looped one give the same result
    _check(derive(kg, gpu_tiling(kg.key, grid=(("m", 16), ("n", 16)), serial=()), cta_tiling(kg.key, consumer_wgs=1)), kg)
    _check(derive(kg, gpu_tiling(kg.key, grid=(("m", 16), ("n", 16)), serial=(("k", 16),)), cta_tiling(kg.key, consumer_wgs=1)), kg)
