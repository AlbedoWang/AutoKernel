"""The golden kernel points are *derived* from gpu/cta tilings (flash attention, split-KV
decode, deferred rmsnorm->GEMM, gated MLP), and every legality rule rejects a crafted violation."""

import pytest

from tests.helpers import kernel_graphs as G  # noqa: E402
from autokernel.mesh.ir import Illegal  # noqa: E402
from autokernel.kernel.kir import WHOLE_CAP, cta_tiling, derive, gpu_tiling, library_leaf  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402


def _kg(g):
    return lower(g, [o.name for o in g.ops], G.no_tiling(g))


def test_flash_attention_is_derived():
    kg = _kg(G.attention_graph(s=64, k=128, h=2, d=16))
    gpu = gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),))
    plan = derive(kg, gpu, cta_tiling(kg.key))
    # the score's contraction is its own kernel axis (lower_ops: a bound use of d is renamed _fold_<i>)
    folds = {a for a in plan.roles if a.startswith("_fold")}
    assert len(folds) == 1 and plan.roles[folds.pop()] == "whole"
    assert {a: r for a, r in plan.roles.items() if not a.startswith("_fold")} == \
        {"s": "grid", "h": "grid", "k": "serial", "d": "whole"}
    assert len(plan.stages) == 1 and plan.stages[0].axis == "k"
    kinds = plan.stages[0].contract.kinds
    assert sorted(kinds) == ["coupled", "coupled", "max"], kinds       # m, l, acc carried online
    assert plan.residency["Q"].kind == "smem"                          # resident across the k loop
    assert plan.residency["K"].kind == "streamed" and plan.residency["V"].kind == "streamed"
    assert plan.split == 1 and plan.merge is None
    assert plan.state_bytes > 0


def test_split_kv_decode_is_derived():
    kg = _kg(G.attention_graph(s=8, k=256, h=4, d=16))
    gpu = gpu_tiling(kg.key, grid=(("h", 1), ("k", 64)), serial=(("k", 16),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    assert plan.roles["k"] == "split" and plan.split == 4 and plan.split_axis == "k"
    assert plan.merge is not None and sorted(plan.merge.contract.kinds) == ["coupled", "coupled", "max"]
    assert "partial_ws" in plan.hooks and plan.ws_bytes > 0


def test_deferred_norm_gemm_is_derived():
    kg = _kg(G.norm_gemm_graph(m=64, e=256, n=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("e", 64),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    kinds = plan.stages[0].contract.kinds
    assert "sum" in kinds and "sum+pulled" in kinds, kinds          # sumsq carried; rsqrt pulled to the epilogue
    assert any(e[0] == "pulled" for e in plan.epilogue)
    assert plan.prologue, "x*g prologue on the A side"
    assert plan.residency["X"].kind == "streamed" and plan.residency["W"].kind == "streamed"


def test_gated_mlp_shared_input():
    kg = _kg(G.gated_mlp_graph(m=64, e=256, f=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("f", 32)), serial=(("e", 64),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    assert sorted(plan.stages[0].contract.kinds) == ["sum", "sum"]      # two accumulators over one X stream
    assert plan.residency["X"].kind == "streamed"


def test_up_act_down_fusion_survives_only_by_size():
    """fusing the down projection: e is reduced (up/gate) and an output axis (down) -> e whole, f looped,
    the up/gate reductions nest inside the f loop.  Legal at a small hidden size, rejected at a real one by
    the smem budget (X held whole along e), never by a template."""
    small = _kg(G.gated_mlp_graph(m=64, e=128, f=128, with_down=True))
    plan = derive(small, gpu_tiling(small.key, grid=(("m", 32),), serial=(("f", 32),)), cta_tiling(small.key, consumer_wgs=1))
    assert plan.roles["e"] == "whole" and plan.roles["f"] == "serial"
    assert plan.stages[0].axis == "f" and plan.stages[0].inner == []            # up/gate over e are whole (in-block)
    big = _kg(G.gated_mlp_graph(m=64, e=4096, f=1024, with_down=True))
    with pytest.raises(Illegal, match="smem"):
        derive(big, gpu_tiling(big.key, grid=(("m", 32),), serial=(("f", 64),)), cta_tiling(big.key, consumer_wgs=1))
    # the output e and the up/gate contraction over e are separate kernel axes: a grid over the output e is legal
    # (each block recomputes up/gate over the whole contraction)
    plan = derive(small, gpu_tiling(small.key, grid=(("m", 32), ("e", 64)), serial=(("f", 32),)), cta_tiling(small.key, consumer_wgs=1))
    assert plan.roles["e"] == "grid" and any(a.startswith("_fold") and r == "whole" for a, r in plan.roles.items())


def test_one_sided_prologue_goes_to_the_register_operand():
    """a per-column scale on the weight side: the roles swap (A = W*S computed in registers, B = X)"""
    kg = _kg(G.scaled_gemm_graph(m=64, k=128, n=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("k", 32),))
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    assert list(plan.prologue) == ["W"]


def test_contraction_invariant_factor_is_an_epilogue_scale():
    kg = _kg(G.scaled_gemm_graph(m=64, k=128, n=64, per_column=True))
    plan = derive(kg, gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("k", 32),)), cta_tiling(kg.key, consumer_wgs=1))
    assert not plan.prologue
    assert [e[0] for e in plan.epilogue] == ["scale"]


def test_both_sided_prologue_rejected_unless_frozen():
    kg = _kg(G.both_sides_scaled_gemm_graph(m=64, k=128, n=64))
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("k", 32),))
    with pytest.raises(Illegal, match="B side"):
        derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    # frozen weights: W*S is folded at parameter time, so only X*T remains a (register) prologue
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1), frozen_params=("W", "S"))
    assert len(plan.prologue) == 2


def test_two_pass_structure_is_derived_when_one_pass_is_not():
    from autokernel.kernel.contract import Stage
    from autokernel.kernel.expr import Tensor, Unary, rmax, rsum
    from autokernel.kernel.kir import BoundaryTensor, KernelGraph
    S = Tensor("S", ("m", "k"))
    V = Tensor("V", ("k", "n"))
    M = rmax("k", S)
    O = rsum("k", Unary("tanh", S - M) * V)                # tanh is not a homomorphism: no online rescale
    kg = KernelGraph("nd", {"m": 32, "k": 128, "n": 32}, ["m", "k", "n"],
                     {"S": BoundaryTensor("S", ("m", "k")), "V": BoundaryTensor("V", ("k", "n"))}, {"O": O})
    gpu = gpu_tiling(kg.key, grid=(("m", 32), ("n", 32)), serial=(("k", 32),))
    # forcing one loop over k (max and sum folded together) is not derivable
    with pytest.raises(Illegal, match="non-separably"):
        derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1), stages=[Stage("k", [M, O])])
    # the derivation finds the two-pass structure itself: a max loop, then a sum loop with M known
    plan = derive(kg, gpu, cta_tiling(kg.key, consumer_wgs=1))
    assert [s.axis for s in plan.stages] == ["k", "k"]
    assert [s.contract.kinds for s in plan.stages] == [("max",), ("sum",)]


def test_library_leaf_detection():
    assert library_leaf(_kg(G.gemm_graph())) == "cublas_gemm"
    assert library_leaf(_kg(G.attention_graph())) == "sdpa"
    assert library_leaf(_kg(G.norm_gemm_graph())) is None


def _attn():
    return _kg(G.attention_graph(s=64, k=128, h=2, d=16))


def test_attention_output_dim_split_keeps_the_score_contraction_whole():
    """the head dim as the output's axis may be split across blocks; the q.k contraction (its own axis) stays whole"""
    kg = _attn()
    plan = derive(kg, gpu_tiling(kg.key, grid=(("s", 32), ("d", 8)), serial=(("k", 32),)), cta_tiling(kg.key, consumer_wgs=1))
    assert plan.roles["d"] == "grid"
    assert all(r == "whole" for a, r in plan.roles.items() if a.startswith("_fold"))


# (case, build -> (kg, gpu, cta, hooks), the Illegal message the right rule produces)
LEGALITY = {
    # L1 roles
    "unknown_axis": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("zz", 1),), serial=(("k", 32),)), None, ()), "not an axis"),
    "unit_twice": (lambda kg: (kg, __import__("autokernel.kernel.kir", fromlist=["kir"]).KTiling("gpu", kg.key, (__import__("autokernel.kernel.kir", fromlist=["kir"]).TileMap("bx", "s", 32), __import__("autokernel.kernel.kir", fromlist=["kir"]).TileMap("bx", "h", 1)),
                                                               (("k", 32),), (("order", "natural"), ("stages", 3))), None, ()), "mapped twice"),
    "tile_not_dividing": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 48), ("h", 1)), serial=(("k", 32),)), None, ()), "does not divide"),
    "serial_over_spatial": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("h", 1),), serial=(("s", 32),)), None, ()), "reduction axis"),
    "whole_over_cap": (lambda kg: (_kg(G.attention_graph(s=8, k=WHOLE_CAP * 2, h=1, d=16)), None, None, ()), "whole extent"),
    # L3 split
    "two_splits": (lambda kg: (_kg(G.out_proj_graph(s=64, h=4, d=64, e=64)), "two_splits", None, ()), "at most one split"),
    "split_single_part": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("h", 1), ("k", 128)), serial=(("k", 16),)), None, ()), ">= 2 parts"),
    "split_part_one_serial_tile": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("h", 1), ("k", 32)), serial=(("k", 32),)), None, ()), ">= 2 serial tiles"),
    "push_with_split": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("h", 1), ("k", 64)), serial=(("k", 16),), persistent=True), None, ("push_owner",)), "push_owner x partial_ws"),
    "partial_ws_without_split": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),)), None, ("partial_ws",)), "without a split"),
    # L5 / cta
    "cta_tile_32": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 64), ("h", 1)), serial=(("k", 32),)), cta_tiling(kg.key, axis="s", tile=32), ()), "64 rows per warpgroup"),
    "cta_splits_non_grid_axis": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 64), ("h", 1)), serial=(("k", 32),)), cta_tiling(kg.key, axis="d", tile=64), ()), "must split a grid axis"),
    # L6 hooks
    "wait_without_persistent": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),), order="rotated"), None, ("staged_wait",)), "persistent"),
    "staged_wait_natural_order": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),), persistent=True), None, ("staged_wait",)), "rotated"),
    "unknown_hook": (lambda kg: (kg, gpu_tiling(kg.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),)), None, ("teleport",)), "unknown hook"),
    # residency budget
    "smem_over_budget": (lambda kg: (_kg(G.attention_graph(s=4096, k=4096, h=1, d=128)), "big_stage", None, ()), "smem"),
}


@pytest.mark.parametrize("case", sorted(LEGALITY))
def test_legality_rejections(case):
    build, msg = LEGALITY[case]
    kg, gpu, cta, hooks = build(_attn())
    if gpu is None:
        gpu = gpu_tiling(kg.key, grid=(("h", 1),), serial=())
    elif gpu == "two_splits":
        gpu = gpu_tiling(kg.key, grid=(("s", 64), ("h", 2), ("d", 32)), serial=())
    elif gpu == "big_stage":
        gpu = gpu_tiling(kg.key, grid=(("s", 4096), ("h", 1)), serial=(("k", 1024),), stages=4)
    cta = cta or cta_tiling(kg.key, consumer_wgs=1)
    with pytest.raises(Illegal, match=msg):
        derive(kg, gpu, cta, hooks=hooks)
