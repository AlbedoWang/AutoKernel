"""PLAN_redesign P0 regressions on existing workload graphs and recorded prices."""
import json
from pathlib import Path

from autokernel.kernel.api import PriceStore


def test_general_family_survives_price_store_roundtrip(tmp_path):
    source = Path(__file__).resolve().parents[2] / "autokernel/data/prices/h100x8.jsonl"
    row = next(r for r in map(json.loads, source.read_text().splitlines())
               if isinstance(r.get("family"), list) and r["family"][:1] == ["general"] and r["status"] == "OK")
    family = "general:" + "".join(row["family"][1:])
    store = PriceStore(str(tmp_path / "prices.jsonl"))
    store.record_measurement(row["key"], family, row["pred"], row["meas"], detail=row["detail"])
    loaded = PriceStore(store.path)
    assert loaded.ratio(family) == store.ratio(family)
    assert loaded.ratio(family)[1] == 1
    # Existing plans and measurement files used a JSON list of individual hash characters.
    loaded.rows = [row]
    loaded.note_pred(row["key"], row["pred"])
    assert loaded.ratio(family) == store.ratio(family)


# ---- Appendix B2 / B4 on the CPU (the CUDA counterparts are tests/gpu/test_redesign_p0.py)
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from autokernel.kernel.expr import Const, axes_of  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.refeval import equivalent, input_tensors, result  # noqa: E402
from autokernel.mesh.sim import reference  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402
from tests.helpers import kernel_graphs as G  # noqa: E402


@pytest.mark.parametrize("ops", [("q_0", "k_0", "v_0", "attn_0"),
                                  ("norm1_0", "q_0", "k_0", "v_0", "attn_0")])
def test_fused_attention_renames_internal_operands(ops):
    """B2: a window-internal operand read under a per-op axis rename (W1 dims of test_mesh_layout)"""
    g = build(L=1, M=16, e=16, h=4, d=4, f=32, mesh=(("u", 1),))
    rng = np.random.default_rng(0)
    values = {t: rng.standard_normal(tuple(g.axes[a].size for a in g.tensors[t].axes))
              for t in set(g.inputs) | g.params.keys()}
    ref = reference(g, values)
    kg = lower(g, list(ops), G.no_tiling(g))
    for name, root in kg.roots.items():
        actual = result(root, ref, kg.order, sizes=kg.axes)
        order = [a for a in kg.order if a in axes_of(root)]
        actual = actual.transpose([order.index(a) for a in g.tensors[name].axes])
        np.testing.assert_allclose(actual, ref[name], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("fn", ["embed", "pick"])
def test_index_equivalence_cannot_accept_zero(fn):
    """B4: integer leaves get integer values, so an index comparison is not vacuously zero"""
    from tests.unit.test_head_tail import _graph
    g = _graph(train=fn == "pick")
    op = next(o for o in g.ops if o.spec.get("fn") == fn)
    kg = lower(g, [op.name], G.no_tiling(g))
    zeros = {name: Const(0) for name in kg.roots}
    assert not equivalent(kg.roots, zeros, input_tensors(kg.roots), kg.axes, kg.order)[0]


def test_stress_check_does_not_depend_on_tensor_names():
    """B4: the fp32 stress inputs are chosen by structure (logit operands), not by tensor-name prefix"""
    from autokernel.kernel.expr import Tensor, exp, inv, rmax, rsum
    g = G.attention_graph(s=8, k=8, h=2, d=4)
    kg = lower(g, ["attn"], G.no_tiling(g))
    q, k, v = Tensor("left", ("s", "h", "d")), Tensor("right", ("k", "h", "d")), Tensor("value", ("k", "h", "d"))
    score = rsum("d", q * k) * 0.5
    shifted, plain = exp(score - rmax("k", score)), exp(score)
    stable = {"O": rsum("k", shifted * v) * inv(rsum("k", shifted))}
    unstable = {"O": rsum("k", plain * v) * inv(rsum("k", plain))}
    ok64, ok32, _ = equivalent(stable, unstable, input_tensors(stable), kg.axes, kg.order)
    assert ok64 and not ok32
