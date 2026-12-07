"""The DeepSeek-V3 layer workloads and numerics v2 (workloads/registry.py, workloads/deepseek_torch.py,
mesh/semantics.py): the HF DeepseekV3 layer 0 traced alone, a prefill and a fixed-position decode step, at the
DeepSeek-V3 dimensions and at a small config (the same structure at reduced widths, 16 heads: divisible by the 8-GPU
mesh).
  W1  both trace through the registry ("ends": {}) under numerics v2 by default, with their I/O contracts
  W2  the decode step's attention has an expression: its constant mask (every key at or before the query) is dropped
  W3  numerics v2: no op expression holds a Cast; the v1 trace of the same layer differs only in its float copies,
      whose Casts are the identity under v2; the inputs and outputs keep their dtypes
  W4  v1 graphs are unchanged: Graph.key of the Llama layer and decode step as on the base commit 005890e
  W5  the DeepSeek-V3 models are traced one layer alone only
  W6  tools/check_ops' task reference: under v1 rounded to the declared dtypes, under v2 not (fp64 operands); the
      declared bf16 program of the small prefill layer is within V2_TOL of the v2 reference
CPU; transformers' DeepseekV3 (HF 5.22)."""
import pytest
import torch

from autokernel.kernel.expr import Cast, struct_key, walk
from autokernel.mesh.ir import Unsupported
from autokernel.workloads.registry import model_workload, workload

SMALL = dict(hidden_size=256, num_attention_heads=16, num_key_value_heads=16, q_lora_rank=64, kv_lora_rank=32,
             qk_rope_head_dim=16, qk_nope_head_dim=32, v_head_dim=32, intermediate_size=512, max_position_embeddings=64)
MODELS = ("deepseek_v3_prefill", "deepseek_v3_decode")
# Graph.key of the v1 Llama graphs at the base commit 005890e (before numerics v2 and the importer's mask rule)
LLAMA_V1 = {"prefill_layer": (dict(kind="torch", model="llama_prefill", L=1, batch=1, mesh=[8], ends={},
                                    config=dict(max_position_embeddings=4096)), "6a2e14214fd4"),
            "decode_L2": (dict(model_workload("llama_decode", 8), L=2), "9088bf1acab4")}


def layer(model, size, numerics_version=None):
    d = dict(kind="torch", model=model, L=1, mesh=[8], ends={}, config=SMALL if size == "small" else None)
    return workload(d, numerics_version=numerics_version)


@pytest.fixture(scope="module", params=[(m, s) for m in MODELS for s in ("small", "full")], ids="-".join)
def traced(request):
    return request.param, layer(*request.param)


def casts(g):
    return [op.name for op in g.ops if any(isinstance(n, Cast) for n in walk(op.roots.values()))]


def test_layers_trace_under_v2_with_their_io_contracts(traced):
    """W1: prefill -- every input and output holding the sequence axis block-sharded over it; decode -- every input and
    output (the hidden state, the latent cache before and after the step) replicated"""
    (model, _), (g, kw) = traced
    assert g.numerics_version == 2
    decode = model == "deepseek_v3_decode"
    assert g.inputs == (["X0", "cos", "sin", "Kcbefore_0", "Vcbefore_0"] if decode else ["X0", "cos", "sin"])
    assert g.outputs == (["X1", "Kc_0", "Vc_0"] if decode else ["X1"])
    layouts = {**kw["input_layouts"], **kw["output_layouts"]}
    assert set(layouts) == set(g.inputs) | set(g.outputs)
    assert {str(lay) for lay in layouts.values()} == ({"u:R"} if decode else {"u:S(s)"})


def test_attention_keeps_its_expression(traced):
    """W2 (the prefill's: causal)"""
    (model, _), (g, _) = traced
    attention, = (op for op in g.ops if op.kind == "attention")
    assert not attention.spec.get("position_mask")
    assert set(attention.roots) == set(attention.outputs)
    assert attention.spec["causal"] == (model == "deepseek_v3_prefill")


def test_v2_copies_are_storage_formats(traced):
    """W3"""
    (model, size), (g2, _) = traced
    assert casts(g2) == []
    if size == "full":
        return
    g1, _ = layer(model, size, numerics_version=1)
    assert g1.numerics_version == 1
    assert [(t, x.axes, x.dtype) for t, x in g1.tensors.items()] == [
        (t, x.axes, x.dtype) for t, x in g2.tensors.items()]
    assert (g1.inputs, g1.outputs) == (g2.inputs, g2.outputs)
    assert {g1.tensors[t].dtype for t in g1.inputs + g1.outputs} == {"bf16"}
    rounded = casts(g1)
    assert rounded
    for o1, o2 in zip(g1.ops, g2.ops, strict=True):
        assert (o1.name, o1.kind, o1.inputs, o1.outputs) == (o2.name, o2.kind, o2.inputs, o2.outputs)
        if o1.name in rounded:
            assert o1.spec["fn"] == "copy"
            (out, root), = o1.roots.items()
            assert isinstance(root, Cast) and root.dst_dtype != root.src_dtype
            assert struct_key(o2.roots[out]) == struct_key(root.x)
        else:
            assert {t: struct_key(r) for t, r in o1.roots.items()} == {t: struct_key(r) for t, r in o2.roots.items()}


@pytest.mark.parametrize("name", LLAMA_V1)
def test_v1_llama_graphs_are_unchanged(name):
    """W4"""
    d, key = LLAMA_V1[name]
    g, _ = workload(d)
    assert g.numerics_version == 1
    assert g.key() == key


@pytest.mark.parametrize("model", MODELS)
def test_deepseek_is_one_layer_only(model):
    """W5: "ends" absent, a head, a tail or both; and the whole-model entry (tools/solve)"""
    for ends in (None, dict(head=True), dict(tail=True), dict(head=True, tail=True)):
        d = dict(kind="torch", model=model, L=1, mesh=[8], config=SMALL, **({} if ends is None else dict(ends=ends)))
        with pytest.raises(Unsupported, match="one layer traced alone only"):
            workload(d)
    with pytest.raises(Unsupported, match="one layer traced alone only"):
        model_workload(model, 8)


def test_check_ops_reference_by_numerics_version():
    """W6: every op of the small prefill layer chained through check_ops._reference_op on the CPU (as check_ops chains
    a task's ops, lib._REF set), from the same values drawn as runtime/harness._init_value draws them (parameters scaled
    by their fan-in), stored at their declared dtypes; v2 upcasts them to fp64 as check_ops does"""
    from autokernel.runtime import lib
    from autokernel.runtime.expression import TORCH_DT
    from autokernel.tools.check_ops import V2_TOL, _reference_op, _rel

    out = {}
    for version in (1, 2):
        g, _ = layer("deepseek_v3_prefill", "small", numerics_version=version)
        gen = torch.Generator().manual_seed(0)
        env = {}
        for t in (*g.inputs, *g.params):
            shape = tuple(g.axes[a].size for a in g.tensors[t].axes)
            x = g.meta["torch"]["consts"].get(t)
            if x is None:
                x = torch.randn(shape, generator=gen) / ((shape[0] if len(shape) > 1 and t in g.params else 1) ** 0.5)
            env[t] = x.reshape(shape).to(TORCH_DT[g.tensors[t].dtype])
            if version == 2 and env[t].is_floating_point():
                env[t] = env[t].double()
        lib._REF[0] = True
        try:
            for op in g.ops:
                part = _reference_op(g, op, {i: env[i] for i in op.inputs})
                if version == 1:
                    assert {t: v.dtype for t, v in part.items()} == {t: TORCH_DT[g.tensors[t].dtype] for t in part}
                else:
                    assert all(v.dtype in (torch.float32, torch.float64) for v in part.values())
                env.update(part)
        finally:
            lib._REF[0] = False
        out[version] = env["X1"]
    assert out[2].dtype == torch.float64
    assert 0 < _rel(out[1], out[2]) < V2_TOL
