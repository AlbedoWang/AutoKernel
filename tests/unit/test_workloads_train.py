"""The GQA attention of a Llama-3-70B training layer, on both upstream front ends that trace one (the T1 plan's one
regression test, decision 3):
  hf     the llama_layer_train workload (workloads/llama_torch.build_layer_train: Hugging Face LlamaDecoderLayer, q / k /
         v projections apart, GQA by K / V repetition) at cases.CONFIGS' C8 widths
  titan  the llama_train workload at TorchTitan's 70B flavor, one layer (workloads/titan_train.build: the fused per-KV-head
         QKV projection, whose query slots the importer reads as a window -- an INNER query axis)
For every attention and attention_bwd op: the library roles of its query (runtime/dispatch.attention_roles) hold 64
heads (batch x head) of dimension 128, and its replicated whole-op price (price/leaf.op_time on the h100x8 tables: a
measured row, else the model) is at least its FLOP time at 64 heads under the causal mask at the machine's peak
(price/leaf.op_model's pair FLOPs: 2 (dqk + dv) forward, 6 dqk + 4 dv backward).  CPU; `titan` skips where TorchTitan is
not importable."""
import math

import pytest

from autokernel.mesh.ir import Tiling
from autokernel.price.leaf import op_time
from autokernel.price.machine import load
from autokernel.runtime.dispatch import attention_roles, library_op
from autokernel.workloads.registry import workload
from proto.ir_study.common.cases import CONFIGS

pytestmark = pytest.mark.slow

HEADS, DH = 64, 128
SEQ = CONFIGS["llama_layer_train"]["full"]["max_position_embeddings"]


def trace(front):
    if front == "hf":
        return workload(dict(kind="torch", model="llama_layer_train", L=1, batch=1, mesh=[8], ends={},
                             config=CONFIGS["llama_layer_train"]["full"]))[0]
    pytest.importorskip("torchtitan.models.llama3.flavors")
    return workload(dict(kind="torch", model="llama_train", flavor="70B", L=1, seq=SEQ, mesh=[8]))[0]


@pytest.mark.parametrize("front", ["hf", "titan"])
def test_70b_gqa_attention_sees_64_heads(front):
    g = trace(front)
    m, tab = load("h100x8")
    ops = [o for o in g.ops if o.kind in ("attention", "attention_bwd")]
    assert sorted(o.kind for o in ops) == ["attention", "attention_bwd"]
    size = lambda axes: math.prod(g.axes[a].size for a in axes)          # noqa: E731
    for o in ops:
        lop = library_op(g, o)
        _, batch, head, seq, inner = attention_roles(g, lop, lop.inputs[0])
        assert (size(batch) * size(head), size(inner)) == (HEADS, DH), (o.name, batch, head, inner)
        pair_flops = 6 * DH + 4 * DH if o.kind == "attention_bwd" else 2 * (DH + DH)
        bound = pair_flops * SEQ * SEQ / 2 * HEADS / m.gpu.compute["tc"]
        assert op_time(g, o, Tiling("mesh", o.name, ()), m, tab) >= bound, o.name
