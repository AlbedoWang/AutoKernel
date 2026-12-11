import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from torch import nn
from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
from autokernel.workloads import deepseek_torch
from autokernel.workloads.aten import _joint
from proto.ir_study.common.cases import _MLA
config = dict(deepseek_torch.CONFIG, max_position_embeddings=256); config.update(_MLA)
cfg = DeepseekV3Config(**dict(config, num_hidden_layers=1, first_k_dense_replace=1)); cfg._attn_implementation = "sdpa"
with torch.device("cpu"), torch.no_grad():
    model = DeepseekV3ForCausalLM(cfg).bfloat16()
class _Step(nn.Module):
    def __init__(self, lm): super().__init__(); self.lm = lm
    def forward(self, ids, labels): return self.lm(input_ids=ids, labels=labels, shift_labels=labels, use_cache=False).loss
ids = torch.zeros((1, 256), dtype=torch.int64)
ep = torch.export.export(_Step(model), (ids, ids.clone()), strict=False)
ep = _joint(ep, 0)
from torch.export.graph_signature import OutputKind
loss = {s.arg.name for s in ep.graph_signature.output_specs if s.kind == OutputKind.LOSS_OUTPUT}
seen, need = set(), [n for n in ep.graph.nodes if n.name in loss]
while need:
    n = need.pop()
    if n not in seen:
        seen.add(n); need += n.all_input_nodes
nodes = {n.name: n for n in ep.graph.nodes}
for name in ("new_empty_strided", "copy_2", "copy_3", "slice_scatter_2", "copy_4"):
    n = nodes[name]
    print(name, "phase:", "fwd" if n in seen else "bwd", "seq_nr:", n.meta.get("seq_nr"), "keys:", sorted(n.meta)[:12])
    print("   from_node:", [getattr(f, "name", f) for f in (n.meta.get("from_node") or [])][:4])
    print("   torch_fn:", n.meta.get("torch_fn"), "shape:", tuple(n.meta["val"].shape))
fwd_by_seq = {}
for n in ep.graph.nodes:
    if n in seen and n.meta.get("seq_nr") is not None: fwd_by_seq.setdefault(n.meta["seq_nr"], []).append(n)
s2 = nodes["copy_2"].meta.get("seq_nr")
for m in fwd_by_seq.get(s2, []):
    print("forward node with same seq_nr:", m.name, m.target, list((m.meta.get("nn_module_stack") or {}).values())[-1:])
    print("   fwd stack:", "\n".join((m.meta.get("stack_trace") or "").strip().splitlines()[-4:]))
