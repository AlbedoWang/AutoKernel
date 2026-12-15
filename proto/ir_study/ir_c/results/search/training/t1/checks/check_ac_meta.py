"""T1 plan, CPU-only read-only PROBE: what torch.export (non-strict, as workloads/aten.trace calls it) and the joint
graph (aten._joint) keep of torch.utils.checkpoint(use_reentrant=False) around one HF Llama decoder layer (small
widths: the structure, not the size, is asked): higher-order ops, node meta tags (recompute / ac_graph_id), node
counts with and without the checkpoint, and the nodes the backward section repeats from the forward (same target)."""
import collections
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaModel

    from autokernel.workloads import llama_torch
    from autokernel.workloads.aten import _joint
    out = {}
    cfg = LlamaConfig(**dict(llama_torch.CONFIG, hidden_size=256, num_attention_heads=32, num_key_value_heads=8,
                             intermediate_size=512, max_position_embeddings=256, num_hidden_layers=1))
    cfg._attn_implementation = "sdpa"
    with torch.no_grad():
        model = LlamaModel(cfg).bfloat16()
        x = torch.empty((1, 256, 256), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.arange(256).unsqueeze(0))

    class _Train(nn.Module):
        def __init__(self, ac):
            super().__init__()
            self.inner, self.ac = llama_torch._Layer(model.layers[0], cfg), ac

        def forward(self, x, cos, sin, dy):
            y = torch.utils.checkpoint.checkpoint(self.inner, x, cos, sin, use_reentrant=False) if self.ac \
                else self.inner(x, cos, sin)
            return (y * dy).sum(dim=(0, 1, 2))

    for ac, strict in ((False, False), (True, False), (True, True)):
        xx = x.clone().normal_().requires_grad_(True)
        rec = {}
        try:
            ep = torch.export.export(_Train(ac), (xx, cos, sin, torch.ones_like(x)), strict=strict)
        except Exception as e:                  # noqa: BLE001 -- recorded
            rec["export_error"] = f"{type(e).__name__}: {str(e)[:1500]}"
            out[f"ac={ac},strict={strict}"] = rec
            continue
        rec["export_targets"] = dict(collections.Counter(str(n.target) for n in ep.graph.nodes
                                                         if n.op == "call_function" and "higher_order" in str(n.target)))
        rec["export_meta_tags"] = dict(collections.Counter(k for n in ep.graph.nodes for k in n.meta
                                                           if k in ("recompute", "ac_graph_id", "partitioner_tag")))
        rec["export_nodes"] = len(ep.graph.nodes)
        try:
            jp = _joint(ep, 0)
        except Exception as e:                  # noqa: BLE001 -- recorded
            rec["joint_error"] = f"{type(e).__name__}: {str(e)[:1500]}"
            out[f"ac={ac},strict={strict}"] = rec
            continue
        nodes = list(jp.graph.nodes)
        rec["joint_nodes"] = len(nodes)
        rec["joint_meta_tags"] = dict(collections.Counter(f"{k}={n.meta[k]}" for n in nodes for k in n.meta
                                                          if k in ("recompute", "ac_graph_id", "partitioner_tag")))
        rec["joint_targets_attention"] = [str(n.target) for n in nodes if "attention" in str(n.target)]
        rec["joint_mm_count"] = sum(1 for n in nodes if str(n.target) in ("aten.mm.default", "aten.bmm.default"))
        out[f"ac={ac},strict={strict}"] = rec
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
