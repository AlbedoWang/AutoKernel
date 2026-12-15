"""T1 plan, CPU-only read-only PROBE: the ops of the HF Llama one-layer training trace (check_train_roots.py's module:
(sum(X1 * dX1), X1.detach()), 70B widths) that read the seed dX1 or X1, with their phase / kind / fn: whether the
vector-Jacobian seed leaves any op besides the forward's loss product and sum."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaModel

    from autokernel.workloads import llama_torch
    from autokernel.workloads.aten import trace
    from check_hf_train import L70B
    seq = int(sys.argv[2])
    cfg = LlamaConfig(**dict(llama_torch.CONFIG, max_position_embeddings=seq, num_hidden_layers=1, **L70B))
    cfg._attn_implementation = "sdpa"
    with torch.device("cpu"), torch.no_grad():
        model = LlamaModel(cfg).bfloat16()
        x = torch.empty((1, seq, cfg.hidden_size), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.arange(seq).unsqueeze(0))

    class _Train(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = llama_torch._Layer(model.layers[0], cfg)

        def forward(self, x, cos, sin, dy):
            y = self.inner(x, cos, sin)
            return (y * dy).sum(dim=(0, 1, 2)), y.detach()
    x = x.normal_().requires_grad_(True)
    g = trace(_Train(), (x, cos, sin, torch.empty_like(x).detach()), names={0: ("b", "s", "e"), 3: ("b", "s", "e")},
              input_names={0: "X0", 1: "cos", 2: "sin", 3: "dX1"}, output_names={0: "loss", 1: "X1", 11: "dX0"},
              mesh=(("u", 8),), preserve_float_casts=True, name="llama_layer_train_probe", joint_loss=0)
    rows = [dict(op=o.name, phase=o.phase, kind=o.kind, fn=o.spec.get("fn"), inputs=list(o.inputs),
                 outputs=list(o.outputs)) for o in g.ops if {"dX1", "X1"} & set(o.inputs)]
    first_bwd = [dict(op=o.name, kind=o.kind, fn=o.spec.get("fn"), inputs=list(o.inputs), outputs=list(o.outputs))
                 for o in g.ops if o.phase == "bwd"][:4]
    rec = dict(readers_of_seed_or_X1=rows, first_bwd_ops=first_bwd)
    json.dump(rec, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
