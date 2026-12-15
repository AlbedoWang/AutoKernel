"""T1 plan, CPU-only read-only PROBE of the proposed training Case roots on the HF Llama-3-70B one-layer training
trace (check_hf_train.py's build, no checkpoint), the module returning (sum(X1 * dX1), X1.detach()): the traced graph's
outputs, and the ops upstream of three root choices (common/cases._upstream's walk over the traced graph):
  user     (dX0, dW_*)            -- the coordinator's wording
  plan     (X1, dX0, dW_*)        -- the plan's proposal (X1: what the next layer reads)
  loss     (loss)                 -- what cases.case's "whole" takes today (g.outputs)
dW_* = the gradient input of every opt op.  Reports per root choice the op counts by phase and the forward ops left
out of it."""
import collections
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
    from autokernel.workloads.aten import _joint, trace
    from check_hf_train import L70B
    from proto.ir_study.common.cases import _classes, _upstream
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
            return (y * dy).sum(dim=(0, 1, 2)), y.detach()      # (AOTAutograd: a non-loss output is detached)
    x = x.normal_().requires_grad_(True)
    mod, args = _Train(), (x, cos, sin, torch.empty_like(x).detach())
    specs = _joint(torch.export.export(mod, args, strict=False), 0).graph_signature.output_specs
    kinds = [str(s.kind).split(".")[-1] for s in specs]
    names = {0: "loss", 1: "X1", kinds.index("GRADIENT_TO_USER_INPUT"): "dX0"}
    g = trace(mod, args, names={0: ("b", "s", "e"), 3: ("b", "s", "e")},
              input_names={0: "X0", 1: "cos", 2: "sin", 3: "dX1"}, output_names=names,
              mesh=(("u", 8),), preserve_float_casts=True, name="llama_layer_train_probe", joint_loss=0)
    _, producers = _classes(g)
    grads = [o.inputs[1] for o in g.ops if o.phase == "opt"]
    rec = dict(output_specs=kinds, outputs={t: [list(g.tensors[t].axes), g.tensors[t].role] for t in g.outputs},
               grads=grads, ops_by_phase=dict(collections.Counter(o.phase for o in g.ops)), roots={})
    fwd = {o.name for o in g.ops if o.phase == "fwd"}
    for label, roots in (("user", ["dX0", *grads]), ("plan", ["X1", "dX0", *grads]), ("loss", ["loss"])):
        ops = set().union(*(_upstream(g, producers, t)[0] for t in roots))
        rec["roots"][label] = dict(by_phase=dict(collections.Counter(g.op_by_name(n).phase for n in ops)),
                                   fwd_left_out=sorted((n, g.op_by_name(n).kind, g.op_by_name(n).spec.get("fn"),
                                                        list(g.op_by_name(n).outputs)) for n in fwd - ops))
    json.dump(rec, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
