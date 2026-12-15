"""T1 plan, CPU-only read-only PROBE: what "attention_bwd takes no digit on its query / key axes (op.spec query_axis /
key_axis)" removes from IR C's Stage-1 spatial space of the attention_bwd op of the HF Llama-3-70B one-layer training
trace (check_hf_train.py's trace, no checkpoint).  Per mesh of cases.MESHES: the spatial digit tuples of
ir_c/space.spatials over space.splittable(op) x ir_c/spatial.zigzags, each member family passing ir.check_family
(spatial.macro_digits' rule for a single-op MacroOp), with and without the two axes; and the per-output contractions."""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def trace70b(seq):
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaModel

    from autokernel.workloads import llama_torch
    from autokernel.workloads.aten import trace
    from check_hf_train import L70B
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
            return (self.inner(x, cos, sin) * dy).sum(dim=(0, 1, 2))
    x = x.normal_().requires_grad_(True)
    return trace(_Train(), (x, cos, sin, torch.empty_like(x).detach()), names={0: ("b", "s", "e"), 3: ("b", "s", "e")},
                 input_names={0: "X0", 1: "cos", 2: "sin", 3: "dX1"}, output_names={0: "loss", 10: "dX0"},
                 mesh=(("u", 8),), preserve_float_casts=True, name="llama_layer_train_probe", joint_loss=0)


def main():
    from autokernel.mesh.ir import Illegal
    from proto.ir_study.common.cases import MESHES
    from proto.ir_study.ir_c.ir import Family, check_family
    from proto.ir_study.ir_c.space import spatials, splittable
    from proto.ir_study.ir_c.spatial import zigzags
    g = trace70b(int(sys.argv[2]))
    op = next(o for o in g.ops if o.kind == "attention_bwd")
    seq = (op.spec["query_axis"], op.spec["key_axis"])
    X = splittable(g, op)
    rec = dict(op=op.name, splittable=X, sizes={a: g.axes[a].size for a in X}, seq_axes=seq,
               out_contract={t: list(op.out_contract(t)) for t in op.outputs}, meshes={})
    for mesh in MESHES:
        row = {}
        for label, axes in (("with_seq", X), ("without_seq", [a for a in X if a not in seq])):
            kept = []
            for sp in spatials(g, list(axes), mesh):
                for digits in zigzags(g, sp):
                    try:
                        check_family(g, dict(mesh), Family(op.name, digits))
                    except Illegal:
                        continue
                    kept.append(tuple((d.axis, d.n, d.role, d.zigzag) for d in digits))
            row[label] = len(kept)
            if label == "without_seq":
                row["kept_examples"] = kept[:12]
        row["removed"] = row["with_seq"] - row["without_seq"]
        rec["meshes"]["x".join(str(n) for _, n in mesh)] = row
    json.dump(rec, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
