import sys, torch
from proto.ir_study.h100_anchor.native_baselines.gate import rel_error
from transformers import LlamaConfig, LlamaModel
torch.set_grad_enabled(False)
ex = torch.load(sys.argv[1], mmap=True, weights_only=True)
S = ex["seq"]
cfg = LlamaConfig.from_dict(ex["config"]); cfg._attn_implementation = "sdpa"
pos = torch.arange(S, device="cuda").unsqueeze(0)
def run(dtype):
    with torch.device("cuda"):
        m = LlamaModel(cfg).to(dtype).eval()
    m.layers[0].load_state_dict({k: v.to(torch.bfloat16).to(dtype) for k, v in ex["hf"].items()}, strict=True)
    x = ex["x"].reshape(1, S, -1).to(torch.bfloat16).to("cuda", dtype)
    cos, sin = m.rotary_emb(x.float(), pos)
    outs = {}
    L = m.layers[0]
    for name, mod in (("input_layernorm", L.input_layernorm), ("self_attn", L.self_attn), ("post_attention_layernorm", L.post_attention_layernorm), ("mlp", L.mlp), ("q_proj", L.self_attn.q_proj), ("o_proj_in", L.self_attn.o_proj), ("down_in", L.mlp.down_proj), ("gate", L.mlp.gate_proj), ("up", L.mlp.up_proj)):
        def hook(mod, inp, out, name=name):
            o = out[0] if isinstance(out, tuple) else out
            outs[name] = o.float().cpu()
            if name.endswith("_in"):
                outs[name + "put"] = inp[0].float().cpu()
        mod.register_forward_hook(hook)
    y = L(x, attention_mask=None, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=(cos.to(dtype), sin.to(dtype)))
    outs["X1"] = y.float().cpu()
    return outs
a = run(torch.float32); b = run(torch.bfloat16)
for k in a:
    print(f"{k:28s} bf16 vs fp32 {rel_error(b[k], a[k]):.3e}  norm {a[k].norm().item():.3e}  absmax {a[k].abs().max().item():.3e}")
