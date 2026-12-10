import sys, torch
from proto.ir_study.h100_anchor.native_baselines.gate import rel_error
from transformers import LlamaConfig, LlamaModel
torch.set_grad_enabled(False)
ex = torch.load(sys.argv[1], mmap=True, weights_only=True)
S = ex["seq"]
cfg = LlamaConfig.from_dict(ex["config"]); cfg._attn_implementation = "sdpa"
ref = ex["ref"]
pos = torch.arange(S, device="cuda").unsqueeze(0)
def run(dtype, round_inputs):
    with torch.device("cuda"):
        m = LlamaModel(cfg).to(dtype).eval()
    sd = {k: (v.to(torch.bfloat16) if round_inputs else v).to(dtype) for k, v in ex["hf"].items()}
    m.layers[0].load_state_dict(sd, strict=True)
    x = ex["x"].reshape(1, S, -1)
    x = (x.to(torch.bfloat16) if round_inputs else x).to("cuda", dtype)
    cos, sin = m.rotary_emb(x.float(), pos)
    y = m.layers[0](x, attention_mask=None, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=(cos.to(dtype), sin.to(dtype)))
    return y.reshape(S, -1).float().cpu()
y32 = run(torch.float32, False); print("fp32 unrounded:", rel_error(y32, ref))
y32r = run(torch.float32, True); print("fp32 compute, bf16-rounded weights+x:", rel_error(y32r, ref))
y16 = run(torch.bfloat16, True); print("bf16:", rel_error(y16, ref), "vs fp32-rounded:", rel_error(y16, y32r))
print("dtype of x in export", ex["x"].dtype, "weights", {k: v.dtype for k, v in list(ex["hf"].items())[:2]}, "ref", ref.dtype)
