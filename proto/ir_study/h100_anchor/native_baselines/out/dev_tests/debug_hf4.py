import sys, torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from proto.ir_study.h100_anchor.native_baselines.gate import rel_error
from transformers import LlamaConfig, LlamaModel
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
torch.set_grad_enabled(False)
ex = torch.load(sys.argv[1], mmap=True, weights_only=True)
S = ex["seq"]
cfg = LlamaConfig.from_dict(ex["config"]); cfg._attn_implementation = "sdpa"
pos = torch.arange(S, device="cuda").unsqueeze(0)
with torch.device("cuda"):
    m = LlamaModel(cfg).float().eval()
L = m.layers[0]
L.load_state_dict({k: v.to(torch.bfloat16).float() for k, v in ex["hf"].items()}, strict=True)
x = ex["x"].reshape(1, S, -1).to(torch.bfloat16).float().cuda()
cos, sin = m.rotary_emb(x, pos)
h = L.input_layernorm(x)
A = L.self_attn
q = A.q_proj(h).view(1, S, -1, 128).transpose(1, 2)
k = A.k_proj(h).view(1, S, -1, 128).transpose(1, 2)
v = A.v_proj(h).view(1, S, -1, 128).transpose(1, 2)
q, k = apply_rotary_pos_emb(q, k, cos, sin)
print("q rms", q.pow(2).mean().sqrt().item(), "k rms", k.pow(2).mean().sqrt().item(), "v rms", v.pow(2).mean().sqrt().item())
logits = (q[0, :4] @ k[0, :1].transpose(-1, -2)) * 128 ** -0.5
print("logit std", logits.std().item(), "max", logits.max().item())
o32 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
    with sdpa_kernel([be]):
        try:
            o = F.scaled_dot_product_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=True, enable_gqa=True)
            print(name, "bf16 SDPA vs fp32 SDPA (same q,k,v)", rel_error(o, o32))
        except Exception as e:
            print(name, "fail", str(e)[:100])
# fp32 SDPA on bf16-rounded q,k,v
o = F.scaled_dot_product_attention(q.bfloat16().float(), k.bfloat16().float(), v.bfloat16().float(), is_causal=True, enable_gqa=True)
print("fp32 SDPA on rounded q,k,v vs fp32:", rel_error(o, o32))
