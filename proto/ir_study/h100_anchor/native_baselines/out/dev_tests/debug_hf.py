import sys, torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from proto.ir_study.h100_anchor.native_baselines.gate import rel_error
from proto.ir_study.h100_anchor.native_baselines.ulysses import build
torch.set_grad_enabled(False)
ex = torch.load(sys.argv[1], mmap=True, weights_only=True)
S = ex["seq"]
cfg, layer, rotary = build(ex, "sdpa")
x = ex["x"].to("cuda", torch.bfloat16).reshape(1, S, -1)
pos = torch.arange(S, device="cuda").unsqueeze(0)
cos, sin = rotary(x, pos)
ref = ex["ref"]
print("x vs ref (residual-only error):", rel_error(x.reshape(S, -1).cpu(), ref))
for name, ctx in (("default", None), ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)):
    with torch.inference_mode(), (sdpa_kernel([ctx]) if ctx else torch.autograd.grad_mode.no_grad()):
        y = layer(x, attention_mask=None, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=(cos, sin))
    print(name, "HF bf16 1 GPU eager vs ref:", rel_error(y.reshape(S, -1).cpu(), ref))
# fp32 cos/sin into the bf16 layer
cos32, sin32 = rotary(x.float(), pos)
with torch.inference_mode():
    y = layer(x, attention_mask=None, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=(cos32.bfloat16(), sin32.bfloat16()))
print("bf16-cast fp32 tables:", rel_error(y.reshape(S, -1).cpu(), ref))
print("cos bf16 vs fp32 tables", rel_error(cos.float(), cos32))
