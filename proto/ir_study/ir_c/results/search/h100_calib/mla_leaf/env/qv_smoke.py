# smoke test of the FA3 build (not the D6 validation): the hdim 64 / dv 512 qv kernel runs, MQA + causal, vs an fp32
# reference of S = scale (q.k + qv.v), O = softmax(S) v
import torch, flash_attn_interface as F
torch.manual_seed(0)
b, s, h, d, dv = 1, 512, 16, 64, 512
q = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
qv = torch.randn(b, s, h, dv, device="cuda", dtype=torch.bfloat16)
k = torch.randn(b, s, 1, d, device="cuda", dtype=torch.bfloat16)
v = torch.randn(b, s, 1, dv, device="cuda", dtype=torch.bfloat16)
scale = 1.0 / (192 ** 0.5)
out = F.flash_attn_func(q, k, v, softmax_scale=scale, causal=True, qv=qv)
out = out[0] if isinstance(out, tuple) else out
qf, qvf, kf, vf = (x.float() for x in (q, qv, k, v))
S = (torch.einsum("bthd,bshd->bhts", qf, kf.expand(-1, -1, h, -1)) + torch.einsum("bthd,bshd->bhts", qvf, vf.expand(-1, -1, h, -1))) * scale
S = S.masked_fill(torch.ones(s, s, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
ref = torch.einsum("bhts,bshd->bthd", S.softmax(-1), vf.expand(-1, -1, h, -1))
err = (out.float() - ref).abs().max().item(); rel = ((out.float() - ref).norm() / ref.norm()).item()
print("QV_SMOKE shape", tuple(out.shape), "max abs err", err, "rel", rel)
