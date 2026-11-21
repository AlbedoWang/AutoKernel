"""The evaluation suite on 8 GPUs: workload name -> solve arguments (tools/solve.py).

  w1_*   one / four pre-norm transformer layers (causal attention 32 x 128 + gated MLP, e 4096, f 16384), sequence-sharded
         inputs: forward or training step (forward + backward + Adam)
  w2_*   the same layer at a long sequence, zigzag sequence shards, attention may shard the sequence (context parallel)
  w3_*   MoE layer (Qwen3-30B-A3B: e 2048, 128 experts x 768, top-8, recorded routing)
  w4_*   decode layer (GQA 64 / 8 heads x 128, e 4096, f 16384), B requests x N KV positions
  c1_*   all-gather + GEMM;  c2_* GEMM + reduce-scatter;  c3_* all-reduce + residual add + RMSNorm
  c4_*   decode attention (GQA 64 / 8 heads);  c5_* context-parallel causal prefill attention
  c6_*   vocabulary-parallel cross entropy;  c7_* RMSNorm -> all-gather -> GEMM
  l70b_* / l8b_*   Llama-3 70B / 8B prefill layers (GQA, 1/N parameter memory) and decode layers
  mla_*  DeepSeek-V2-Lite MLA decode attention block with its graph-level alternatives
  mirage_*  Mirage's six benchmarks at Mirage's shapes, one GPU"""
import json

W4 = [dict(B=b, D=128, E=4096, F=16384, Hkv=8, Hq=64, N=n) for b in (1, 8) for n in (32768, 131072)]
C4 = [dict(B=b, D=128, Hkv=8, Hq=64, N=n) for b in (1, 8) for n in (32768, 131072, 524288)]


def _single(case, shape):
    return ["--workload", "single", "--case", case, "--shape", json.dumps(shape)]


def _llama(e, h, f, S, B=8):
    return ["--workload", "llama", "--llama", json.dumps(dict(B=B, S=S, e=e, h=h, d=128, f=f, kv=8)), "--param_shard"]


WORKLOADS = {
    "w1_L1_M32768_fwd": ["--workload", "w1", "--L", "1", "--M", "32768", "--fwd_only"],
    "w1_L1_M32768_step": ["--workload", "w1", "--L", "1", "--M", "32768"],
    "w1_L4_M32768_step": ["--workload", "w1", "--L", "4", "--M", "32768"],
    "w2_M131072_fwd": ["--workload", "w1", "--L", "1", "--M", "131072", "--fwd_only", "--s_dist", "zz", "--attn", "any"],
    "w3_M16384_fwd": ["--workload", "w3", "--M", "16384", "--fwd_only"],
    "w3_M16384_step": ["--workload", "w3", "--M", "16384"],
    **{f"w4_B{c['B']}_N{c['N']}": _single("W4", c) for c in W4},
    **{f"c4_B{c['B']}_N{c['N']}": _single("C4", c) for c in C4},
    **{f"c1_M{m}_N{n}": _single("C1", dict(M=m, K=8192, N=n)) for m, n in ((16384, 14336), (65536, 14336), (16384, 5120))},
    **{f"c2_M{m}_K{k}": _single("C2", dict(M=m, K=k, N=8192)) for m, k in ((16384, 14336), (65536, 14336), (16384, 4096))},
    **{f"c3_M{m}": _single("C3", dict(M=m, H=8192)) for m in (8, 128, 2048, 16384)},
    "c7_M16384_N14336": _single("C7", dict(M=16384, K=8192, N=14336)),
    **{f"c5_S{S}": _single("C5", dict(S=S, H=32, D=128)) for S in (32768, 65536, 131072)},
    **{f"c6_M{m}_V{v}": _single("C6", dict(M=m, E=4096, V=v)) for m in (4096, 16384) for v in (32000, 128256)},
    "l70b_T8192": _llama(8192, 64, 28672, 1024),
    "l70b_T32768": _llama(8192, 64, 28672, 4096),
    "l8b_T8192": _llama(4096, 32, 14336, 1024),
    "l8b_T32768": _llama(4096, 32, 14336, 4096),
    **{f"mla_B{b}_N{n}": ["--workload", "mla", "--variant", "alt", "--shape", json.dumps(dict(B=b, N=n))]
       for b in (1, 8, 32, 64) for n in (8192, 32768, 65536)},
    # Llama decode layers (the decode-layer case at the models' dims)
    **{f"l70b_decode_B{b}_N8192": _single("W4", dict(B=b, N=8192, Hq=64, Hkv=8, D=128, E=8192, F=28672)) for b in (8, 128, 256)},
    **{f"l8b_decode_B{b}_N8192": _single("W4", dict(B=b, N=8192, Hq=32, Hkv=8, D=128, E=4096, F=14336)) for b in (8, 128, 256)},
    # Llama prefill at the tier-1 token counts (8 sequences of T / 8 tokens)
    "l70b_T1024": _llama(8192, 64, 28672, 128),
    "l70b_T65536": _llama(8192, 64, 28672, 8192),
    "l8b_T1024": _llama(4096, 32, 14336, 128),
    "l8b_T65536": _llama(4096, 32, 14336, 8192),
}
for _n in ("rmsnorm", "gated_mlp", "lora", "gqa", "qknorm_gqa", "ntrans"):
    WORKLOADS[f"mirage_{_n}"] = ["--workload", "mirage", "--shape", json.dumps(dict(name=_n, bs=1))]

# tier 2b: attention variants under a sequence split (workloads/variants.py)
for _k in ("softcap", "sigmoid", "diff"):
    for _S in (32768, 65536, 131072):
        WORKLOADS[f"var_{_k}_S{_S}"] = ["--workload", "variant", "--shape", json.dumps(dict(variant=_k, mode="prefill", S=_S))]
    for _b in (1, 8):
        for _n in (32768, 131072):
            WORKLOADS[f"var_{_k}_decode_B{_b}_N{_n}"] = ["--workload", "variant", "--shape",
                                                          json.dumps(dict(variant=_k, mode="decode", B=_b, N=_n))]

# whole models (tools/solve_model.py: solved layer by layer, stitched, with the embedding / lm_head (+ loss) ends of
# workloads/head_tail.py over each model's vocabulary): name -> solve_model arguments
from autokernel.workloads.head_tail import VOCAB as _VOC  # noqa: E402
MODELS = {}
for _b in (1, 8, 32, 64):
    for _n in (8192, 32768, 65536):
        for _v in ("abs", "asw"):                 # MLA's two forms at model scale; T1.1 reports the better one
            MODELS[f"dsv2lite_decode_{_v}_B{_b}_N{_n}"] = ["--model", "dsv2lite_decode", "--layers", "27", "--vocab", str(_VOC["dsv2lite"]),
                                                          "--llama", json.dumps(dict(variant=_v, B=_b, N=_n))]
for _m, _sz in (("l8b", dict(e=4096, h=32, d=128, f=14336, kv=8, L=32)), ("l70b", dict(e=8192, h=64, d=128, f=28672, kv=8, L=80))):
    _L = _sz.pop("L")
    for _b in (8, 128, 256):
        MODELS[f"{_m}_decode_model_B{_b}_N8192"] = ["--model", "llama_decode", "--layers", str(_L), "--vocab", str(_VOC["llama3"]), "--llama",
                                                    json.dumps(dict(_sz, B=_b, N=8192))]
    MODELS[f"{_m}_prefill_model_T8192"] = ["--model", "llama", "--layers", str(_L), "--vocab", str(_VOC["llama3"]), "--llama",
                                           json.dumps(dict(_sz, B=8, S=1024))]
    MODELS[f"{_m}_train_model_T8192"] = ["--model", "llama", "--layers", str(_L), "--vocab", str(_VOC["llama3"]), "--train", "--llama",
                                         json.dumps(dict(_sz, B=8, S=1024))]

MODELS["qwen3moe_train_model_M16384"] = ["--model", "moe", "--layers", "48", "--vocab", str(_VOC["qwen3moe"]), "--train",
                                         "--llama", json.dumps(dict(M=16384))]

# tiers of the evaluation specification (paper_notes/EVAL_SPEC.md): 1 hand co-designs, 2a regimes (tier-1 sweeps on a
# second machine), 2b new structures, 3 whole models, "suite" = the earlier co-design cases kept for continuity
TIER1 = {"T1.1": [n for n in WORKLOADS if n.startswith("mla_")],
         "T1.2": [n for n in WORKLOADS if n.startswith(("l70b_decode_", "l8b_decode_"))],
         "T1.3": [n for n in WORKLOADS if n.startswith(("l70b_T", "l8b_T"))],
         "T1.4": [n for n in WORKLOADS if n.startswith("c5_")] + ["w2_M131072_fwd"],
         "T1.5": ["w3_M16384_fwd", "w3_M16384_step"]}
TIERS = {n: "1" for ns in TIER1.values() for n in ns}
TIERS.update({n: "2b" for n in WORKLOADS if n.startswith("var_")})
TIERS.update({n: ("1" if n.startswith("dsv2lite") else "3") for n in MODELS})
TIERS.update({n: "suite" for n in WORKLOADS if n not in TIERS})


def tier(name):
    return TIERS.get(name, "suite")


# the representative subset the ablations and the two-stage baseline run on
ABLATION_SET = ["w1_L1_M32768_fwd", "w2_M131072_fwd", "w3_M16384_fwd", "w4_B1_N131072", "c1_M16384_N14336", "c5_S65536",
                "c6_M16384_V128256", "l70b_T8192", "mla_B32_N8192"]
