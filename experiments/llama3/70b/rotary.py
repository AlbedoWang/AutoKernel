import torch
from proto.ir_study.common.cases import CONFIGS
from proto.ir_study.h100_anchor.native_baselines.export import hf_module
with torch.no_grad():
    cfg, model = hf_module("llama_prefill", CONFIGS["llama_layer_train"]["full"])
    seq = cfg.max_position_embeddings
    x = torch.empty((1, seq, cfg.hidden_size), device="cuda", dtype=torch.float32)
    positions = torch.arange(seq, device="cuda").unsqueeze(0)
    cos, sin = model.rotary_emb.float().cuda()(x, positions)
    torch.save(dict(config=cfg.to_dict(), cos=cos[0].cpu(), sin=sin[0].cpu()), "c8-rotary.pt")
    print(cfg, cos.shape, sin.shape)
