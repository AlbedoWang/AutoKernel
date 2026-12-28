"""Full initialization and two adjacent C4 next-token sequences for the anchor."""
import hashlib
import json

import torch
from tokenizers import Tokenizer
from transformers import LlamaConfig, LlamaForCausalLM

from autokernel.workloads.llama_torch import CONFIG, LAYERS
from proto.ir_study.common.cases import CONFIGS

torch.manual_seed(0)
config = dict(CONFIG, **CONFIGS["llama_layer_train"]["full"], num_hidden_layers=LAYERS, use_cache=False)
cfg = LlamaConfig(**config)
cfg._attn_implementation = "sdpa"
length = cfg.max_position_embeddings
tok = Tokenizer.from_file("tokenizer.json")
assert tok.get_vocab_size() == cfg.vocab_size
tokens = []
with open("data.json") as f:
    for line in f:
        tokens.append(tok.token_to_id("<|begin_of_text|>"))
        tokens.extend(tok.encode(json.loads(line)["text"], add_special_tokens=False).ids)
        tokens.append(tok.token_to_id("<|end_of_text|>"))
        if len(tokens) > 2 * length:
            break
ids = torch.tensor(tokens[:2*length + 1], dtype=torch.int64)
assert ids.numel() == 2*length + 1
model = LlamaForCausalLM(cfg).bfloat16().train()
print(cfg, sum(p.numel() for p in model.parameters()), len(model.state_dict()))
print("tokens", ids.size(), hashlib.sha256(ids.numpy()).hexdigest(), ids[:12])
with torch.no_grad():
    cos, sin = model.model.rotary_emb(model.model.embed_tokens.weight, torch.arange(length)[None])
torch.save(dict(config=config, cos=cos, sin=sin), "rotary.pt")
torch.save(ids, "tokens.pt")
if cfg.tie_word_embeddings != (model.lm_head.weight is model.model.embed_tokens.weight):
    raise ValueError("unexpected LM head weight alias")
torch.save({k: p.detach() for k, p in model.named_parameters()}, "weights.pt")
