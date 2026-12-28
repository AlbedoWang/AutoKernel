"""CPU, shape-only import of the complete training step. No parameter values are executed."""
import copy
import sys
import gzip
import pickle
from collections import Counter
import torch
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from autokernel.workloads.llama_torch import CONFIG, LAYERS, _Prefill
from autokernel.workloads.aten import trace
from proto.ir_study.common.cases import CONFIGS, SEARCH_MESHES


class _Step(_Prefill):
    def forward(self, tokens, labels):
        logits = super().forward(tokens.unsqueeze(0))
        return torch.nn.functional.cross_entropy(logits.squeeze(0).float(), labels)


class _TiedStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, labels):
        hidden = self.model(input_ids=tokens.unsqueeze(0), use_cache=False).last_hidden_state
        logits = torch.nn.functional.linear(hidden, self.model.embed_tokens.weight)
        return torch.nn.functional.cross_entropy(logits.squeeze(0).float(), labels)


print(torch.__version__, transformers.__version__)
cfg = LlamaConfig(**dict(CONFIG, **CONFIGS['llama_layer_train']['full'], num_hidden_layers=LAYERS, use_cache=False))
cfg._attn_implementation = 'sdpa'
with torch.device("meta"):
    model = (LlamaModel if cfg.tie_word_embeddings else LlamaForCausalLM)(cfg).bfloat16()
model.to_empty(device="cpu")
decoder = model if cfg.tie_word_embeddings else model.model
decoder.rotary_emb = LlamaRotaryEmbedding(cfg).bfloat16()
step = (_TiedStep if cfg.tie_word_embeddings else _Step)(model).train()
print("layers", len(decoder.layers), "parameters", sum(t.numel() for t in model.parameters()))
tokens = torch.zeros(cfg.max_position_embeddings, dtype=torch.int64)
g = trace(step, (tokens, tokens.clone()), mesh=SEARCH_MESHES[sys.argv[1]], name=f"llama_train_L{LAYERS}",
          preserve_float_casts=True, names={0: ("s",), 1: ("s",)}, input_names={0:"tok",1:"labels"},
          output_names={0:"loss"}, int_ranges={0: cfg.vocab_size,1: cfg.vocab_size}, joint_loss=0)
print(g.outputs, len(g.ops), Counter((o.kind,o.phase) for o in g.ops))
with gzip.open('full_graph.pkl.gz','wb') as f:
    pickle.dump(g,f,protocol=5)

# Cross-check the invariant slice on the original trace. Extraction can merge duplicate concat inputs.
from autokernel.runtime import lib

static = copy.copy(g)
static.ops = []
meta = g.meta["torch"]
values = dict(meta["consts"])
buffers = dict(step.named_buffers())
for t, (kind, name, _) in meta["sources"].items():
    if kind == "param" and name in buffers:
        values[t] = buffers[name]
values = {t: x.reshape(tuple(g.axes[a].size for a in g.tensors[t].axes)) for t, x in values.items()}
known = set(values)
for op in g.ops:
    if set(op.inputs) <= known:
        static.ops.append(op)
        known.update(op.outputs)
out = {x for op in g.ops if op not in static.ops for x in op.inputs if x in known - set(values)}
expected = decoder.rotary_emb(decoder.embed_tokens.weight, torch.arange(cfg.max_position_embeddings)[None])
actual = lib._reference(static, values, None, "cpu", out)
assert len(out) == len(expected)
for y in expected:
    hits = [x for x in out if actual[x].dtype == y.dtype and torch.equal(actual[x], y.squeeze(0))]
    if len(hits) != 1:
        raise ValueError(("fixed input mismatch",out,hits))
    print("exact immutable output",hits[0],tuple(y.shape),y.dtype)
print("fixed ops", [o.name for o in static.ops])
