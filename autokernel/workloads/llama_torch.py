"""Trace the head, repeated decoder layer and tail of a Hugging Face Llama decode step or prefill."""
import torch
from torch import nn

from autokernel.workloads.aten import Stream, compose, trace

# Llama-3-8B (meta-llama/Meta-Llama-3-8B config.json), one decode step at batch 8 over an 8192-token cache
CONFIG = dict(vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_attention_heads=32,
              num_key_value_heads=8, max_position_embeddings=8192, rms_norm_eps=1e-5, rope_theta=500000.0)
BATCH = 8
LAYERS = 32
# the wrapper's own cache tensors: input before the step, output after it, axes (b, kv, k, d) as named below
CACHES = (("Kcbefore_{}", "Kc_{}"), ("Vcbefore_{}", "Vc_{}"))


class _Layer(nn.Module):
    def __init__(self, layer, config, context):
        super().__init__()
        self.layer, self.config, self.context = layer, config, context

    def forward(self, x, positions, cos, sin, keys, values):
        from transformers.cache_utils import StaticCache
        from transformers.masking_utils import create_causal_mask

        cache = StaticCache(config=self.config, max_cache_len=self.context)
        state = cache.layers[0]
        state.keys, state.values = keys, values
        state.device, state.is_initialized = keys.device, True
        state.cumulative_length = positions.clone()
        pos = positions.reshape(1, -1)
        mask = create_causal_mask(self.config, x, None, cache, position_ids=pos)
        y = self.layer(x, attention_mask=mask, position_embeddings=(cos, sin),
                       position_ids=pos, past_key_values=cache, use_cache=True)
        return y, state.keys, state.values


class _PrefillLayer(nn.Module):
    """one decoder layer of a prefill from position 0 without a cache, called as LlamaModel.forward calls it"""

    def __init__(self, layer, config):
        super().__init__()
        self.layer, self.config = layer, config

    def forward(self, x, cos, sin):
        from transformers.masking_utils import create_causal_mask

        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        mask = create_causal_mask(self.config, x, None, None, position_ids=pos)
        return self.layer(x, attention_mask=mask, position_embeddings=(cos, sin), position_ids=pos)


class _Head(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.embed_tokens, self.rotary_emb = model.embed_tokens, model.rotary_emb
        self.stream = Stream()

    def forward(self, ids, positions=None):
        x = self.embed_tokens(ids)
        if positions is None:          # a prefill from position 0: LlamaModel.forward's own positions
            positions = torch.arange(ids.shape[1], device=ids.device)
        return self.stream(x, *self.rotary_emb(x, positions.reshape(1, -1)))


class _Tail(nn.Module):
    def __init__(self, norm, lm_head=None):
        super().__init__()
        self.stream, self.norm, self.lm_head = Stream(), norm, lm_head

    def forward(self, x):
        x = self.norm(self.stream(x))
        return x if self.lm_head is None else self.lm_head(x)


def build(config, batch, layers, ends, mesh, numerics_version, prefill=False):
    """prefill: instead of a decode step, one forward of a whole context window (max_position_embeddings tokens per
    sequence) from position 0 without a cache, through LlamaForCausalLM's LM head at every position (its default
    logits_to_keep=0)"""
    config, batch = dict(CONFIG, **(config or {})), batch or BATCH
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    from autokernel.mesh.serialize import graph_from_json, graph_to_json
    from autokernel.search.export import rename_tensors
    from autokernel.search.periodic import end_rename, layer_rename

    context = config["max_position_embeddings"]
    cfg = LlamaConfig(**dict(config, num_hidden_layers=1))
    cfg._attn_implementation = "sdpa"
    base = "llama_prefill" if prefill else "llama_decode"
    # The HF mask constructs integer constants whose values the ATen importer must inspect.
    with torch.device("cpu"), torch.no_grad():
        causal_lm = LlamaForCausalLM(cfg).bfloat16().eval() if prefill else None
        model = causal_lm.model if prefill else LlamaModel(cfg).bfloat16().eval()
        model.rotary_emb = LlamaRotaryEmbedding(cfg)
        kw = dict(mesh=mesh, preserve_float_casts=True)
        if prefill:
            ids = torch.empty((batch, context), dtype=torch.int64)
            x = torch.empty((batch, context, cfg.hidden_size), dtype=torch.bfloat16)
            cos, sin = model.rotary_emb(x, torch.arange(context).reshape(1, -1))
            layer = trace(_PrefillLayer(model.layers[0], cfg), (x, cos, sin), name=f"{base}_layer", layer=True,
                          names={0: ("b", "s", "e")}, input_names={0: "X0", 1: "cos", 2: "sin"},
                          output_names={0: "X1"}, **kw)
        else:
            ids = torch.empty((batch, 1), dtype=torch.int64)
            positions = torch.full((1,), context - 1, dtype=torch.int64)
            x = torch.empty((batch, 1, cfg.hidden_size), dtype=torch.bfloat16)
            cos, sin = model.rotary_emb(x, positions.reshape(1, -1))
            shape = (batch, cfg.num_key_value_heads, context, cfg.head_dim)
            keys, values = (torch.empty(shape, dtype=torch.bfloat16) for _ in range(2))
            layer = trace(_Layer(model.layers[0], cfg, context), (x, positions, cos, sin, keys, values),
                          name=f"{base}_layer", layer=True, int_ranges={1: context},
                          names={0: ("b", None, "e"), 4: ("b", "kv", "k", "d"), 5: ("b", "kv", "k", "d")},
                          input_names={0: "X0", 1: "positions", 2: "cos", 3: "sin", 4: "Kcbefore_0", 5: "Vcbefore_0"},
                          output_names={0: "X1", 1: "Kc_0", 2: "Vc_0"}, **kw)
        layer.numerics_version = min(layer.numerics_version, numerics_version)
        if layers == 1 and not ends:
            return layer

        def end(part):
            boundary = []
            for t in (("X0", "cos", "sin") if part == "head" else ("X0",)):
                axes = layer.tensors[t].axes
                boundary.append((t, axes, {a: layer.axes[a].flags for a in axes}))
            if part == "head":
                module, args = _Head(model), ((ids,) if prefill else (ids, positions))
                ints = {0: cfg.vocab_size} if prefill else {0: cfg.vocab_size, 1: context}
                names = {0: "tok"} if prefill else {0: "tok", 1: "positions"}
            else:
                module, args, ints, names = _Tail(model.norm, causal_lm.lm_head if prefill else None), (x,), None, None
            g = trace(module, args, name=f"{base}_{part}", part=part, boundary=boundary, int_ranges=ints,
                      input_names=names, output_names={0: "logits" if prefill else "Xf"} if part == "tail" else None,
                      **kw)
            # Bind the rotary concatenation's component axes to the same boundary type as the layer.
            if part == "head":
                d = layer.tensors["cos"].axes[-1]
                left, right = g.axes[d], layer.axes[d]
                axes = dict(zip(left.sum_of, right.sum_of, strict=True))
                if tuple(g.axes[a].size for a in axes) != tuple(layer.axes[a].size for a in axes.values()):
                    raise ValueError("Llama rotary dimensions differ across the periodic boundary")
                g = graph_from_json(g, rename_tensors(graph_to_json(g), axes))
            g.numerics_version = min(g.numerics_version, numerics_version)
            return g

        head, tail = ends.get("head"), ends.get("tail")
        if layers == 0 and bool(head) != bool(tail):
            return end("head" if head else "tail")
        parts = [(end("head"), end_rename(layers, "head"), "model.")] if head else []
        parts += [(layer, layer_rename(layers, i), f"model.layers.{i}.") for i in range(layers)]
        if tail:
            parts.append((end("tail"), end_rename(layers, "tail"), "model."))
        g = compose(parts, mesh, f"{base}_L{layers}")
        sources = g.meta["torch"]["sources"]
        for name, (kind, src, rows) in sources.items():
            if kind == "param" and src.startswith("model.layers."):
                sources[name] = (kind, src.replace(".layer.", ".", 1), rows)
        if prefill:
            return g
        # Cache states are independently observable outputs of every layer.
        g.outputs[:] = [t for t in g.outputs if not t.startswith(("Kc_", "Vc_"))]
        for i in range(layers):
            for j, name in enumerate(("Kc", "Vc")):
                g.outputs.append(f"{name}_{i}")
                src = f"{name}before_{i}"
                sources[src] = ("input", 2 + 2 * i + j, None)
        return g


def io_layouts(g, mesh):
    """The deployment's I/O contract: every layer's KV cache is held sharded over its KV heads (the cache layout of a
    tensor-parallel server), the same layout in and out of the step; the final hidden state is replicated; the prefill's
    logits are held sharded over the vocabulary (a vocabulary-parallel LM head)."""
    from autokernel.mesh.ir import Layout, R, sharded

    (unit, _), = mesh
    inl, outl = {}, {}
    for i in range(sum(1 for t in g.inputs if t.startswith("Kcbefore_"))):
        for before, after in CACHES:
            src, dst = before.format(i), after.format(i)
            heads = g.tensors[src].axes[1]
            inl[src], outl[dst] = sharded(g, src, unit, heads), sharded(g, dst, unit, heads)
    if "Xf" in g.outputs:
        outl["Xf"] = Layout("Xf", "mesh", ((unit, R),))
    if "logits" in g.outputs:
        outl["logits"] = sharded(g, "logits", unit, g.tensors["logits"].axes[-1])
    return inl, outl
