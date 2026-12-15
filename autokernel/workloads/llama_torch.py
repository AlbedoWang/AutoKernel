"""Trace a whole Hugging Face Llama decode step or prefill."""
import torch
from torch import nn

from autokernel.workloads.aten import trace

# Llama-3-8B (meta-llama/Meta-Llama-3-8B config.json), one decode step at batch 8 over an 8192-token cache
CONFIG = dict(vocab_size=128256, hidden_size=4096, intermediate_size=14336, num_attention_heads=32,
              num_key_value_heads=8, max_position_embeddings=8192, rms_norm_eps=1e-5, rope_theta=500000.0)
BATCH = 8
LAYERS = 32
# the wrapper's own cache tensors: input before the step, output after it, axes (b, kv, k, d) as named below
CACHES = (("Kcbefore_{}", "Kc_{}"), ("Vcbefore_{}", "Vc_{}"))


class _Decode(nn.Module):
    """one decode step of LlamaModel.forward at a fixed position over a full static cache: the token ids, the position
    and every layer's keys / values before the step in; the final hidden state and every layer's keys / values after it
    out"""

    def __init__(self, model, config, context):
        super().__init__()
        self.model, self.config, self.context = model, config, context

    def forward(self, ids, positions, *caches):
        from transformers.cache_utils import StaticCache

        cache = StaticCache(config=self.config, max_cache_len=self.context)
        for state, keys, values in zip(cache.layers, caches[0::2], caches[1::2], strict=True):
            state.keys, state.values = keys, values
            state.device, state.is_initialized = keys.device, True
            state.cumulative_length = positions.clone()
        out = self.model(input_ids=ids, position_ids=positions.reshape(1, -1), past_key_values=cache, use_cache=True)
        return (out.last_hidden_state, *(t for state in cache.layers for t in (state.keys, state.values)))


class _Prefill(nn.Module):
    """one prefill of LlamaForCausalLM.forward from position 0 without a cache: the logits at every position"""

    def __init__(self, causal_lm):
        super().__init__()
        self.causal_lm = causal_lm

    def forward(self, ids):
        return self.causal_lm(input_ids=ids, use_cache=False).logits


class _Layer(nn.Module):
    """one decoder layer of a prefill from position 0 without a cache, called as LlamaModel.forward calls it: the
    positions and the causal mask it builds, the rotary tables (cos, sin) its rotary module computed"""

    def __init__(self, layer, config):
        super().__init__()
        self.layer, self.config = layer, config

    def forward(self, x, cos, sin):
        from transformers.masking_utils import create_causal_mask

        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=None, past_key_values=None,
                                  position_ids=positions)
        return self.layer(x, attention_mask=mask, position_ids=positions, past_key_values=None, use_cache=False,
                          position_embeddings=(cos, sin))


def build_layer(config, batch, mesh, numerics_version):
    """the first decoder layer of the prefill (build prefill=True) traced alone from LlamaDecoderLayer.forward: the
    hidden state X0 [b, s, e] and the rotary tables cos / sin in, X1 out"""
    config, batch = dict(CONFIG, **(config or {})), batch or BATCH
    from transformers import LlamaConfig, LlamaModel

    context = config["max_position_embeddings"]
    cfg = LlamaConfig(**dict(config, num_hidden_layers=1))
    cfg._attn_implementation = "sdpa"
    with torch.device("cpu"), torch.no_grad():
        model = LlamaModel(cfg).bfloat16().eval()
        x = torch.empty((batch, context, cfg.hidden_size), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.arange(context).unsqueeze(0))
        g = trace(_Layer(model.layers[0], cfg), (x, cos, sin), names={0: ("b", "s", "e")},
                  input_names={0: "X0", 1: "cos", 2: "sin"}, output_names={0: "X1"}, mesh=mesh,
                  preserve_float_casts=True, name="llama_prefill_layer")
    g.numerics_version = min(g.numerics_version, numerics_version)
    return g


class _LayerStep(nn.Module):
    """one decoder layer inside a training step: (sum(X1 * dX1), X1) for X1 the layer's output (_Layer) and dX1 the
    gradient of X1 that the step's later layers return.  The scalar's gradient with respect to X1 is dX1, so the joint
    graph's backward is the layer's own; X1 is detached (AOTAutograd differentiates the scalar only)"""

    def __init__(self, layer, config):
        super().__init__()
        self.layer = _Layer(layer, config)

    def forward(self, x, cos, sin, dy):
        y = self.layer(x, cos, sin)
        return (y * dy).sum(dim=(0, 1, 2)), y.detach()


@torch.enable_grad()
def build_layer_train(config, batch, mesh, numerics_version):
    """build_layer's decoder layer in a training step, traced forward and backward (trace joint_loss: AOTAutograd's
    joint graph): X0 [b, s, e], the rotary tables cos / sin and dX1 [b, s, e] in; X1 and dX0 (the gradient of X0) out;
    every weight's gradient ends in its optimizer op (trace).  The scalar the trace differentiates (_LayerStep) is not
    a result of the layer: it is not an output"""
    config, batch = dict(CONFIG, **(config or {})), batch or BATCH
    from transformers import LlamaConfig, LlamaModel

    context = config["max_position_embeddings"]
    cfg = LlamaConfig(**dict(config, num_hidden_layers=1))
    cfg._attn_implementation = "sdpa"
    with torch.device("cpu"), torch.no_grad():
        model = LlamaModel(cfg).bfloat16()
        x = torch.empty((batch, context, cfg.hidden_size), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.arange(context).unsqueeze(0))
    step = _LayerStep(model.layers[0], cfg)
    # the joint program's outputs: the scalar, X1, a gradient per parameter, then X0's gradient (it requires grad)
    dx0 = 2 + sum(1 for _ in step.parameters())
    g = trace(step, (x.requires_grad_(True), cos, sin, torch.empty_like(x)),
              names={0: ("b", "s", "e"), 3: ("b", "s", "e")}, input_names={0: "X0", 1: "cos", 2: "sin", 3: "dX1"},
              output_names={0: "loss", 1: "X1", dx0: "dX0"}, mesh=mesh, preserve_float_casts=True,
              name="llama_layer_train", joint_loss=0)
    g.outputs.remove("loss")
    g.numerics_version = min(g.numerics_version, numerics_version)
    return g


def build(config, batch, layers, ends, mesh, numerics_version, prefill=False):
    """the whole model -- its embedding, every decoder layer and its final norm (and, for a prefill, the LM head) --
    traced in one piece from the upstream module's forward; its repeated layers are found by subgraph clustering
    (search/repeated.py, search/cluster.py), not declared here.
    prefill: instead of a decode step, one forward of a whole context window (max_position_embeddings tokens per
    sequence) from position 0 without a cache, through LlamaForCausalLM's LM head at every position (its default
    logits_to_keep=0)"""
    from autokernel.mesh.ir import Unsupported
    if not (ends.get("head") and ends.get("tail")):
        raise Unsupported("the Llama model is traced whole: its head, every layer and its tail")
    config, batch = dict(CONFIG, **(config or {})), batch or BATCH
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel

    context = config["max_position_embeddings"]
    cfg = LlamaConfig(**dict(config, num_hidden_layers=layers))
    cfg._attn_implementation = "sdpa"
    base = "llama_prefill" if prefill else "llama_decode"
    kw = dict(mesh=mesh, preserve_float_casts=True, name=f"{base}_L{layers}")
    # The HF mask constructs integer constants whose values the ATen importer must inspect.
    with torch.device("cpu"), torch.no_grad():
        if prefill:
            ids = torch.empty((batch, context), dtype=torch.int64)
            g = trace(_Prefill(LlamaForCausalLM(cfg).bfloat16().eval()), (ids,), names={0: ("b", "s")},
                      int_ranges={0: cfg.vocab_size}, input_names={0: "tok"}, output_names={0: "logits"}, **kw)
        else:
            ids = torch.empty((batch, 1), dtype=torch.int64)
            positions = torch.full((1,), context - 1, dtype=torch.int64)
            shape = (batch, cfg.num_key_value_heads, context, cfg.head_dim)
            caches = [torch.empty(shape, dtype=torch.bfloat16) for _ in range(2 * layers)]
            names, inputs, outputs = {0: ("b", None)}, {0: "tok", 1: "positions"}, {0: "Xf"}
            for i in range(layers):
                for j, (before, after) in enumerate(CACHES):
                    names[2 + 2 * i + j] = ("b", "kv", "k", "d")
                    inputs[2 + 2 * i + j] = before.format(i)
                    outputs[1 + 2 * i + j] = after.format(i)
            g = trace(_Decode(LlamaModel(cfg).bfloat16().eval(), cfg, context), (ids, positions, *caches),
                      names=names, int_ranges={0: cfg.vocab_size, 1: context}, input_names=inputs,
                      output_names=outputs, **kw)
    g.numerics_version = min(g.numerics_version, numerics_version)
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
