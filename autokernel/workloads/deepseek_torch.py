"""Trace one decoder layer of Hugging Face DeepSeek-V3 (MLA attention) alone: layer 0, whose MLP is dense
(first_k_dense_replace), with the de-interleaved rotary embedding (rope_interleave False: the importer does not trace
the interleaved form).  A prefill from position 0 without a cache, or one decode step at a fixed position over a full
latent cache."""
import torch
from torch import nn

from autokernel.workloads.aten import trace
from autokernel.workloads.llama_torch import _Layer

# DeepSeek-V3's dimensions (deepseek-ai/DeepSeek-V3 config.json) over an 8192-token context with the default rotary
# embedding (no rope_parameters), batch 8
CONFIG = dict(vocab_size=129280, hidden_size=7168, intermediate_size=18432, num_attention_heads=128,
              num_key_value_heads=128, q_lora_rank=1536, kv_lora_rank=512, qk_rope_head_dim=64, qk_nope_head_dim=128,
              v_head_dim=128, max_position_embeddings=8192, rms_norm_eps=1e-6, rope_interleave=False)
BATCH = 8


class _Decode(nn.Module):
    """one decoder layer of a decode step at the last position of a full static cache, called as DeepseekV3Model.forward
    calls it: the cache before the step in (the normalized latents and the rotated positional keys, one head each), the
    layer output and the cache after the step's write out.  The position is a constant of the trace, so every key is at
    or before the query and the attention has no mask (workloads/aten.py)"""

    def __init__(self, layer, config, context):
        super().__init__()
        self.layer, self.config, self.context = layer, config, context
        self.register_buffer("positions", torch.full((1,), context - 1, dtype=torch.int64))

    def forward(self, x, cos, sin, latents, rotated):
        from transformers.cache_utils import StaticCache
        from transformers.masking_utils import create_causal_mask

        cache = StaticCache(config=self.config, max_cache_len=self.context)
        state = cache.layers[0]
        state.keys, state.values = latents, rotated
        state.device, state.is_initialized = latents.device, True
        state.cumulative_length = self.positions.clone()
        positions = self.positions.reshape(1, -1)
        mask = create_causal_mask(config=self.config, inputs_embeds=x, attention_mask=None, past_key_values=cache,
                                  position_ids=positions)
        y = self.layer(x, attention_mask=mask, position_ids=positions, past_key_values=cache, use_cache=True,
                       position_embeddings=(cos, sin))
        return y, state.keys, state.values


def build_layer(config, batch, mesh, numerics_version, decode):
    """layer 0 traced alone from DeepseekV3DecoderLayer.forward over a context of max_position_embeddings tokens.
    prefill (llama_torch._Layer, from position 0 without a cache): the hidden state X0 [b, s, e] and the rotary tables
    cos / sin in, X1 out.  decode (_Decode, at position context - 1): X0 [b, e], cos / sin and the latent cache before
    the step -- Kcbefore_0 the normalized latents [b, k, r], Vcbefore_0 the rotated positional keys [b, k, p] -- in; X1
    and the cache after the step (Kc_0, Vc_0) out"""
    config, batch = dict(CONFIG, **(config or {})), batch or BATCH
    from transformers import DeepseekV3Config, DeepseekV3Model

    context = config["max_position_embeddings"]
    cfg = DeepseekV3Config(**dict(config, num_hidden_layers=1, first_k_dense_replace=1))
    cfg._attn_implementation = "sdpa"
    kw = dict(mesh=mesh, preserve_float_casts=True, numerics_version=numerics_version)
    with torch.device("cpu"), torch.no_grad():
        model = DeepseekV3Model(cfg).bfloat16().eval()
        if not decode:
            x = torch.empty((batch, context, cfg.hidden_size), dtype=torch.bfloat16)
            cos, sin = model.rotary_emb(x, torch.arange(context).unsqueeze(0))
            return trace(_Layer(model.layers[0], cfg), (x, cos, sin), names={0: ("b", "s", "e")},
                         input_names={0: "X0", 1: "cos", 2: "sin"}, output_names={0: "X1"},
                         name="deepseek_v3_prefill_layer", **kw)
        x = torch.empty((batch, 1, cfg.hidden_size), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.full((1, 1), context - 1))
        latents = torch.empty((batch, 1, context, cfg.kv_lora_rank), dtype=torch.bfloat16)
        rotated = torch.empty((batch, 1, context, cfg.qk_rope_head_dim), dtype=torch.bfloat16)
        return trace(_Decode(model.layers[0], cfg, context), (x, cos, sin, latents, rotated),
                     names={0: ("b", None, "e"), 3: ("b", None, "k", "r"), 4: ("b", None, "k", "p")},
                     input_names={0: "X0", 1: "cos", 2: "sin", 3: "Kcbefore_0", 4: "Vcbefore_0"},
                     output_names={0: "X1", 1: "Kc_0", 2: "Vc_0"}, name="deepseek_v3_decode_layer", **kw)
