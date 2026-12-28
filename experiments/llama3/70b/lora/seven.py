"""Keep seven independent native TorchTitan LoRA factors in the HF decoder example."""
import torch
from torchtitan.config.transform.lora import LoRATransform, _make_linear_lora_config
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder_sharding import replicated_input_colwise_sharding_config
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.linear import maybe_gather_tp_input
from torchtitan.models.llama3 import flavors


def _adapt(config):
    recipe = LoRATransform()
    return _make_linear_lora_config(config, rank=recipe.rank, alpha=recipe.alpha).build()


def _column(in_features, out_features):
    return _adapt(Linear.Config(in_features=in_features, out_features=out_features,
                  param_init=flavors._LINEAR_INIT, sharding_config=replicated_input_colwise_sharding_config()))


class _QKV(Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        dim = config.wqkv.in_features
        self.wq = _column(dim, config.n_heads * config.head_dim)
        self.wk = _column(dim, config.n_kv_heads * config.head_dim)
        self.wv = _column(dim, config.n_kv_heads * config.head_dim)

    def forward(self, x):
        x = maybe_gather_tp_input(self, x)
        return tuple(proj(x).view(x.shape[0], -1, self.head_dim) for proj in (self.wq, self.wk, self.wv))


class _GateUp(Module):
    def __init__(self, config):
        super().__init__()
        self.w1 = _column(config.in_features, config.out_features)
        self.w3 = _column(config.in_features, config.out_features)

    def forward(self, x):
        x = maybe_gather_tp_input(self, x)
        return torch.stack((self.w1(x), self.w3(x)), dim=1)


def adapt(model, cfg):
    model.requires_grad_(False)
    for layer, spec in zip(model.layers.values(), cfg.layers, strict=True):
        layer.attention.qkv_linear = _QKV(spec.attention.qkv_linear)
        layer.attention.wo = _adapt(spec.attention.wo)
        layer.feed_forward.w13 = _GateUp(spec.feed_forward.w13)
        layer.feed_forward.w2 = _adapt(spec.feed_forward.w2)
        trainable = {name for name, p in layer.named_parameters() if p.requires_grad}
        if len(trainable) != 14 or any(".lora_" not in name for name in trainable):
            raise ValueError(("LoRA trainable set", trainable))


def convert(adapter, values, to_hf):
    """Q and K output rows use the same RoPE permutation for B as for the base."""
    att = adapter.model_config.layers[0].attention
    heads = {"self_attn.q_proj": att.n_heads, "self_attn.k_proj": att.n_kv_heads}
    mapping = {}
    for hf, native in adapter.from_hf_map.items():
        if native is None or not hf.startswith("model.layers.{}."):
            continue
        name = hf.removeprefix("model.layers.{}.").removesuffix(".weight")
        key = native.removeprefix("layers.{}.").removesuffix(".weight")
        if key in ("feed_forward.w1", "feed_forward.w3"):
            key = key.replace("feed_forward.", "feed_forward.w13.")
        for suffix in (".weight", ".lora_a.weight", ".lora_b.weight"):
            src, dst = (key, name) if to_hf else (name, key)
            mapping[src + suffix] = dst + suffix, heads.get(name) if suffix != ".lora_a.weight" else None
    result = {}
    for source, value in values.items():
        key, n = mapping[source]
        if n is not None:
            value = adapter._permute(value, n) if to_hf else adapter._reverse_permute(value, n)
        result[key] = value
    return result
