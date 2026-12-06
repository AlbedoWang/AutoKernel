"""Trace one whole denoising-step forward of diffusers' WanTransformer3DModel (text to video), batch 1.

One piece of the upstream code is our own, with the same values: the rotary tables.  diffusers concatenates the
temporal / height / width tables along the head dimension (WanRotaryPosEmbed.forward) and the attention processor then
reads every second position of the result (WanAttnProcessor.__call__: cos at the even positions, sin at the odd ones).
_HalfRope reads those positions of each table before concatenating (every table's length is even, so they are the same
positions) and _HalfRopeProcessor rotates with them directly: the concatenated axis is never split, which the importer
does not express (workloads/aten: a direct sum is not refined)."""
import math

import torch
from torch import nn

from autokernel.workloads.aten import trace

# Wan2.1-T2V-14B transformer (Wan-AI/Wan2.1-T2V-14B-Diffusers transformer/config.json)
CONFIG = dict(patch_size=(1, 2, 2), num_attention_heads=40, attention_head_dim=128, in_channels=16, out_channels=16,
              text_dim=4096, freq_dim=256, ffn_dim=13824, num_layers=40, cross_attn_norm=True,
              qk_norm="rms_norm_across_heads", eps=1e-6, image_dim=None, added_kv_proj_dim=None, rope_max_seq_len=1024)
# The pipeline's defaults (WanPipeline.__call__): 832 x 480, 81 frames -> the VAE latent (channels, frames, height,
# width) at strides (4, 8, 8); a 512-token umT5 prompt embedding.  Workload config keys "latent" / "text_len" override.
LATENT = (16, 21, 60, 104)
TEXT_LEN = 512
BATCH = 1
LAYERS = 40


class _HalfRope(nn.Module):
    """diffusers' WanRotaryPosEmbed.forward (0.43), each table read at the positions WanAttnProcessor reads it at"""

    def __init__(self, rope):
        super().__init__()
        self.rope = rope

    def forward(self, hidden_states):
        r = self.rope
        _, _, frames, height, width = hidden_states.shape
        sizes = (frames // r.patch_size[0], height // r.patch_size[1], width // r.patch_size[2])
        split = [r.t_dim, r.h_dim, r.w_dim]
        tables = []
        for table, offset in ((r.freqs_cos, 0), (r.freqs_sin, 1)):
            parts = []
            for k, part in enumerate(table.split(split, dim=1)):
                shape = [1, 1, 1, -1]
                shape[k] = sizes[k]
                parts.append(part[: sizes[k], offset::2].view(shape).expand(*sizes, -1))
            tables.append(torch.cat(parts, dim=-1).reshape(1, math.prod(sizes), 1, -1))
        return tuple(tables)


def _rotate(x, cos, sin):
    """WanAttnProcessor's apply_rotary_emb, the tables already read at its positions"""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(x)


class _HalfRopeProcessor:
    """diffusers' WanAttnProcessor.__call__ (0.43) of the text-to-video model's self-attention (no added image
    projections), rotating with _HalfRope's tables"""
    _attention_backend = None
    _parallel_config = None

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.transformers.transformer_wan import _get_qkv_projections

        from autokernel.mesh.ir import Unsupported
        if attn.add_k_proj is not None:
            raise Unsupported("Wan attention with added image projections")
        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        query, key = attn.norm_q(query), attn.norm_k(key)
        query, key, value = (x.unflatten(2, (attn.heads, -1)) for x in (query, key, value))
        if rotary_emb is not None:
            query, key = _rotate(query, *rotary_emb), _rotate(key, *rotary_emb)
        hidden_states = dispatch_attention_fn(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
            backend=self._attention_backend,
            parallel_config=(self._parallel_config if encoder_hidden_states is None else None))
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](hidden_states))


def half_rope(model):
    """model with its rotary tables read as the attention reads them (_HalfRope, _HalfRopeProcessor): the same function"""
    from autokernel.mesh.ir import Unsupported
    r = model.rope
    if any(d % 2 for d in (r.t_dim, r.h_dim, r.w_dim)):
        raise Unsupported("a rotary table of odd length: its every-second positions are not those of the concatenation")
    model.rope = _HalfRope(r)
    for block in model.blocks:
        block.attn1.set_processor(_HalfRopeProcessor())
    return model


def _deployed(model):
    """the dtypes WanTransformer3DModel.from_pretrained(torch_dtype=torch.bfloat16) loads: the parameters of the modules
    in _keep_in_fp32_modules fp32, the others bf16; the rotary tables (buffers) fp32"""
    keep = model._keep_in_fp32_modules
    for name, p in model.named_parameters():
        p.data = p.data.to(torch.float32 if any(k in name.split(".") for k in keep) else torch.bfloat16)
    for m in model.modules():
        for k, b in m._buffers.items():
            if b is not None and b.is_floating_point():
                m._buffers[k] = b.float()
    return model.eval()


def _inputs(config, batch):
    latent, text = config["latent"], config["text_len"]
    return (torch.randn((batch, *latent), dtype=torch.bfloat16), torch.full((batch,), 999, dtype=torch.int64),
            torch.randn((batch, text, config["text_dim"]), dtype=torch.bfloat16))


def build(config, batch, layers, ends, mesh, numerics_version):
    """the whole model -- patchify, timestep / text embeddings, rotary tables, every block, output norm, projection,
    unpatchify -- traced in one piece from WanTransformer3DModel.forward; its repeated blocks are found by subgraph
    clustering (search/repeated.py, search/cluster.py), not declared here"""
    from autokernel.mesh.ir import Unsupported
    if not (ends.get("head") and ends.get("tail")):
        raise Unsupported("the Wan model is traced whole: its head, every block and its tail")
    config = {**CONFIG, "latent": LATENT, "text_len": TEXT_LEN, **(config or {})}
    batch = batch or BATCH
    from diffusers import WanTransformer3DModel

    model_cfg = {k: v for k, v in config.items() if k not in ("latent", "text_len")}
    with torch.device("cpu"), torch.no_grad():
        model = half_rope(_deployed(WanTransformer3DModel(**dict(model_cfg, num_layers=layers))))
        g = trace(model, _inputs(config, batch), dict(return_dict=False), mesh=mesh, preserve_float_casts=True,
                  name=f"wan_L{layers}", int_ranges={1: 1000}, input_names={0: "latent", 1: "timestep", 2: "text"},
                  output_names={0: "out"})
    g.numerics_version = min(g.numerics_version, numerics_version)
    return g


def io_layouts(g, mesh):
    """the deployment's I/O contract (as the pipeline's multi-GPU inference: every rank holds the latent, the timestep
    and the prompt embedding, and every rank receives the whole prediction): every input and the output replicated"""
    from autokernel.mesh.ir import Layout, R

    (unit, _), = mesh
    return {}, {t: Layout(t, "mesh", ((unit, R),)) for t in g.outputs}
