"""Trace the head, repeated transformer block and tail of one denoising-step forward of diffusers'
WanTransformer3DModel (text to video), batch 1."""
import torch
from torch import nn

from autokernel.workloads.aten import Stream, compose, trace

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


class _Block(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, context, temb, cos, sin):
        return self.block(x, context, temb, (cos, sin))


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
    config = {**CONFIG, "latent": LATENT, "text_len": TEXT_LEN, **(config or {})}
    batch = batch or BATCH
    from diffusers import WanTransformer3DModel

    model_cfg = {k: v for k, v in config.items() if k not in ("latent", "text_len")}
    with torch.device("cpu"), torch.no_grad():
        model = _deployed(WanTransformer3DModel(**dict(model_cfg, num_layers=1)))
        args = _inputs(config, batch)
        kw = dict(mesh=mesh, preserve_float_casts=True)
        # the ends: the model's own forward with its blocks replaced by the Stream; the block's arguments are what that
        # forward passes it -- the stream, the text embedding, the timestep projection (batch, 6, dim), the rotary tables
        block = _Block(model.blocks[0])
        model.blocks = nn.ModuleList([Stream()])
        pre = {}
        model.blocks[0].register_forward_hook(lambda m, a, kw_, out: pre.update(args=a), with_kwargs=True)
        model(*args, return_dict=False)
        x, context, temb, (cos, sin) = pre["args"]
        layer = trace(block, (x, context, temb, cos, sin), name="wan_layer", layer=True,
                      names={0: (None, "s", "e"), 1: (None, "c", "e"), 3: (None, "s", None, "r"),
                             4: (None, "s", None, "r")},
                      input_names={0: "X0", 1: "ctx", 2: "temb", 3: "cos", 4: "sin"}, output_names={0: "X1"}, **kw)
        layer.numerics_version = min(layer.numerics_version, numerics_version)
        if layers == 1 and not ends:
            return layer
        pieces = sorted(t for t in layer.inputs if t.startswith("tembp"))      # (the block reads temb's six rows)
        sides = ("X0", "ctx", *pieces, "cos", "sin")

        def end(part):
            boundary = []
            for t in (sides if part == "head" else ("X0",)):
                axes = [(a, tuple((p, layer.axes[p].size) for p in layer.axes[a].parts)) if layer.axes[a].parts else a
                        for a in layer.tensors[t].axes]
                leaves = [p for a in layer.tensors[t].axes for p in (layer.axes[a].parts or (a,))]
                boundary.append((t, axes, {a: layer.axes[a].flags for a in leaves}))
            g = trace(model, args, dict(return_dict=False), name=f"wan_{part}", part=part, boundary=boundary,
                      split_sides={1: len(pieces)} if part == "head" else None,
                      int_ranges={1: 1000} if part == "head" else None,
                      input_names={0: "latent", 1: "timestep", 2: "text"} if part == "head" else None,
                      output_names={0: "out"} if part == "tail" else None, **kw)
            g.numerics_version = min(g.numerics_version, numerics_version)
            return g

        head, tail = ends.get("head"), ends.get("tail")
        if layers == 0 and bool(head) != bool(tail):
            return end("head" if head else "tail")
        from autokernel.search.periodic import end_rename, layer_rename
        parts = [(end("head"), end_rename(layers, "head"), "")] if head else []
        parts += [(layer, layer_rename(layers, i), f"blocks.{i}.") for i in range(layers)]
        if tail:
            parts.append((end("tail"), end_rename(layers, "tail"), ""))
        g = compose(parts, mesh, f"wan_L{layers}")
        sources = g.meta["torch"]["sources"]
        for name, (kind, src, rows) in sources.items():
            if kind == "param" and src.startswith("blocks."):
                sources[name] = (kind, src.replace(".block.", ".", 1), rows)
        return g


def io_layouts(g, mesh):
    """the deployment's I/O contract (as the pipeline's multi-GPU inference: every rank holds the latent, the timestep
    and the prompt embedding, and every rank receives the whole prediction): every input and the output replicated"""
    from autokernel.mesh.ir import Layout, R

    (unit, _), = mesh
    return {}, {t: Layout(t, "mesh", ((unit, R),)) for t in g.outputs}
