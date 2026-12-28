"""One training step of TorchTitan's Llama3 (torchtitan 0.4.0): the model's logits for one document of `seq` tokens, the
mean cross-entropy of its labels, the backward AOTAutograd derives (the joint graph, workloads/aten.trace joint_loss) and
an Adam update of every parameter (mesh/semantics.ADAM); no gradient clipping.

The model is configured as TorchTitan's GraphTrainer configures one whose whole step it traces (experiments/graph_trainer
configs.to_graph_trainer_config): no local compile regions, no in-place weight-gradient accumulation; attention is the
varlen backend (TorchTitan has no SDPA for language models), one document spanning the tokens (positions 0 .. seq - 1,
the attention metadata TorchTitan builds from them).  One component differs from the flavor: RoPE is TorchTitan's
real-valued CosSinRoPE (rotate-half, the flavor's head dimension and theta, no frequency scaling) in place of
ComplexRoPE, whose traced form packs bf16 pairs into int32 words (bit shifts and masks the named-axis IR does not
express); the baseline arm runs the same configuration (baselines/titan_bench)."""
import dataclasses
import inspect

import torch
import torch.nn.functional as F
from torch import nn

FLAVOR = "8B"
SEQ = 8192


class _Step(nn.Module):
    """the loss of one document of tokens [T] (TorchTitan's packed layout), labels [T]"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, labels):
        positions = torch.arange(tokens.shape[0])
        meta = _metadata(self.model, positions)
        return F.cross_entropy(self.model(tokens, positions, meta).float(), labels)


class _Block(nn.Module):
    """the first block of the model over one document of hidden states [T, dim], called as Decoder.forward calls it:
    the positions and the block's attention metadata _Step builds (the block is reached through the model, not
    registered a second time: export then loses the metadata argument)"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        positions = torch.arange(x.shape[0])
        meta = _metadata(self.model, positions)
        block, = self.model.layers.values()
        return block(x, meta.get(type(block.attention.inner_attention)), positions)


def _metadata(model, positions):
    """the attention metadata of one document of these positions, as Decoder.forward's caller builds it: TorchTitan
    0.4.0 takes the context length as an argument, 9b8c733 reads it from the model config (model_config's seq)"""
    kw = dict(max_num_documents=1)
    if "max_context_length" in inspect.signature(model._get_attention_metadata).parameters:
        kw["max_context_length"] = positions.shape[0]
    return model._get_attention_metadata(positions, **kw)


def model_config(flavor, seq, layers=None, *, parallelism=None, attn_backend="varlen", traced=True):
    """the TorchTitan model config of the step: the flavor's first `layers` layers with CosSinRoPE; traced: as
    GraphTrainer configures a model it traces (no local compile regions, no in-place weight-gradient accumulation) --
    the baseline arm (baselines/titan_bench) runs the same model with TorchTitan's own settings (traced False)"""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.experiments.graph_trainer.common_utils import disable_inplace_wgrad_accum
    from torchtitan.models.common.rope import CosSinRoPE
    from torchtitan.models.llama3.flavors import build_model_config
    cfg = build_model_config(flavor, parallelism=parallelism or ParallelismConfig(), seq_len=seq,
                             attn_backend=attn_backend)
    if layers is not None:
        cfg.layers = cfg.layers[:layers]
    if traced:
        # no local compile regions: TorchTitan 0.4.0's config field, 9b8c733's local_compile config without regions
        if any(f.name == "local_compile_regions" for f in dataclasses.fields(cfg)):
            cfg.local_compile_regions = []
        else:
            from torchtitan.distributed.local_compile import LocalCompileConfig
            cfg.local_compile = LocalCompileConfig()
        disable_inplace_wgrad_accum(cfg)
    for layer in cfg.layers:
        r = layer.attention.rope
        layer.attention.rope = CosSinRoPE.Config(dim=r.dim, max_context_length=r.max_context_length, theta=r.theta)
    return cfg


def _model(cfg):
    # (on the CPU: the attention metadata TorchTitan builds from the positions are integer constants whose values the
    # importer reads; parameters are created in bf16, the step's compute dtype)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cpu"), torch.no_grad():
            return cfg.build()
    finally:
        torch.set_default_dtype(default)


def build_layer(flavor, seq, mesh, numerics_version):
    """the flavor's first block traced alone, forward only (no loss, so no backward and no optimizer): the hidden
    state X0 [s, dim] in, X1 out"""
    from autokernel.workloads.aten import trace
    cfg = model_config(flavor or FLAVOR, seq or SEQ, 1)
    x = torch.empty((seq or SEQ, cfg.dim), dtype=torch.bfloat16)
    g = trace(_Block(_model(cfg)), (x,), mesh=mesh, name="llama_train_layer", preserve_float_casts=True,
              names={0: ("s", "e")}, input_names={0: "X0"}, output_names={0: "X1"})
    g.numerics_version = min(g.numerics_version, numerics_version)
    return g


def build(flavor, layers, seq, mesh, numerics_version):
    from autokernel.workloads.aten import trace
    cfg = model_config(flavor or FLAVOR, seq or SEQ, layers)
    model = _model(cfg)
    tokens = torch.zeros(seq or SEQ, dtype=torch.int64)
    g = trace(_Step(model), (tokens, tokens.clone()), mesh=mesh, name=f"llama_train_L{len(cfg.layers)}",
              preserve_float_casts=True, names={0: ("s",), 1: ("s",)}, input_names={0: "tok", 1: "labels"},
              output_names={0: "loss"}, int_ranges={0: cfg.vocab_size, 1: cfg.vocab_size}, joint_loss=0)
    g.numerics_version = min(g.numerics_version, numerics_version)
    return g


def io_layouts(g, mesh):
    """the step's contract: the loss replicated (token and label inputs replicated: registry); parameters, their
    gradients and the optimizer state are placed by the search"""
    from autokernel.mesh.ir import Layout, R
    return {}, {"loss": Layout("loss", "mesh", tuple((unit, R) for unit, _ in mesh))}
