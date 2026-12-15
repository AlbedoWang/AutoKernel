"""T0.4 CPU-only preparation (no GPU): the model and the arms' parallelization built for real, sharded on a fake
process group of 8 ranks (torch.testing fake_pg, rank 0's view), nothing executed on a device.
  model    TorchTitan main's Llama-3 70B flavor through graph_trainer's flavor builder
           (experiments/graph_trainer/llama3/flavors.py: the flavor + disable_inplace_wgrad_accum), truncated to 4
           decoder layers; tok_embeddings / norm / lm_head set to None, the way a pipeline middle stage has them
           (Decoder.forward passes h through: decoder.py forward_embeddings, _pre_lm_head_norm_and_gather); the inner
           attention forced to FA3 (VarlenInnerAttention.sdpa_backends = ["FLASH_ATTENTION"]); RoPE as the flavor has it
  arms     I*: GraphTrainerLlama3Model.parallelize (TP via the module sharding configs, then graph_trainer's
           apply_simple_fsdp: SimpleFSDP data_parallel over the dp mesh, TP as its non-dp mesh) for FSDP 8, FSDP 2 x
           TP 4 (SP), TP 8 (SP); full activation remat via TorchTitan's FullActivationRematConfig.apply.
           N1: Llama3Model.parallelize (FSDP2 fully_shard through FullyShardConfig) for the same three meshes
  reports  the config fields (dims, heads, FFN, RoPE, eps), parameters per layer, every parameter's placement and local
           shape per arm, the resident parameter bytes per rank, and which modules torch_remat wrapped
usage: CUDA_VISIBLE_DEVICES= python prep_cpu.py OUT.json   (titan_env; PYTHONPATH empty)"""
import dataclasses
import json
import os
import sys
import tempfile

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

ARMS = {"fsdp8": dict(dp_shard=8, tp=1), "fsdp2_tp4": dict(dp_shard=2, tp=4), "tp8": dict(dp_shard=1, tp=8)}


def config(par, seq):
    from torchtitan.experiments.graph_trainer.llama3.flavors import build_model_config
    cfg = build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="varlen")
    cfg.layers = cfg.layers[:4]
    for lay in cfg.layers:
        lay.attention.inner_attention.sdpa_backends = ["FLASH_ATTENTION"]
    return cfg


def fields(cfg):
    lay = cfg.layers[0]
    att, ffn = lay.attention, lay.feed_forward
    return dict(dim=cfg.dim, n_layers=len(cfg.layers), n_heads=att.n_heads, n_kv_heads=att.n_kv_heads,
                head_dim=att.rope.dim, ffn_hidden=ffn.w2.in_features, rope_theta=att.rope.theta,
                rope_scaling=repr(att.rope.scaling), norm_eps=lay.attention_norm.eps,
                attention=type(att.inner_attention).__qualname__,
                sdpa_backends=list(att.inner_attention.sdpa_backends), local_compile=list(cfg.local_compile.regions))


def build(cls_cfg, ctx):
    from torchtitan.tools import utils
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cls_cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
    return model


def placements(model):
    out = {}
    for n, p in model.named_parameters():
        loc = p.to_local() if hasattr(p, "to_local") else p
        out[n] = dict(shape=list(p.shape), local=list(loc.shape), dtype=str(loc.dtype),
                      placements=[str(x) for x in getattr(p, "placements", ())],
                      mesh=list(getattr(getattr(p, "device_mesh", None), "mesh_dim_names", None) or []))
    return out


def main(out):
    dist.init_process_group("fake", rank=0, world_size=8, store=FakeStore())
    from torchtitan.config.configs import PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
    seq = 16384
    rec = dict(torch=torch.__version__, arms={})
    for name, deg in ARMS.items():
        par = ParallelismConfig(data_parallel_shard_degree=deg["dp_shard"], tensor_parallel_degree=deg["tp"],
                                enable_sequence_parallel=deg["tp"] > 1)
        ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=8), dump_folder=tempfile.mkdtemp())
        cfg = config(par, seq)
        rec.setdefault("fields", fields(cfg))
        prec = PrecisionConfig(dtype="bfloat16")
        for impl in ("graph_trainer_simplefsdp", "titan_fsdp2"):
            row = {}
            try:
                if impl == "graph_trainer_simplefsdp":
                    model = build(cfg, ctx)
                    rec.setdefault("params_per_layer", sum(p.numel() for p in model.layers["0"].parameters()))
                    model = model.parallelize(parallelism_context=ctx, precision=prec,
                                              training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=seq),
                                              parallelism=par, compile_config=GraphTrainerCompileConfig(),
                                              activation_remat=None, dump_folder=tempfile.mkdtemp())
                    FullActivationRematConfig().apply(model, block_container_fqns=["layers"])
                else:
                    from torchtitan.models.llama3 import flavors
                    base = flavors.build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="varlen")
                    base.layers = base.layers[:4]
                    for lay in base.layers:
                        lay.attention.inner_attention.sdpa_backends = ["FLASH_ATTENTION"]
                    base.local_compile.regions = [r for r in base.local_compile.regions if r != "loss"]
                    model = build(base, ctx)
                    model = model.parallelize(parallelism_context=ctx, precision=prec, parallelism=par,
                                              local_compile=base.local_compile,
                                              activation_remat=FullActivationRematConfig(),
                                              dump_folder=tempfile.mkdtemp())
                pl = placements(model)
                row.update(ok=True, model=type(model).__qualname__,
                           block=type(model.layers["0"]).__qualname__,
                           resident_bytes_per_rank=sum(
                               (p.to_local() if hasattr(p, "to_local") else p).numel() * 2
                               for p in model.parameters()),
                           params=pl)
            except Exception as e:                                       # noqa: BLE001 -- recorded
                import traceback
                row.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
            rec["arms"][f"{name}/{impl}"] = row
            print(f"{name}/{impl}: ok={row['ok']}" + (f" resident {row['resident_bytes_per_rank'] / 2**20:.0f} MiB"
                                                      if row.get("ok") else f" {row['error'][:300]}"), flush=True)
    print(json.dumps(rec["fields"]), "params per layer", rec.get("params_per_layer"))
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
