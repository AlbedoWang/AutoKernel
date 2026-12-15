"""T0.4 CPU-only check of the I-arm plumbing under Dynamo (no GPU): probe.py's model construction for an arm
(graph_trainer flavor, layers[:4], SimpleFSDP via GraphTrainerLlama3Model.parallelize, full remat) on a fake process
group of 8 (rank 0's view; collectives return without communicating), materialized on CPU, then one forward +
backward at a small S under torch.compile(backend="aot_eager") with TORCH_LOGS=graph_breaks, so that graph breaks
from SimpleFSDP's parametrization, spmd_types, the remat regions or the decoder show before any GPU time.  The
attention cannot be FA3 here (CUDA only): the flavor's "flex" backend stands in for this check only; the mesh's rank
layout (tp innermost) is printed for probe.py's token sharding.
usage: CUDA_VISIBLE_DEVICES= TORCH_LOGS=graph_breaks python prep_cpu_compile.py ARM SEQ   (titan_env)"""
import sys
import tempfile

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

import probe


def main(arm, seq):
    dist.init_process_group("fake", rank=0, world_size=8, store=FakeStore())
    from torch._dynamo.utils import counters
    from torchtitan.config.configs import PrecisionConfig, TrainingConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
    from torchtitan.experiments.graph_trainer.llama3.flavors import build_model_config
    from torchtitan.models.common.attention import FlexInnerAttention
    from torchtitan.tools import utils
    a = probe.ARMS[arm]
    par = ParallelismConfig(data_parallel_shard_degree=a["dp"], tensor_parallel_degree=a["tp"],
                            enable_sequence_parallel=a["tp"] > 1)
    ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=8), dump_folder=tempfile.mkdtemp())
    if a["tp"] > 1:
        print("tp mesh of rank 0:", ctx.get_mesh("tp").mesh.tolist(), flush=True)
    cfg = build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="flex")
    cfg.layers = cfg.layers[:probe.LAYERS]
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
    model = model.parallelize(parallelism_context=ctx, precision=PrecisionConfig(dtype="bfloat16"),
                              training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=seq), parallelism=par,
                              compile_config=GraphTrainerCompileConfig(), activation_remat=None,
                              dump_folder=tempfile.mkdtemp())
    FullActivationRematConfig().apply(model, block_container_fqns=["layers"])
    with ctx.activate_spmd():
        # uninitialized values: only the traced program matters here (the fake process group returns garbage
        # anyway); init_weights cannot run without a GPU (DTensor's RNG tracker divides by the device count,
        # torch/distributed/tensor/_random.py _resolve_device, on TorchTitan's "cuda" mesh, tools/utils.py)
        model.to_empty(device="cpu")
    n = seq // a["tp"]
    x = torch.randn(n, probe.DIM, dtype=torch.bfloat16)
    dy = torch.randn(n, probe.DIM, dtype=torch.bfloat16)
    positions = torch.arange(seq)
    with ctx.activate_spmd():
        meta = {FlexInnerAttention: cfg.layers[0].attention.inner_attention.build_attention_metadata(
            positions, max_context_length=seq)}
        fn = torch.compile(model, backend="aot_eager")
        y = fn(x, positions, meta)
        y.backward(dy)
    print(f"{arm} S={seq}: forward + backward done, output {tuple(y.shape)}; graph breaks "
          f"{sum(counters['graph_break'].values())}: {dict(counters['graph_break'])}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
