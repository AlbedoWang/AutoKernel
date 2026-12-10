import dataclasses, os, tempfile
import torch, torch.distributed as dist
rank = int(os.environ["RANK"]); torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.configs import PrecisionConfig
from torchtitan.distributed.parallelism_context import ParallelismContext, DistributedTopology
from torchtitan.models.llama3 import flavors
from torchtitan.tools import utils
par = ParallelismConfig(tensor_parallel_degree=8, data_parallel_shard_degree=1, enable_sequence_parallel=True)
ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=8), dump_folder=tempfile.mkdtemp())
cfg = flavors._8b("flex", seq_len=1024, parallelism=par)
cfg.layers = cfg.layers[:1]
cfg.local_compile.regions = [r for r in cfg.local_compile.regions if r != "loss"]
with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
    model = cfg.build()
model = model.parallelize(parallelism_context=ctx, precision=PrecisionConfig(dtype="bfloat16"), parallelism=par,
                          local_compile=cfg.local_compile, activation_remat=None, dump_folder=tempfile.mkdtemp())
with ctx.activate_spmd():
    model.to_empty(device="cuda")
    with torch.no_grad():
        model.init_weights(buffer_device=None)
if rank == 0:
    for n, p in model.named_parameters():
        print("param", n, type(p).__name__, type(p.data).__name__, tuple(p.shape), getattr(p, "placements", None), p.dtype)
    sd = model.state_dict()
    for k, v in sd.items():
        print("sd", k, type(v).__name__, tuple(v.shape), getattr(v, "placements", None))
    for n, b in model.named_buffers():
        print("buf", n, tuple(b.shape), b.dtype)
    print(model.layers["0"])
dist.barrier()
dist.destroy_process_group()
