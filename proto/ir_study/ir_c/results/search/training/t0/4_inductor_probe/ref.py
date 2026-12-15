"""T0.4 numeric-gate reference: the same TorchTitan model (main's Llama-3 70B flavor, layers[:4], tok_embeddings /
norm / lm_head None) on one GPU in fp32 autograd, no parallelism, no remat, with probe.py's values (every parameter's
bf16-rounded deterministic value and the seeded X0 / dY, in fp32).  Attention: FlexInnerAttention (the flavor's
"flex" backend: FA3 has no fp32 path), causal over the one document as the varlen metadata of the arms.
Saves {"out": X4 [S, 8192] fp32, "grads": {name: dW fp32}} for probe.py --action gate.
usage: torchrun --nproc_per_node=1 ref.py OUT.pt --seq S   (titan_env)"""
import argparse
import os
import tempfile

import torch
import torch.distributed as dist

from probe import LAYERS, activation, full_value


def main(out, seq):
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    from torchtitan.config.configs import PrecisionConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.models.common.attention import FlexInnerAttention
    from torchtitan.models.llama3.flavors import build_model_config
    from torchtitan.tools import utils
    par = ParallelismConfig(data_parallel_shard_degree=1, tensor_parallel_degree=1)
    ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=1), dump_folder=tempfile.mkdtemp())
    cfg = build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="flex")
    cfg.layers = cfg.layers[:LAYERS]
    cfg.local_compile.regions = [r for r in cfg.local_compile.regions if r != "loss"]
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.float32):
        model = cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
    prec = PrecisionConfig(dtype="float32", param_dtype="float32")         # param_dtype defaults to bfloat16
    model = model.parallelize(parallelism_context=ctx, precision=prec, parallelism=par,
                              local_compile=cfg.local_compile, activation_remat=None, dump_folder=tempfile.mkdtemp())
    with ctx.activate_spmd():
        model.to_empty(device="cuda")
        model.init_weights(buffer_device=None)
    with torch.no_grad():                       # parallelize wraps the parameters as DTensors on a 1-rank mesh
        for n, p in model.named_parameters():
            loc = p.to_local() if hasattr(p, "to_local") else p
            assert tuple(loc.shape) == tuple(p.shape), (n, loc.shape, p.shape)
            loc.copy_(full_value(n, tuple(p.shape)).float())
    x = activation("X0", seq).float()
    dy = activation("dY", seq).float()
    positions = torch.arange(seq, device="cuda")
    inner = cfg.layers[0].attention.inner_attention
    with ctx.activate_spmd():
        meta = {FlexInnerAttention: inner.build_attention_metadata(positions, max_context_length=seq)}
        y = model(x, positions, meta)
        y.backward(dy)
    grads = {n: (p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad).detach().cpu()
             for n, p in model.named_parameters()}
    y = y.full_tensor() if hasattr(y, "full_tensor") else y
    torch.save(dict(seq=seq, out=y.detach().cpu(), grads=grads,
                    attention=type(model.layers["0"].attention.inner_attention).__qualname__), out)
    print(f"saved {out}: out {tuple(y.shape)}, {sum(1 for _ in model.parameters())} grads", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seq", type=int, required=True)
    a = ap.parse_args()
    main(a.out, a.seq)
