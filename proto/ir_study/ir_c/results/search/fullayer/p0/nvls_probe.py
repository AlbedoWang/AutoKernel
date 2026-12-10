"""P0 (user's plan): NVLS health on the 8 H100s with NCCL defaults (NCCL_NVLS_ENABLE not set): one world all_reduce,
reduce_scatter_tensor and all_gather_into_tensor of 64 MiB bf16, as execute.py creates its communicator
(autokernel.runtime.nccl_env.configure_nccl, then init_process_group("nccl", device_id)); m4_final/nccl_probe.py
extended to the three collectives.  Rank 0 prints the result, the NVLS-related environment and the per-call seconds;
run with NCCL_DEBUG=INFO to see whether NCCL set up NVLS.
usage (box, torchrun --nproc_per_node=8): python -m proto.ir_study.ir_c.results.search.fullayer.p0.nvls_probe"""
import os
import time

import torch
import torch.distributed as dist

from autokernel.runtime.nccl_env import configure_nccl


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    configure_nccl()
    try:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
        n = 32 << 20                                   # 32M bf16 = 64 MiB
        x = torch.full((n,), float(rank + 1), device="cuda", dtype=torch.bfloat16)
        out = {}
        t0 = time.time()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        out["all_reduce"] = (time.time() - t0, x[0].item())
        y = torch.empty(n // world, device="cuda", dtype=torch.bfloat16)
        t0 = time.time()
        dist.reduce_scatter_tensor(y, torch.ones(n, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()
        out["reduce_scatter"] = (time.time() - t0, y[0].item())
        z = torch.empty(n, device="cuda", dtype=torch.bfloat16)
        t0 = time.time()
        dist.all_gather_into_tensor(z, torch.full((n // world,), float(rank), device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()
        out["all_gather"] = (time.time() - t0, z[(n // world) * (world - 1)].item())
        if rank == 0:
            env = {k: v for k, v in os.environ.items() if k.startswith("NCCL_")}
            print(f"ok: {out}; expected all_reduce {world * (world + 1) / 2}, reduce_scatter {world}, all_gather "
                  f"{world - 1}; NCCL env {env}", flush=True)
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001  (a diagnosis: the error is the result)
        if rank == 0:
            print(f"failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
        raise


if __name__ == "__main__":
    main()
