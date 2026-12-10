"""M4 final, box diagnosis: NCCL communicator creation on the 8 GPUs as execute.py does it (configure_nccl, then
init_process_group("nccl", device_id)), one all_reduce over the world and one over each 4-GPU subgroup (new_group),
under the environment the caller sets (e.g. NCCL_NVLS_ENABLE).  Prints per rank 0 the result or the error.
usage (box, torchrun --nproc_per_node=8): python -m ... nccl_probe"""
import os

import torch
import torch.distributed as dist

from autokernel.runtime.nccl_env import configure_nccl


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    configure_nccl()
    try:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
        x = torch.ones(1 << 20, device="cuda")
        dist.all_reduce(x)
        groups = [dist.new_group(list(range(0, 4))), dist.new_group(list(range(4, 8)))]
        y = torch.ones(1 << 20, device="cuda")
        dist.all_reduce(y, group=groups[rank // 4])
        torch.cuda.synchronize()
        if rank == 0:
            print(f"ok: world all_reduce {x[0].item()}, subgroup all_reduce {y[0].item()}; NCCL_NVLS_ENABLE="
                  f"{os.environ.get('NCCL_NVLS_ENABLE')}", flush=True)
        dist.destroy_process_group()
    except Exception as e:  # noqa: BLE001  (a diagnosis: the error is the result)
        if rank == 0:
            print(f"failed: {type(e).__name__}: {str(e)[:400]}", flush=True)
        raise


if __name__ == "__main__":
    main()
