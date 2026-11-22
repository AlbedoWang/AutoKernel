"""tests/gpu/test_lower_transfers.disjoint_view alone (torchrun --nproc_per_node=8), for a crash's stack"""
import faulthandler
import os
import sys

import torch
import torch.distributed as dist

faulthandler.enable(all_threads=True)
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
from autokernel.runtime.nccl_env import configure_nccl  # noqa: E402
configure_nccl()
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
from tests.gpu.test_lower_transfers import disjoint_view  # noqa: E402
ok = disjoint_view(rank, world)
print("RANK", rank, "OK" if ok else "FAIL", flush=True)
dist.barrier()
sys.stdout.flush()
os._exit(0 if ok else 1)
