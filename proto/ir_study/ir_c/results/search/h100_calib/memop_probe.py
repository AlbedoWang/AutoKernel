"""H100 calibration step 2 evidence: the cost of the harness's flag mem-ops inside a CUDA graph (runtime/sync.write_value
to a peer's flag word, wait_value on an already-set own flag word), one by one vs batched in one cuStreamBatchMemOp, on a
stream with nothing else in flight.  Every rank at once; slowest rank; ms per graph replay of `n` ops / n.
usage: torchrun --nproc_per_node=8 proto/ir_study/ir_c/results/search/h100_calib/memop_probe.py"""
import ctypes
import os

import torch
import torch.distributed as dist

from autokernel.probes.common import gtime
from autokernel.runtime.sync import Symm, wait_value, write_value


class _Op(ctypes.Structure):                 # CUstreamBatchMemOpParams (writeValue / waitValue share the layout)
    _fields_ = [("operation", ctypes.c_uint), ("pad", ctypes.c_uint), ("address", ctypes.c_uint64),
                ("value", ctypes.c_uint64), ("flags", ctypes.c_uint), ("pad2", ctypes.c_uint),
                ("alias", ctypes.c_uint64), ("rest", ctypes.c_uint64)]   # 48 bytes


def batch(ops):
    lib = ctypes.CDLL("libcuda.so.1")
    arr = (_Op * len(ops))(*ops)
    rc = lib.cuStreamBatchMemOp_v2(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), len(ops), arr, 0)
    if rc:
        raise RuntimeError(f"cuStreamBatchMemOp rc={rc}")


def main():
    r, W = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(r)
    dist.init_process_group("nccl", device_id=torch.device("cuda", r))
    sy = Symm()
    mine, peers = sy.flags(64)
    mine.fill_(1)
    torch.cuda.synchronize()
    dist.barrier()
    others = [j for j in range(W) if j != r]
    res = {}
    res["write_peer_x7"] = gtime(lambda: [write_value(peers[j], r, 1) for j in others], reps=5, trials=5) / 7
    res["wait_own_set_x7"] = gtime(lambda: [wait_value(mine, j, 1) for j in others], reps=5, trials=5) / 7
    WAIT, WRITE = 1, 2                        # CU_STREAM_MEM_OP_WAIT_VALUE_32, CU_STREAM_MEM_OP_WRITE_VALUE_32
    res["wait_own_set_batch7"] = gtime(lambda: batch([_Op(operation=WAIT, address=mine.data_ptr() + 4 * j, value=1, flags=0)
                                                       for j in others]), reps=5, trials=5) / 7
    res["write_peer_batch7"] = gtime(lambda: batch([_Op(operation=WRITE, address=peers[j].data_ptr() + 4 * r, value=1, flags=0)
                                                     for j in others]), reps=5, trials=5) / 7
    out = [None] * W
    dist.all_gather_object(out, res)
    if r == 0:
        for k in res:
            print(f"{k}: per op {max(o[k] for o in out) * 1e3:.2f} us (slowest rank), min rank {min(o[k] for o in out) * 1e3:.2f}")
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
