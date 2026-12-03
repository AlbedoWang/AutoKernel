"""Coalesced HBM read sweep on GPU 0, ld.global.cg vs cp.async.cg (ported from the H100 decode-node-pricing probe,
hbm_deep.py; the decode benchmark timer it imported is replaced by common.replay_samples with the same protocol).
Kernel in cp_async.cu, 128 threads per CTA, 148 KiB dynamic shared memory reserved per CTA (one CTA per SM).
Sweep: 16 / 32 / 64 / 132 CTAs x 8 / 16 / 32 requests of 16 B per thread x {ld.global, cp.async}. Every geometry reads
the same cold buffer (the smallest multiple of a common read quantum that is >= 2 x L2, so every grid divides it
evenly). A CUDA graph holds 5 launches; 5 samples of 20 replays after 3 warm replays; per-launch us = replay ms * 1000 / 5.
The per-thread checksums are verified.
hw_probe.py: movers.hbm_cp_async_per_sm.curve.peak = per-SM cp.async cap fitted on the 32-request cp.async rows at
16 / 64 / 132 CTAs (32 CTAs held out), on top of the fitted memories.hbm curve.
usage: python cp_async.py <cp_async.so>"""
import ctypes
import itertools
import json
import math
import os
import sys
from statistics import median, stdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from common import replay_samples  # noqa: E402

CALLS = 5
SHARED = 148 << 10


def main():
    torch.cuda.set_device(0)
    info = torch.cuda.get_device_properties(0)
    grids = (16, 32, 64, 132)
    quantum = math.lcm(*grids) * 128 * 32 * 16
    size = math.ceil(2 * info.L2_cache_size / quantum) * quantum
    x = torch.ones(size // 4, dtype=torch.int32, device="cuda")
    y = torch.empty(max(grids) * 128, dtype=torch.int32, device="cuda")
    lib = ctypes.CDLL(sys.argv[1])
    lib.run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long] + [ctypes.c_int] * 4 + [ctypes.c_size_t]
    lib.run.restype = ctypes.c_int
    for grid, depth, async_copy in itertools.product(grids, (8, 16, 32), (0, 1)):
        def step():
            for _ in range(CALLS):
                rc = lib.run(x.data_ptr(), y.data_ptr(), size // 16, grid, SHARED, depth, async_copy,
                             torch.cuda.current_stream().cuda_stream)
                if rc != 0:
                    raise RuntimeError(f"CUDA return {rc}")
        raw = replay_samples(step, iters=20, trials=5)
        # every vector holds four int32 ones and the grid divides the read length evenly
        assert torch.all(y[:grid * 128] == size // 4 // (grid * 128)).item()
        samples = [1000 * ms / CALLS for ms in raw]
        print(json.dumps(dict(probe="hbm", path="cp.async.cg" if async_copy else "ld.global.cg",
                              ctas=grid, threads=128, requests_per_worker=depth, shared_bytes=SHARED,
                              working_set="cold", work_bytes=size, us=median(samples), sd_us=stdev(samples),
                              samples_us=samples, bandwidth_gbs=size / median(samples) / 1000)), flush=True)


if __name__ == "__main__":
    main()
