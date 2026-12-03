"""HMMA dependency-chain microbenchmark on GPU 0 (ported from the H100 decode-gap probe, mma-ring.py; the decode
benchmark timer it imported is replaced by common.replay_samples with the same protocol). Kernel in mma_ring.cu.
Sweep: 32 / 64 / 132 CTAs x 1 / 2 / 4 / 8 independent accumulator chains. A CUDA graph holds 12 back-to-back launches;
7 samples of 20 replays after 3 warm replays; per-launch us = replay ms * 1000 / 12. The output (all-ones bf16 operands)
is checked to equal 16 * 4096 per thread.
hw_probe.py: gpu.compute.mma_sync_latency = 32-CTA 1-chain median / 4096; mma_sync_chains = the chain count with the
lowest 32-CTA median (the 64 / 132-CTA rows add cp.async contention and are kept as context).
usage: python mma_ring.py <mma_ring.so>"""
import ctypes
import json
import os
import sys
from statistics import median, stdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from common import replay_samples  # noqa: E402

CALLS = 12


def main():
    torch.cuda.set_device(0)
    lib = ctypes.CDLL(sys.argv[1])
    lib.run.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    lib.run.restype = ctypes.c_int
    for ctas in (32, 64, 132):
        data = torch.ones((ctas, 512, 128, 8), device="cuda", dtype=torch.bfloat16)
        dst = torch.zeros((ctas, 128), device="cuda")
        for chains in (1, 2, 4, 8):
            def step():
                for _ in range(CALLS):
                    rc = lib.run(dst.data_ptr(), data.data_ptr(), ctas, chains, torch.cuda.current_stream().cuda_stream)
                    if rc:
                        raise RuntimeError(f"CUDA return {rc}")
            raw = replay_samples(step, iters=20, trials=7)
            assert torch.all(dst == 16 * 4096).item()
            samples = [ms * 1000 / CALLS for ms in raw]
            print(json.dumps(dict(probe="mma_ring", ctas=ctas, threads=128, instructions_per_warp=4096,
                                  independent_accumulators=chains, median_us=median(samples), sd_us=stdev(samples),
                                  samples_us=samples)), flush=True)


if __name__ == "__main__":
    main()
