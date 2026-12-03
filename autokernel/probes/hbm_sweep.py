"""Local-memory and launch microbenchmarks on one GPU (ported from autokernel/v3/profile/hbm_sweep.py).
Feeds memories.hbm / hbm_write / l2, movers.hbm_ldst, cta_concurrency, gpu.launch.graph / eager, gpu.cta_rate
(fitted by hw_probe.py). Triton kernels from common.py, CUDA-graph or eager event timing:
  hbm    persistent read BW vs (grid, warps, BLK) on 1 GiB (L2-cold by size); write and copy on a subset
  stages persistent read with tl.range(num_stages=ST): CTA-level pipelining depth (H3)
  waves  non-persistent read (one tile per program) vs total tiles
  l2     read BW vs working set, hot (same buffer re-read back to back)
  lat    dependent-load latency vs buffer size (L2 / HBM / HBM+TLB)
  launch empty kernel per-launch time, eager vs CUDA graph, vs grid
usage: python hbm_sweep.py [quick]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from common import (chase_buffer, device_info, emit, etime, gtime, k_chase, k_copy, k_empty,  # noqa: E402
                    k_read, k_read1, k_write)

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
GiB = 1 << 30


def main():
    torch.cuda.set_device(0)
    info = device_info()
    emit(probe="device", **info)
    sms = info["sms"]
    n = GiB // 2                              # bf16 elements in 1 GiB
    X = torch.randn(n, device="cuda").to(torch.bfloat16)
    Z = torch.empty_like(X)
    Y = torch.empty(1 << 20, device="cuda")

    grids = [33, 66, 132, 264, 396, 528, 792, 1056, 1584, 2112, 4224]
    warps_l = [1, 2, 4, 8, 16]
    blks = [512, 1024, 2048, 4096, 8192]
    if QUICK:
        grids, warps_l, blks = [132, 528, 2112], [4], [4096]

    # hbm: read
    for w in warps_l:
        for blk in blks:
            if blk < 32 * w:
                continue
            nt = n // blk
            for g in grids:
                ms = gtime(lambda g=g, blk=blk, w=w, nt=nt: k_read[(g,)](X, Y, nt, g, blk, 0, num_warps=w), reps=5)
                emit(probe="hbm", op="read", grid=g, warps=w, blk=blk, elem=2, inflight_B=g * blk * 2,
                     bytes=nt * blk * 2, ms=ms, GBs=nt * blk * 2 / ms / 1e6)
    # hbm: write, copy (subset)
    for w in ([4] if QUICK else [4, 8]):
        for blk in ([4096] if QUICK else [1024, 4096]):
            nt = n // blk
            for g in grids:
                ms = gtime(lambda g=g, blk=blk, w=w, nt=nt: k_write[(g,)](X, nt, g, blk, num_warps=w), reps=5)
                emit(probe="hbm", op="write", grid=g, warps=w, blk=blk, elem=2, inflight_B=g * blk * 2,
                     bytes=nt * blk * 2, ms=ms, GBs=nt * blk * 2 / ms / 1e6)
                ms = gtime(lambda g=g, blk=blk, w=w, nt=nt: k_copy[(g,)](X, Z, nt, g, blk, num_warps=w), reps=5)
                emit(probe="hbm", op="copy", grid=g, warps=w, blk=blk, elem=2, inflight_B=g * blk * 2,
                     bytes=2 * nt * blk * 2, ms=ms, GBs=2 * nt * blk * 2 / ms / 1e6)
    X.copy_(torch.randn(n, device="cuda").to(torch.bfloat16))

    # stages: same read with software pipelining
    for blk in ([4096] if QUICK else [1024, 4096]):
        nt = n // blk
        for st in (2, 3, 4):
            for g in grids:
                try:
                    ms = gtime(lambda g=g, blk=blk, st=st, nt=nt: k_read[(g,)](X, Y, nt, g, blk, st, num_warps=4),
                               reps=5)
                except Exception as e:  # noqa: BLE001
                    emit(probe="stages", blk=blk, st=st, grid=g, error=f"{type(e).__name__}: {str(e)[:160]}")
                    break
                emit(probe="stages", op="read", grid=g, warps=4, blk=blk, st=st, inflight_B=g * blk * 2,
                     bytes=nt * blk * 2, ms=ms, GBs=nt * blk * 2 / ms / 1e6)

    # waves: one tile per program, total tiles sweep (the multi-wave regime of generated kernels)
    for w in (4, 8):
        for blk in (1024, 4096, 16384):
            res = min(32, 64 // w)            # resident CTAs/SM when warps are the limit
            for waves in (0.25, 0.5, 1, 2, 4, 8, 32, 128):
                tiles = max(1, int(waves * sms * res))
                if tiles * blk > n:
                    continue
                ms = gtime(lambda tiles=tiles, blk=blk, w=w: k_read1[(tiles,)](X, Y, blk, num_warps=w), reps=20)
                emit(probe="waves", grid=tiles, warps=w, blk=blk, bytes=tiles * blk * 2, ms=ms,
                     GBs=tiles * blk * 2 / ms / 1e6)

    # l2: hot working-set sweep (re-read the same prefix back to back inside one graph)
    for mb in ([8, 32, 128] if QUICK else [2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 256]):
        m = mb * (1 << 20) // 2
        blk = 4096
        nt = m // blk
        g = min(2112, nt)
        ms = gtime(lambda g=g, nt=nt: k_read[(g,)](X, Y, nt, g, blk, 0, num_warps=4), reps=50)
        emit(probe="l2", ws_MB=mb, grid=g, bytes=nt * blk * 2, ms=ms, GBs=nt * blk * 2 / ms / 1e6)

    # lat: dependent loads
    out = torch.empty(1, dtype=torch.int32, device="cuda")
    for mb in ([4, 1024] if QUICK else [1, 4, 16, 32, 64, 256, 1024, 4096]):
        P = chase_buffer(mb << 20)
        steps = 20000
        ms = gtime(lambda P=P: k_chase[(1,)](P, out, steps, num_warps=1), reps=3, trials=3)
        emit(probe="lat", where="local", ws_MB=mb, steps=steps, ns=ms * 1e6 / steps)
        del P
    torch.cuda.empty_cache()

    # launch: empty kernel
    for g in (1, sms, 8 * sms, 64 * sms, 512 * sms):
        e = etime(lambda g=g: k_empty[(g,)](Y), reps=200)
        gr = gtime(lambda g=g: k_empty[(g,)](Y), reps=200)
        emit(probe="launch", grid=g, eager_us=e * 1e3, graph_us=gr * 1e3)
    emit(probe="done")


if __name__ == "__main__":
    main()
