"""Slowdown matrix gamma[victim, interferer] (ported from autokernel/v3/profile/contention.py); feeds `contention`
(hw_probe.py). Every rank runs the same pair, peer movers pull from the pair partner (rank 2k <-> 2k+1), so peer
traffic is bidirectional as in a real collective; NCCL all_gather runs on the whole world.
Victims: cuBLAS GEMM (C1 shape 4096x5120x8192), cuBLAS GEMM small (1024x5120x8192),
         local HBM stream read (528 CTAs).
Interferers: CE peer pull (copy_ on a peer view), SM peer pull-copy with k CTAs, NCCL all_gather,
             local HBM stream read with k CTAs, a second cuBLAS GEMM.
Method: the interferer is sized to run >= 2x the victim's solo time and is issued first on a side
stream, so the whole victim window overlaps it; gamma_victim = t_with / t_alone. Roles are then
swapped (victim sized 2x) to get the interferer's own slowdown.
usage: torchrun --nproc_per_node=8 contention.py [quick] [nccl_only]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from common import emit, init_dist, k_copy, k_read, symm  # noqa: E402

QUICK = "quick" in sys.argv[1:]
NCCL_ONLY = "nccl_only" in sys.argv[1:]      # PCIe boxes: no peer-memory kernels, NCCL + local interferers only


def main():
    r, W, gn = init_dist(symm=not NCCL_ONLY)
    side = torch.cuda.Stream()
    n = (512 << 20) // 2
    if NCCL_ONLY:
        peer = None
    else:
        own, peer = symm(n, torch.bfloat16, gn, r)
        own.copy_(torch.randn(n, device="cuda").to(torch.bfloat16))
    loc = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    X = torch.randn(n, device="cuda").to(torch.bfloat16)
    Y = torch.empty(1 << 16, device="cuda")
    ag_out = torch.empty((256 << 20) // 2, dtype=torch.bfloat16, device="cuda")
    A = {s: (torch.randn(s[0], s[2], device="cuda").to(torch.bfloat16),
             torch.randn(s[2], s[1], device="cuda").to(torch.bfloat16)) for s in ((4096, 5120, 8192), (1024, 5120, 8192))}
    A2 = (torch.randn(4096, 8192, device="cuda").to(torch.bfloat16),
          torch.randn(8192, 8192, device="cuda").to(torch.bfloat16))
    torch.cuda.synchronize()
    dist.barrier()

    def gemm(shape):
        a, b = A[shape]
        return lambda: torch.mm(a, b)

    def hbm(k, nbytes=256 << 20):
        nt = nbytes // 2 // 4096
        return lambda: k_read[(k,)](X, Y, nt, k, 4096, 0, num_warps=4)

    def ce_pull(nbytes=64 << 20):
        m = nbytes // 2
        return lambda: loc[:m].copy_(peer[:m])

    def sm_pull(k, nbytes=64 << 20):
        nt = nbytes // 2 // 4096
        return lambda: k_copy[(k,)](peer, loc, nt, k, 4096, num_warps=8)

    def nccl_ag(nbytes=64 << 20):
        m = nbytes // 2
        return lambda: dist.all_gather_into_tensor(ag_out[:m], X[:m // W])

    def gemm2():
        return lambda: torch.mm(*A2)

    victims = {"gemm_4096": gemm((4096, 5120, 8192)), "gemm_1024": gemm((1024, 5120, 8192)), "hbm_528": hbm(528)}
    inter = {"nccl_ag": nccl_ag(), "gemm2": gemm2()}
    if not NCCL_ONLY:
        inter["ce_pull"] = ce_pull()
    for k in ((32,) if QUICK else (8, 32, 132)):
        if not NCCL_ONLY:
            inter[f"sm_pull_{k}"] = sm_pull(k)
        inter[f"hbm_{k}"] = hbm(k)
    if NCCL_ONLY:
        inter["nccl_rs"] = (lambda m=(64 << 20) // 2: dist.reduce_scatter_tensor(X[:m // W], ag_out[:m]))
        inter["nccl_ar"] = (lambda m=(64 << 20) // 2: dist.all_reduce(ag_out[:m]))

    def solo(fn, reps):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) / reps

    def pair(vfn, vreps, ifn, ireps):
        """issue the interferer first on `side`, then the victim on the current stream; per-call ms of both"""
        torch.cuda.synchronize()
        dist.barrier()
        cur = torch.cuda.current_stream()
        ia, ib = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        va, vb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            ia.record()
            for _ in range(ireps):
                ifn()
            ib.record()
        va.record()
        for _ in range(vreps):
            vfn()
        vb.record()
        cur.wait_stream(side)
        torch.cuda.synchronize()
        return va.elapsed_time(vb) / vreps, ia.elapsed_time(ib) / ireps

    def agree(x):
        t = torch.tensor([x], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.item()

    # solo calibration
    tv = {k: agree(solo(f, 20)) for k, f in victims.items()}
    ti = {k: agree(solo(f, 10)) for k, f in inter.items()}
    if r == 0:
        emit(probe="solo", victims=tv, interferers=ti)
    for vk, vfn in victims.items():
        for ik, ifn in inter.items():
            vreps = 20
            ireps = max(2, int(2 * vreps * tv[vk] / ti[ik]) + 1)      # interferer covers the victim window
            res = []
            for _ in range(3):
                v, _i = pair(vfn, vreps, ifn, ireps)
                res.append(v)
            gv = agree(sorted(res)[1]) / tv[vk]
            ireps2 = 10
            vreps2 = max(2, int(2 * ireps2 * ti[ik] / tv[vk]) + 1)    # victim covers the interferer window
            res = []
            for _ in range(3):
                _v, i = pair(vfn, vreps2, ifn, ireps2)
                res.append(i)
            gi = agree(sorted(res)[1]) / ti[ik]
            if r == 0:
                emit(probe="contention", victim=vk, interferer=ik, gamma_victim=gv, gamma_interferer=gi,
                     victim_ms=tv[vk], interferer_ms=ti[ik])
    if r == 0:
        emit(probe="done")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
