"""GPU<->GPU mover microbenchmarks (ported from autokernel/v3/profile/link_sweep.py); torch symmetric memory maps the
pair partner's buffer (rank 2k <-> 2k+1, every pair runs at once on any world size). Feeds memories.peer_hbm,
movers.peer_ldst / peer_sm_copy / peer_push / peer_ce, gpu.launch.copy_eager (fitted by hw_probe.py). Rank 0's time:
  sm     SM-driven pull (load peer -> reduce), pull-copy (peer -> local), push-copy (local -> peer)
         BW vs (grid, warps, BLK); dir=uni (even ranks move, odd ranks idle) or bi (every rank moves)
  ce     copy-engine copy via copy_ on a peer view: per-op time vs size, pull/push, uni/bi, eager/graph;
         c concurrent copies on c streams splitting one transfer
  lat    dependent-load latency on a peer buffer
usage: torchrun --nproc_per_node=8 link_sweep.py [quick]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from common import (chase_buffer, device_info, emit, etime, gtime, init_dist, k_chase, k_copy,  # noqa: E402
                    k_read, symm)

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"


def main():
    r, W, gn = init_dist()
    info = device_info()
    if r == 0:
        emit(probe="device", **info, world=W)
    n = (256 << 20) // 2                      # 256 MiB bf16 per rank
    own, peer = symm(n, torch.bfloat16, gn, r)
    own.copy_(torch.randn(n, device="cuda").to(torch.bfloat16))
    loc = torch.empty(n, dtype=torch.bfloat16, device="cuda")
    Y = torch.empty(1 << 20, device="cuda")
    torch.cuda.synchronize()
    dist.barrier()

    def run(tag, fn, timer=gtime, reps=5, **kw):
        """dir=uni: even ranks time fn while their odd partners idle; dir=bi: every rank runs fn concurrently"""
        for d in ("uni", "bi"):
            dist.barrier()
            torch.cuda.synchronize()
            if d == "uni" and r & 1:
                ms = float("nan")
                # the timing ranks call dist.barrier() before each timed replay; mirror the count
                for _ in range(5):
                    dist.barrier()
            else:
                ms = timer(fn, reps=reps, trials=5, sync=dist.barrier)
            torch.cuda.synchronize()
            t = torch.tensor([ms], device="cuda")
            dist.broadcast(t, 0)
            if r == 0:
                emit(probe=tag, dir=d, ms=t.item(), **kw)

    grids = [8, 16, 32, 64, 132, 264, 528, 1056, 2112]
    if QUICK:
        grids = [32, 132, 528]
    for w in ([4] if QUICK else [4, 8]):
        for blk in ([4096] if QUICK else [1024, 4096, 16384]):
            if blk // (32 * w) > 128:
                continue
            nt = n // blk
            for g in grids:
                b = nt * blk * 2
                run("sm", lambda g=g, blk=blk, w=w, nt=nt: k_read[(g,)](peer, Y, nt, g, blk, 0, num_warps=w),
                    op="pull_read", grid=g, warps=w, blk=blk, inflight_B=g * blk * 2, bytes=b)
                run("sm", lambda g=g, blk=blk, w=w, nt=nt: k_copy[(g,)](peer, loc, nt, g, blk, num_warps=w),
                    op="pull_copy", grid=g, warps=w, blk=blk, inflight_B=g * blk * 2, bytes=b)
                run("sm", lambda g=g, blk=blk, w=w, nt=nt: k_copy[(g,)](loc, peer, nt, g, blk, num_warps=w),
                    op="push_copy", grid=g, warps=w, blk=blk, inflight_B=g * blk * 2, bytes=b)

    # copy engine: per-op time vs size (pull = own CE reads the peer; push = own CE writes the peer)
    sizes = [1 << k for k in range(16, 29, 2)]  # 64 KiB .. 256 MiB
    if QUICK:
        sizes = [1 << 20, 1 << 24, 1 << 28]
    for sz in sizes:
        m = sz // 2
        for op, fn in (("ce_pull", lambda m=m: loc[:m].copy_(peer[:m])),
                       ("ce_push", lambda m=m: peer[:m].copy_(loc[:m]))):
            reps = 50 if sz <= (1 << 22) else 10
            run("ce", fn, timer=etime, reps=reps, op=op, mode="eager", bytes=sz)
            run("ce", fn, timer=gtime, reps=reps, op=op, mode="graph", bytes=sz)
    # c concurrent copies on c streams, one transfer of sz split c ways
    for sz in ([1 << 24, 1 << 28] if not QUICK else [1 << 28]):
        for c in (1, 2, 4, 8):
            m = sz // 2 // c
            streams = [torch.cuda.Stream() for _ in range(c)]

            def fn(m=m, c=c, streams=streams):
                cur = torch.cuda.current_stream()
                for j, s in enumerate(streams):
                    s.wait_stream(cur)
                    with torch.cuda.stream(s):
                        loc[j * m:(j + 1) * m].copy_(peer[j * m:(j + 1) * m])
                for s in streams:
                    cur.wait_stream(s)
            run("ce_conc", fn, timer=etime, reps=10, op="ce_pull", streams=c, bytes=sz)

    # latency of a dependent load chain on the peer's memory
    for mb in ([4, 64] if QUICK else [1, 4, 64, 1024]):
        P, Pp = symm((mb << 20) // 4, torch.int32, gn, r)
        P.copy_(chase_buffer(mb << 20))
        torch.cuda.synchronize()
        dist.barrier()
        out = torch.empty(1, dtype=torch.int32, device="cuda")
        steps = 5000
        if r == 0:
            ms = gtime(lambda Pp=Pp: k_chase[(1,)](Pp, out, steps, num_warps=1), reps=3, trials=3)
            emit(probe="lat", where="peer", ws_MB=mb, steps=steps, ns=ms * 1e6 / steps)
        torch.cuda.synchronize()
        dist.barrier()
        del P, Pp
    if r == 0:
        emit(probe="done")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
