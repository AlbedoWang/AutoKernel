"""Synchronization and collective latency microbenchmarks (ported from autokernel/v3/profile/sync_lat.py). The
pairwise probes run in every pair (rank 2k <-> 2k+1) at once; NCCL runs on the whole world. Feeds syncs.flag_poll /
cta_barrier / lamport / memop / barrier_kernel / stream_event, movers.nccl_*, gpu.launch.barrier_eager / event_hop /
nccl_eager_* (fitted by hw_probe.py).
  pingpong  one 1-CTA kernel per rank bouncing a flag N times (atomic release store / plain store)
  memop     the same ping-pong with cuStreamWriteValue32 / cuStreamWaitValue32 (no SM)
  kbar      1-CTA epoch barrier kernel, eager and CUDA graph
  nccl      all_reduce / all_gather / reduce_scatter / all_to_all vs bytes, eager and CUDA graph
  hop       cross-stream event dependency inside a CUDA graph
All in-kernel waits are 1-CTA (safe w.r.t. the multi-wave wait pathology) and bounded by LIMIT.
usage: torchrun --nproc_per_node=8 sync_lat.py [quick] [nccl_only]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from common import LIMIT, emit, etime, gtime, init_dist, k_empty, symm, wait_value, write_value  # noqa: E402

QUICK = "quick" in sys.argv[1:]
NCCL_ONLY = "nccl_only" in sys.argv[1:]      # PCIe boxes: no in-kernel peer-sync kernels


@triton.jit
def k_pingpong(MINE, PEER, ERR, base, N, R: tl.constexpr, MODE: tl.constexpr, LIMIT: tl.constexpr):
    """pair role R 0 sends i, R 1 echoes i; MODE 0 atomic release store, MODE 1 plain store (Lamport style)"""
    bad = 0
    for k in range(1, N + 1):
        i = base + k
        it = 0
        if R == 1:
            fl = tl.load(MINE, volatile=True)
            while (fl < i) & (it < LIMIT):
                fl = tl.load(MINE, volatile=True)
                it += 1
        if MODE == 0:
            tl.atomic_xchg(PEER, i, sem='release', scope='sys')
        else:
            tl.store(PEER, i)
        if R == 0:
            fl = tl.load(MINE, volatile=True)
            while (fl < i) & (it < LIMIT):
                fl = tl.load(MINE, volatile=True)
                it += 1
        bad = tl.maximum(bad, (it >= LIMIT).to(tl.int32))
    if bad > 0:
        tl.atomic_xchg(ERR, 1)


@triton.jit
def k_kbar(CNT, MINE, PEER, ERR, R: tl.constexpr, LIMIT: tl.constexpr):
    ep = tl.load(CNT) + 1
    tl.store(CNT, ep)
    tl.atomic_xchg(PEER + R, ep, sem='release', scope='sys')
    fl = tl.load(MINE + 1 - R, volatile=True)
    it = 0
    while (fl < ep) & (it < LIMIT):
        fl = tl.load(MINE + 1 - R, volatile=True)
        it += 1
    if it >= LIMIT:
        tl.atomic_xchg(ERR, 1)


def nccl_part(r, W):
    # nccl collectives vs bytes, eager and CUDA graph
    sizes = [1 << k for k in range(10, 30, 1 if not QUICK else 4)]       # 1 KiB .. 512 MiB
    big = torch.zeros((1 << 29) // 2, dtype=torch.bfloat16, device="cuda")
    out = torch.zeros_like(big)
    # eager pass first: a failed graph capture must not cost the eager numbers
    for mode, timer in (("eager", etime), ("graph", gtime)):
        for sz in sizes:
            m = sz // 2
            ops = {
                "all_reduce": lambda m=m: dist.all_reduce(big[:m]),
                "all_gather": lambda m=m: dist.all_gather_into_tensor(out[:m], big[:m // W]),
                "reduce_scatter": lambda m=m: dist.reduce_scatter_tensor(out[:m // W], big[:m]),
                "all_to_all": lambda m=m: dist.all_to_all_single(out[:m], big[:m]),
            }
            reps = 50 if sz <= (1 << 22) else 5
            for op, fn in ops.items():
                try:
                    us = timer(fn, reps=reps, trials=5, sync=dist.barrier) * 1e3
                    if r == 0:
                        emit(probe="nccl", op=op, mode=mode, bytes=sz, us=us)
                except Exception as e:  # noqa: BLE001
                    torch.cuda.synchronize()
                    if r == 0:
                        emit(probe="nccl", op=op, mode=mode, bytes=sz, error=f"{type(e).__name__}: {str(e)[:160]}")
                    break
    del big, out
    torch.cuda.empty_cache()



def main():
    r, W, gn = init_dist(symm=not NCCL_ONLY)
    err = torch.zeros(1, dtype=torch.int32, device="cuda")

    def check_err(tag):
        e = err.clone()
        dist.all_reduce(e, op=dist.ReduceOp.MAX)
        if e.item():
            if r == 0:
                emit(probe=tag, error="spin bound hit")
            err.zero_()
            return False
        return True

    def timed_both(fn):
        """both ranks run fn after a barrier; rank 0's event time (ms)"""
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        t = torch.tensor([a.elapsed_time(b)], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.item()

    if NCCL_ONLY:
        nccl_part(r, W)
        if r == 0:
            emit(probe="done")
        dist.barrier()
        dist.destroy_process_group()
        return
    # pingpong
    flags, pflags = symm(64, torch.int32, gn, r)
    flags.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    base = 0
    N = 2000 if QUICK else 20000
    for mode in (0, 1):
        for rep in range(3):
            ms = timed_both(lambda: k_pingpong[(1,)](flags, pflags, err, base, N, r & 1, mode, LIMIT, num_warps=1))
            base += N
            if check_err("pingpong") and rep > 0 and r == 0:
                emit(probe="pingpong", mode=("atomic", "plain")[mode], N=N, oneway_us=ms * 1e3 / (2 * N))

    # memop ping-pong (stream front-end, no SMs)
    flags.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    mine_a, peer_a = flags.data_ptr() + 4 * 8, pflags.data_ptr() + 4 * 8
    Nm = 200 if QUICK else 2000
    ep = 0
    try:
        for rep in range(3):
            def f(ep=ep):
                for k in range(1, Nm + 1):
                    if r & 1 == 0:
                        write_value(peer_a, ep + k)
                        wait_value(mine_a, ep + k)
                    else:
                        wait_value(mine_a, ep + k)
                        write_value(peer_a, ep + k)
            ms = timed_both(f)
            ep += Nm
            if rep > 0 and r == 0:
                emit(probe="memop", N=Nm, oneway_us=ms * 1e3 / (2 * Nm))
    except Exception as e:  # noqa: BLE001
        if r == 0:
            emit(probe="memop", error=f"{type(e).__name__}: {str(e)[:200]}")
        torch.cuda.synchronize()

    # kbar
    kf, kpf = symm(64, torch.int32, gn, r)
    kf.zero_()
    cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()
    dist.barrier()
    kb = lambda: k_kbar[(1,)](cnt, kf, kpf, err, r & 1, LIMIT, num_warps=1)  # noqa: E731
    ye = torch.empty(1, device="cuda")
    for mode, timer in (("eager", etime), ("graph", gtime)):
        ms = timer(kb, reps=200, trials=5, sync=dist.barrier)
        ms2 = timer(lambda: (kb(), k_empty[(132,)](ye)), reps=200, trials=5, sync=dist.barrier)
        if check_err("kbar") and r == 0:
            emit(probe="kbar", mode=mode, us=ms * 1e3, with_kernel_us=ms2 * 1e3)

    nccl_part(r, W)

    # hop: graph of N empty kernels on one stream vs alternating two streams through events
    s2 = torch.cuda.Stream()
    yh = torch.empty(1, device="cuda")

    def one():
        for _ in range(20):
            k_empty[(1,)](yh)

    def alt():
        cur = torch.cuda.current_stream()
        for i in range(20):
            if i % 2:
                s2.wait_stream(cur)
                with torch.cuda.stream(s2):
                    k_empty[(1,)](yh)
            else:
                if i:
                    cur.wait_stream(s2)
                k_empty[(1,)](yh)
        cur.wait_stream(s2)
    t1 = gtime(one, reps=10)
    t2 = gtime(alt, reps=10)
    if r == 0:
        emit(probe="hop", kernel_us=t1 * 1e3 / 20, alt_us=t2 * 1e3 / 20, hop_us=(t2 - t1) * 1e3 / 20)
        emit(probe="done")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
