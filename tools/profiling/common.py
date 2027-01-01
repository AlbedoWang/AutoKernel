"""Shared helpers of the machine-profile microbenchmarks (ported from the v3 profile, autokernel/v3/profile/common.py).
Every probe prints one JSON object per line on stdout; hw_probe.py fits them into machine-JSON parameters.
Standalone: imports only torch, triton and the CUDA driver (ctypes), never another autokernel module.
Timers (CUDA events, all medians or raw samples in ms):
  gtime           fn issued `reps` times inside one CUDA graph, one replay per trial (v3 probes)
  etime           fn issued eagerly `reps` times back to back (v3 probes)
  replay_samples  a CUDA graph holding one step(), `iters` replays per trial, 3 warm replays first (CUDA probes)"""
import ctypes
import json
import os
import statistics

import torch
import triton
import triton.language as tl

LIMIT = 2_000_000      # spin bound for every in-kernel wait


def emit(**row):
    print(json.dumps(row), flush=True)


def _events():
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def gtime(fn, reps=20, trials=5, sync=None):
    """median per-call ms of fn replayed `reps` times inside one CUDA graph; sync() runs before each replay"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        if sync:
            sync()
        a, b = _events()
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        res.append(a.elapsed_time(b) / reps)
    del g
    return statistics.median(res)


def etime(fn, reps=20, trials=5, sync=None):
    """median per-call ms of fn issued eagerly `reps` times back to back"""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        if sync:
            sync()
        a, b = _events()
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        b.synchronize()
        res.append(a.elapsed_time(b) / reps)
    return statistics.median(res)


def replay_samples(step, iters=20, trials=7, warm=3):
    """per-replay ms of a CUDA graph capturing one step() (step runs once eagerly first): `trials` samples, each the
    mean over `iters` back-to-back replays after `warm` untimed replays"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        a, b = _events()
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        res.append(a.elapsed_time(b) / iters)
    del g
    return res


def device_info():
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(name=p.name, sms=p.multi_processor_count, l2=getattr(p, "L2_cache_size", 0),
                mem=p.total_memory, cc=f"{p.major}.{p.minor}")


# ---- kernels shared by several probes -------------------------------------------------------------

@triton.jit
def k_read(X, Y, n_tiles, nprog, BLK: tl.constexpr, ST: tl.constexpr):
    """persistent read: program p reads tiles p, p+nprog, ...; one BLK-wide load in flight per
    iteration unless ST > 0 asks the pipeliner for ST stages"""
    pid = tl.program_id(0)
    acc = tl.zeros((BLK,), dtype=tl.float32)
    if ST == 0:
        for i in range(pid, n_tiles, nprog):
            acc += tl.load(X + i.to(tl.int64) * BLK + tl.arange(0, BLK)).to(tl.float32)
    else:
        for i in tl.range(pid, n_tiles, nprog, num_stages=ST):
            acc += tl.load(X + i.to(tl.int64) * BLK + tl.arange(0, BLK)).to(tl.float32)
    tl.store(Y + pid, tl.sum(acc))


@triton.jit
def k_read1(X, Y, BLK: tl.constexpr):
    """non-persistent read: one tile per program"""
    pid = tl.program_id(0)
    v = tl.load(X + pid.to(tl.int64) * BLK + tl.arange(0, BLK)).to(tl.float32)
    tl.store(Y + pid, tl.sum(v))


@triton.jit
def k_write(X, n_tiles, nprog, BLK: tl.constexpr):
    pid = tl.program_id(0)
    v = tl.full((BLK,), 1.0, tl.bfloat16)
    for i in range(pid, n_tiles, nprog):
        tl.store(X + i.to(tl.int64) * BLK + tl.arange(0, BLK), v)


@triton.jit
def k_copy(X, Z, n_tiles, nprog, BLK: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(pid, n_tiles, nprog):
        o = i.to(tl.int64) * BLK + tl.arange(0, BLK)
        tl.store(Z + o, tl.load(X + o))


@triton.jit
def k_chase(P, OUT, steps):
    """dependent-load chain: latency of one load = time / steps"""
    i = tl.load(P)
    for _ in range(steps):
        i = tl.load(P + i)
    tl.store(OUT, i)


@triton.jit
def k_empty(Y):
    pass


def chase_buffer(nbytes, device="cuda", line=128, seed=0):
    """int32 buffer holding a random single cycle over `line`-byte lines (values are element offsets)"""
    stride = line // 4
    nl = max(2, nbytes // line)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(nl, generator=g)
    nxt = torch.roll(perm, -1)
    P = torch.zeros(nl * stride, dtype=torch.int32)
    P[perm * stride] = (nxt * stride).to(torch.int32)      # line 0 is on the cycle, so the chain starts at P[0]
    return P.to(device)


# ---- CUDA driver stream memops (flags without SMs) ----------------------------------------------

_CU = None


def _cu():
    global _CU
    if _CU is None:
        _CU = ctypes.CDLL("libcuda.so.1")
        _CU.cuStreamWriteValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        _CU.cuStreamWriteValue32_v2.restype = ctypes.c_int
        _CU.cuStreamWaitValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        _CU.cuStreamWaitValue32_v2.restype = ctypes.c_int
    return _CU


CU_STREAM_WAIT_VALUE_GEQ = 0


def write_value(addr, v, stream=None):
    s = stream or torch.cuda.current_stream()
    rc = _cu().cuStreamWriteValue32_v2(ctypes.c_void_p(s.cuda_stream), addr, v, 0)
    if rc:
        raise RuntimeError(f"cuStreamWriteValue32 rc={rc}")


def wait_value(addr, v, stream=None):
    s = stream or torch.cuda.current_stream()
    rc = _cu().cuStreamWaitValue32_v2(ctypes.c_void_p(s.cuda_stream), addr, v, CU_STREAM_WAIT_VALUE_GEQ)
    if rc:
        raise RuntimeError(f"cuStreamWaitValue32 rc={rc}")


# ---- multi-rank setup (pairwise probes pair rank 2k with 2k+1) -----------------------------------

def init_dist(symm=True):
    import torch.distributed as dist
    r = int(os.environ["RANK"])
    torch.cuda.set_device(r)
    dist.init_process_group("nccl", device_id=torch.device("cuda", r))
    gn = dist.group.WORLD.group_name
    if symm:
        import torch.distributed._symmetric_memory as sm
        sm.enable_symm_mem_for_group(gn)
    return r, int(os.environ["WORLD_SIZE"]), gn


def symm(n, dtype, gn, rank):
    """symmetric buffer of n elements: (own tensor, peer view mapped on this device)"""
    import torch.distributed._symmetric_memory as sm
    t = sm.empty(n, dtype=dtype, device="cuda")
    h = sm.rendezvous(t, gn)
    return t, h.get_buffer(rank ^ 1, (n,), dtype, 0)          # pairwise probes: 0<->1, 2<->3, ... on any world
