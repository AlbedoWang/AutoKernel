"""Rowwise template: one program per row (or row block), the row streamed in column
chunks so register use stays bounded at any width.  Kernels: rmsnorm forward (y = x * rstd * g, rstd out),
rmsnorm backward (dx), gain gradient (column reduction of dy * x * rstd over rows, two stage).
Prologue hook SRC_N: the input row is the sum of SRC_N source buffers (consumer-fused merge of partials,
e.g. all-reduce + norm with the partials read from peers or a staging buffer).  bf16 in / out, fp32 math.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


LIMIT = 2_000_000


@triton.jit
def k_rmsnorm_fwd(X, X2, X3, G, Y, RSTD, FLAGS, ERR, PTAB, N, sxm, sym, eps, SRC_N: tl.constexpr, N_EXTRA: tl.constexpr,
                  HAS_G: tl.constexpr, SYNC: tl.constexpr, R: tl.constexpr, W: tl.constexpr, BN: tl.constexpr,
                  ONE_PASS: tl.constexpr, LIMIT: tl.constexpr):
    """x = X[row] + sum(X2 peers) + sum(X3 replicated residuals); y = x * rstd * g.
    SYNC 1: spin until every peer's flag is set (stream mem-ops signal their partials complete).
    SYNC 2: in-kernel epoch barrier, no host/stream sync at all: FLAGS = [W-1 peer slots | my epoch | done
    counter]; program 0 release-stores epoch+1 into every peer's slot for me (PTAB = peer flag addresses),
    every program acquire-spins on its own slots, and the last program to finish advances the epoch
    (CUDA-graph safe: the epoch lives on the device)."""
    row = tl.program_id(0)
    if SYNC == 1:
        for j in tl.static_range(SRC_N - 1):
            fl_ = tl.load(FLAGS + j, volatile=True)
            it_ = tl.load(ERR, volatile=True) * LIMIT
            while (fl_ < 1) & (it_ < LIMIT):
                fl_ = tl.load(FLAGS + j, volatile=True)
                it_ += 1
            if it_ >= LIMIT:
                tl.atomic_xchg(ERR, 1)
    if SYNC == 2:
        ep_ = tl.load(FLAGS + (W - 1)) + 1
        if row == 0:
            for j in tl.static_range(W):
                if j != R:
                    p = tl.load(PTAB + j).to(tl.pointer_type(tl.int32))
                    if R > j:
                        tl.atomic_xchg(p + (R - 1), ep_, sem="release", scope="sys")
                    else:
                        tl.atomic_xchg(p + R, ep_, sem="release", scope="sys")
        for j in tl.static_range(W):
            if j != R:
                if j > R:
                    sl = j - 1
                else:
                    sl = j
                fl_ = tl.load(FLAGS + sl, volatile=True)
                it_ = tl.load(ERR, volatile=True) * LIMIT
                while (fl_ < ep_) & (it_ < LIMIT):
                    fl_ = tl.load(FLAGS + sl, volatile=True)
                    it_ += 1
                if it_ >= LIMIT:
                    tl.atomic_xchg(ERR, 1)
                fl_ = tl.atomic_add(FLAGS + sl, 0, sem="acquire", scope="sys")
    xr = X + row * sxm
    if ONE_PASS:
        # the whole row fits one block: every source is read exactly once (a remote source costs one NVLink
        # round trip instead of 2 x N/BN), the row stays in registers between the statistic and the normalize
        cols = tl.arange(0, BN)
        m = cols < N
        x = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        for j in tl.static_range(SRC_N - 1):
            x += tl.load(X2[j] + row * sxm + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
        for j in tl.static_range(N_EXTRA):
            x += tl.load(X3[j] + row * sxm + cols, mask=m, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
        tl.store(RSTD + row, rstd)
        y = x * rstd
        if HAS_G:
            y = y * tl.load(G + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(Y + row * sym + cols, y.to(tl.bfloat16), mask=m)
        if SYNC == 2:
            done_ = tl.atomic_add(FLAGS + W, 1, sem="acq_rel", scope="gpu")
            if done_ == tl.num_programs(0) - 1:
                tl.store(FLAGS + W, 0)
                tl.store(FLAGS + (W - 1), ep_)
        return
    ss = tl.zeros((BN,), dtype=tl.float32)
    for c0 in range(0, N, BN):
        cols = c0 + tl.arange(0, BN)
        m = cols < N
        x = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        for j in tl.static_range(SRC_N - 1):
            x += tl.load(X2[j] + row * sxm + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
        for j in tl.static_range(N_EXTRA):
            x += tl.load(X3[j] + row * sxm + cols, mask=m, other=0.0).to(tl.float32)
        ss += x * x
    rstd = 1.0 / tl.sqrt(tl.sum(ss, axis=0) / N + eps)
    tl.store(RSTD + row, rstd)
    for c0 in range(0, N, BN):
        cols = c0 + tl.arange(0, BN)
        m = cols < N
        x = tl.load(xr + cols, mask=m, other=0.0).to(tl.float32)
        for j in tl.static_range(SRC_N - 1):
            x += tl.load(X2[j] + row * sxm + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
        for j in tl.static_range(N_EXTRA):
            x += tl.load(X3[j] + row * sxm + cols, mask=m, other=0.0).to(tl.float32)
        y = x * rstd
        if HAS_G:
            y = y * tl.load(G + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(Y + row * sym + cols, y.to(tl.bfloat16), mask=m)
    if SYNC == 2:
        # last program to finish advances my epoch (all programs read it at their start)
        done_ = tl.atomic_add(FLAGS + W, 1, sem="acq_rel", scope="gpu")
        if done_ == tl.num_programs(0) - 1:
            tl.store(FLAGS + W, 0)
            tl.store(FLAGS + (W - 1), ep_)


@triton.jit
def k_rmsnorm_bwd(DY, X, G, RSTD, DX, N, sm, HAS_G: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    rstd = tl.load(RSTD + row)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for c0 in range(0, N, BN):
        cols = c0 + tl.arange(0, BN)
        m = cols < N
        x = tl.load(X + row * sm + cols, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * sm + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_G:
            dy = dy * tl.load(G + cols, mask=m, other=0.0).to(tl.float32)
        acc += dy * x
    c = tl.sum(acc, axis=0) * rstd * rstd / N          # mean(dxhat * xhat)
    for c0 in range(0, N, BN):
        cols = c0 + tl.arange(0, BN)
        m = cols < N
        x = tl.load(X + row * sm + cols, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY + row * sm + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_G:
            dy = dy * tl.load(G + cols, mask=m, other=0.0).to(tl.float32)
        dx = rstd * (dy - x * c)
        tl.store(DX + row * sm + cols, dx.to(tl.bfloat16), mask=m)


@triton.jit
def k_rmsnorm_dgain(DY, X, RSTD, PART, M, N, sm, ROWS: tl.constexpr, SUB: tl.constexpr, BN: tl.constexpr):
    """PART[pid_m, cols] = sum over rows [pid_m*ROWS, +ROWS) of dy * x * rstd, in SUB-row sub-blocks"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    cm = cols < N
    acc = tl.zeros((SUB, BN), dtype=tl.float32)
    r0 = pid_m * ROWS
    for rr in range(0, ROWS, SUB):
        rows = r0 + rr + tl.arange(0, SUB)
        rm = rows < M
        m2 = rm[:, None] & cm[None, :]
        x = tl.load(X + rows[:, None] * sm + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + rows[:, None] * sm + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        acc += dy * x * rstd[:, None]
    tl.store(PART + pid_m * N + cols, tl.sum(acc, axis=0), mask=cm)


def rmsnorm_fwd(x, g, y, rstd, eps=1e-6, x2=None, x3=None, flags=None, err=None, ptab=None, rank=0, world=1):
    """x: [M, N] bf16 (rows contiguous); g: [N] or None; x2: a peer partial or a tuple of peer partials;
    x3: a replicated residual or a tuple of residuals. flags/err: wait for the peers' mem-op signals;
    with ptab (int64 peer flag addresses) the kernel runs its own epoch barrier instead.  Writes y, rstd."""
    M, N = x.shape
    one_pass = N <= 8192
    bn = triton.next_power_of_2(N) if one_pass else 2048
    f = flags if flags is not None else rstd
    e = err if err is not None else rstd
    sync = 0 if flags is None else (2 if ptab is not None else 1)
    peers = x2 if isinstance(x2, tuple) else (() if x2 is None else (x2,))
    extras = x3 if isinstance(x3, tuple) else (() if x3 is None else (x3,))
    k_rmsnorm_fwd[(M,)](x, peers, extras, g if g is not None else x, y, rstd,
                        f, e, ptab if ptab is not None else f, N, x.stride(0), y.stride(0), eps,
                        SRC_N=1 + len(peers), N_EXTRA=len(extras), HAS_G=g is not None, SYNC=sync,
                        R=rank, W=world, BN=bn, ONE_PASS=one_pass, LIMIT=LIMIT,
                        num_warps=4 if bn <= 1024 else (8 if bn <= 4096 else 16))
    return y, rstd


def rmsnorm_bwd(dy, x, g, rstd, dx):
    M, N = x.shape
    bn = min(2048, triton.next_power_of_2(N))
    k_rmsnorm_bwd[(M,)](dy, x, g if g is not None else x, rstd, dx, N, x.stride(0), HAS_G=g is not None, BN=bn,
                        num_warps=4 if bn <= 1024 else 8)
    return dx


def rmsnorm_dgain(dy, x, rstd, out=None):
    M, N = x.shape
    ROWS, SUB, BN = 128, 4, 512
    grid = (triton.cdiv(M, ROWS), triton.cdiv(N, BN))
    part = torch.empty(grid[0], N, dtype=torch.float32, device=x.device)
    k_rmsnorm_dgain[grid](dy, x, rstd, part, M, N, x.stride(0), ROWS=ROWS, SUB=SUB, BN=BN, num_warps=4)
    res = part.sum(dim=0)
    if out is not None:
        out.copy_(res.to(out.dtype))
        return out
    return res.to(dy.dtype)


def _test():
    torch.manual_seed(0)
    M, N = 8192, 4096
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    g = (1 + 0.1 * torch.randn(N, device="cuda")).to(torch.bfloat16)
    dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    rstd = torch.empty(M, device="cuda", dtype=torch.float32)
    rmsnorm_fwd(x, g, y, rstd)
    xf = x.float()
    rstd_ref = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    y_ref = xf * rstd_ref * g.float()
    print("fwd rel", ((y.float() - y_ref).norm() / y_ref.norm()).item(), "rstd rel", ((rstd - rstd_ref.squeeze()).norm() / rstd_ref.norm()).item())
    dx = torch.empty_like(x)
    rmsnorm_bwd(dy, x, g, rstd, dx)
    xhat = xf * rstd_ref
    dxhat = dy.float() * g.float()
    dx_ref = rstd_ref * (dxhat - xhat * (dxhat * xhat).mean(-1, keepdim=True))
    print("bwd rel", ((dx.float() - dx_ref).norm() / dx_ref.norm()).item())
    dg = rmsnorm_dgain(dy, x, rstd)
    dg_ref = (dy.float() * xhat).sum(0)
    print("dgain rel", ((dg.float() - dg_ref).norm() / dg_ref.norm()).item())
    import time
    for name, fn, byt in (("fwd", lambda: rmsnorm_fwd(x, g, y, rstd), 4 * M * N), ("bwd", lambda: rmsnorm_bwd(dy, x, g, rstd, dx), 6 * M * N),
                          ("dgain", lambda: rmsnorm_dgain(dy, x, rstd), 4 * M * N),
                          ("torch F.rms_norm fwd", lambda: torch.nn.functional.rms_norm(x, (N,), weight=g, eps=1e-6), 4 * M * N)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        t = (time.time() - t0) / 20
        print(f"{name:22s} {t * 1e6:7.1f} us  {byt / t / 1e12:.2f} TB/s")


if __name__ == "__main__":
    _test()
