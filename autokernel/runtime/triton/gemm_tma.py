"""Persistent TMA GEMM (Hopper): tensor-descriptor loads, optional warp specialization, same hooks as
gemm.py for the A operand (A_MODE 0 local / 2 staged chunks with flag waits).  Standalone test vs cuBLAS.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

LIMIT = 2_000_000


@triton.jit
def k_gemm_tma(a_desc, b_desc, c_desc, FLAGS, EPOCH, ERR, PROG,
               M, N, K, T_PER_BLOCK, CH_T, ROT, RANK,
               A_MODE: tl.constexpr, B_T: tl.constexpr, COUNT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               BK: tl.constexpr, GM: tl.constexpr, NPROG: tl.constexpr, STAGES: tl.constexpr, WS: tl.constexpr,
               LIMIT: tl.constexpr):
    """A_MODE 0: plain.  A_MODE 2: A is the gathered buffer whose foreign row-blocks land chunk by chunk
    (CE copies + mem-op flags); tiles of a foreign block spin on FLAGS[slot * chunks + chunk] >= EPOCH first.
    Own rows are visited first (ROT = RANK * T_PER_BLOCK)."""
    pid = tl.program_id(0)
    tm = tl.cdiv(M, BM)
    tn = tl.cdiv(N, BN)
    kt = tl.cdiv(K, BK)
    for t in range(pid, tm * tn, NPROG):
        gsz = GM * tn
        fm = (t // gsz) * GM
        gm = min(tm - fm, GM)
        pm = (fm + (t % gsz) % gm + ROT) % tm
        pn = (t % gsz) // gm
        off_m = pm * BM
        off_n = pn * BN
        if A_MODE == 2:
            owner = pm // T_PER_BLOCK
            if owner != RANK:
                slot = owner - (owner > RANK).to(tl.int32)
                ci = slot * (T_PER_BLOCK // CH_T) + (pm % T_PER_BLOCK) // CH_T
                ep = tl.load(EPOCH)
                fl_ = tl.load(FLAGS + ci, volatile=True)
                it_ = tl.load(ERR, volatile=True) * LIMIT
                while (fl_ < ep) & (it_ < LIMIT):
                    fl_ = tl.load(FLAGS + ci, volatile=True)
                    it_ += 1
                if it_ >= LIMIT:
                    tl.atomic_xchg(ERR, 1)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in tl.range(kt, num_stages=STAGES, warp_specialize=WS):
            a = a_desc.load([off_m, k * BK])
            if B_T:
                b = b_desc.load([off_n, k * BK])
                acc = tl.dot(a, tl.trans(b), acc)
            else:
                b = b_desc.load([k * BK, off_n])
                acc = tl.dot(a, b, acc)
        c_desc.store([off_m, off_n], acc.to(tl.bfloat16))
        if COUNT:
            # producer-side fusion: count finished tiles per row-block; a stream mem-op wait on PROG[block]
            # releases the CE copy of that block to its owner once every tile of it is stored
            tl.debug_barrier()
            tl.atomic_add(PROG + pm // T_PER_BLOCK, 1, sem="release")


class GemmTMA:
    def __init__(self, M, N, K, bm=128, bn=256, bk=64, warps=8, stages=3, gm=8, ws=False, a_mode=0, nsm=132):
        self.M, self.N, self.K = M, N, K
        self.bm, self.bn, self.bk, self.warps, self.stages, self.gm, self.ws = bm, bn, bk, warps, stages, gm, ws
        self.a_mode = a_mode
        self.tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
        self.nprog = min(self.tiles, nsm)
        self._desc = {}

    def desc(self, t, block):
        key = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), tuple(block))
        d = self._desc.get(key)
        if d is None:
            d = TensorDescriptor.from_tensor(t, list(block))
            self._desc[key] = d
        return d

    def __call__(self, A, B, C, A_stg=None, flags=None, epoch=None, err=None, block_rows=0, t_per_block=1, ch_t=1,
                 rot=0, rank=0, prog=None):
        """A: [M, K] -- for A_MODE 2 the gathered buffer (own block in place, foreign blocks arriving)"""
        dev = A.device
        f = flags if flags is not None else torch.zeros(1, dtype=torch.int32, device=dev)
        e = epoch if epoch is not None else torch.ones(1, dtype=torch.int32, device=dev)
        er = err if err is not None else torch.zeros(1, dtype=torch.int32, device=dev)
        a_d = self.desc(A, [self.bm, self.bk])
        if B.stride(1) == 1:                                  # [K, N] row-major
            b_d, bt = self.desc(B, [self.bk, self.bn]), False
        elif B.stride(0) == 1:                                # a transposed view: [N, K] row-major underneath
            b_d, bt = self.desc(B.t(), [self.bn, self.bk]), True
        else:
            raise ValueError("B must be contiguous along one dim")
        c_d = self.desc(C, [self.bm, self.bn])
        pr = prog if prog is not None else er
        k_gemm_tma[(self.nprog,)](a_d, b_d, c_d, f, e, er, pr, self.M, self.N, self.K, t_per_block, ch_t, rot, rank,
                                  A_MODE=self.a_mode, B_T=bt, COUNT=prog is not None, BM=self.bm, BN=self.bn, BK=self.bk,
                                  GM=self.gm, NPROG=self.nprog, STAGES=self.stages, WS=self.ws, LIMIT=LIMIT, num_warps=self.warps)
        return C


def _bench(fn, n=20):
    import time
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def _test():
    torch.manual_seed(0)
    for (M, N, K) in ((2048, 4096, 4096), (8192, 4096, 4096), (8192, 16384, 4096), (4096, 5120, 8192)):
        A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
        ref = A @ B
        Bt = B.t().contiguous().t()                            # [K, N] view of an [N, K] row-major tensor
        g_bt = GemmTMA(M, N, K, 128, 256, 64, 8, 3, 8, False)
        g_bt(A, Bt, C)
        torch.cuda.synchronize()
        print(f"\n{M}x{N}x{K} transposed-B rel {((C.float() - ref.float()).norm() / ref.float().norm()).item():.1e} "
              f"{_bench(lambda: g_bt(A, Bt, C)) * 1e6:.1f} us", flush=True)
        tc = _bench(lambda: torch.matmul(A, B, out=C))
        print(f"\n{M}x{N}x{K}: cuBLAS {tc * 1e6:7.1f} us {2 * M * N * K / tc / 1e12:4.0f} TF/s", flush=True)
        for cfg in ((128, 256, 64, 8, 3, False), (128, 256, 64, 8, 4, False), (128, 256, 64, 8, 3, True),
                    (128, 128, 64, 8, 4, False), (128, 128, 64, 4, 4, False), (256, 128, 64, 8, 3, True)):
            bm, bn, bk, w, st, ws = cfg
            try:
                g = GemmTMA(M, N, K, bm, bn, bk, w, st, 8, ws)
                g(A, B, C)
                torch.cuda.synchronize()
                rel = ((C.float() - ref.float()).norm() / ref.float().norm()).item()
                t = _bench(lambda: g(A, B, C))
                print(f"   cfg bm{bm} bn{bn} bk{bk} w{w} s{st} ws{int(ws)}: {t * 1e6:7.1f} us {2 * M * N * K / t / 1e12:4.0f} TF/s "
                      f"({t / tc:.2f}x cuBLAS) rel {rel:.1e}", flush=True)
            except Exception as ex:  # noqa: BLE001
                print(f"   cfg {cfg}: FAIL {str(ex)[:120]}", flush=True)


if __name__ == "__main__":
    _test()
