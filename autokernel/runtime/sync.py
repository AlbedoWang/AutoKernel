"""Cross-device primitives for fused realizations: symmetric memory, flag regions,
the 1-CTA barrier kernel and stream mem-op flag writes.  The four primitives KernBarrier, SymmPool, write_flag and
sm_copy are re-exported from runtime/symm.py."""
from __future__ import annotations


import torch
import torch.distributed as dist

from autokernel.runtime.symm import KernBarrier, SymmPool, _write_flag, sm_copy  # noqa: E402

__all__ = ["KernBarrier", "SymmPool", "write_flag", "sm_copy", "Symm", "wait_value", "write_value"]

_CU = None
CU_STREAM_WAIT_VALUE_GEQ = 0


def _cu():
    global _CU
    if _CU is None:
        import ctypes
        _CU = ctypes.CDLL("libcuda.so.1")
        _CU.cuStreamWaitValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        _CU.cuStreamWaitValue32_v2.restype = ctypes.c_int
        _CU.cuStreamWriteValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        _CU.cuStreamWriteValue32_v2.restype = ctypes.c_int
    return _CU


def wait_value(t: torch.Tensor, i: int, v: int):
    """cuStreamWaitValue32 (>=) on the current stream: later work on this stream starts once t[i] >= v.
    Executed by the stream front-end (no SM), capturable."""
    import ctypes
    rc = _cu().cuStreamWaitValue32_v2(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), t.data_ptr() + 4 * i, v,
                                      CU_STREAM_WAIT_VALUE_GEQ)
    if rc:
        raise RuntimeError(f"cuStreamWaitValue32 rc={rc}")


def write_value(t: torch.Tensor, i: int, v: int):
    """cuStreamWriteValue32 on the current stream to any mapped address (a peer's flag view included)"""
    import ctypes
    rc = _cu().cuStreamWriteValue32_v2(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), t.data_ptr() + 4 * i, v, 0)
    if rc:
        raise RuntimeError(f"cuStreamWriteValue32 rc={rc}")


def write_flag(flags: torch.Tensor, i: int, v: int = 1):
    """cuStreamWriteValue32 on the current stream (no SM, capturable): flags[i] = v after prior work"""
    _write_flag(flags, i, v)


class Symm:
    """per-process symmetric-memory context: pool, barrier, flag allocation"""

    def __init__(self, group=None, buffers=None):
        gn = (group or dist.group.WORLD).group_name
        self.bound = buffers is not None
        self.pool = SymmPool.get(gn) if buffers is None else SymmPool(gn, flag_words=0, err=buffers["err"])
        self.rank, self.world = self.pool.rank, self.pool.world
        self.err = self.pool.err
        self.barrier = None if self.bound else KernBarrier(self.pool, self.rank, self.world)
        self.one = buffers["one"] if self.bound else torch.ones(1, dtype=torch.int32, device="cuda")
        self.check = buffers["check"] if self.bound else None

    def new_barrier(self, buffers=None):
        """a barrier of its own (own flag words and arrival counter): barriers of different users launched on
        different streams can run concurrently inside a captured graph; one shared counter would pair the calls up
        in a different order on different ranks (deadlock)"""
        if self.bound and buffers is None:
            raise ValueError("constructed execution requires declared barrier buffers")
        return KernBarrier(self.pool, self.rank, self.world, buffers)

    def tensor(self, shape, dtype, multicast=False):
        """(local tensor, {peer rank: view of the peer's copy}) [, multicast address]"""
        return self.pool.tensor(tuple(shape), dtype, multicast)

    def flags(self, n):
        """(my flag words, {peer: view}) -- zeroed; the owner resets them at the end of each step"""
        mine, peers = self.pool.flag_region(n)
        mine.zero_()
        return mine, peers

    def check_err(self):
        e = self.err.clone() if self.check is None else self.check.copy_(self.err)
        dist.all_reduce(e, op=dist.ReduceOp.MAX)
        bad = e.item() != 0
        if bad:
            self.err.zero_()
        return bad
