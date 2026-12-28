"""Symmetric-memory runtime pieces the executor uses: the pool of symmetric buffers and flag regions, the 1-CTA
cross-device barrier kernel, the SM copy kernel and the stream mem-op flag write."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl

SPIN_LIMIT = 2_000_000          # bounded cross-device waits; overflow raises the ERR flag


@triton.jit
def _k_kbar(CNT, MINE, PTAB, ERR, R: tl.constexpr, W: tl.constexpr, WP: tl.constexpr, LIMIT: tl.constexpr):
    """signal every peer with this rank's call epoch, then wait for every peer's.  One lane per peer (WP: W rounded up to
    a power of two): the W-1 sys-scope release exchanges, the polls and the acquires are each issued at once -- a scalar
    loop over the peers serializes the exchanges' round trips (8xH100: 22.1 us per call at W=8 vs 4.8 us,
    scripts/checks/diag_kbar.py)"""
    ep_ = tl.load(CNT) + 1
    tl.store(CNT, ep_)
    offs = tl.arange(0, WP)
    peer = (offs != R) & (offs < W)
    ptrs = tl.load(PTAB + offs, mask=peer, other=0).to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(ptrs + R, tl.full((WP,), 0, tl.int32) + ep_, mask=peer, sem='release', scope='sys')
    fl_ = tl.load(MINE + offs, mask=peer, other=1 << 30, volatile=True)
    it_ = tl.load(ERR, volatile=True) * LIMIT
    while (tl.min(fl_, 0) < ep_) & (it_ < LIMIT):
        fl_ = tl.load(MINE + offs, mask=peer, other=1 << 30, volatile=True)
        it_ += 1
    if it_ >= LIMIT:
        tl.atomic_xchg(ERR, 1)
    tl.atomic_add(MINE + offs, tl.zeros((WP,), tl.int32), mask=peer, sem='acquire', scope='sys')


class KernBarrier:
    """Stream-ordered cross-device barrier step: the peer reached the same step of the same
    call => (stream order) all its earlier kernels are done (RAW and WAR on peer buffers).

    Bound buffers are zero-initialized with the arena before execution. Do not reset flag regions when binding:
    an earlier peer may already have signaled this barrier's first epoch.
    """

    def __init__(self, pool, rank, W, buffers=None):
        if buffers is None:
            self.mine, peers = pool.flag_region(W)
            self.ptab = torch.zeros(W, dtype=torch.int64, device="cuda")
            self.cnt = torch.zeros(1, dtype=torch.int32, device="cuda")
        else:
            self.mine, peers, self.ptab, self.cnt = buffers
            if (self.mine.numel(), self.ptab.numel(), self.cnt.numel()) != (W, W, 1) \
                    or (self.mine.dtype, self.ptab.dtype, self.cnt.dtype) != (torch.int32, torch.int64, torch.int32):
                raise ValueError("barrier buffers differ from the world-size flag/table and scalar counter contract")
        for j, v in peers.items():
            self.ptab[j] = v.data_ptr()
        self.err, self.R, self.W = pool.err, rank, W

    def __call__(self):
        _k_kbar[(1,)](self.cnt, self.mine, self.ptab, self.err, self.R, self.W, triton.next_power_of_2(self.W), SPIN_LIMIT,
                      num_warps=1)



class SymmPool:
    _inst = None

    def __init__(self, group_name, flag_words=1 << 22, err=None):
        import torch.distributed._symmetric_memory as sm
        self.sm, self.gn = sm, group_name
        sm.enable_symm_mem_for_group(group_name)
        group = dist.distributed_c10d._resolve_process_group(group_name)
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        self.nwords = flag_words
        self.err = torch.zeros(1, dtype=torch.int32, device="cuda") if err is None else err
        if flag_words:
            self._new_flags()

    @staticmethod
    def p2p_native_atomics():
        """cudaDevP2PAttrNativeAtomicSupported between the two visible GPUs."""
        import ctypes
        try:
            lib = ctypes.CDLL("libcudart.so")
        except OSError:
            import glob
            import os
            cands = glob.glob(os.path.join(os.path.dirname(torch.__file__), "lib", "libcudart*.so*")) + \
                glob.glob("/usr/local/cuda/lib64/libcudart.so*")
            import site
            for sp in site.getsitepackages():
                cands += glob.glob(os.path.join(sp, "nvidia", "*", "lib", "libcudart.so*"))
                cands += glob.glob(os.path.join(sp, "nvidia", "cuda_runtime", "lib", "libcudart.so*"))
            cands = [c for c in cands if not c.endswith(".a")]
            if not cands:
                return False
            lib = ctypes.CDLL(cands[0])
        if torch.cuda.device_count() < 2:
            return False
        v = ctypes.c_int(0)
        rc = lib.cudaDeviceGetP2PAttribute(ctypes.byref(v), 3, 0, 1)
        return rc == 0 and v.value == 1

    def _new_flags(self):
        self.flags = self.sm.empty(self.nwords, dtype=torch.int32, device="cuda")
        self.flags.zero_()
        self.fh = self.sm.rendezvous(self.flags, self.gn)
        torch.cuda.synchronize()
        dist.barrier()
        self.foff = 0

    @classmethod
    def get(cls, gn):
        if cls._inst is None:
            cls._inst = SymmPool(gn)
        return cls._inst

    def flag_region(self, n):
        if not self.nwords:
            mine, peers = self.tensor((n,), torch.int32)
            mine.zero_()
            return mine, peers
        if self.foff + n > self.nwords:
            self._new_flags()
        off = self.foff
        self.foff += n
        mine = self.flags[off:off + n]
        peers = {j: self.fh.get_buffer(j, (n,), torch.int32, off)
                 for j in range(self.world) if j != self.rank}
        return mine, peers

    def tensor(self, shape, dtype, multicast=False):
        """(local tensor, {peer: view of its copy}) [, multicast address]: with multicast=True also the NVLink multicast
        address of the allocation (0 when the machine has no multicast: no NVSwitch / NVLS)"""
        t = self.sm.empty(*shape, dtype=dtype, device="cuda")
        h = self.sm.rendezvous(t, self.gn)
        peers = {j: h.get_buffer(j, tuple(shape), dtype) for j in range(self.world) if j != self.rank}
        if not multicast:
            return t, peers
        mc = int(getattr(h, "multicast_ptr", 0) or 0)
        self._handles = getattr(self, "_handles", []) + [h]          # keep the handle (and its mapping) alive
        return t, peers, mc



@triton.jit
def _copy_kernel(src, dst, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(dst + offs, tl.load(src + offs, mask=m), mask=m)


def sm_copy(dst, src, ctas=32):
    n = dst.numel()
    _copy_kernel[(ctas,)](src, dst, n, BLOCK=4096, num_warps=8)



_LIBCUDA = None


def _write_flag(t, i, v):
    """cuStreamWriteValue32 on the current stream: executed by the stream
    front-end after prior work (memory fence included), needs no SM, so a
    spinning consumer occupying every SM cannot starve it; capturable."""
    global _LIBCUDA
    import ctypes
    if _LIBCUDA is None:
        _LIBCUDA = ctypes.CDLL("libcuda.so.1")
        _LIBCUDA.cuStreamWriteValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
                                                     ctypes.c_uint]
        _LIBCUDA.cuStreamWriteValue32_v2.restype = ctypes.c_int
    rc = _LIBCUDA.cuStreamWriteValue32_v2(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                                          t.data_ptr() + 4 * i, v, 0)
    if rc:
        raise RuntimeError(f"cuStreamWriteValue32 failed: {rc}")
