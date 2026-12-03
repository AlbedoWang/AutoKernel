"""Measure a machine's NVLink multicast movers (price/hw.py movers mc_reduce, mc_store) and write them into the machine
model as (bytes, seconds) tables.

The movers are timed with the multimem instructions the general engine's movers use (codegen/rt/ak_rt.cuh
multimem_load_bf16x8 / multimem_store16) in a full-grid kernel, every rank at once (the slowest rank):
  mc_reduce(n)  every rank reduce-loads n bytes through the multicast address (multimem.ld_reduce ... acc::f32 bf16x2:
                the switch sums every rank's copy) into a local buffer -- the one-shot read (all rows) and the
                reduce-scatter half (own rows) both move n bytes per rank
  mc_store(n)   every rank stores its own n-byte block through the multicast address into every rank's copy (multimem.st)
torch's one-shot multimem all-reduce is timed too, for reference only (a latency-oriented kernel: it does not reach the
switch's bandwidth on large tensors).  CUDA-graph timing, median of trials.  Needs an NVSwitch node (NVLS).
usage: torchrun --nproc_per_node=8 -m autokernel.tools.profile_movers --mover mc [--machine h100x8] [--write]"""
import argparse
import json
import os
import statistics

import torch
import torch.distributed as dist

SIZES = [1 << k for k in range(12, 29)]          # 4 KiB .. 256 MiB


def time_graph(fn, iters=20, trials=5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(iters):
            fn()
    out = []
    for _ in range(trials):
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e-3 / iters)
    return statistics.median(out)


def slowest(t):
    x = torch.tensor([t], device="cuda", dtype=torch.float64)
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    return x.item()


KSRC = r"""
#include <cuda_bf16.h>
#include <cstdint>
__global__ void ak_mcb_red(const __nv_bfloat16* __restrict__ mc, uint4* __restrict__ out, long long n16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    unsigned r0, r1, r2, r3;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(mc + 8 * i) : "memory");
    out[i] = make_uint4(r0, r1, r2, r3);
  }
}
__global__ void ak_mcb_st(const uint4* __restrict__ src, char* mc, long long n16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    const uint4 v = src[i];
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mc + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}
extern "C" __attribute__((visibility("default"))) int ak_mcb_red_launch(unsigned long long mc, unsigned long long out,
    long long n16, int grid, int block, unsigned long long stream) {
  ak_mcb_red<<<grid, block, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)mc, (uint4*)out, n16);
  return (int)cudaGetLastError();
}
extern "C" __attribute__((visibility("default"))) int ak_mcb_st_launch(unsigned long long src, unsigned long long mc,
    long long n16, int grid, int block, unsigned long long stream) {
  ak_mcb_st<<<grid, block, 0, (cudaStream_t)stream>>>((const uint4*)src, (char*)mc, n16);
  return (int)cudaGetLastError();
}
"""


def _kernels():
    import ctypes
    import hashlib

    from autokernel.codegen.build import compile_so
    from autokernel.codegen.locations import GEN
    os.makedirs(GEN, exist_ok=True)
    path = os.path.join(GEN, "ak_mcb_" + hashlib.sha1(KSRC.encode()).hexdigest()[:10] + ".cu")
    if not os.path.exists(path):
        open(path, "w").write(KSRC)
    L = ctypes.CDLL(compile_so(path))
    for f in (L.ak_mcb_red_launch, L.ak_mcb_st_launch):
        f.argtypes = [ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_longlong, ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
        f.restype = ctypes.c_int
    return L


def profile_mc():
    import torch.distributed._symmetric_memory as symm_mem
    gn = dist.group.WORLD.group_name
    W, rank = dist.get_world_size(), dist.get_rank()
    L = _kernels() if rank == 0 else None
    dist.barrier()
    L = L or _kernels()
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    red, store, torch_one = [], [], []
    for n in SIZES:
        el = n // 2
        n16 = n // 16
        grid, block = max(1, min(4 * sms, (n16 + 511) // 512)), 512
        x = symm_mem.empty(el, dtype=torch.bfloat16, device="cuda")
        h = symm_mem.rendezvous(x, gn)
        if not getattr(h, "multicast_ptr", 0):
            raise SystemExit("no NVLink multicast on this machine")
        x.normal_()
        out = torch.empty_like(x)
        mc = h.multicast_ptr

        def rd():
            rc = L.ak_mcb_red_launch(mc, out.data_ptr(), n16, grid, block, torch.cuda.current_stream().cuda_stream)
            assert rc == 0, rc
        red.append((n, slowest(time_graph(rd))))
        # stores: every rank its own n-byte block of a W*n-byte symmetric tensor, into every rank's copy
        x2 = symm_mem.empty(el * W, dtype=torch.bfloat16, device="cuda")
        h2 = symm_mem.rendezvous(x2, gn)
        src = torch.randn(el, dtype=torch.bfloat16, device="cuda")
        mc2 = h2.multicast_ptr + rank * n

        def st():
            rc = L.ak_mcb_st_launch(src.data_ptr(), mc2, n16, grid, block, torch.cuda.current_stream().cuda_stream)
            assert rc == 0, rc
        store.append((n, slowest(time_graph(st))))
        torch_one.append((n, slowest(time_graph(lambda: torch.ops.symm_mem.multimem_one_shot_all_reduce_out(x, "sum", gn, out)))))
        del x, x2, out, src
    return dict(mc_reduce=red, mc_store=store), dict(torch_one_shot=torch_one)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mover", default="mc", choices=["mc"])
    ap.add_argument("--machine", default=os.environ.get("AK_MACHINE", "h100x8"))
    ap.add_argument("--write", action="store_true", help="rank 0 writes the tables into data/machines/<machine>.json")
    args = ap.parse_args()
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    tabs, ref = profile_mc()
    if dist.get_rank() == 0:
        print(json.dumps(tabs))
        print(json.dumps(ref))
        if args.write:
            from autokernel.paths import machine_json
            p = machine_json(args.machine)
            d = json.load(open(p))
            for name, tab in tabs.items():
                mv = d["movers"].setdefault(name, dict(executor="nvls", src="peer_hbm", dst="sm", fixed=0.0, occupies="sm",
                                                       duplex=1.0, curve=dict(peak=1e11, latency=1e-6, p=3.0)))
                mv["table"] = [list(x) for x in tab]
                peak = max(n / t for n, t in tab)
                mv["curve"] = dict(peak=peak, latency=min(t for _, t in tab), p=3.0)
            d.setdefault("source", {})["mc"] = "tools/profile_movers.py --mover mc (full-grid multimem.ld_reduce / multimem.st kernels, ew generator's instructions)"
            json.dump(d, open(p, "w"), indent=1)
            print("wrote", p)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
