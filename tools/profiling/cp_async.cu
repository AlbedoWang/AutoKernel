// Coalesced HBM read microbenchmark, ld.global vs cp.async (ported from the H100 decode-node-pricing probe,
// mover_deep.cu). Feeds movers.hbm_cp_async_per_sm (fitted by hw_probe.py).
// A grid-stride loop: each thread issues `Depth` independent 16 B requests per iteration (ld.global.cg.v4 into
// registers, or cp.async.cg into a shared staging area followed by commit/wait_group 0), then sums them into a
// per-thread checksum written to result.
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -shared -Xcompiler -fPIC cp_async.cu -o cp_async.so
#include <cuda_runtime.h>
#include <cstdint>

template<int Depth, bool Async>
__global__ void read_vectors(const uint4* src, unsigned* result, long vectors) {
    extern __shared__ __align__(16) unsigned char shared[];
    auto* staging = reinterpret_cast<uint4*>(shared);
    const long group = long(blockIdx.x) * blockDim.x * Depth;
    const long stride = long(gridDim.x) * blockDim.x * Depth;
    const int lane = threadIdx.x;
    unsigned checksum = 0;
    for (long base = group; base < vectors; base += stride) {
        uint4 values[Depth];
        #pragma unroll
        for (int k = 0; k < Depth; ++k) {
            auto* p = src + base + k * blockDim.x + lane;
            if constexpr (Async) {
                unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(staging + k * blockDim.x + lane));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(p) : "memory");
            } else {
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(values[k].x), "=r"(values[k].y), "=r"(values[k].z), "=r"(values[k].w)
                             : "l"(p) : "memory");
            }
        }
        if constexpr (Async) {
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        }
        #pragma unroll
        for (int k = 0; k < Depth; ++k) {
            uint4 v = Async ? staging[k * blockDim.x + lane] : values[k];
            checksum += v.x + v.y + v.z + v.w;
        }
    }
    result[blockIdx.x * blockDim.x + lane] = checksum;
}

template<int Depth, bool Async>
static int launch(const uint4* src, unsigned* out, long n, int grid, int smem, cudaStream_t stream) {
    auto rc = cudaFuncSetAttribute(read_vectors<Depth, Async>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (rc != cudaSuccess) return rc;
    read_vectors<Depth, Async><<<grid, 128, smem, stream>>>(src, out, n);
    return cudaGetLastError();
}

extern "C" int run(const uint4* src, unsigned* out, long n, int grid, int smem, int depth, int async,
                   std::uintptr_t stream) {
    const auto s = reinterpret_cast<cudaStream_t>(stream);
    if (depth == 8)
        return async ? launch<8, true>(src,out,n,grid,smem,s) : launch<8, false>(src,out,n,grid,smem,s);
    if (depth == 16)
        return async ? launch<16, true>(src,out,n,grid,smem,s) : launch<16, false>(src,out,n,grid,smem,s);
    if (depth == 32)
        return async ? launch<32, true>(src,out,n,grid,smem,s) : launch<32, false>(src,out,n,grid,smem,s);
    return cudaErrorInvalidValue;
}
