// HMMA dependency-chain microbenchmark (ported from the H100 decode-gap probe, mma-ring.cu). Feeds
// gpu.compute.mma_sync_latency and gpu.compute.mma_sync_chains (fitted by hw_probe.py).
// Each CTA (128 threads) runs 512 batches; per batch it waits on a four-stage cp.async ring (16 B per thread per
// stage), reads its shared-memory operand, re-enqueues the slot, and issues 8 mma.sync.m16n8k16 bf16 -> f32
// instructions spread round-robin over `Chains` independent accumulators: 4,096 HMMA per warp. With Chains = 1 every
// HMMA depends on the previous one, so time / 4096 is the issue interval of one dependent chain.
// Build: nvcc -O3 -std=c++17 -arch=sm_90 -shared -Xcompiler -fPIC mma_ring.cu -o mma_ring.so
#include <cuda_runtime.h>

__device__ __forceinline__ void enqueue(uint4* dst, const uint4* src) {
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(smem), "l"(src) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int Chains>
__global__ void mma_ring(float* out, const uint4* in) {
    constexpr int Threads = 128;
    constexpr int Depth = 4;
    constexpr int Batches = 512;
    __shared__ __align__(16) uint4 ring[Depth][Threads];
    int tid = threadIdx.x;
    const uint4* input = in + blockIdx.x * Batches * Threads + tid;
    float d[Chains][4] = {};
    for (int i = 0; i < Depth; ++i)
        enqueue(&ring[i][tid], input + i * Threads);
    for (int i = 0; i < Batches; ++i) {
        // The shared operand is private to this lane. An in-flight stage is never consumed.
        if (i < Batches - Depth) {
            asm volatile("cp.async.wait_group 3;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        const int slot = i % Depth;
        const uint4 a = ring[slot][tid];
        if (i + Depth < Batches)
            enqueue(&ring[slot][tid], input + (i + Depth) * Threads);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            auto& acc = d[j % Chains];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
                         " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%4,%5}, {%0,%1,%2,%3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w));
        }
    }
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < Chains; ++j)
        sum += d[j][tid & 3];
    out[blockIdx.x * Threads + tid] = sum;
}

extern "C" int run(void* dst, const void* src, int ctas, int chains, void* stream) {
    auto out = static_cast<float*>(dst);
    auto in = static_cast<const uint4*>(src);
    auto s = static_cast<cudaStream_t>(stream);
    switch (chains) {
      case 1: mma_ring<1><<<ctas, 128, 0, s>>>(out, in); break;
      case 2: mma_ring<2><<<ctas, 128, 0, s>>>(out, in); break;
      case 4: mma_ring<4><<<ctas, 128, 0, s>>>(out, in); break;
      case 8: mma_ring<8><<<ctas, 128, 0, s>>>(out, in); break;
      default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}
