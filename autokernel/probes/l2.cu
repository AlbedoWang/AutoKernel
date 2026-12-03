// L2 / TMA / loop-latency / L2-prefetch microbenchmarks for the machine model (sm_90a). Driven and fitted by l2.py.
//   reread_k   usable L2: a persistent grid (blocks x threads, ld.global.cg.v4, i.e. L2 only, no L1) re-reads one
//              buffer of W bytes `passes` times, 8 loads in flight per thread; bytes / s against W. ROTATE = 1 moves
//              every CTA's slice of lines to a different CTA (another SM) on every pass, ROTATE = 0 keeps them.
//              Consumers: kernel/cost.py _passes (0.8 x l2_bytes) and search/prefetch.py / mesh/frag.py budgets.
//   tma_bw_k   sm90 l2_tma_bw: one thread per CTA keeps `stages` bulk copies L2 -> shared memory in flight, each
//              completing on its own mbarrier (complete_tx); source buffer L2-resident. TENSOR = 0:
//              cp.async.bulk (contiguous `chunk` bytes); TENSOR = 1: cp.async.bulk.tensor.2d with a 128-byte
//              swizzled box of 64 bf16 x chunk/128 rows (the CUTLASS K-major operand box the generated mainloops
//              load). Bytes / s, whole GPU. Consumer: kernel/cost.py l2_tma_bw (B/s).
//   ring_k     gpu.iter_latency: the producer / consumer handoff of a TMA mainloop. Warp 0 lane 0 waits the stage's
//              `empty` mbarrier, arms `full` with expect_tx and issues a cp.async.bulk of `chunk` bytes (L2-resident
//              source); four consumer warps wait `full`, read the stage, and each warp's lane 0 arrives on `empty`.
//              `depth` stages; seconds per iteration = CTA globaltimer delta / iters. Consumer: kernel/cost.py
//              t_chain (iter_latency / depth) and loop_chain (iter_latency per serial iteration).
//   sync_k     the synchronous loop of a cooperative tile stage (codegen/general.py T0/T4: load, store to shared,
//              __syncthreads, read shared, __syncthreads), one 16 B ld.global.cg per thread per iteration from an
//              L2-resident buffer. Seconds per iteration.
//   pf_k       movers.hbm_l2_prefetch: the runtime's L2 prefetch kernel as codegen/skel/ak_l2_prefetch.cu launches it
//              (128 threads per CTA, one prefetch.global.L2 per 128-byte line, ceil(lines / 128) CTAs).
//   pf_grid_k  the same instruction from a fixed grid (grid-stride over the lines), to sweep the CTA count.
//   pf_variant_k  reported alternatives: prefetch.global.L2::evict_last per line; cp.async.bulk.prefetch.L2 per 4 KiB.
//   read_k     one pass over a buffer (L2 flush, cold / warm / after-prefetch reads), optionally after an
//              in-kernel spin of D ns (how long after the prefetch kernel the data has landed in L2).
//   empty_k    launch floor of the event timer (one stream-ordered kernel boundary).
//   delay_k    spins on %globaltimer so the timed launches queue behind it (no host launch gaps in event times).
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -shared -Xcompiler -fPIC -Xptxas -v l2.cu
//        -o l2.so -lcuda
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>

struct Clk {
    long long c0, c1;
    unsigned long long t0, t1;
};

__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void clk_start(Clk* clk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        clk[blockIdx.x].t0 = global_ns();
        clk[blockIdx.x].c0 = clock64();
    }
}

__device__ __forceinline__ void clk_stop(Clk* clk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        clk[blockIdx.x].c1 = clock64();
        clk[blockIdx.x].t1 = global_ns();
    }
}

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ uint4 ldcg(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(saddr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(saddr(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(saddr(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned parity) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(saddr(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(saddr(dst)), "l"(src), "r"(bytes), "r"(saddr(bar)) : "memory");
}

__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(saddr(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(saddr(bar))
                 : "memory");
}

__device__ __forceinline__ unsigned char* align1024(unsigned char* p) {
    return reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(p) + 1023) & ~uintptr_t(1023));
}

// ---------------------------------------------------------------- usable L2: persistent re-read
// The buffer is `rows` x (blocks x threads) vectors of 16 B; every pass, thread t reads vectors t + k x nthr
// (k < rows) of its slice. Loads are issued in batches of 8 across pass boundaries so a pass is never latency-bound.
// ROTATE: on pass p thread t reads the slice of thread (t + p x shift) mod nthr, shift = (blocks / 2 + 1) CTAs.
constexpr int BATCH = 8;

template <bool ROTATE>
__global__ void reread_k(const uint4* buf, int rows, int passes, unsigned* sink) {
    const long nthr = long(gridDim.x) * blockDim.x;
    const long t = long(blockIdx.x) * blockDim.x + threadIdx.x;
    const long shift = long(gridDim.x / 2 + 1) * blockDim.x;
    const long total = long(rows) * passes;                  // a multiple of BATCH (l2.py)
    long src = t, p = 0;
    int k = 0;
    unsigned acc = 0;
    for (long m = 0; m < total; m += BATCH) {
        uint4 v[BATCH];
#pragma unroll
        for (int j = 0; j < BATCH; ++j) {
            v[j] = ldcg(buf + src + k * nthr);
            if (++k == rows) {
                k = 0;
                ++p;
                if (ROTATE) src = (t + p * shift) % nthr;
            }
        }
#pragma unroll
        for (int j = 0; j < BATCH; ++j) acc += v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = acc;
}

// one pass over `vecs` vectors (L2 flush, cold / warm / after-prefetch reads), after every thread has spun `spin_ns`
// (CTA b reads the grid-stride slice of CTA (b + shift) mod grid: shift != 0 touches every line from another CTA)
__global__ void read_k(const uint4* buf, long vecs, unsigned long long spin_ns, int shift, unsigned* sink) {
    const unsigned long long t0 = global_ns();
    while (global_ns() - t0 < spin_ns) {
    }
    const long nthr = long(gridDim.x) * blockDim.x;
    long i = long((blockIdx.x + shift) % gridDim.x) * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (; i + 3 * nthr < vecs; i += 4 * nthr) {
        const uint4 a = ldcg(buf + i), b = ldcg(buf + i + nthr), c = ldcg(buf + i + 2 * nthr),
                    d = ldcg(buf + i + 3 * nthr);
        acc += (a.x ^ a.y ^ a.z ^ a.w) + (b.x ^ b.y ^ b.z ^ b.w) + (c.x ^ c.y ^ c.z ^ c.w) + (d.x ^ d.y ^ d.z ^ d.w);
    }
    for (; i < vecs; i += nthr) {
        const uint4 a = ldcg(buf + i);
        acc += a.x ^ a.y ^ a.z ^ a.w;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = acc;
}

// ---------------------------------------------------------------- TMA bandwidth
template <bool TENSOR>
__global__ void tma_bw_k(const unsigned char* src, long src_bytes, int chunk, int stages, int iters,
                         const __grid_constant__ CUtensorMap map, Clk* clk) {
    extern __shared__ unsigned char smem_raw[];
    __shared__ uint64_t full[8];
    unsigned char* buf = align1024(smem_raw);
    if (threadIdx.x == 0) {
        for (int s = 0; s < stages; ++s) mbar_init(&full[s], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    clk_start(clk);
    if (threadIdx.x == 0) {
        const long rows = chunk / 128, src_rows = src_bytes / 128;
        for (int i = 0; i < iters; ++i) {
            const int s = i % stages;
            if (i >= stages) mbar_wait(&full[s], (i / stages - 1) & 1);
            mbar_expect_tx(&full[s], chunk);
            const long q = long(blockIdx.x) * iters + i;
            if constexpr (TENSOR) tma_2d(buf + s * chunk, &map, 0, int((q * rows) % src_rows), &full[s]);
            else bulk_g2s(buf + s * chunk, src + (q * chunk) % src_bytes, chunk, &full[s]);
        }
        for (int i = iters > stages ? iters - stages : 0; i < iters; ++i) mbar_wait(&full[i % stages], (i / stages) & 1);
    }
    clk_stop(clk);
}

// ---------------------------------------------------------------- loop floors
constexpr int RING_CONSUMER_WARPS = 4;

__global__ void ring_k(const unsigned char* src, long src_bytes, int chunk, int depth, int iters, unsigned* sink,
                       Clk* clk) {
    extern __shared__ unsigned char smem_raw[];
    __shared__ uint64_t full[8], empty[8];
    unsigned char* buf = align1024(smem_raw);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int s = 0; s < depth; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], RING_CONSUMER_WARPS);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    unsigned acc = 0;
    clk_start(clk);
    if (warp == 0) {
        if (lane == 0) {
            for (int i = 0; i < iters; ++i) {
                const int s = i % depth;
                if (i >= depth) mbar_wait(&empty[s], (i / depth - 1) & 1);
                mbar_expect_tx(&full[s], chunk);
                const long q = long(blockIdx.x) * 7919 + i;
                bulk_g2s(buf + s * chunk, src + (q * chunk) % src_bytes, chunk, &full[s]);
            }
        }
    } else {
        for (int i = 0; i < iters; ++i) {
            const int s = i % depth;
            mbar_wait(&full[s], (i / depth) & 1);
            acc += reinterpret_cast<const unsigned*>(buf + s * chunk)[(threadIdx.x - 32) % (chunk / 4)];
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[s]);
        }
    }
    clk_stop(clk);
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = acc;
}

__global__ void sync_k(const uint4* src, long vecs, int iters, unsigned* sink, Clk* clk) {
    __shared__ uint4 stage[1024];
    unsigned acc = 0;
    const long base = long(blockIdx.x) * 7919 * blockDim.x;
    clk_start(clk);
    for (int it = 0; it < iters; ++it) {
        stage[threadIdx.x] = ldcg(src + (base + long(it) * blockDim.x + threadIdx.x) % vecs);
        __syncthreads();
        acc += stage[(threadIdx.x + 1) % blockDim.x].x;
        __syncthreads();
    }
    clk_stop(clk);
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = acc;
}

// ---------------------------------------------------------------- L2 prefetch
static constexpr unsigned line_bytes = 128;
static constexpr unsigned block_threads = 128;

__global__ void pf_k(uintptr_t begin, uint64_t size) {          // codegen/skel/ak_l2_prefetch.cu l2_prefetch
    const uintptr_t first_line = begin & ~(uintptr_t(line_bytes) - 1);
    const uint64_t line = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uintptr_t address = line ? first_line + line * line_bytes : begin;
    if (address - begin < size)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(address));
}

__global__ void pf_grid_k(uintptr_t begin, uint64_t size) {
    for (uint64_t off = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * line_bytes; off < size;
         off += uint64_t(gridDim.x) * blockDim.x * line_bytes)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(begin + off));
}

// reported variants of the same one-shot launch shape: MODE 1 prefetch.global.L2::evict_last per 128-byte line,
// MODE 2 cp.async.bulk.prefetch.L2 of one 4 KiB chunk per thread
constexpr unsigned BULK_PF = 4096;

template <int MODE>
__global__ void pf_variant_k(uintptr_t begin, uint64_t size) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if constexpr (MODE == 1) {
        if (t * line_bytes < size) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(begin + t * line_bytes));
    } else {
        if (t * BULK_PF < size) {
            const uint64_t n = size - t * BULK_PF < BULK_PF ? size - t * BULK_PF : BULK_PF;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(begin + t * BULK_PF), "r"(unsigned(n))
                         : "memory");
        }
    }
}

__global__ void empty_k() {}

__global__ void delay_k(unsigned long long ns) {                   // keeps the GPU busy while the host enqueues
    const unsigned long long t0 = global_ns();
    while (global_ns() - t0 < ns) {
    }
}

// ---------------------------------------------------------------- launchers (return a cudaError_t / CUresult)
static cudaStream_t as_stream(std::uintptr_t s) { return reinterpret_cast<cudaStream_t>(s); }

extern "C" int reread_run(const void* buf, int rows, int passes, int rotate, int blocks, int threads,
                          unsigned* sink, std::uintptr_t stream) {
    if ((long(rows) * passes) % BATCH) return cudaErrorInvalidValue;
    const auto k = rotate ? reread_k<true> : reread_k<false>;
    k<<<blocks, threads, 0, as_stream(stream)>>>(static_cast<const uint4*>(buf), rows, passes, sink);
    return cudaGetLastError();
}

extern "C" int read_run(const void* buf, long bytes, unsigned long long spin_ns, int shift, int blocks, int threads,
                        unsigned* sink, std::uintptr_t stream) {
    read_k<<<blocks, threads, 0, as_stream(stream)>>>(static_cast<const uint4*>(buf), bytes / 16, spin_ns, shift, sink);
    return cudaGetLastError();
}

extern "C" int tma_bw_run(int tensor, const void* src, long src_bytes, int chunk, int stages, int iters, int blocks,
                          Clk* clk, std::uintptr_t stream) {
    if (stages > 8 || chunk % 128 || src_bytes % chunk) return cudaErrorInvalidValue;
    CUtensorMap map{};
    if (tensor) {
        const cuuint64_t dims[2] = {64, cuuint64_t(src_bytes / 128)};
        const cuuint64_t strides[1] = {128};
        const cuuint32_t box[2] = {64, cuuint32_t(chunk / 128)};
        const cuuint32_t elem[2] = {1, 1};
        const CUresult r = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(src),
                                                  dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (r != CUDA_SUCCESS) return 10000 + r;
    }
    const auto k = tensor ? tma_bw_k<true> : tma_bw_k<false>;
    const int smem = 1024 + stages * chunk;
    const auto rc = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (rc != cudaSuccess) return rc;
    k<<<blocks, 32, smem, as_stream(stream)>>>(static_cast<const unsigned char*>(src), src_bytes, chunk, stages, iters,
                                               map, clk);
    return cudaGetLastError();
}

extern "C" int ring_run(const void* src, long src_bytes, int chunk, int depth, int iters, int blocks, unsigned* sink,
                        Clk* clk, std::uintptr_t stream) {
    if (depth > 8 || chunk % 16 || src_bytes % chunk) return cudaErrorInvalidValue;
    const int smem = 1024 + depth * chunk;
    const auto rc = cudaFuncSetAttribute(ring_k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (rc != cudaSuccess) return rc;
    ring_k<<<blocks, 32 * (1 + RING_CONSUMER_WARPS), smem, as_stream(stream)>>>(
        static_cast<const unsigned char*>(src), src_bytes, chunk, depth, iters, sink, clk);
    return cudaGetLastError();
}

extern "C" int sync_run(const void* src, long src_bytes, int iters, int blocks, int threads, unsigned* sink, Clk* clk,
                        std::uintptr_t stream) {
    if (threads > 1024) return cudaErrorInvalidValue;
    sync_k<<<blocks, threads, 0, as_stream(stream)>>>(static_cast<const uint4*>(src), src_bytes / 16, iters, sink, clk);
    return cudaGetLastError();
}

extern "C" int pf_run(const void* pointer, uint64_t size, std::uintptr_t stream) {   // ak_l2_prefetch launch shape
    const uint64_t p = reinterpret_cast<uint64_t>(pointer);
    const uint64_t lines = ((p % line_bytes) + size + line_bytes - 1) / line_bytes;
    if (size)
        pf_k<<<(lines + block_threads - 1) / block_threads, block_threads, 0, as_stream(stream)>>>(p, size);
    return cudaGetLastError();
}

extern "C" int pf_grid_run(const void* pointer, uint64_t size, int blocks, std::uintptr_t stream) {
    pf_grid_k<<<blocks, block_threads, 0, as_stream(stream)>>>(reinterpret_cast<uint64_t>(pointer), size);
    return cudaGetLastError();
}

extern "C" int pf_variant_run(int mode, const void* pointer, uint64_t size, std::uintptr_t stream) {
    const uint64_t p = reinterpret_cast<uint64_t>(pointer);
    if (p % BULK_PF || size % 16) return cudaErrorInvalidValue;
    const uint64_t units = mode == 1 ? (size + line_bytes - 1) / line_bytes : (size + BULK_PF - 1) / BULK_PF;
    const unsigned grid = unsigned((units + block_threads - 1) / block_threads);
    if (mode == 1) pf_variant_k<1><<<grid, block_threads, 0, as_stream(stream)>>>(p, size);
    else if (mode == 2) pf_variant_k<2><<<grid, block_threads, 0, as_stream(stream)>>>(p, size);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

extern "C" int empty_run(std::uintptr_t stream) {
    empty_k<<<1, 32, 0, as_stream(stream)>>>();
    return cudaGetLastError();
}

extern "C" int delay_run(unsigned long long ns, std::uintptr_t stream) {
    delay_k<<<1, 1, 0, as_stream(stream)>>>(ns);
    return cudaGetLastError();
}
