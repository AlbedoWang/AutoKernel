// SM compute-rate microbenchmarks for the machine model (sm_90a). Feeds, through compute.py:
//   gpu.compute.ew   elementwise rate, ew ops/s, whole GPU. One ew op = one non-SFU expression node evaluated on one
//                    element (kernel/kstats.py ew_ops); generated code evaluates it as one fp32 instruction
//                    (codegen/general.py BINARY_C / UNARY_C). Kernel ew_k: OP 0 add.f32, 1 mul.f32, 2 max.f32,
//                    3 fma.rn.f32 (two ew ops: a mul node and an add node), 4 cvt.rn.bf16.f32 + widen (cast_bf16).
//   gpu.compute.sfu  special-function rate, sfu ops/s, whole GPU, in kstats.SFU_FNS units (exp = 1, sigmoid = 2).
//                    Kernel sfu_k evaluates the generated forms (codegen/general.py UNARY_C, compiled without
//                    fast-math as codegen/build.py does): OP 0 __expf(-x) (exp), 1 ex2.approx.ftz.f32 (bare MUFU.EX2),
//                    2 rsqrtf (rsqrt), 3 1.0f / x (inv), 4 __fdividef(1, 1 + __expf(-x)) (sigmoid, two sfu ops).
//   sm90 smem_bw_bytes_per_clk_sm  shared-memory bytes per SM per SM clock: kernel smem_k, one 1024-thread CTA per
//                    SM, conflict-free ld.shared.v4 (OP 0) / st.shared.v4 (OP 1) / ld.shared.b32 (OP 2), bytes over the
//                    CTA's clock64 delta. The accesses are .volatile so ptxas keeps every one (plain loads of
//                    loop-invariant addresses are merged across the unrolled steps).
//   gpu.compute.tc, sm90 mma_eff  dense bf16 tensor-core FLOP/s (2 M N K) of wgmma.mma_async m64nNk16 f32.bf16.bf16,
//                    both operands in shared memory (K-major, 128-byte swizzle, the CUTLASS layout the generated
//                    mainloops use), accumulators in registers, no global traffic. Kernel wgmma_k: one CTA per SM,
//                    W consumer warpgroups (own A tile, shared B tile), per iteration one K = 64 slab (4 instructions)
//                    then commit_group / wait_group 1 (the CUTLASS mainloop issue pattern).
//   sm90 clock_hz    every kernel writes per-CTA clock64 and %globaltimer at start and end (Clk); the SM clock under
//                    that load is d(clock64) / d(globaltimer).
// No global memory traffic inside the timed loops; register results are folded into a guarded store so nothing is
// dead. Launchers take a CUDA stream; compute.py times them with CUDA events.
// Build: nvcc -O3 -std=c++17 -arch=sm_90a -shared -Xcompiler -fPIC -Xptxas -v compute.cu -o compute.so
#include <cstdint>
#include <cuda_bf16.h>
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

constexpr int CHAINS = 8;     // independent dependency chains per thread
constexpr int UNROLL = 16;    // chain steps per loop iteration

// ---------------------------------------------------------------- elementwise
template <int OP>
__global__ void ew_k(int iters, float a, float b, float* sink, Clk* clk) {
    float x[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) x[i] = 1.0f + 1e-3f * float(threadIdx.x + i);
    clk_start(clk);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i) {
                if constexpr (OP == 0) asm volatile("add.f32 %0, %0, %1;" : "+f"(x[i]) : "f"(a));
                if constexpr (OP == 1) asm volatile("mul.f32 %0, %0, %1;" : "+f"(x[i]) : "f"(a));
                if constexpr (OP == 2) asm volatile("max.f32 %0, %0, %1;" : "+f"(x[i]) : "f"(u & 1 ? a : b));
                if constexpr (OP == 3) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x[i]) : "f"(a), "f"(b));
                if constexpr (OP == 4)
                    asm volatile("{.reg .b16 h; cvt.rn.bf16.f32 h, %0; mov.b32 %0, {0, h};}" : "+f"(x[i]));
            }
        }
    }
    clk_stop(clk);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += x[i];
    if (s == -1.0f) sink[blockIdx.x] = s;
}

// ---------------------------------------------------------------- special functions
template <int OP>
__global__ void sfu_k(int iters, float* sink, Clk* clk) {
    float x[CHAINS];
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) x[i] = 0.5f + 1e-4f * float(threadIdx.x + i);
    clk_start(clk);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
            for (int i = 0; i < CHAINS; ++i) {
                if constexpr (OP == 0) x[i] = __expf(-x[i]);
                if constexpr (OP == 1)
                    asm volatile("{.reg .f32 t; neg.f32 t, %0; ex2.approx.ftz.f32 %0, t;}" : "+f"(x[i]));
                if constexpr (OP == 2) x[i] = rsqrtf(x[i]);
                if constexpr (OP == 3) x[i] = 1.0f / x[i];
                if constexpr (OP == 4) x[i] = __fdividef(1.0f, 1.0f + __expf(-x[i]));
            }
        }
    }
    clk_stop(clk);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < CHAINS; ++i) s += x[i];
    if (s == -1.0f) sink[blockIdx.x] = s;
}

// ---------------------------------------------------------------- shared memory
constexpr int SMEM_VEC = 2048;   // 32 KiB of uint4

template <int OP>
__global__ void __launch_bounds__(1024, 1) smem_k(int iters, unsigned* sink, Clk* clk) {
    __shared__ uint4 buf[SMEM_VEC];
    for (int i = threadIdx.x; i < SMEM_VEC; i += blockDim.x) buf[i] = make_uint4(i, i + 1, i + 2, i + 3);
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(buf));
    uint32_t addr[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        const uint32_t idx = (threadIdx.x + u * blockDim.x) % SMEM_VEC;
        addr[u] = OP == 2 ? base + 4 * idx : base + 16 * idx;  // b32: consecutive words; v4: consecutive 16 B
    }
    uint32_t r0 = threadIdx.x, r1 = 1, r2 = 2, r3 = 3;
    clk_start(clk);
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            if constexpr (OP == 0) {
                uint32_t v0, v1, v2, v3;
                asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(addr[u]));
                r0 ^= v0; r1 ^= v1; r2 ^= v2; r3 ^= v3;
            }
            if constexpr (OP == 1)
                asm volatile("st.volatile.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(addr[u]), "r"(r0), "r"(r1), "r"(r2),
                             "r"(it) : "memory");
            if constexpr (OP == 2) {
                uint32_t v0;
                asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(v0) : "r"(addr[u]));
                r0 ^= v0;
            }
        }
    }
    clk_stop(clk);
    if ((r0 ^ r1 ^ r2 ^ r3) == 0x9e3779b9u) sink[blockIdx.x] = r0;
}

// ---------------------------------------------------------------- WGMMA
template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t a, uint64_t b);
template <> __device__ __forceinline__ void wgmma_ss<8>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<16>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<32>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<64>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<96>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<192>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
               : "l"(a), "l"(b), "r"(1));
}
template <> __device__ __forceinline__ void wgmma_ss<256>(float* d, uint64_t a, uint64_t b) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
               : "l"(a), "l"(b), "r"(1));
}

// K-major, 128-byte swizzle shared-memory matrix descriptor (PTX ISA "matrix descriptor"): start address >> 4,
// leading byte offset unused for swizzled K-major (1), stride byte offset 1024 B (eight 128-byte rows), swizzle 128B.
__device__ __forceinline__ uint64_t sw128_desc(uint32_t saddr) {
    return uint64_t((saddr & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}

constexpr int A_TILE = 64 * 128;   // one warpgroup's A: 64 rows x K 64 bf16 (128 B)

template <int N>
__global__ void wgmma_k(int iters, float* sink, Clk* clk) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const int wg = threadIdx.x / 128;
    const int b_bytes = (N * 128 + 1023) & ~1023;            // B: N rows x K 64 bf16
    const int total = b_bytes + (blockDim.x / 128) * A_TILE;
    // bf16 pairs with random sign and mantissa, magnitude in [0.5, 1)
    for (int i = threadIdx.x; i < total / 4; i += blockDim.x) {
        uint32_t h = (i + 1) * 0x9E3779B1u;
        h ^= h >> 15; h *= 0x85EBCA77u; h ^= h >> 13;
        reinterpret_cast<uint32_t*>(smem)[i] = (h & 0x807F807Fu) | 0x3F003F00u;
    }
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic-proxy stores -> wgmma (async proxy)
    __syncthreads();
    float d[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) d[i] = 0.0f;
    const uint64_t db = sw128_desc(static_cast<uint32_t>(__cvta_generic_to_shared(smem)));
    const uint64_t da = sw128_desc(static_cast<uint32_t>(__cvta_generic_to_shared(smem + b_bytes + wg * A_TILE)));
    clk_start(clk);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < 4; ++k) wgmma_ss<N>(d, da + 2 * k, db + 2 * k);   // +32 B per K = 16 step
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    clk_stop(clk);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) s += d[i];
    if (s == -1.0f) sink[blockIdx.x] = s;
}

// ---------------------------------------------------------------- launchers (return a cudaError_t)
template <typename... P, typename... A>
static int launch(void (*k)(P...), int blocks, int threads, int smem, std::uintptr_t stream, A... args) {
    if (smem > 48 * 1024) {
        const auto rc = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (rc != cudaSuccess) return rc;
    }
    k<<<blocks, threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(args...);
    return cudaGetLastError();
}

// work = elementwise instructions issued (ops per instruction is applied in compute.py)
extern "C" int ew_run(int op, int blocks, int threads, int iters, float a, float b, float* sink, Clk* clk,
                      std::uintptr_t stream) {
    switch (op) {
        case 0: return launch(ew_k<0>, blocks, threads, 0, stream, iters, a, b, sink, clk);
        case 1: return launch(ew_k<1>, blocks, threads, 0, stream, iters, a, b, sink, clk);
        case 2: return launch(ew_k<2>, blocks, threads, 0, stream, iters, a, b, sink, clk);
        case 3: return launch(ew_k<3>, blocks, threads, 0, stream, iters, a, b, sink, clk);
        case 4: return launch(ew_k<4>, blocks, threads, 0, stream, iters, a, b, sink, clk);
    }
    return cudaErrorInvalidValue;
}

extern "C" int sfu_run(int op, int blocks, int threads, int iters, float* sink, Clk* clk, std::uintptr_t stream) {
    switch (op) {
        case 0: return launch(sfu_k<0>, blocks, threads, 0, stream, iters, sink, clk);
        case 1: return launch(sfu_k<1>, blocks, threads, 0, stream, iters, sink, clk);
        case 2: return launch(sfu_k<2>, blocks, threads, 0, stream, iters, sink, clk);
        case 3: return launch(sfu_k<3>, blocks, threads, 0, stream, iters, sink, clk);
        case 4: return launch(sfu_k<4>, blocks, threads, 0, stream, iters, sink, clk);
    }
    return cudaErrorInvalidValue;
}

extern "C" int smem_run(int op, int blocks, int threads, int iters, unsigned* sink, Clk* clk, std::uintptr_t stream) {
    switch (op) {
        case 0: return launch(smem_k<0>, blocks, threads, 0, stream, iters, sink, clk);
        case 1: return launch(smem_k<1>, blocks, threads, 0, stream, iters, sink, clk);
        case 2: return launch(smem_k<2>, blocks, threads, 0, stream, iters, sink, clk);
    }
    return cudaErrorInvalidValue;
}

extern "C" int wgmma_run(int n, int warpgroups, int blocks, int iters, float* sink, Clk* clk, std::uintptr_t stream) {
    const int smem = 1024 + ((n * 128 + 1023) & ~1023) + warpgroups * A_TILE;
    const int threads = 128 * warpgroups;
    switch (n) {
        case 8: return launch(wgmma_k<8>, blocks, threads, smem, stream, iters, sink, clk);
        case 16: return launch(wgmma_k<16>, blocks, threads, smem, stream, iters, sink, clk);
        case 32: return launch(wgmma_k<32>, blocks, threads, smem, stream, iters, sink, clk);
        case 64: return launch(wgmma_k<64>, blocks, threads, smem, stream, iters, sink, clk);
        case 96: return launch(wgmma_k<96>, blocks, threads, smem, stream, iters, sink, clk);
        case 128: return launch(wgmma_k<128>, blocks, threads, smem, stream, iters, sink, clk);
        case 192: return launch(wgmma_k<192>, blocks, threads, smem, stream, iters, sink, clk);
        case 256: return launch(wgmma_k<256>, blocks, threads, smem, stream, iters, sink, clk);
    }
    return cudaErrorInvalidValue;
}
