// NVLink multicast reduce-load / store movers, hand-written (driven by multicast.py; built with nvcc, loaded by ctypes).
//
// mc_red  every 16-byte vector of an n-byte region reduce-loaded through the multicast address
//         (multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2: the switch sums every rank's copy) into a
//         local buffer.
// mc_st   every 16-byte vector of a local n-byte block stored through the multicast address into every rank's copy
//         (multimem.st.relaxed.sys.global.v4.f32).
// Both are grid-stride loops, one vector per thread per iteration.  The *_run variants visit the same vectors as a
// [rows, pitch] tensor read in column tiles `run` bytes wide (each warp's vectors are contiguous runs of `run` bytes,
// one run per row, consecutive rows at the pitch): the access shape of a kernel whose CTA tile covers only part of the
// row.  run == pitch is the contiguous order.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 mc_load(const void* a) {
  uint4 v;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory");
  return v;
}

__device__ __forceinline__ void mc_store(void* a, uint4 v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(a), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w) : "memory");
}

// vector index of the i-th visited vector: column tile, then row, then vector within the run
__device__ __forceinline__ long long run_index(long long i, long long rows, long long vr, long long pitch16) {
  const long long tile = i / (rows * vr), within = i % (rows * vr);
  return (within / vr) * pitch16 + tile * vr + within % vr;
}

__global__ void mc_red(const char* mc, uint4* out, long long n16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x)
    out[i] = mc_load(mc + 16 * i);
}

__global__ void mc_st(const uint4* src, char* mc, long long n16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x)
    mc_store(mc + 16 * i, src[i]);
}

__global__ void mc_red_run(const char* mc, uint4* out, long long n16, long long rows, long long vr, long long pitch16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    const long long k = run_index(i, rows, vr, pitch16);
    out[k] = mc_load(mc + 16 * k);
  }
}

__global__ void mc_st_run(const uint4* src, char* mc, long long n16, long long rows, long long vr, long long pitch16) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    const long long k = run_index(i, rows, vr, pitch16);
    mc_store(mc + 16 * k, src[k]);
  }
}

// op 0: mc_red, 1: mc_st; run_bytes 0: contiguous kernels.  local is the destination (reduce) or source (store).
extern "C" __attribute__((visibility("default"))) int mc_launch(int op, unsigned long long mc, unsigned long long local,
    long long n16, long long run_bytes, long long pitch_bytes, int grid, int block, unsigned long long stream) {
  cudaStream_t s = (cudaStream_t)stream;
  if (run_bytes == 0) {
    if (op == 0) mc_red<<<grid, block, 0, s>>>((const char*)mc, (uint4*)local, n16);
    else mc_st<<<grid, block, 0, s>>>((const uint4*)local, (char*)mc, n16);
  } else {
    if (run_bytes % 16 || pitch_bytes % run_bytes || (16 * n16) % pitch_bytes) return (int)cudaErrorInvalidValue;
    const long long rows = 16 * n16 / pitch_bytes, vr = run_bytes / 16, pitch16 = pitch_bytes / 16;
    if (op == 0) mc_red_run<<<grid, block, 0, s>>>((const char*)mc, (uint4*)local, n16, rows, vr, pitch16);
    else mc_st_run<<<grid, block, 0, s>>>((const uint4*)local, (char*)mc, n16, rows, vr, pitch16);
  }
  return (int)cudaGetLastError();
}
