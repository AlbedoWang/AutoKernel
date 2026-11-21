// AutoKernel: one-shot Lamport all-gather of a small tensor (an S -> R reshard; (f) applied to a
// gather).  The local shard, viewed as [outer, inner] (inner = the sharded axis' local extent times the extents of
// the axes after it, in 16-byte vectors), is gathered into [outer, W, inner].
// Every thread loads its vectors of the shard, stores them into slot `slot` of every peer's symmetric buffer
// [3][W][n] (plain NVLink stores; -0.0 canonicalized to +0.0 so a value never reads as 'not yet written') and into
// its own output, then polls its local slots of the same vectors from every peer until none holds the -0.0 sentinel
// -- one poll re-reads every vector still missing, the loads independent and in flight together -- stores them into
// the output and re-arms the slot used two calls later.  No barrier: one exchange latency per call.
// Slot choice: a per-CTA call counter (meta[4 + cta]); every rank runs the same grid with the same vector -> CTA map,
// so the CTAs exchanging a vector agree on the call.  meta = [rank, world, -, -, call per CTA ...].
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace aklag {

__device__ __forceinline__ uint4 ldv(const uint4* q) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
  return v;
}
__device__ __forceinline__ unsigned fix(unsigned w) {
  if ((w & 0xffffu) == 0x8000u) w &= 0xffff0000u;
  if ((w >> 16) == 0x8000u) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ bool hole(uint4 v) {
  const unsigned* w = reinterpret_cast<const unsigned*>(&v);
  bool h = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) h |= ((w[i] & 0xffffu) == 0x8000u) || ((w[i] >> 16) == 0x8000u);
  return h;
}

template <int W, int U>
__global__ void __launch_bounds__(256) lag_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, uint4* __restrict__ lb,
                                                 const long long* __restrict__ plb, int* err, int* meta, long long outer,
                                                 long long inner8) {
  const long long n8 = outer * inner8;
  const int R = meta[0];
  const int call = __ldcg(meta + 4 + blockIdx.x);
  const int slot = call % 3, clr = (slot + 2) % 3;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const long long f0 = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  uint4 own[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    if (f < n8) own[u] = __ldg(x + f);
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    if (f < n8) {
      uint4 q = own[u];
      q.x = fix(q.x); q.y = fix(q.y); q.z = fix(q.z); q.w = fix(q.w);
#pragma unroll
      for (int j = 0; j < W; ++j)
        if (j != R) reinterpret_cast<uint4*>(plb[j])[(long long)(slot * W + R) * n8 + f] = q;
      const long long o = f / inner8, i = f - o * inner8;
      y[(o * W + R) * inner8 + i] = own[u];
    }
  }
  uint4 q[U][W];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
#pragma unroll
    for (int r = 0; r < W; ++r) q[u][r] = make_uint4(0u, 0u, 0u, 0u);
    if (f < n8) {
#pragma unroll
      for (int r = 0; r < W; ++r)
        if (r != R) q[u][r] = ldv(lb + (long long)(slot * W + r) * n8 + f);
    }
  }
  for (long long it = 1;; ++it) {
    bool h = false;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const long long f = f0 + u * stride;
      if (f < n8) {
#pragma unroll
        for (int r = 0; r < W; ++r)
          if (r != R && hole(q[u][r])) { h = true; q[u][r] = ldv(lb + (long long)(slot * W + r) * n8 + f); }
      }
    }
    if (!h) break;
    if ((it & 1023) == 0 && (it > (1LL << 26) || *reinterpret_cast<volatile int*>(err))) { atomicExch(err, 1); break; }
  }
  const uint4 sentinel = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    if (f < n8) {
      const long long o = f / inner8, i = f - o * inner8;
#pragma unroll
      for (int r = 0; r < W; ++r)
        if (r != R) {
          y[(o * W + r) * inner8 + i] = q[u][r];
          lb[(long long)(clr * W + r) * n8 + f] = sentinel;
        }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) meta[4 + blockIdx.x] = call + 1;     // next call: next slot
}

template <int W>
int launch_w(const void* x, void* y, void* lb, const long long* plb, int* err, int* meta, long long outer, long long inner8, int grid,
             int U, cudaStream_t st) {
  auto a = [&](auto k) {
    k<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), reinterpret_cast<uint4*>(lb), plb, err, meta,
                            outer, inner8);
  };
  if (U == 1) a(lag_kernel<W, 1>);
  else if (U == 2) a(lag_kernel<W, 2>);
  else if (U == 4) a(lag_kernel<W, 4>);
  else return -4;
  return (int)cudaGetLastError();
}

}  // namespace aklag

extern "C" {
__attribute__((visibility("default"))) int ak_set_device(int d) { return (int)cudaSetDevice(d); }

// x: own shard [outer, inner] bf16 (contiguous); y: gathered [outer, W, inner]; lb: own slot buffer [3][W][outer*inner];
// plb: device table of every rank's lb; grid / U: launch shape (grid * 256 * U >= outer * inner / 8); meta has >= 4 + grid ints
__attribute__((visibility("default"))) int ak_lamport_ag(unsigned long long x, unsigned long long y, unsigned long long lb,
                                                         unsigned long long plb, unsigned long long err, unsigned long long meta,
                                                         long long outer, long long inner, int W, int grid, int U,
                                                         unsigned long long stream) {
  if (inner % 8) return -3;
  const auto* P = reinterpret_cast<const long long*>(plb);
  auto st = reinterpret_cast<cudaStream_t>(stream);
  int* E = reinterpret_cast<int*>(err);
  int* M = reinterpret_cast<int*>(meta);
  const void* X = reinterpret_cast<const void*>(x);
  void* Y = reinterpret_cast<void*>(y);
  void* L = reinterpret_cast<void*>(lb);
  switch (W) {
    case 2: return aklag::launch_w<2>(X, Y, L, P, E, M, outer, inner / 8, grid, U, st);
    case 4: return aklag::launch_w<4>(X, Y, L, P, E, M, outer, inner / 8, grid, U, st);
    case 8: return aklag::launch_w<8>(X, Y, L, P, E, M, outer, inner / 8, grid, U, st);
    default: return -5;
  }
}
}
