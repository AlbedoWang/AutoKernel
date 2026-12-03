// One Lamport exchange round per launch, hand-written (driven by lamport.py; built with nvcc, loaded with ctypes).
//
// The hardware pattern is the one-round 16-byte-vector Lamport all-reduce of a bf16 partial (3-slot protocol):
//   slot = epoch[cta] % 3 (per-CTA launch counter)
//   every worker thread owns one 16-byte vector (8 bf16) of this rank's partial:
//     publish  the vector, -0.0 (0x8000) lanes rewritten to +0.0, plain-stored into slot `slot`, row `self`, of
//              every peer's receive buffer [3][W][N] (the payload is its own arrival flag)
//     receive  volatile 16-byte loads of every peer's row of my slot, re-read while any lane still holds the
//              -0.0 sentinel (bounded: sets *err)
//     re-arm   the slot two launches ahead ((slot + 2) % 3) refilled with the sentinel for every peer row
//     reduce   the W vectors summed in rank order in fp32, stored as bf16
//   then every thread of the CTA joins and thread 0 advances the CTA's counter.
// W == 1 is the control: the same kernel without peers (own load, sum, store, counter).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define LAM_MAX_W 8

struct LamArgs {
  const uint4* own;                    // this rank's partial: N bf16
  uint4* out;                          // the reduced result: N bf16
  unsigned short* box;                 // this rank's receive buffer [3][W][N] (bf16 bit patterns)
  unsigned short* peer[LAM_MAX_W];     // every rank's receive buffer
  unsigned* epoch;                     // per-CTA launch counters
  unsigned* err;                       // set when a poll exceeds its bound
  long long N;                         // elements per rank
  int self, W, vec_per_cta, pad;       // vec_per_cta <= blockDim.x: one round
};

__device__ __forceinline__ uint4 ldv16(const void* q) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
  return v;
}

__device__ __forceinline__ bool hole(uint4 v) {
  const unsigned* w = reinterpret_cast<const unsigned*>(&v);
  bool h = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) h |= ((w[i] & 0xffffu) == 0x8000u) || ((w[i] >> 16) == 0x8000u);
  return h;
}

__global__ void __launch_bounds__(1024) lam_round(const __grid_constant__ LamArgs a) {
  const int u = blockIdx.x;
  const unsigned ep = a.epoch[u];
  const long long slot = ep % 3u, N = a.N;
  for (int v = threadIdx.x; v < a.vec_per_cta; v += blockDim.x) {
    const long long gi = ((long long)u * a.vec_per_cta + v) * 8;
    const uint4 own = a.own[gi / 8];
    uint4 q = own;
    unsigned* w = reinterpret_cast<unsigned*>(&q);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if ((w[k] & 0xffffu) == 0x8000u) w[k] &= 0xffff0000u;
      if ((w[k] >> 16) == 0x8000u) w[k] &= 0x0000ffffu;
    }
    for (int pj = 0; pj < a.W; ++pj)
      if (pj != a.self) *reinterpret_cast<uint4*>(a.peer[pj] + (slot * a.W + a.self) * N + gi) = q;
    uint4 r[LAM_MAX_W];
#pragma unroll
    for (int pj = 0; pj < LAM_MAX_W; ++pj)
      if (pj < a.W) r[pj] = pj == a.self ? own : ldv16(a.box + (slot * a.W + pj) * N + gi);
    for (long long c = 0;; ++c) {
      bool h = false;
#pragma unroll
      for (int pj = 0; pj < LAM_MAX_W; ++pj)
        if (pj < a.W && pj != a.self && hole(r[pj])) { h = true; r[pj] = ldv16(a.box + (slot * a.W + pj) * N + gi); }
      if (!h) break;
      if ((c & 1023) == 0 && *(volatile unsigned*)a.err) break;
      if (c > (1LL << 26)) { atomicExch(a.err, 1u); break; }
    }
    for (int pj = 0; pj < a.W; ++pj)
      if (pj != a.self)
        *reinterpret_cast<uint4*>(a.box + (((slot + 2) % 3) * a.W + pj) * N + gi) =
            make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int pj = 0; pj < LAM_MAX_W; ++pj)
      if (pj < a.W) {
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&r[pj]);
#pragma unroll
        for (int k = 0; k < 8; ++k) s[k] += __bfloat162float(h[k]);
      }
    uint4 o;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
    for (int k = 0; k < 8; ++k) ob[k] = __float2bfloat16(s[k]);
    a.out[gi / 8] = o;
  }
  __syncthreads();
  if (threadIdx.x == 0) a.epoch[u] = ep + 1u;
}

extern "C" __attribute__((visibility("default"))) int lam_launch(
    unsigned long long own, unsigned long long out, unsigned long long box, const unsigned long long* peers,
    unsigned long long epoch, unsigned long long err, long long N, int self, int W, int vec_per_cta, int grid,
    int block, unsigned long long stream) {
  if (W < 1 || W > LAM_MAX_W || vec_per_cta > block) return (int)cudaErrorInvalidValue;
  LamArgs a{};
  a.own = (const uint4*)own;
  a.out = (uint4*)out;
  a.box = (unsigned short*)box;
  for (int j = 0; j < W; ++j) a.peer[j] = (unsigned short*)peers[j];
  a.epoch = (unsigned*)epoch;
  a.err = (unsigned*)err;
  a.N = N;
  a.self = self;
  a.W = W;
  a.vec_per_cta = vec_per_cta;
  lam_round<<<grid, block, 0, (cudaStream_t)stream>>>(a);
  return (int)cudaGetLastError();
}
