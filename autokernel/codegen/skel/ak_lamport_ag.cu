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
// The same slots carry an all-to-all (ak_lamport_a2a) and the lse merge of a partial attention output
// (ak_lamport_merge): there every rank pushes a different piece to each peer.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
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

// ------------------------------------------------------------------------------- all-to-all and lse merge
// Piece j of a tile (what rank j receives, or where the piece from rank j lands) is a strided 2-D region in 16-byte
// vectors: rows of `inner` vectors `stride` apart, starting at `step * j`.  Both ends order a piece's elements
// row-major over its shape (the tensor's axis order with one axis narrowed), so vector f of a piece is the same data at
// the source and at the destination.
struct Side {
  long long inner, stride, step;
};

__device__ __forceinline__ long long at(const Side& s, int j, long long f) {
  const long long o = f / s.inner;
  return o * s.stride + (long long)j * s.step + (f - o * s.inner);
}

// Rows of a merged piece: its row dims (row-major sizes) and, per row dim, the stride of the statistic's dim it maps
// to (the statistic's axes may be ordered differently from the value's); piece j starts at statistic offset j * lstep.
struct Rows {
  int nd;
  long long size[4], lstride[4], lstep;
};

__device__ __forceinline__ long long lrow(const Rows& r, int j, long long row) {
  long long off = (long long)j * r.lstep;
  for (int k = r.nd - 1; k >= 0; --k) {
    const long long q = row / r.size[k];
    off += (row - q * r.size[k]) * r.lstride[k];
    row = q;
  }
  return off;
}

__device__ __forceinline__ unsigned ldw(const unsigned* q) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(q));
  return v;
}

constexpr unsigned kHoleF32 = 0x80000000u;          // the fp32 sentinel (-0.0); a pushed -0.0 is sent as +0.0

template <int W, int U>
__global__ void __launch_bounds__(256) la2a_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, uint4* __restrict__ lb,
                                                  const long long* __restrict__ plb, int* err, int* meta, long long n8, Side src,
                                                  Side dst) {
  const int R = meta[0];
  const int call = __ldcg(meta + 4 + blockIdx.x);
  const int slot = call % 3, clr = (slot + 2) % 3;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const long long f0 = blockIdx.x * (long long)blockDim.x + threadIdx.x;
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    if (f >= n8) continue;
#pragma unroll
    for (int j = 0; j < W; ++j) {
      uint4 v = __ldg(x + at(src, j, f));
      if (j == R) {
        y[at(dst, R, f)] = v;
      } else {
        v.x = fix(v.x); v.y = fix(v.y); v.z = fix(v.z); v.w = fix(v.w);
        reinterpret_cast<uint4*>(plb[j])[(long long)(slot * W + R) * n8 + f] = v;
      }
    }
  }
  uint4 q[U][W];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
#pragma unroll
    for (int r = 0; r < W; ++r) {
      q[u][r] = make_uint4(0u, 0u, 0u, 0u);
      if (f < n8 && r != R) q[u][r] = ldv(lb + (long long)(slot * W + r) * n8 + f);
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
#pragma unroll
      for (int r = 0; r < W; ++r)
        if (r != R) {
          y[at(dst, r, f)] = q[u][r];
          lb[(long long)(clr * W + r) * n8 + f] = sentinel;
        }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) meta[4 + blockIdx.x] = call + 1;
}

// O = sum_r exp(L_r - L) O_r, L = logsumexp_r L_r (natural log; an empty part has L_r = -inf) over the pieces of the
// value (bf16, rows of v8 vectors) and of its fp32 statistic (one per row), written to y in piece order.
template <int W, int U>
__global__ void __launch_bounds__(256) lmerge_kernel(const uint4* __restrict__ x, const float* __restrict__ lx, uint4* __restrict__ y,
                                                    uint4* __restrict__ lb, unsigned* __restrict__ llb,
                                                    const long long* __restrict__ plb, const long long* __restrict__ pllb, int* err,
                                                    int* meta, long long n8, long long v8, Side src, Rows rows) {
  const int R = meta[0];
  const int call = __ldcg(meta + 4 + blockIdx.x);
  const int slot = call % 3, clr = (slot + 2) % 3;
  const long long nrow = n8 / v8;
  const long long stride = (long long)gridDim.x * blockDim.x;
  const long long f0 = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  uint4 own[U];
  float lown[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    own[u] = make_uint4(0u, 0u, 0u, 0u);
    lown[u] = 0.f;
    if (f >= n8) continue;
    const long long row = f / v8;
    const bool first = f == row * v8;
#pragma unroll
    for (int j = 0; j < W; ++j) {
      uint4 v = __ldg(x + at(src, j, f));
      const float l = __ldg(lx + lrow(rows, j, row));
      if (j == R) {
        own[u] = v;
        lown[u] = l;
      } else {
        v.x = fix(v.x); v.y = fix(v.y); v.z = fix(v.z); v.w = fix(v.w);
        reinterpret_cast<uint4*>(plb[j])[(long long)(slot * W + R) * n8 + f] = v;
        if (first) {
          const unsigned w = __float_as_uint(l);
          reinterpret_cast<unsigned*>(pllb[j])[(long long)(slot * W + R) * nrow + row] = w == kHoleF32 ? 0u : w;
        }
      }
    }
  }
  uint4 q[U][W];
  unsigned l[U][W];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    const long long row = f / v8;
#pragma unroll
    for (int r = 0; r < W; ++r) {
      q[u][r] = make_uint4(0u, 0u, 0u, 0u);
      l[u][r] = 0u;
      if (f < n8 && r != R) {
        q[u][r] = ldv(lb + (long long)(slot * W + r) * n8 + f);
        l[u][r] = ldw(llb + (long long)(slot * W + r) * nrow + row);
      }
    }
  }
  for (long long it = 1;; ++it) {
    bool h = false;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const long long f = f0 + u * stride;
      if (f < n8) {
        const long long row = f / v8;
#pragma unroll
        for (int r = 0; r < W; ++r)
          if (r != R) {
            if (hole(q[u][r])) { h = true; q[u][r] = ldv(lb + (long long)(slot * W + r) * n8 + f); }
            if (l[u][r] == kHoleF32) { h = true; l[u][r] = ldw(llb + (long long)(slot * W + r) * nrow + row); }
          }
      }
    }
    if (!h) break;
    if ((it & 1023) == 0 && (it > (1LL << 26) || *reinterpret_cast<volatile int*>(err))) { atomicExch(err, 1); break; }
  }
  const uint4 sentinel = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const long long f = f0 + u * stride;
    if (f >= n8) continue;
    float lr[W];
    float m = -INFINITY;
#pragma unroll
    for (int r = 0; r < W; ++r) {
      lr[r] = r == R ? lown[u] : __uint_as_float(l[u][r]);
      m = fmaxf(m, lr[r]);
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float s = 0.f;
#pragma unroll
    for (int r = 0; r < W; ++r) {
      if (lr[r] == -INFINITY) continue;                  // an empty part (its value may be NaN): no weight
      const float w = expf(lr[r] - m);
      s += w;
      const uint4 v = r == R ? own[u] : q[u][r];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 t = __bfloat1622float2(p[e]);
        acc[2 * e] += w * t.x;
        acc[2 * e + 1] += w * t.y;
      }
    }
    const float inv = s > 0.f ? 1.f / s : 0.f;
    uint4 o;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int e = 0; e < 4; ++e) po[e] = __floats2bfloat162_rn(acc[2 * e] * inv, acc[2 * e + 1] * inv);
    y[f] = o;
    const long long row = f / v8;
#pragma unroll
    for (int r = 0; r < W; ++r)
      if (r != R) {
        lb[(long long)(clr * W + r) * n8 + f] = sentinel;
        if (f == row * v8) llb[(long long)(clr * W + r) * nrow + row] = kHoleF32;
      }
  }
  __syncthreads();
  if (threadIdx.x == 0) meta[4 + blockIdx.x] = call + 1;
}

template <int W>
int launch_a2a(const void* x, void* y, void* lb, const long long* plb, int* err, int* meta, long long n8, Side src, Side dst,
               int grid, int U, cudaStream_t st) {
  auto a = [&](auto k) {
    k<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(x), reinterpret_cast<uint4*>(y), reinterpret_cast<uint4*>(lb), plb, err, meta,
                            n8, src, dst);
  };
  if (U == 1) a(la2a_kernel<W, 1>);
  else if (U == 2) a(la2a_kernel<W, 2>);
  else if (U == 4) a(la2a_kernel<W, 4>);
  else return -4;
  return (int)cudaGetLastError();
}

template <int W>
int launch_merge(const void* x, const float* lx, void* y, void* lb, void* llb, const long long* plb, const long long* pllb, int* err,
                 int* meta, long long n8, long long v8, Side src, const Rows& rows, int grid, int U, cudaStream_t st) {
  auto a = [&](auto k) {
    k<<<grid, 256, 0, st>>>(reinterpret_cast<const uint4*>(x), lx, reinterpret_cast<uint4*>(y), reinterpret_cast<uint4*>(lb),
                            reinterpret_cast<unsigned*>(llb), plb, pllb, err, meta, n8, v8, src, rows);
  };
  if (U == 1) a(lmerge_kernel<W, 1>);
  else if (U == 2) a(lmerge_kernel<W, 2>);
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

// x: own source tile; y: own destination tile (bf16, contiguous); n: elements per piece; (si, ss, sp) / (di, ds, dp):
// the source / destination piece regions (inner, stride, step) in elements; lb: own slot buffer [3][W][n]; plb, err,
// meta, grid, U as for ak_lamport_ag
__attribute__((visibility("default"))) int ak_lamport_a2a(unsigned long long x, unsigned long long y, unsigned long long lb,
                                                          unsigned long long plb, unsigned long long err, unsigned long long meta,
                                                          long long n, long long si, long long ss, long long sp, long long di,
                                                          long long ds, long long dp, int W, int grid, int U,
                                                          unsigned long long stream) {
  if (n % 8 || si % 8 || ss % 8 || sp % 8 || di % 8 || ds % 8 || dp % 8) return -3;
  const aklag::Side src{si / 8, ss / 8, sp / 8}, dst{di / 8, ds / 8, dp / 8};
  const auto* P = reinterpret_cast<const long long*>(plb);
  auto st = reinterpret_cast<cudaStream_t>(stream);
  int* E = reinterpret_cast<int*>(err);
  int* M = reinterpret_cast<int*>(meta);
  const void* X = reinterpret_cast<const void*>(x);
  void* Y = reinterpret_cast<void*>(y);
  void* L = reinterpret_cast<void*>(lb);
  switch (W) {
    case 2: return aklag::launch_a2a<2>(X, Y, L, P, E, M, n / 8, src, dst, grid, U, st);
    case 4: return aklag::launch_a2a<4>(X, Y, L, P, E, M, n / 8, src, dst, grid, U, st);
    case 8: return aklag::launch_a2a<8>(X, Y, L, P, E, M, n / 8, src, dst, grid, U, st);
    default: return -5;
  }
}

// x / lx: own partial value (bf16) and statistic (fp32) tiles; y: own merged piece (bf16, contiguous, n elements in
// rows of v); (si, ss, sp): the value's piece region in elements; rows: host long long[10] = nd, size[4], lstride[4],
// lstep (statistic elements); lb / llb: own value [3][W][n] (bf16) and statistic [3][W][n / v] (fp32) slots; plb /
// pllb: every rank's lb / llb
__attribute__((visibility("default"))) int ak_lamport_merge(unsigned long long x, unsigned long long lx, unsigned long long y,
                                                            unsigned long long lb, unsigned long long llb, unsigned long long plb,
                                                            unsigned long long pllb, unsigned long long err, unsigned long long meta,
                                                            long long n, long long v, long long si, long long ss, long long sp,
                                                            unsigned long long rows, int W, int grid, int U,
                                                            unsigned long long stream) {
  if (n % 8 || v % 8 || n % v || si % 8 || ss % 8 || sp % 8) return -3;
  const auto* h = reinterpret_cast<const long long*>(rows);
  aklag::Rows r{};
  r.nd = (int)h[0];
  if (r.nd < 1 || r.nd > 4) return -6;
  for (int k = 0; k < 4; ++k) {
    r.size[k] = h[1 + k];
    r.lstride[k] = h[5 + k];
  }
  r.lstep = h[9];
  const aklag::Side src{si / 8, ss / 8, sp / 8};
  const auto* P = reinterpret_cast<const long long*>(plb);
  const auto* PL = reinterpret_cast<const long long*>(pllb);
  auto st = reinterpret_cast<cudaStream_t>(stream);
  int* E = reinterpret_cast<int*>(err);
  int* M = reinterpret_cast<int*>(meta);
  const void* X = reinterpret_cast<const void*>(x);
  const float* LX = reinterpret_cast<const float*>(lx);
  void* Y = reinterpret_cast<void*>(y);
  void* L = reinterpret_cast<void*>(lb);
  void* LL = reinterpret_cast<void*>(llb);
  switch (W) {
    case 2: return aklag::launch_merge<2>(X, LX, Y, L, LL, P, PL, E, M, n / 8, v / 8, src, r, grid, U, st);
    case 4: return aklag::launch_merge<4>(X, LX, Y, L, LL, P, PL, E, M, n / 8, v / 8, src, r, grid, U, st);
    case 8: return aklag::launch_merge<8>(X, LX, Y, L, LL, P, PL, E, M, n / 8, v / 8, src, r, grid, U, st);
    default: return -5;
  }
}
}
