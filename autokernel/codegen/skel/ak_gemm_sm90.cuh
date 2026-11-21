// AutoKernel GEMM-class skeleton for sm90.
// Control structure: 1 producer warpgroup (one elected thread issues TMA through CUTLASS's sm90 TMA/GMMA
// warp-specialized mainloop, `load` per tile) + 2 cooperating consumer warpgroups (`mma` per tile: 128-row
// tile split 2 x 64).  Everything around the per-tile calls is ours: the persistent tile scheduler (GM-grouped
// raster + rotation, the formula shared with runtime/triton/gemm_tma.py and the lowering), the epilogue (a generated
// elementwise chain on the fp32 accumulator, bf16 stores), and the hooks:
//   HK_STAGED  before a tile's loads, the producer acquire-spins on the chunk flag of the rows' owner, then
//              fences the async proxy (all-gather absorbed: rows arrive by CE copies + release flags)
//   HK_PTRSEL  A is read through one of two TMA descriptors per tile (own rows | the owner's peer mapping)
//   HK_PROG    after a tile's stores, one consumer thread releases a per-tile flag = epoch
//   HK_PUSH    foreign output rows are stored straight into the owner's receive slot (NVLink) and the owner's
//              per-tile flag is released (reduce-scatter absorbed); own rows go to `out`
// The generated .cu defines `struct Epi` (fields + `float operator()(float acc, int r, int c) const`) and
// includes this header.
#pragma once
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cuda_bf16.h>
#include "ak_rt.cuh"
#include "ak_dualb_mainloop.cuh"

namespace akg {
using namespace cute;

enum : int { HK_STAGED = 1, HK_PTRSEL = 2, HK_PROG = 4, HK_PUSH = 8 };

template <int BM, int BN, int BK, int STAGES, bool B_KMAJOR = false, int CM = 1, bool EPI_TMA = false, bool DUAL = false>
struct Cfg {
  // DUAL: sibling contractions X B1, X B2 (shared A and K loop) in one kernel: B tile = [B1 half | B2 half], output tile
  // BN / 2 wide, the generated epilogue combines the two accumulators of each output element
  static constexpr bool kDual = DUAL;
  static constexpr int kBNo = DUAL ? BN / 2 : BN;
  // EPI_TMA: the epilogue stages BM x 32 subtiles in smem and writes them with TMA stores; otherwise each thread
  // stores its bf16 pairs directly (both are kernel-level choices measured per shape)
  static constexpr bool kEpiTma = EPI_TMA;
  // CM = 2: a 2 x 1 thread-block cluster; the two CTAs compute vertically adjacent tiles that share the B tile,
  // which TMA multicasts to both (the collective builder picks SM90_TMA_LOAD_MULTICAST for B)
  static constexpr int kClusterM = CM;
  using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
  using ClusterShape = Shape<Int<CM>, _1, _1>;
  using LayoutA = cutlass::layout::RowMajor;      // A [M, K], K contiguous
  // B [K, N] with N contiguous (MN-major operand), or B stored [N, K] (K-major; CUTLASS "ColumnMajor" B)
  using LayoutB = cute::conditional_t<B_KMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using BaseMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, LayoutA, 8, cutlass::bfloat16_t, LayoutB, 8, float,
      TileShape, ClusterShape, cutlass::gemm::collective::StageCount<STAGES>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
  using Mainloop = cute::conditional_t<DUAL, DualBMainloop<BaseMainloop>, BaseMainloop>;
  using Pipeline = typename BaseMainloop::MainloopPipeline;
  using PipeState = typename BaseMainloop::PipelineState;
  using TiledMma = typename BaseMainloop::TiledMma;
  using StrideA = typename BaseMainloop::StrideA;
  using StrideB = typename BaseMainloop::StrideB;
  static constexpr int EPI_N = 32;                // epilogue subtile: BM x 32 bf16, two buffers (TMA store ring)
  struct SharedStorage {
    typename BaseMainloop::TensorStorage tensors;
    alignas(16) typename BaseMainloop::PipelineStorage pipeline;
    alignas(128) __nv_bfloat16 epi[EPI_TMA ? 2 : 1][EPI_TMA ? BM * EPI_N : 8];
  };
  static constexpr int kThreads = 384;
  static constexpr int kSmem = sizeof(SharedStorage);
};

template <class C, class Epi>
struct Params {
  typename C::Mainloop::Params ml;        // own A (and B)
  typename C::Mainloop::Params ml_peer;   // HK_PTRSEL: A through the owner's peer mapping
  int M, N, K;
  __nv_bfloat16* out;
  long long ldo;
  CUtensorMap tmap_out;                   // TMA store of the output (box BM x EPI_N); used unless HK_PUSH
  __nv_bfloat16* outs[4];                 // DUAL: every exported output of the window (generated order)
  long long ldos[4];
  Epi epi;
  int gm, rot;                            // raster group (tiles along M) and rotation of the M tile index
  int split;                              // split-K: work unit = (tile, K slice); fp32 partials to ws, merged after
  float* ws;                              // [split][M][N] fp32 partial accumulators (split > 1)
  // hooks
  const int* flags;                       // HK_STAGED: chunk flags (slot * nch + chunk)
  const int* epoch;
  int* err;
  int rank, world, t_per_block, ch_t;     // t_per_block: M tiles per owner block; ch_t: M tiles per chunk
  long long limit;
  int* prog;                              // HK_PROG: own per-tile flags [tm * tn]
  const long long* push_dst;              // HK_PUSH: per owner, base of my receive slot there (bf16 [Mloc, N])
  const long long* push_prog;             // HK_PUSH: per owner, base of my per-tile flags there ([t_per_block * tn])
};

__device__ __forceinline__ void tile_of(int t, int tm, int tn, int gm, int rot, int& pm, int& pn) {
  const int gsz = gm * tn;
  const int fm = (t / gsz) * gm;
  const int g = min(tm - fm, gm);
  pm = (fm + (t % gsz) % g + rot) % tm;
  pn = (t % gsz) / g;
}

template <class C, class Epi, int HOOKS>
__global__ void __launch_bounds__(384, 1) ak_gemm_kernel(const __grid_constant__ Params<C, Epi> p) {
  using Mainloop = typename C::Mainloop;
  using Pipeline = typename C::Pipeline;
  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<typename C::SharedStorage*>(smem_raw);
  const int wg = cutlass::canonical_warp_group_idx();
  const int warp_in_wg = (threadIdx.x / 32) % 4;
  const int lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    Mainloop::prefetch_tma_descriptors(p.ml);
    if constexpr (HOOKS & HK_PTRSEL) Mainloop::prefetch_tma_descriptors(p.ml_peer);
  }
  typename Pipeline::Params pp;
  if (wg == 0) pp.role = Pipeline::ThreadCategory::Producer;
  else pp.role = Pipeline::ThreadCategory::Consumer;
  pp.is_leader = (threadIdx.x % 128) == 0;
  pp.num_consumers = 256;
  pp.transaction_bytes = p.ml.tma_transaction_bytes;
  Pipeline pipeline(ss.pipeline, pp, typename C::ClusterShape{});
  if constexpr (C::kClusterM > 1) {
    cute::cluster_arrive_relaxed();
    cute::cluster_wait();
  } else {
    __syncthreads();
  }
  const int crank = C::kClusterM > 1 ? (int)cute::block_rank_in_cluster() : 0;
  const int cid = blockIdx.x / C::kClusterM, ncl = gridDim.x / C::kClusterM;

  Mainloop mainloop;
  auto shape_mnkl = make_shape(p.M, p.N, p.K, 1);
  const int tm = (p.M + get<0>(typename C::TileShape{}) - 1) / get<0>(typename C::TileShape{});
  const int tn = (p.N + C::kBNo - 1) / C::kBNo;
  const int k_tiles = (p.K + get<2>(typename C::TileShape{}) - 1) / get<2>(typename C::TileShape{});
  const int ntiles = tm * tn;
  constexpr int BM = get<0>(typename C::TileShape{});
  constexpr int BN = get<1>(typename C::TileShape{});

  if (wg == 0) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp_in_wg == 0) {
      auto in_own = mainloop.load_init(shape_mnkl, p.ml);
      auto state = cutlass::make_producer_start_state<Pipeline>();
      const int ep = (HOOKS & HK_STAGED) ? *p.epoch : 0;
      const int tmc = (tm + C::kClusterM - 1) / C::kClusterM;
      const int kps = (k_tiles + p.split - 1) / p.split;
      for (int u = cid; u < tmc * tn * p.split; u += ncl) {
        const int t = u / p.split, ks = u % p.split;
        const int kb = ks * kps, kc = min(kps, k_tiles - kb);
        int pm, pn;
        tile_of(t, tmc, tn, p.gm, p.rot / C::kClusterM, pm, pn);
        pm = pm * C::kClusterM + crank;
        const int owner = (HOOKS & (HK_STAGED | HK_PTRSEL)) ? min(pm, tm - 1) / p.t_per_block : 0;
        if constexpr (HOOKS & HK_STAGED) {
          if (owner != p.rank) {
            if (lane == 0) {
              const int slot = owner - (owner > p.rank ? 1 : 0);
              const int ci = slot * (p.t_per_block / p.ch_t) + (pm % p.t_per_block) / p.ch_t;
#ifdef AK_SPIN_DEBUG
              if (!ak::spin_ge(p.flags + ci, ep, p.err, p.limit))
                printf("[ak staged timeout] rank %d cid %d u %d owner %d slot %d ci %d pm %d pn %d tm %d tn %d tpb %d ch_t %d rot %d "
                       "flags %p val %d ep %d\n", p.rank, cid, u, owner, slot, ci, pm, pn, tm, tn, p.t_per_block, p.ch_t, p.rot,
                       (const void*)p.flags, *(volatile const int*)(p.flags + ci), ep);
#else
              ak::spin_ge(p.flags + ci, ep, p.err, p.limit);
#endif
            }
            __syncwarp();
            ak::fence_proxy_async_global();         // every lane: the TMA issuer is elected inside load()
          }
        }
        auto k_iter = cute::make_coord_iterator(idx2crd(kb, shape<3>(get<0>(in_own))), shape<3>(get<0>(in_own)));
        auto blk = make_coord(pm, pn, _, 0);
        if constexpr (HOOKS & HK_PTRSEL) {
          if (owner != p.rank) {
            auto in_peer = mainloop.load_init(shape_mnkl, p.ml_peer);
            mainloop.load(p.ml_peer, pipeline, state, in_peer, blk, k_iter, kc, lane, crank, ss.tensors);
          } else {
            mainloop.load(p.ml, pipeline, state, in_own, blk, k_iter, kc, lane, crank, ss.tensors);
          }
        } else {
          mainloop.load(p.ml, pipeline, state, in_own, blk, k_iter, kc, lane, crank, ss.tensors);
        }
        state.advance(kc);
      }
      mainloop.load_tail(pipeline, state);
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<232>();
    const int mma_tid = threadIdx.x - 128;
    typename C::TiledMma tiled_mma;
    typename C::PipeState state;
    auto thr = tiled_mma.get_thread_slice(mma_tid);
    Tensor cD = make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{}));
    Tensor tCcD = thr.partition_C(cD);
    const int ep = (HOOKS & (HK_PROG | HK_PUSH)) ? *p.epoch : 0;
    const int tmc = (tm + C::kClusterM - 1) / C::kClusterM;
    const int kps = (k_tiles + p.split - 1) / p.split;
    for (int u = cid; u < tmc * tn * p.split; u += ncl) {
      const int t = u / p.split, ks = u % p.split;
      const int kc = min(kps, k_tiles - ks * kps);
      int pm, pn;
      tile_of(t, tmc, tn, p.gm, p.rot / C::kClusterM, pm, pn);
      pm = pm * C::kClusterM + crank;
      auto acc = partition_fragment_C(tiled_mma, take<0, 2>(typename C::TileShape{}));
      mainloop.mma(pipeline, state, acc, kc, mma_tid, ss.tensors, p.ml);
      mainloop.mma_tail(pipeline, state, kc);
      state.advance(kc);
      if (!C::kDual && p.split > 1) {                      // fp32 partial of this K slice; the merge kernel finishes
        float* wsl = p.ws + (long long)ks * p.M * p.N;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); i += 2) {
          const int r = pm * BM + get<0>(tCcD(i)), c = pn * BN + get<1>(tCcD(i));
          if (r < p.M && c + 1 < p.N + 1) *reinterpret_cast<float2*>(wsl + (long long)r * p.N + c) = make_float2(acc(i), acc(i + 1));
        }
        continue;
      }
      if constexpr (C::kDual) {
        // accumulator value v (columns of B1) and v + V0/2 (same row, same output column, B2)
        constexpr int V0 = size<0>(decltype(acc){});
        constexpr int HV = V0 / 2;
        CUTLASS_PRAGMA_UNROLL
        for (int mm = 0; mm < size<1>(acc); ++mm) {
          CUTLASS_PRAGMA_UNROLL
          for (int v = 0; v < HV; v += 2) {
            const int r = pm * BM + get<0>(tCcD(v, mm, 0)), c = pn * C::kBNo + get<1>(tCcD(v, mm, 0));
            if (r < p.M && c < p.N) {
              CUTLASS_PRAGMA_UNROLL
              for (int k = 0; k < Epi::kOuts; ++k) {
                const float o0 = p.epi.out(k, acc(v, mm, 0), acc(v + HV, mm, 0), r, c);
                const float o1 = p.epi.out(k, acc(v + 1, mm, 0), acc(v + 1 + HV, mm, 0), r, c + 1);
                *reinterpret_cast<__nv_bfloat162*>(p.outs[k] + (long long)r * p.ldos[k] + c) = __floats2bfloat162_rn(o0, o1);
              }
            }
          }
        }
        continue;
      }
      // ---- epilogue: generated chain.  Local output: BM x 32 subtiles staged in smem (2-buffer ring) and written by
      // TMA stores; pushed output (HK_PUSH): bf16 pairs stored straight to the owner (peer memory over NVLink)
      if constexpr (!C::kDual && !(HOOKS & HK_PUSH) && C::kEpiTma) {
        constexpr int EPI_N = C::EPI_N;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int j = 0; j < BN / EPI_N; ++j) {
          const int b = j & 1;
          if (mma_tid == 0) ak::tma_store_wait_read<1>();       // the store that last used buffer b has read it
          cutlass::arch::NamedBarrier::sync(256, 2);
          __nv_bfloat16* sb = ss.epi[b];
          // GMMA accumulator value mode = (2 cols, 2 rows, BN/8 column groups), column-group fastest after the
          // 2 x 2 pair: the 32 columns of subtile j are mode-0 values [16 j, 16 j + 16) of every M block
          constexpr int V0 = size<0>(decltype(acc){});
          static_assert(V0 == 4 * (BN / 8), "unexpected accumulator layout");
          CUTLASS_PRAGMA_UNROLL
          for (int mm = 0; mm < size<1>(acc); ++mm) {
            CUTLASS_PRAGMA_UNROLL
            for (int vv = 0; vv < 4 * (EPI_N / 8); vv += 2) {
              const int v = j * 4 * (EPI_N / 8) + vv;
              const int rl = get<0>(tCcD(v, mm, 0)), cl = get<1>(tCcD(v, mm, 0));
              float o0, o1;
              p.epi.pair(acc(v, mm, 0), acc(v + 1, mm, 0), pm * BM + rl, pn * BN + cl, o0, o1);
              *reinterpret_cast<__nv_bfloat162*>(sb + rl * EPI_N + (cl - j * EPI_N)) = __floats2bfloat162_rn(o0, o1);
            }
          }
          ak::fence_proxy_async_smem();
          cutlass::arch::NamedBarrier::sync(256, 2);
          if (mma_tid == 0) {
            ak::tma_store_2d(&p.tmap_out, sb, pn * BN + j * EPI_N, pm * BM);
            ak::tma_store_commit();
          }
        }
        if constexpr (HOOKS & HK_PROG) {
          if (mma_tid == 0) ak::tma_store_wait_all();            // the tile is in global memory before its flag
        }
      }
      __nv_bfloat16* dst = p.out;
      long long row0 = 0;
      int owner = p.rank;
      if constexpr (HOOKS & HK_PUSH) {
        const int Mloc = p.M / p.world;
        owner = (pm * BM) / Mloc;
        row0 = (long long)owner * Mloc;               // out (own rows) and the owner's slot are [Mloc, N]
        if (owner != p.rank) dst = reinterpret_cast<__nv_bfloat16*>(p.push_dst[owner]);
      }
      if constexpr (!C::kDual && ((HOOKS & HK_PUSH) || !C::kEpiTma)) {
        // direct epilogue: GMMA accumulator values come in pairs of adjacent columns (c, c + 1) of one row
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); i += 2) {
          const int r = pm * BM + get<0>(tCcD(i)), c = pn * BN + get<1>(tCcD(i));
          if (r < p.M && c + 1 < p.N + 1) {
            float o0, o1;
            p.epi.pair(acc(i), acc(i + 1), r, c, o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(dst + (r - row0) * p.ldo + c) = __floats2bfloat162_rn(o0, o1);
          }
        }
      }
      if constexpr (HOOKS & (HK_PROG | HK_PUSH)) {
        cutlass::arch::NamedBarrier::sync(256, 1);
        if (mma_tid == 0) {
          ak::fence_acq_rel_sys();
          if constexpr (HOOKS & HK_PUSH) {
            if (owner != p.rank) {
              int* fl = reinterpret_cast<int*>(p.push_prog[owner]);
              ak::st_release_sys(fl + (pm % p.t_per_block) * tn + pn, ep);
            }
          }
          if constexpr (HOOKS & HK_PROG) ak::st_release_sys(p.prog + pm * tn + pn, ep);
        }
      }
    }
    if constexpr (C::kEpiTma) {
      if (mma_tid == 0) ak::tma_store_wait_all();
    }
  }
}

// ------------------------------------------------------------------------------------------ split-K merge
// out[r, c] = epi(sum_s ws[s][r][c]) in slice order (deterministic); two adjacent columns per thread step
template <class Epi>
__global__ void __launch_bounds__(256) ak_splitk_merge_kernel(const float* ws, __nv_bfloat16* out, long long ldo, int M, int N, int split,
                                                               const Epi epi) {
  const long long n2 = (long long)M * N / 2;
  for (long long f = blockIdx.x * (long long)blockDim.x + threadIdx.x; f < n2; f += (long long)gridDim.x * blockDim.x) {
    const long long e = f * 2;
    const int r = (int)(e / N), c = (int)(e % N);
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < split; ++s) {
      const float2 v = *reinterpret_cast<const float2*>(ws + (long long)s * M * N + e);
      a0 += v.x;
      a1 += v.y;
    }
    float o0, o1;
    epi.pair(a0, a1, r, c, o0, o1);
    *reinterpret_cast<__nv_bfloat162*>(out + (long long)r * ldo + c) = __floats2bfloat162_rn(o0, o1);
  }
}

// ------------------------------------------------------------------------------------------ owner side of HK_PUSH
// the owner adds its own rows (written by its GEMM to `own` [Mloc, N]) and every peer's pushed rows
// (recv[par][slot] [Mloc, N]) per GEMM tile as soon as that tile's flags arrive; sum in rank order.
template <int BM, int BN>
__global__ void __launch_bounds__(256) ak_rs_add_kernel(const __nv_bfloat16* own, const __nv_bfloat16* recv, __nv_bfloat16* out,
                                                         const int* flags, const int* epoch, int* err, int Mloc, int N, int rank,
                                                         int world, long long limit, const int* own_prog) {
  __shared__ int ok;
  const int ep = *epoch, par = ep & 1;
  const int tpb = Mloc / BM, tn = (N + BN - 1) / BN, ntiles = tpb * tn;
  for (int t = blockIdx.x; t < ntiles; t += gridDim.x) {
    const int lm = t / tn, pn = t % tn;
    if (threadIdx.x == 0) {
      bool good = true;
      for (int s = 0; s < world - 1; ++s) good &= ak::spin_ge(flags + s * ntiles + lm * tn + pn, ep, err, limit);
      if (own_prog) good &= ak::spin_ge(own_prog + (rank * tpb + lm) * tn + pn, ep, err, limit);
      ok = good;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < BM * BN / 8; i += blockDim.x) {
      const int rr = i / (BN / 8), cc = (i % (BN / 8)) * 8;
      const int c = pn * BN + cc;
      if (c >= N) continue;
      const long long lo = (long long)(lm * BM + rr) * N + c;
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int r = 0; r < world; ++r) {
        uint4 v;
        if (r == rank) v = ak::ld_cg_v4(own + lo);
        else v = ak::ld_cg_v4(recv + ((long long)par * (world - 1) + (r - (r > rank ? 1 : 0))) * (long long)Mloc * N + lo);
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
        for (int e = 0; e < 8; ++e) acc[e] += __bfloat162float(b[e]);
      }
      uint4 o;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
      for (int e = 0; e < 8; ++e) ob[e] = __float2bfloat16_rn(acc[e]);
      *reinterpret_cast<uint4*>(out + lo) = o;
    }
    __syncthreads();
  }
}

// a waiting copy driven by HK_PROG flags (the consumer side of count_progress: a copy of each finished tile)
template <int BM, int BN>
__global__ void __launch_bounds__(256) ak_prog_copy_kernel(const __nv_bfloat16* src, __nv_bfloat16* dst, const int* prog, const int* epoch,
                                                            int* err, int M, int N, long long limit) {
  __shared__ int ok;
  const int ep = *epoch;
  const int tm = M / BM, tn = (N + BN - 1) / BN;
  for (int t = blockIdx.x; t < tm * tn; t += gridDim.x) {
    const int pm = t / tn, pn = t % tn;
    if (threadIdx.x == 0) ok = ak::spin_ge(prog + pm * tn + pn, ep, err, limit);
    __syncthreads();
    for (int i = threadIdx.x; i < BM * BN / 8; i += blockDim.x) {
      const int rr = i / (BN / 8), cc = (i % (BN / 8)) * 8;
      const int c = pn * BN + cc;
      if (c >= N) continue;
      const long long lo = (long long)(pm * BM + rr) * N + c;
      ak::st_v4(dst + lo, ak::ld_cg_v4(src + lo));
    }
    __syncthreads();
  }
}

// host: Params for A [M,K] row-major (lda = K), B [K,N] row-major (ldb = N)
template <class C, class Epi>
inline Params<C, Epi> make_params(const void* A, const void* A_peer, const void* B, int M, int N, int K, void* out, long long ldo, const Epi& epi) {
  using Mainloop = typename C::Mainloop;
  Params<C, Epi> p{};
  auto sA = cutlass::make_cute_packed_stride(typename C::StrideA{}, make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename C::StrideB{}, make_shape(N, K, 1));
  typename Mainloop::Arguments a{reinterpret_cast<const cutlass::bfloat16_t*>(A), sA, reinterpret_cast<const cutlass::bfloat16_t*>(B), sB};
  p.ml = Mainloop::to_underlying_arguments(make_shape(M, N, K, 1), a, nullptr);
  if (A_peer) {
    typename Mainloop::Arguments a2{reinterpret_cast<const cutlass::bfloat16_t*>(A_peer), sA, reinterpret_cast<const cutlass::bfloat16_t*>(B), sB};
    p.ml_peer = Mainloop::to_underlying_arguments(make_shape(M, N, K, 1), a2, nullptr);
  } else {
    p.ml_peer = p.ml;
  }
  p.M = M; p.N = N; p.K = K;
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.ldo = ldo;
  ak::make_tmap_2d(&p.tmap_out, out, M, N, (uint64_t)ldo * 2, get<0>(typename C::TileShape{}), C::EPI_N, 0);
  p.epi = epi;
  p.gm = 8; p.rot = 0;
  p.split = 1; p.ws = nullptr;
  p.limit = 20000000;
  return p;
}

// host: DUAL params -- A [M,K], B1 and B2 [K,N] row-major (N = output width)
template <class C, class Epi>
inline Params<C, Epi> make_params_dual(const void* A, const void* B1, const void* B2, int M, int N, int K, const Epi& epi) {
  using Mainloop = typename C::Mainloop;
  Params<C, Epi> p{};
  auto sA = cutlass::make_cute_packed_stride(typename C::StrideA{}, make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename C::StrideB{}, make_shape(N, K, 1));
  typename Mainloop::Arguments a{reinterpret_cast<const cutlass::bfloat16_t*>(A), sA, reinterpret_cast<const cutlass::bfloat16_t*>(B1), sB,
                                 reinterpret_cast<const cutlass::bfloat16_t*>(B2)};
  p.ml = Mainloop::to_underlying_arguments(make_shape(M, N, K, 1), a, nullptr);
  p.ml_peer = p.ml;
  p.M = M; p.N = N; p.K = K;
  p.epi = epi;
  p.gm = 8; p.rot = 0;
  p.split = 1; p.ws = nullptr;
  p.limit = 20000000;
  return p;
}

template <class C, class Epi, int HOOKS>
inline int launch(const Params<C, Epi>& p, int grid, cudaStream_t st) {
  auto k = ak_gemm_kernel<C, Epi, HOOKS>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    init = true;
  }
  if constexpr (C::kClusterM > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((grid / C::kClusterM) * C::kClusterM, 1, 1);
    cfg.blockDim = dim3(C::kThreads, 1, 1);
    cfg.dynamicSmemBytes = C::kSmem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = C::kClusterM;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return (int)cudaLaunchKernelEx(&cfg, k, p);
  } else {
    k<<<grid, C::kThreads, C::kSmem, st>>>(p);
  }
  return (int)cudaGetLastError();
}

}  // namespace akg
