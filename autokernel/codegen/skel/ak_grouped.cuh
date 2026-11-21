// AutoKernel grouped (MoE expert) GEMM skeleton for sm90.
// The kernel graph is a batched contraction with the expert axis as the batch axis and a ragged row axis (rows of
// one expert = the (token, slot) pairs routed to it).  The rows are scattered once into an expert-sorted buffer whose
// groups start on tile boundaries (host side: skeletons/grouped.grouping); the group table is in global memory.
//   MODE_ROWS  out-rows ragged (forward X We, input gradient dY We^T): A = sorted rows [rows_max, K] (2-D TMA,
//              batch 0), B = the weights [G, K, N] or [G, N, K] (3-D TMA, batch = the tile's group).  Persistent
//              CTAs walk (row tile, column tile); a tile of padding rows is skipped by producer and consumers alike;
//              the epilogue stores each valid row straight to its (token, slot) pair row (inverse permutation).
//   MODE_DW    contraction ragged (weight gradient X_g^T dY_g): A = sorted X rows read M-major ([K = rows, M]),
//              B = sorted dY rows [K = rows, N]; work unit (group, M tile, N tile) loops K over the group's rows only;
//              an empty group writes zeros.
// Mainloop: CUTLASS's sm90 TMA warp-specialized cooperative collective (BSD-3-Clause, NVIDIA) with the load split so
// that A and B use different batch coordinates; consumer MMA identical to the base collective.
#pragma once
#include <algorithm>

#include "ak_gemm_sm90.cuh"

namespace akg {
using namespace cute;

enum : int { MODE_ROWS = 0, MODE_DW = 1 };

template <class Base>
struct GroupedMainloop {
  using TileShape = typename Base::TileShape;
  using DispatchPolicy = typename Base::DispatchPolicy;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  using TiledMma = typename Base::TiledMma;
  using ElementA = typename Base::ElementA;
  using ElementB = typename Base::ElementB;
  using StrideA = typename Base::StrideA;
  using StrideB = typename Base::StrideB;
  using GmemTiledCopyA = typename Base::GmemTiledCopyA;
  using GmemTiledCopyB = typename Base::GmemTiledCopyB;
  using SmemLayoutA = typename Base::SmemLayoutA;
  using SmemLayoutB = typename Base::SmemLayoutB;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using PipelineState = typename Base::PipelineState;
  using TensorStorage = typename Base::TensorStorage;
  using PipelineStorage = typename Base::PipelineStorage;
  using InternalElementA = typename Base::InternalElementA;
  using InternalElementB = typename Base::InternalElementB;
  static constexpr int K_PIPE_MMAS = 1;
  static_assert(cute::size(ClusterShape{}) == 1, "grouped mainloop: cluster size 1");

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
  };

  struct Params {
    using TMA_A = decltype(make_tma_copy_A_sm90(GmemTiledCopyA{},
        make_tensor(static_cast<InternalElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutA{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{}));
    using TMA_B = decltype(make_tma_copy_B_sm90(GmemTiledCopyB{},
        make_tensor(static_cast<InternalElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        SmemLayoutB{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{}));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = Base::TmaTransactionBytes;
  };

  // problem (M, N, K, L): A is one [M, K] matrix (batch 1); B holds L batches of [N, K]
  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void*) {
    auto [M, N, K, L] = problem_shape;
    auto ptr_A = reinterpret_cast<InternalElementA const*>(args.ptr_A);
    auto ptr_B = reinterpret_cast<InternalElementB const*>(args.ptr_B);
    Tensor tensor_a = make_tensor(ptr_A, make_layout(make_shape(M, K, 1), args.dA));
    Tensor tensor_b = make_tensor(ptr_B, make_layout(make_shape(N, K, L), args.dB));
    Params p;
    p.tma_load_a = make_tma_copy_A_sm90(GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{});
    p.tma_load_b = make_tma_copy_B_sm90(GmemTiledCopyB{}, tensor_b, SmemLayoutB{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{});
    p.tma_transaction_bytes = Base::TmaTransactionBytes;
    return p;
  }

  CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& p) {
    cute::prefetch_tma_descriptor(p.tma_load_a.get_tma_descriptor());
    cute::prefetch_tma_descriptor(p.tma_load_b.get_tma_descriptor());
  }

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& p) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    Tensor mA = p.tma_load_a.get_tma_tensor(make_shape(M, K, 1));
    Tensor mB = p.tma_load_b.get_tma_tensor(make_shape(N, K, L));
    Tensor gA = local_tile(mA, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});        // (BM, BK, m, k, 1)
    Tensor gB = local_tile(mB, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});        // (BN, BK, n, k, l)
    return cute::make_tuple(gA, gB);
  }

  // blk_coord = (m tile, n tile, -, B batch); A is always batch 0
  template <class TensorA, class TensorB, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& p, MainloopPipeline pipeline, PipelineState smem_pipe_write,
                           cute::tuple<TensorA, TensorB> const& in, BlockCoord const& blk_coord, KTileIterator k_tile_iter,
                           int k_tile_count, int thread_idx, uint32_t block_rank_in_cluster, TensorStorage& shared_tensors) {
    if (cute::elect_one_sync()) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
      Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
      auto block_tma_a = p.tma_load_a.get_slice(0);
      auto block_tma_b = p.tma_load_b.get_slice(0);
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor gA = get<0>(in)(_, _, m_coord, _, 0);
      Tensor gB = get<1>(in)(_, _, n_coord, _, l_coord);
      Tensor tAgA = block_tma_a.partition_S(gA);
      Tensor tAsA = block_tma_a.partition_D(sA);
      Tensor tBgB = block_tma_b.partition_S(gB);
      Tensor tBsB = block_tma_b.partition_D(sB);
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        pipeline.producer_acquire(smem_pipe_write);
        using BarrierType = typename MainloopPipeline::ProducerBarrierType;
        BarrierType* bar = pipeline.producer_get_barrier(smem_pipe_write);
        const int s = smem_pipe_write.index();
        copy(p.tma_load_a.with(*bar, 0), tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, s));
        copy(p.tma_load_b.with(*bar, 0), tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, s));
        ++k_tile_iter;
        ++smem_pipe_write;
      }
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    if (cute::elect_one_sync()) pipeline.producer_tail(smem_pipe_write);
  }

  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC& accum, int k_tile_count, int thread_idx,
                          TensorStorage& shared_tensors, Params const&) {
    Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.data()), SmemLayoutB{});
    constexpr int MmaWarpGroups = size(TiledMma{}) / cutlass::NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout = make_layout(Int<MmaWarpGroups>{}, Int<cutlass::NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
    TiledMma tiled_mma;
    auto thread_mma = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCsA = thread_mma.partition_A(sA);
    Tensor tCsB = thread_mma.partition_B(sB);
    Tensor tCrA = thread_mma.make_fragment_A(tCsA);
    Tensor tCrB = thread_mma.make_fragment_B(tCsB);
    PipelineState smem_pipe_release = smem_pipe_read;
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    warpgroup_fence_operand(accum);
    {
      auto tok = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, tok);
      int read_stage = smem_pipe_read.index();
      warpgroup_arrive();
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < size<2>(tCrA); ++k_block) {
        cute::gemm(tiled_mma, tCrA(_, _, k_block, read_stage), tCrB(_, _, k_block, read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
      }
      warpgroup_commit_batch();
      ++smem_pipe_read;
    }
    tiled_mma.accumulate_ = GMMA::ScaleOut::One;
    warpgroup_fence_operand(accum);
    k_tile_count -= 1;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      auto tok = pipeline.consumer_try_wait(smem_pipe_read);
      pipeline.consumer_wait(smem_pipe_read, tok);
      int read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      warpgroup_arrive();
      cute::gemm(tiled_mma, tCrA(_, _, _, read_stage), tCrB(_, _, _, read_stage), accum);
      warpgroup_commit_batch();
      warpgroup_wait<K_PIPE_MMAS>();
      warpgroup_fence_operand(accum);
      pipeline.consumer_release(smem_pipe_release);
      ++smem_pipe_read;
      ++smem_pipe_release;
    }
    warpgroup_fence_operand(accum);
  }

  CUTLASS_DEVICE void mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release, int k_tile_count) {
    k_tile_count -= 1;
    smem_pipe_release.advance(k_tile_count);
    warpgroup_wait<0>();
    pipeline.consumer_release(smem_pipe_release);
    ++smem_pipe_release;
  }
};

template <int BM, int BN, int BK, int STAGES, bool A_MMAJOR, bool B_KMAJOR>
struct GCfg {
  using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
  using ClusterShape = Shape<_1, _1, _1>;
  // A [M, K]: K contiguous (RowMajor) or M contiguous (ColumnMajor, the weight gradient's X^T)
  using LayoutA = cute::conditional_t<A_MMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  // B [K, N]: N contiguous (RowMajor) or stored [N, K] (ColumnMajor = K-major)
  using LayoutB = cute::conditional_t<B_KMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using Base = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, cutlass::bfloat16_t, LayoutA, 8, cutlass::bfloat16_t, LayoutB, 8, float,
      TileShape, ClusterShape, cutlass::gemm::collective::StageCount<STAGES>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
  using Mainloop = GroupedMainloop<Base>;
  using Pipeline = typename Base::MainloopPipeline;
  using PipeState = typename Base::PipelineState;
  using TiledMma = typename Base::TiledMma;
  using StrideA = typename Base::StrideA;
  using StrideB = typename Base::StrideB;
  struct SharedStorage {
    typename Base::TensorStorage tensors;
    alignas(16) typename Base::PipelineStorage pipeline;
  };
  static constexpr int kThreads = 384;
  static constexpr int kSmem = sizeof(SharedStorage);
};

constexpr int GMAX = 512;                 // groups held in shared memory

template <class C, class Epi>
struct GParams {
  typename C::Mainloop::Params ml;
  int M, N, K, L;                         // MODE_ROWS: M = sorted rows, L = groups; MODE_DW: M x N per group, K = sorted rows
  int G;                                  // groups
  const int* ends;                        // [G] cumulative padded group ends (multiples of the alignment)
  const int* cnt;                         // [G] real rows per group
  const int* inv;                         // MODE_ROWS: [M] pair row of each sorted row (-1: padding)
  __nv_bfloat16* out;
  long long ldo;                          // output row stride
  long long bstride;                      // MODE_DW: output stride between groups
  Epi epi;
};

template <class C, class Epi, int MODE>
__global__ void __launch_bounds__(384, 1) ak_grouped_kernel(const __grid_constant__ GParams<C, Epi> p) {
  using Mainloop = typename C::Mainloop;
  using Pipeline = typename C::Pipeline;
  extern __shared__ char smem_raw[];
  __shared__ int s_end[GMAX], s_cnt[GMAX];
  auto& ss = *reinterpret_cast<typename C::SharedStorage*>(smem_raw);
  const int wg = cutlass::canonical_warp_group_idx();
  const int warp_in_wg = (threadIdx.x / 32) % 4;
  const int lane = threadIdx.x % 32;
  if (threadIdx.x == 0) Mainloop::prefetch_tma_descriptors(p.ml);
  for (int i = threadIdx.x; i < p.G; i += blockDim.x) {
    s_end[i] = p.ends[i];
    s_cnt[i] = p.cnt[i];
  }
  typename Pipeline::Params pp;
  if (wg == 0) pp.role = Pipeline::ThreadCategory::Producer;
  else pp.role = Pipeline::ThreadCategory::Consumer;
  pp.is_leader = (threadIdx.x % 128) == 0;
  pp.num_consumers = 256;
  pp.transaction_bytes = p.ml.tma_transaction_bytes;
  Pipeline pipeline(ss.pipeline, pp, typename C::ClusterShape{});
  __syncthreads();

  constexpr int BM = get<0>(typename C::TileShape{});
  constexpr int BN = get<1>(typename C::TileShape{});
  constexpr int BK = get<2>(typename C::TileShape{});
  Mainloop mainloop;
  auto shape_mnkl = make_shape(p.M, p.N, p.K, p.L);
  const int tm = (p.M + BM - 1) / BM;
  const int tn = (p.N + BN - 1) / BN;
  const int units = MODE == MODE_ROWS ? tm * tn : p.G * tm * tn;
  const int G = p.G;

  // the work of unit u: MODE_ROWS -> (row tile pm, column tile pn, group g; valid = the tile holds real rows);
  // MODE_DW -> (group g, pm, pn, first K tile kb, K tiles kc)
  auto unit = [&](int u, int& pm, int& pn, int& g, int& kb, int& kc) -> bool {
    if (MODE == MODE_ROWS) {
      pm = u / tn;
      pn = u % tn;
      const int r0 = pm * BM;
      int lo = 0, hi = G;                                 // first group whose end is past r0
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (s_end[mid] <= r0) lo = mid + 1;
        else hi = mid;
      }
      g = lo;
      if (g >= G) return false;
      const int start = g ? s_end[g - 1] : 0;
      kb = 0;
      kc = (p.K + BK - 1) / BK;
      return r0 < start + s_cnt[g];
    } else {
      g = u / (tm * tn);
      const int t = u % (tm * tn);
      pm = t / tn;
      pn = t % tn;
      const int start = g ? s_end[g - 1] : 0;
      kb = start / BK;
      kc = (s_end[g] - start) / BK;
      return true;
    }
  };

  if (wg == 0) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (warp_in_wg == 0) {
      auto in = mainloop.load_init(shape_mnkl, p.ml);
      auto state = cutlass::make_producer_start_state<Pipeline>();
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        int pm, pn, g, kb, kc;
        if (!unit(u, pm, pn, g, kb, kc) || kc == 0) continue;
        auto k_iter = cute::make_coord_iterator(idx2crd(kb, shape<3>(get<0>(in))), shape<3>(get<0>(in)));
        auto blk = make_coord(pm, pn, _, MODE == MODE_ROWS ? g : 0);
        mainloop.load(p.ml, pipeline, state, in, blk, k_iter, kc, lane, 0, ss.tensors);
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
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      int pm, pn, g, kb, kc;
      if (!unit(u, pm, pn, g, kb, kc)) continue;
      auto acc = partition_fragment_C(tiled_mma, take<0, 2>(typename C::TileShape{}));
      if (kc > 0) {
        mainloop.mma(pipeline, state, acc, kc, mma_tid, ss.tensors, p.ml);
        mainloop.mma_tail(pipeline, state, kc);
        state.advance(kc);
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); ++i) acc(i) = 0.0f;  // an expert without rows: zero weight gradient
      }
      if constexpr (MODE == MODE_ROWS) {
        const int start = g ? s_end[g - 1] : 0;
        const int rend = start + s_cnt[g];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); i += 2) {
          const int q = pm * BM + get<0>(tCcD(i)), c = pn * BN + get<1>(tCcD(i));
          if (q < rend && c + 1 < p.N + 1) {
            const int r = p.inv[q];                         // the (token, slot) pair row
            float o0, o1;
            p.epi.pair(acc(i), acc(i + 1), r, c, o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(p.out + (long long)r * p.ldo + c) = __floats2bfloat162_rn(o0, o1);
          }
        }
      } else {
        __nv_bfloat16* og = p.out + (long long)g * p.bstride;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); i += 2) {
          const int r = pm * BM + get<0>(tCcD(i)), c = pn * BN + get<1>(tCcD(i));
          if (r < p.M && c + 1 < p.N + 1) {
            float o0, o1;
            p.epi.pair(acc(i), acc(i + 1), r, c, o0, o1);
            *reinterpret_cast<__nv_bfloat162*>(og + (long long)r * p.ldo + c) = __floats2bfloat162_rn(o0, o1);
          }
        }
      }
    }
  }
}

// host: MODE_ROWS -- A = sorted rows [M, K] row-major, B = L groups of [K, N] (N-contiguous) or [N, K] (K-contiguous);
//       MODE_DW   -- A = sorted X rows [K, M] read M-major, B = sorted dY rows [K, N]; L = 1
template <class C, class Epi>
inline GParams<C, Epi> make_gparams(const void* A, const void* B, int M, int N, int K, int L, void* out, long long ldo, const Epi& epi) {
  using Mainloop = typename C::Mainloop;
  GParams<C, Epi> p{};
  auto sA = cutlass::make_cute_packed_stride(typename C::StrideA{}, make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(typename C::StrideB{}, make_shape(N, K, L));
  typename Mainloop::Arguments a{reinterpret_cast<const cutlass::bfloat16_t*>(A), sA, reinterpret_cast<const cutlass::bfloat16_t*>(B), sB};
  p.ml = Mainloop::to_underlying_arguments(make_shape(M, N, K, L), a, nullptr);
  p.M = M; p.N = N; p.K = K; p.L = L;
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.ldo = ldo;
  p.epi = epi;
  return p;
}

template <class C, class Epi, int MODE>
inline int launch_grouped(const GParams<C, Epi>& p, int grid, cudaStream_t st) {
  auto k = ak_grouped_kernel<C, Epi, MODE>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    init = true;
  }
  k<<<grid, C::kThreads, C::kSmem, st>>>(p);
  return (int)cudaGetLastError();
}

#ifdef AK_GROUPED_GATHER_RT
// the operand scatter of a grouped task in one pass: out[r] = X[src[r]] (16-byte vectors), zero where src[r] < 0
// (padding rows: the weight gradient contracts over them)
__global__ void __launch_bounds__(256) ak_gather_rows_kernel(const uint4* __restrict__ X, long long ldx8, const long long* __restrict__ src,
                                                            uint4* __restrict__ out, long long rows, int k8) {
  const long long n = rows * k8;
  for (long long f = blockIdx.x * 256LL + threadIdx.x; f < n; f += (long long)gridDim.x * 256) {
    const long long r = f / k8;
    const long long s = __ldg(src + r);
    out[f] = s >= 0 ? __ldg(X + s * ldx8 + (f - r * k8)) : make_uint4(0u, 0u, 0u, 0u);
  }
}

inline int gather_rows(const void* X, long long ldx, const long long* src, void* out, long long rows, int K, int sms, cudaStream_t st) {
  if (K % 8 || ldx % 8) return -3;
  const long long n = rows * (K / 8);
  const long long grid = std::min<long long>((n + 255) / 256, (long long)sms * 8);
  ak_gather_rows_kernel<<<(int)std::max<long long>(grid, 1), 256, 0, st>>>(reinterpret_cast<const uint4*>(X), ldx / 8, src,
                                                                          reinterpret_cast<uint4*>(out), rows, K / 8);
  return (int)cudaGetLastError();
}
#endif

}  // namespace akg
