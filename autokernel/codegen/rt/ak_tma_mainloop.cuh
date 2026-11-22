// T1's GEMM collective, extracted from the GEMM / dual-B skeletons. The kernel scheduler, state fields,
// epilogue and communication stay in KProg; CUTLASS supplies the TMA layouts, pipeline and WGMMA collective.
#pragma once
#include "ak_rt.cuh"
#include "ak_dualb_mainloop.cuh"
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace ak {
using namespace cute;

// The parameter ABI contains only CUDA's tensor maps. For these unbatched matrix layouts, CuTe's
// coordinate transforms are static types; no compiler-specific Copy_Atom object crosses the host/device ABI.
struct alignas(64) TmaPair { CUtensorMap a, b; };
struct alignas(64) TmaTriple { CUtensorMap a, b, b2; };
static_assert(sizeof(TmaPair) == 256);
static_assert(sizeof(TmaTriple) == 384);

struct PeerRows {
  const void* const* bases;
  long long rows;
  long long stride;
};

template <class Base, bool Dual = false, int ClusterM = 1>
struct TmaMainloop : Base {
  using Producer = cute::conditional_t<Dual, akg::DualBMainloop<Base>, Base>;
  using Params = cute::conditional_t<Dual, TmaTriple, TmaPair>;
  using Pipeline = typename Base::MainloopPipeline;
  using State = typename Base::PipelineState;
  using TensorStorage = typename Base::TensorStorage;
  using TMA_A = typename Producer::Params::TMA_A;
  using TMA_B = typename Producer::Params::TMA_B;
  static_assert(!Dual || ClusterM == 1);
  static_assert(is_static<decltype(TMA_A{}.aux_params_.g_stride_)>::value);
  static_assert(is_static<decltype(TMA_B{}.aux_params_.g_stride_)>::value);

  template <class Shape>
  CUTLASS_DEVICE auto load_init(Shape const& shape, Params const&) const {
    return Producer{}.load_init(shape, typename Producer::Params{});
  }

  template <bool PeerA = false, class Inputs, class Block, class KIterator>
  CUTLASS_DEVICE void load(Params const& p, Pipeline pipeline, State state, Inputs const& in,
                           Block const& block, KIterator k_iter, int count, TensorStorage& storage,
                           uint32_t cluster_rank = 0, PeerRows peer = {}, long long k_start = 0) {
    const bool issue = PeerA ? threadIdx.x == 0 : bool(cute::elect_one_sync());
    if (PeerA || issue) {
      TMA_A a;
      TMA_B b;
      auto sA = make_tensor(make_smem_ptr(storage.smem_A.data()), typename Base::SmemLayoutA{});
      auto sB = make_tensor(make_smem_ptr(storage.smem_B.data()), typename Base::SmemLayoutB{});
      auto [m, n, k, l] = block;
      auto gA = get<0>(in)(_, _, m, _, l);
      auto gB = get<1>(in)(_, _, n, _, l);
      auto a_slice = a.get_slice(0);
      auto b_slice = b.get_slice(cluster_rank);
      constexpr uint16_t b_mask = ClusterM > 1 ? (1u << ClusterM) - 1u : 0u;
      auto ag = a_slice.partition_S(gA);
      auto as = a_slice.partition_D(sA);
      auto bg = b_slice.partition_S(gB);
      constexpr int rows = size<0>(typename Base::SmemLayoutA{});
      constexpr int cols = size<1>(typename Base::SmemLayoutA{});
      for (; count > 0; --count, ++k_iter, ++state, k_start += cols) {
        if (issue) pipeline.producer_acquire(state);
        const int slot = state.index();
        if constexpr (PeerA) {
          // Reuse the WGMMA A layout. B is the transaction that releases this slot after A is ready.
          __syncwarp();
          for (int v = threadIdx.x; v < rows * (cols / 8); v += 32) {
            const int r = v / (cols / 8), c = (v % (cols / 8)) * 8;
            const long long gr = (long long)m * rows + r;
            auto* src = static_cast<const cute::bfloat16_t*>(peer.bases[gr / peer.rows]);
            ak::cp_async_16(&sA(r, c, slot), src + (gr % peer.rows) * peer.stride + k_start + c);
          }
          ak::cp_async_commit();
          ak::cp_async_wait_all();
          ak::fence_proxy_async_smem();
          __syncwarp();
        }
        if (!issue) continue;
        auto* bar = pipeline.producer_get_barrier(state);
        if constexpr (!PeerA) copy(a.with(&p.a, *bar, 0), ag(_, _, _, *k_iter), as(_, _, _, slot));
        if constexpr (Dual) {
          using Half = typename Producer::SmemLayoutBHalf;
          constexpr int stage_elems = cosize(typename Base::SmemLayoutB{}) / Base::DispatchPolicy::Stages;
          auto* dst = storage.smem_B.data() + slot * stage_elems;
          auto sb0 = make_tensor(make_smem_ptr(dst), Half{});
          auto sb1 = make_tensor(make_smem_ptr(dst + cosize(Half{})), Half{});
          auto bg2 = b_slice.partition_S(get<2>(in)(_, _, n, _, l));
          copy(b.with(&p.b, *bar, 0), bg(_, _, _, *k_iter), b_slice.partition_D(sb0));
          copy(b.with(&p.b2, *bar, 0), bg2(_, _, _, *k_iter), b_slice.partition_D(sb1));
        } else {
          auto bs = b_slice.partition_D(sB);
          copy(b.with(&p.b, *bar, b_mask), bg(_, _, _, *k_iter), bs(_, _, _, slot));
        }
      }
    }
  }

  template <class Acc>
  CUTLASS_DEVICE void mma(Pipeline pipeline, State state, Acc& acc, int count, int tid,
                          TensorStorage& storage, Params const&) {
    Base::mma(pipeline, state, acc, count, tid, storage, typename Base::Params{});
  }
};

template <int BM, int BN, int BK, int STAGES, bool B_KMAJOR, bool Dual = false, int ClusterM = 1,
          bool A_MMAJOR = false, int ConsumerWgs = 2>
struct TmaCfg {
  using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
  using ClusterShape = Shape<Int<ClusterM>, _1, _1>;
  using LayoutA = cute::conditional_t<A_MMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using LayoutB = cute::conditional_t<B_KMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using Schedule = cute::conditional_t<ConsumerWgs == 2, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                                       cutlass::gemm::KernelTmaWarpSpecialized>;
  using Base = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
      cutlass::bfloat16_t, LayoutA, 8, cutlass::bfloat16_t, LayoutB, 8, float,
      TileShape, ClusterShape, cutlass::gemm::collective::StageCount<STAGES>, Schedule>::CollectiveOp;
  using Mainloop = TmaMainloop<Base, Dual, ClusterM>;
  using Params = typename Mainloop::Params;
  using Pipeline = typename Base::MainloopPipeline;
  using State = typename Base::PipelineState;
  using TiledMma = typename Base::TiledMma;
  using SharedStorage = typename Base::SharedStorage;
  static_assert(size(TiledMma{}) == 128 * ConsumerWgs);
  static_assert(sizeof(SharedStorage) == ((2 * (BM + BN) * BK * STAGES + 16 * STAGES + 127) / 128) * 128);

  CUTLASS_DEVICE static void invalidate(typename Pipeline::SharedStorage& pipe) {
    for (int s = 0; s < STAGES; ++s) {
      ak::mbar_inval(reinterpret_cast<uint64_t*>(&pipe.full_barrier_[s]));
      ak::mbar_inval(reinterpret_cast<uint64_t*>(&pipe.empty_barrier_[s]));
    }
  }

  static int make_params(Params& out, const void* a, const void* b, int M, int N, int K, const void* b2 = nullptr) {
    if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)b2) & 15u) return (int)cudaErrorInvalidValue;
    auto shape = make_shape(M, N, K, 1);
    auto sa = cutlass::make_cute_packed_stride(typename Base::StrideA{}, make_shape(M, K, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Base::StrideB{}, make_shape(N, K, 1));
    typename Base::Arguments args{reinterpret_cast<const cutlass::bfloat16_t*>(a), sa,
                                 reinterpret_cast<const cutlass::bfloat16_t*>(b), sb};
    if (!Base::can_implement(shape, args)) return (int)cudaErrorInvalidValue;
    if constexpr (Dual) {
      using Producer = typename Mainloop::Producer;
      typename Producer::Arguments dual{args.ptr_A, sa, args.ptr_B, sb,
                                       reinterpret_cast<const cutlass::bfloat16_t*>(b2)};
      auto p = Producer::to_underlying_arguments(shape, dual, nullptr);
      out.a = *p.tma_load_a.get_tma_descriptor();
      out.b = *p.tma_load_b.get_tma_descriptor();
      out.b2 = *p.tma_load_b2.get_tma_descriptor();
    } else {
      auto p = Base::to_underlying_arguments(shape, args, nullptr);
      out.a = *p.tma_load_a.get_tma_descriptor();
      out.b = *p.tma_load_b.get_tma_descriptor();
    }
    return 0;
  }
};
}  // namespace ak
