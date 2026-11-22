// T1's GEMM collective, extracted from the GEMM / dual-B skeletons. The kernel scheduler, state fields,
// epilogue and communication stay in KProg; CUTLASS supplies the TMA layouts, pipeline and WGMMA collective.
#pragma once
#include "ak_rt.cuh"
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/dispatch_policy.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <cutlass/util/packed_stride.hpp>

namespace ak {
using namespace cute;

// The parameter ABI contains only CUDA's two tensor maps. For these unbatched matrix layouts, CuTe's
// coordinate transforms are static types; no compiler-specific Copy_Atom object crosses the host/device ABI.
struct alignas(64) TmaPair { CUtensorMap a, b; };
static_assert(sizeof(TmaPair) == 256);

template <class Base>
struct TmaMainloop : Base {
  using Params = TmaPair;
  using Pipeline = typename Base::MainloopPipeline;
  using State = typename Base::PipelineState;
  using TensorStorage = typename Base::TensorStorage;
  using TMA_A = typename Base::Params::TMA_A;
  using TMA_B = typename Base::Params::TMA_B;
  static_assert(is_static<decltype(TMA_A{}.aux_params_.g_stride_)>::value);
  static_assert(is_static<decltype(TMA_B{}.aux_params_.g_stride_)>::value);

  template <class Shape>
  CUTLASS_DEVICE auto load_init(Shape const& shape, Params const&) const {
    return Base::load_init(shape, typename Base::Params{});
  }

  template <class Inputs, class Block, class KIterator>
  CUTLASS_DEVICE void load(Params const& p, Pipeline pipeline, State state, Inputs const& in,
                           Block const& block, KIterator k_iter, int count, TensorStorage& storage) {
    if (cute::elect_one_sync()) {
      TMA_A a;
      TMA_B b;
      auto sA = make_tensor(make_smem_ptr(storage.smem_A.data()), typename Base::SmemLayoutA{});
      auto sB = make_tensor(make_smem_ptr(storage.smem_B.data()), typename Base::SmemLayoutB{});
      auto [m, n, k, l] = block;
      auto gA = get<0>(in)(_, _, m, _, l);
      auto gB = get<1>(in)(_, _, n, _, l);
      auto a_slice = a.get_slice(0);
      auto b_slice = b.get_slice(0);
      auto ag = a_slice.partition_S(gA);
      auto as = a_slice.partition_D(sA);
      auto bg = b_slice.partition_S(gB);
      auto bs = b_slice.partition_D(sB);
      for (; count > 0; --count, ++k_iter, ++state) {
        pipeline.producer_acquire(state);
        auto* bar = pipeline.producer_get_barrier(state);
        copy(a.with(&p.a, *bar, 0), ag(_, _, _, *k_iter), as(_, _, _, state.index()));
        copy(b.with(&p.b, *bar, 0), bg(_, _, _, *k_iter), bs(_, _, _, state.index()));
      }
    }
  }

  template <class Acc>
  CUTLASS_DEVICE void mma(Pipeline pipeline, State state, Acc& acc, int count, int tid,
                          TensorStorage& storage, Params const&) {
    Base::mma(pipeline, state, acc, count, tid, storage, typename Base::Params{});
  }
};

template <int BM, int BN, int BK, int STAGES, bool B_KMAJOR>
struct TmaCfg {
  using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
  using ClusterShape = Shape<_1, _1, _1>;
  using LayoutB = cute::conditional_t<B_KMAJOR, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  using Base = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
      cutlass::bfloat16_t, cutlass::layout::RowMajor, 8, cutlass::bfloat16_t, LayoutB, 8, float,
      TileShape, ClusterShape, cutlass::gemm::collective::StageCount<STAGES>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
  using Mainloop = TmaMainloop<Base>;
  using Pipeline = typename Base::MainloopPipeline;
  using State = typename Base::PipelineState;
  using TiledMma = typename Base::TiledMma;
  using SharedStorage = typename Base::SharedStorage;
  static_assert(size(TiledMma{}) == 256);
  static_assert(sizeof(SharedStorage) == ((2 * (BM + BN) * BK * STAGES + 16 * STAGES + 127) / 128) * 128);

  static int make_params(TmaPair& out, const void* a, const void* b, int M, int N, int K) {
    if (((uintptr_t)a | (uintptr_t)b) & 15u) return (int)cudaErrorInvalidValue;
    auto shape = make_shape(M, N, K, 1);
    auto sa = cutlass::make_cute_packed_stride(typename Base::StrideA{}, make_shape(M, K, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Base::StrideB{}, make_shape(N, K, 1));
    typename Base::Arguments args{reinterpret_cast<const cutlass::bfloat16_t*>(a), sa,
                                 reinterpret_cast<const cutlass::bfloat16_t*>(b), sb};
    if (!Base::can_implement(shape, args)) return (int)cudaErrorInvalidValue;
    auto p = Base::to_underlying_arguments(shape, args, nullptr);
    out.a = *p.tma_load_a.get_tma_descriptor();
    out.b = *p.tma_load_b.get_tma_descriptor();
    return 0;
  }
};
}  // namespace ak
