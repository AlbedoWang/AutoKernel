#pragma once

#include "ak_rt.cuh"
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>

namespace ak {
using namespace cute;

template <int M, int K, int D, int N, int Wgs, int Depth = 0>
struct OnlineSoftmaxTile {
  using Element = cute::bfloat16_t;
  using ScoreShape = Shape<Int<M>, Int<K>, Int<D>>;
  using ValueShape = Shape<Int<M>, Int<N>, Int<K>>;
  using Warpgroups = Layout<Shape<Int<Wgs>, _1, _1>>;
  using ScoreMma = decltype(make_tiled_mma(
      GMMA::ss_op_selector<Element, Element, float, ScoreShape, GMMA::Major::K, GMMA::Major::K>(), Warpgroups{}));
  using ValueMma = decltype(make_tiled_mma(
      GMMA::rs_op_selector<Element, Element, float, ValueShape, GMMA::Major::K, GMMA::Major::MN>(), Warpgroups{}));
  using QLayout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{}, Shape<Int<M>, Int<D>>{}));
  using KLayout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Element>{}, Shape<Int<K>, Int<D>>{}));
  using VOrder = cute::conditional_t<(Depth > 0), GenRowMajor, GenColMajor>;
  using VLayout = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<Element>{}, Shape<Int<N>, Int<K>>{}, VOrder{}));
  static constexpr int Slots = Depth > 0 ? Depth : 1;
  struct alignas(128) Storage {
    Element q[cosize_v<QLayout>], k[Slots][cosize_v<KLayout>], v[Slots][cosize_v<VLayout>];
  };
  static_assert(size(ScoreMma{}) == 128 * Wgs && size(ValueMma{}) == 128 * Wgs);
  static_assert(sizeof(Storage) == 2 * (M * D + Slots * (K * D + N * K)));
};

// A 64-element BF16 box row has the same SW128 layout as one feature slab of Q, K or V.
template <int Rows, int Width>
__device__ __forceinline__ void load_online_tile(
    cute::bfloat16_t* dst, const CUtensorMap* map, uint64_t* bar, int feature, int inner, int row, int outer) {
  CUTE_UNROLL
  for (int f = 0; f < Width; f += 64)
    SM90_TMA_LOAD_4D::copy(map, bar, uint64_t(TMA::CacheHintSm90::EVICT_NORMAL),
                          dst + Rows * f, feature + f, inner, row, outer);
}

#ifndef __CUDACC_RTC__
static inline int make_online_map(CUtensorMap* map, const void* base, uint64_t features, uint64_t inner,
                                  uint64_t rows, uint64_t outer, uint32_t tile_rows) {
  const cuuint64_t dims[] = {features, inner, rows, outer};
  const cuuint64_t strides[] = {2 * features, 2 * features * inner, 2 * features * inner * rows};
  const cuuint32_t box[] = {64, 1, tile_rows, 1}, steps[] = {1, 1, 1, 1};
  return int(cuTensorMapEncodeTiled(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(base),
                                   dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
#endif

template <bool Clear, class Mma, class A, class B, class Acc>
__device__ __forceinline__ void gmma_tile(Mma& mma, A const& a, B const& b, Acc& acc) {
  mma.accumulate_ = Clear ? GMMA::ScaleOut::Zero : GMMA::ScaleOut::One;
  warpgroup_fence_operand(acc);
  warpgroup_arrive();
  CUTE_UNROLL
  for (int k = 0; k < size<2>(b); ++k) {
    cute::gemm(mma, a(_, _, k), b(_, _, k), acc);
    mma.accumulate_ = GMMA::ScaleOut::One;
  }
  warpgroup_commit_batch();
  warpgroup_wait<0>();
  warpgroup_fence_operand(acc);
}

}  // namespace ak
