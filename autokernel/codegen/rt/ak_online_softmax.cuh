#pragma once

#include "ak_rt.cuh"
#include <cute/arch/mma_sm90.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

namespace ak {
using namespace cute;

template <int M, int K, int D, int N, int Wgs>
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
  using VLayout = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom<Element>{}, Shape<Int<N>, Int<K>>{}));
  struct alignas(128) Storage {
    Element q[cosize_v<QLayout>], k[cosize_v<KLayout>], v[cosize_v<VLayout>];
  };
  static_assert(size(ScoreMma{}) == 128 * Wgs && size(ValueMma{}) == 128 * Wgs);
  static_assert(sizeof(Storage) == 2 * (M * D + K * D + N * K));
};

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
