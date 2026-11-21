// AutoKernel: dual-B mainloop for sibling contractions.
// Two contractions share the A operand and the K loop (X W1, X W2).  Their B tiles are loaded into the two halves of
// one BN-wide smem B tile (half 0 <- B1, half 1 <- B2, each through its own half-width TMA descriptor) and multiplied
// by one WGMMA of N = BN: accumulator columns [0, BN/2) hold X W1, [BN/2, BN) hold X W2 of the same output columns.
// Derived from CUTLASS's sm90_mma_tma_gmma_ss_warpspecialized collective (BSD-3-Clause, NVIDIA): same pipeline,
// same barrier placement; only the B loads differ.  Requires MN-major B (N contiguous), where the first half of a
// stage's N extent is the first half of that stage's smem.
#pragma once
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/collective/collective_builder.hpp>

namespace akg {
using namespace cute;

template <class Base>
struct DualBMainloop {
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
  using SmemLayoutAtomB = typename Base::SmemLayoutAtomB;
  using MainloopPipeline = typename Base::MainloopPipeline;
  using PipelineState = typename Base::PipelineState;
  using SharedStorage = typename Base::SharedStorage;
  using TensorStorage = typename Base::TensorStorage;
  using PipelineStorage = typename Base::PipelineStorage;
  using InternalElementA = typename Base::InternalElementA;
  using InternalElementB = typename Base::InternalElementB;
  static constexpr int K_PIPE_MMAS = 1;
  static constexpr int BN = size<1>(TileShape{});
  static_assert(cutlass::gemm::detail::is_major<0, StrideB>(), "dual-B needs MN-major (N-contiguous) B operands");
  static_assert(BN % 128 == 0, "dual-B halves must be multiples of 64 columns");
  // the B halves are loaded without multicast masks: a cluster (which multicasts B) would never complete its
  // transaction barriers -- measured as a hang with a 2 x 1 cluster
  static_assert(cute::size(ClusterShape{}) == 1, "dual-B mainloop: cluster size 1 only");

  using TileShapeHalf = Shape<decltype(get<0>(TileShape{})), Int<BN / 2>, decltype(get<2>(TileShape{}))>;
  using SmemLayoutBHalf = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(Int<BN / 2>{}, shape<2>(TileShape{})), Step<_2, _1>{}));

  struct Arguments {
    ElementA const* ptr_A;
    StrideA dA;
    ElementB const* ptr_B;
    StrideB dB;
    ElementB const* ptr_B2;
  };

  struct Params {
    using TMA_A = decltype(make_tma_copy_A_sm90(GmemTiledCopyA{},
        make_tensor(static_cast<InternalElementA const*>(nullptr), repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutA{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{}));
    using TMA_B = decltype(make_tma_copy_B_sm90(GmemTiledCopyB{},
        make_tensor(static_cast<InternalElementB const*>(nullptr), repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        SmemLayoutBHalf{}, TileShapeHalf{}, ClusterShape{}));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    TMA_B tma_load_b2;
    uint32_t tma_transaction_bytes = Base::TmaTransactionBytes;
  };

  // problem (M, N_out, K, L): B1, B2 are [K, N_out] each
  template <class ProblemShape>
  static Params to_underlying_arguments(ProblemShape const& problem_shape, Arguments const& args, void*) {
    auto [M, N, K, L] = append<4>(problem_shape, 1);
    auto ptr_A = reinterpret_cast<InternalElementA const*>(args.ptr_A);
    auto ptr_B = reinterpret_cast<InternalElementB const*>(args.ptr_B);
    auto ptr_B2 = reinterpret_cast<InternalElementB const*>(args.ptr_B2);
    Tensor tensor_a = make_tensor(ptr_A, make_layout(make_shape(M, K, L), args.dA));
    Tensor tensor_b = make_tensor(ptr_B, make_layout(make_shape(N, K, L), args.dB));
    Tensor tensor_b2 = make_tensor(ptr_B2, make_layout(make_shape(N, K, L), args.dB));
    Params p;
    p.tma_load_a = make_tma_copy_A_sm90(GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_, _, cute::Int<0>{}), TileShape{}, ClusterShape{});
    p.tma_load_b = make_tma_copy_B_sm90(GmemTiledCopyB{}, tensor_b, SmemLayoutBHalf{}, TileShapeHalf{}, ClusterShape{});
    p.tma_load_b2 = make_tma_copy_B_sm90(GmemTiledCopyB{}, tensor_b2, SmemLayoutBHalf{}, TileShapeHalf{}, ClusterShape{});
    p.tma_transaction_bytes = Base::TmaTransactionBytes;
    return p;
  }

  CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const& p) {
    cute::prefetch_tma_descriptor(p.tma_load_a.get_tma_descriptor());
    cute::prefetch_tma_descriptor(p.tma_load_b.get_tma_descriptor());
    cute::prefetch_tma_descriptor(p.tma_load_b2.get_tma_descriptor());
  }

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL, Params const& p) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    Tensor mA = p.tma_load_a.get_tma_tensor(make_shape(M, K, L));
    Tensor mB = p.tma_load_b.get_tma_tensor(make_shape(N, K, L));
    Tensor mB2 = p.tma_load_b2.get_tma_tensor(make_shape(N, K, L));
    Tensor gA = local_tile(mA, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});        // (BM, BK, m, k, l)
    Tensor gB = local_tile(mB, TileShapeHalf{}, make_coord(_, _, _), Step<X, _1, _1>{});    // (BN/2, BK, n, k, l)
    Tensor gB2 = local_tile(mB2, TileShapeHalf{}, make_coord(_, _, _), Step<X, _1, _1>{});
    return cute::make_tuple(gA, gB, gB2);
  }

  template <class TensorA, class TensorB, class TensorB2, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& p, MainloopPipeline pipeline, PipelineState smem_pipe_write,
                           cute::tuple<TensorA, TensorB, TensorB2> const& in, BlockCoord const& blk_coord, KTileIterator k_tile_iter,
                           int k_tile_count, int thread_idx, uint32_t block_rank_in_cluster, TensorStorage& shared_tensors) {
    if (cute::elect_one_sync()) {
      Tensor sA = make_tensor(make_smem_ptr(shared_tensors.smem_A.data()), SmemLayoutA{});
      auto block_tma_a = p.tma_load_a.get_slice(0);
      auto block_tma_b = p.tma_load_b.get_slice(0);
      auto block_tma_b2 = p.tma_load_b2.get_slice(0);
      auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
      Tensor gA = get<0>(in)(_, _, m_coord, _, l_coord);
      Tensor gB = get<1>(in)(_, _, n_coord, _, l_coord);
      Tensor gB2 = get<2>(in)(_, _, n_coord, _, l_coord);
      Tensor tAgA = block_tma_a.partition_S(gA);
      Tensor tAsA = block_tma_a.partition_D(sA);
      Tensor tBgB = block_tma_b.partition_S(gB);
      Tensor tBgB2 = block_tma_b2.partition_S(gB2);
      constexpr int stage_elems = cosize(SmemLayoutB{}) / DispatchPolicy::Stages;
      constexpr int half_elems = cosize(SmemLayoutBHalf{});
      CUTLASS_PRAGMA_NO_UNROLL
      for (; k_tile_count > 0; --k_tile_count) {
        pipeline.producer_acquire(smem_pipe_write);
        using BarrierType = typename MainloopPipeline::ProducerBarrierType;
        BarrierType* bar = pipeline.producer_get_barrier(smem_pipe_write);
        const int s = smem_pipe_write.index();
        auto* bbase = shared_tensors.smem_B.data() + s * stage_elems;
        Tensor sB0 = make_tensor(make_smem_ptr(bbase), SmemLayoutBHalf{});
        Tensor sB1 = make_tensor(make_smem_ptr(bbase + half_elems), SmemLayoutBHalf{});
        copy(p.tma_load_a.with(*bar, 0), tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, s));
        copy(p.tma_load_b.with(*bar, 0), tBgB(_, _, _, *k_tile_iter), block_tma_b.partition_D(sB0));
        copy(p.tma_load_b2.with(*bar, 0), tBgB2(_, _, _, *k_tile_iter), block_tma_b2.partition_D(sB1));
        ++k_tile_iter;
        ++smem_pipe_write;
      }
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    if (cute::elect_one_sync()) pipeline.producer_tail(smem_pipe_write);
  }

  // consumer: identical to the base collective (full BN-wide B tile)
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

}  // namespace akg
