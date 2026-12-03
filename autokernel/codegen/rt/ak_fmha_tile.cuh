// The T6 tile (a whole online-softmax stage, PLAN_redesign D5) on the CUTLASS Hopper FMHA collective
// (examples/88_hopper_fmha: FmhaMainloopTmaWarpSpecialized): one producer warpgroup loads Q and streams K / V by TMA, two
// consumer warpgroups run S = Q K^T in SS-WGMMA, the online softmax and O += P V in RS-WGMMA over one 128-row query
// tile.  The consumers hand the normalized O fragment and the rows' log-sum-exp to the engine's epilogue (a callable:
// the stores of the kernel program's outputs, codegen/fmha.py).  The warp roles, pipelines and the math warpgroup
// order barrier follow the example's kernel/fmha_kernel_tma_warpspecialized.hpp (one tile per CTA).
#pragma once
#include "cutlass/cutlass.h"
#include "cutlass/arch/reg_reconfig.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "collective/fmha_common.hpp"
#include "collective/fmha_fusion.hpp"
#include "collective/fmha_collective_tma_warpspecialized.hpp"

namespace akfmha {
using namespace cute;

using Stride = cute::tuple<int, cute::_1, cute::tuple<int, int>>;      // (sequence, head dim, (batch, head))
using Problem = cute::tuple<int, int, int, int, int>;                  // (batch, heads, query rows, keys, head dim)

template <class Mainloop>
struct Tile {
  static constexpr int NumMmaWarpGroups = Mainloop::NumMmaWarpGroups;
  static constexpr int Threads = (NumMmaWarpGroups + 1) * cutlass::NumThreadsPerWarpGroup;
  using PipelineOuter = typename Mainloop::MainloopPipelineQ;
  using PipelineInner = typename Mainloop::MainloopPipeline;
  using PipelineReducer = cutlass::PipelineAsync<2>;
  using OrderBarrier = cutlass::OrderedSequenceBarrier<2, NumMmaWarpGroups>;

  struct SharedStorage {
    typename Mainloop::SharedStorage mainloop;
    alignas(16) typename PipelineInner::SharedStorage inner;
    alignas(16) typename PipelineOuter::SharedStorage outer;
    alignas(16) typename PipelineReducer::SharedStorage reducer;
    alignas(16) typename OrderBarrier::SharedStorage order;
    alignas(16) cutlass::arch::ClusterBarrier load_warp_barrier;
  };

  static constexpr uint32_t LoadRegisters = 40 - 2 * 8;
  static constexpr uint32_t RegisterSupply = (64 * 1024 / Threads / 8) * 8 * Threads / cutlass::NumThreadsPerWarpGroup;
  static constexpr uint32_t MmaRegisters = ((RegisterSupply - LoadRegisters) / NumMmaWarpGroups / 8) * 8;

  // every thread of the CTA calls run(); blk = (query tile, _0, (batch, head)) in the problem's tile units
  template <class BlkCoord, class Epilogue>
  static CUTLASS_DEVICE void run(typename Mainloop::Params const& params, Problem const& problem, BlkCoord const& blk,
                                 SharedStorage& storage, Epilogue&& epilogue) {
    enum { kReducer = 0, kLoadKV = 1 };
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int warp_in_group = warp_idx % cutlass::NumWarpsPerWarpGroup;
    const int group = cutlass::canonical_warp_group_idx();
    const int consumer = group - 1;
    const int lane_predicate = cute::elect_one_sync();
    if (warp_idx == 0 && lane_predicate) Mainloop::prefetch_tma_descriptors(params);

    typename PipelineOuter::Params outer_params;
    outer_params.transaction_bytes = Mainloop::kOuterLoadBytes;
    outer_params.is_leader = lane_predicate && group == 0 && warp_in_group == kLoadKV;    // Q with the K / V warp
    outer_params.num_consumers = cutlass::NumThreadsPerWarpGroup;
    typename PipelineInner::Params inner_params;
    inner_params.transaction_bytes = Mainloop::kInnerLoadBytes;
    inner_params.is_leader = lane_predicate && group == 0 && warp_in_group == kLoadKV;
    inner_params.num_consumers = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
    typename PipelineReducer::Params reducer_params;
    reducer_params.producer_arv_count = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
    reducer_params.consumer_arv_count = cutlass::NumThreadsPerWarp;
    if (group == 0 && warp_in_group == kLoadKV) {
      inner_params.role = PipelineInner::ThreadCategory::Producer;
      outer_params.role = PipelineOuter::ThreadCategory::Producer;
    }
    if (group == 0 && warp_in_group == kReducer) reducer_params.role = PipelineReducer::ThreadCategory::Consumer;
    if (group > 0) {
      inner_params.role = PipelineInner::ThreadCategory::Consumer;
      outer_params.role = PipelineOuter::ThreadCategory::Consumer;
      reducer_params.role = PipelineReducer::ThreadCategory::Producer;
    }
    PipelineOuter pipeline_outer(storage.outer, outer_params, Shape<_1, _1, _1>{});
    PipelineInner pipeline_inner(storage.inner, inner_params, typename Mainloop::ClusterShape{});
    PipelineReducer pipeline_reducer(storage.reducer, reducer_params);
    typename OrderBarrier::Params order_params;
    order_params.group_id = consumer;
    order_params.group_size = cutlass::NumThreadsPerWarpGroup;
    OrderBarrier order(storage.order, order_params);
    __syncthreads();                                   // pipeline / barrier initialization visible to every role

    Mainloop mainloop;
    if (group == 0) {
      cutlass::arch::warpgroup_reg_dealloc<LoadRegisters>();
      if (warp_in_group == kLoadKV) {
        auto write_inner = cutlass::make_producer_start_state<PipelineInner>();
        auto write_outer = cutlass::make_producer_start_state<PipelineOuter>();
        mainloop.template load_kv_maybe_q<true>(0, blk, params, problem, pipeline_inner, write_inner, pipeline_outer,
                                                write_outer, storage.mainloop, storage.load_warp_barrier, false);
      }
    } else {
      cutlass::arch::warpgroup_reg_alloc<MmaRegisters>();
      typename Mainloop::PipelineState read_inner;
      typename Mainloop::PipelineStateQ read_outer;
      auto write_reducer = cutlass::make_producer_start_state<PipelineReducer>();
      read_outer.advance(consumer * Mainloop::kOuterLoads);
      auto wg_coord = blk;
      get<0>(wg_coord) = NumMmaWarpGroups * get<0>(wg_coord) + consumer;     // this warpgroup's 64-row block
      auto result = mainloop.compute(blk, wg_coord, params, problem, pipeline_inner, read_inner, pipeline_outer,
                                     read_outer, pipeline_reducer, write_reducer, storage.mainloop, order);
      epilogue(wg_coord, get<0>(result), get<1>(result), typename Mainloop::TiledMmaPV{});
    }
  }
};

// the rows (the accumulator's M coordinates) a thread holds, for per-row values such as the log-sum-exp
template <class TiledMma, class Layout>
CUTLASS_DEVICE auto rows_of(TiledMma const& mma, Layout const& layout) {
  return cutlass::fmha::collective::layout_acc_mn(mma, layout);
}

}  // namespace akfmha
