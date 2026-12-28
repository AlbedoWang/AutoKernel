# AutoKernel

## Default entry point for full-layer experiments (IR C)

Run `python -m proto.ir_study.h100_anchor.e2e` **once from the repository root**. The default run
searches from the original model, freezes the top plan, then launches eight GPU ranks for correctness
checks and timing. The launcher handles `torchrun` internally. Give each invocation a new output directory.

### Requirements

- **Search** needs Linux, PyTorch, Transformers, NumPy, `gurobipy` with a suitable Gurobi license, and the
  H100x8 machine description and library measurements included in this repository.
- **GPU execution** needs one node with eight visible H100s, CUDA, NCCL, Triton and the attention libraries
  used by the plan. C8 also needs FA3 and TorchTitan with AsyncTP support in the same Python environment.
- **Mesh** defaults to `8`. The alternatives `2x4` and `4x2` also use all eight GPUs.
  `2x8` is an offline two-host target and requires `--search-only`.

| `--case` | Workload | `--rotary` for GPU execution |
|---|---|---|
| C8 (default) | Llama 3 70B, B1 S16384, four decoder blocks, forward and backward | Required. [Prepare the 70B config and RoPE tables](proto/ir_study/h100_anchor/TRAINING.md#prepare-c8-rotary-inputs) |
| C4 | Llama 3 8B, B1 S32768, one prefill layer | Optional matching C4 export |
| C6 | DeepSeek-V3, B1 S32768, one dense MLA prefill layer | Optional matching C6 export |
| C7 | DeepSeek-V3, B8, one decode step with an 8192-token cache | Required. C7 export with RoPE and references for the activation and both cache outputs |

### Commands

```sh
export PYTHONHASHSEED=0 AK_MACHINE=h100x8
mkdir -p results

# Search only on a CPU host. No rotary file or GPU is required.
python -m proto.ir_study.h100_anchor.e2e results/c8-search --case C8 --mesh 8 --search-only

# Two hosts of eight H100s, CPU search and replay only.
python -m proto.ir_study.h100_anchor.e2e results/c7-two-host --case C7 --mesh 2x8 --search-only

# Full training comparison after preparing results/c8-rotary.pt.
python -m proto.ir_study.h100_anchor.e2e results/c8 --case C8 --mesh 8 --rotary results/c8-rotary.pt

# Full prefill runs with the harness's seeded inputs.
python -m proto.ir_study.h100_anchor.e2e results/c4 --case C4 --mesh 8
python -m proto.ir_study.h100_anchor.e2e results/c6 --case C6 --mesh 8

# Create the decode references on a GPU, then search, validate and time C7.
python -m proto.ir_study.h100_anchor.native_baselines.export results/c7.pt --case C7 --seq 8192
python -m proto.ir_study.h100_anchor.e2e results/c7 --case C7 --mesh 8 --rotary results/c7.pt
```

C8 compares the selected AutoKernel plan with TorchTitan AsyncTP8 on the same four blocks, with
BF16 inputs, FA3 and no activation checkpointing. The measured region excludes embeddings, the loss
head and the optimizer update. For native prefill comparisons, supply the same C4 or C6 export to both
implementations so they use identical rotary tables.

### Two-host search

The layer trace, e-graph, spatial solver, temporal search and replay use the requested mesh.
Ranks 0–7 and 8–15 occupy separate hosts. Local groups keep the existing CE and NCCL prices.
For a group spanning hosts, only expressible NCCL collectives are eligible. The lookup uses the
actual participant counts per host and the bytes of that collective. For example, ranks 0 and 8
use the two-host, one-rank-per-host profile. A single collective spanning all 16 ranks uses the
two-host, eight-ranks-per-host profile once. Unpriced or unimplemented transfers are excluded.

The remote costs use a provisional [AutoParallel RoCE 400G profile](https://github.com/meta-pytorch/autoparallel/blob/099ba293586192f7978cc419902d26e492d1bb53/autoparallel/cost_models/nccl_cost_model.py#L1388-L1405)
([parameters and license](proto/ir_study/common/_autoparallel/)). The schedule retains NCCL queue
occupancy and HBM traffic. The local CE link and local AllGather contention factors apply only within
a host. Contention between different groups sharing a NIC is uncalibrated. The GPU executor remains
single-host. C8 requires measured FA3 rows for every generated shape, including the new 2D shards.
A missing row stops training search before plan selection.

### Search and results

Every run builds the e-graph and searches spatial layouts and temporal decompositions from scratch.
The original graph and unchunked programs remain eligible. A winner can keep either or both.
Use only intermediate results from the current invocation during search. Reserve older plan generators
and direct executor calls for diagnostics and replay of frozen plans.

| Artifact | What to check |
|---|---|
| `search.log` | Input settings, data hashes, e-graph alternatives, generated and scored candidates, selected choices and time splits, and time to freeze |
| `winner.json` | Frozen plan after CPU replay and checks for sharding, output layouts and task coverage. `--search-only` stops here |
| `results.jsonl` | GPU checks and timings from a full run. C8 also records pre-timing checks in `results.jsonl.check` |

CPU replay checks plan structure. Use GPU measurements for performance claims and a device trace to
establish actual communication overlap. See the [IR C run guide](proto/ir_study/h100_anchor/TRAINING.md)
for input preparation, search budgets, validation and diagnostics.

For fresh searches with the current checkout, see [experiments](experiments/README.md).
It groups the 8B step, 70B four-block training and LoRA, Mistral sliding windows and
both MLA workloads by model. For the original comparison, use the
[five-workload reproduction guide](artifacts/five-workloads/README.md).
It pins the experiment source, restores each search and execution variant and lists
the AutoParallel, TorchTitan and Megatron commands with their validation limits.
The [original comparison plan](proto/ir_study/h100_anchor/COMPARISON.md) describes the protocol.

## Core library and component tools

Joint search of distributed parallel strategies and GPU kernels for a computation graph on a GPU mesh (meshes of at
most two dimensions).  One decision per op and level, `Tiling(level, op)` at the mesh, GPU-grid and CTA levels
(including mesh-level serial loops: ring attention, streamed all-gather + GEMM, pushed reduce-scatter); layouts,
block-level transfers and partial-sum merges are derived from it; one Gurobi MILP chooses tilings, parameter
residency, transfer realizations, fusion windows, generated kernels, persistent programs, keep / recompute.  The chosen
plan is lowered to a task list and executed by an interpreter on the GPUs (NCCL, copy engines, symmetric memory,
generated CUDA kernels, CUDA-graph capture).

## Layout

```
autokernel/
  mesh/        mesh-level IR: Mesh / Dist / Tiling / Layout (ir), block regions, transfer derivation, per-dim
               reshard, serial steps, partial-merge derivation, schedule (Assignment, transfers, memory), autodiff,
               candidate enumeration, numpy fp64 simulator
  kernel/      kernel-level IR: expressions, kernel graphs, contracts, op lowering, algebraic rewrites and generated
               variants, Mirage µGraph import, kernel-plan enumeration, feasibility, analytic kernel cost, tile programs
               (tir / lower_plan / tsim), reference evaluators
  price/       cost model: machine model (hw), library-leaf tables, transfer / serial-op / fused-realization prices
  search/      search space switches, edge realizations (Real), mesh-level problem, fusion windows and boundaries,
               kernel providers, persistent programs, graph alternatives, MILP, plan export (plan JSON)
  codegen/     CUDA code generation: general generator (any tile program), skeleton generators (gemm, attn, decode,
               ew, grouped, skinny), persistent-program runtime, fold printer, nvcc build cache; rt/ and skel/ hold
               the device runtime and the hand-written CUDA skeletons
  runtime/     execution on the GPUs: lowering (plan -> tasks), interpreter, library kernels, transfers over
               sub-groups, serial-op executor, symmetric memory and flags, NCCL settings, Triton templates, harness
  verify/      correctness gates (per-kernel numeric check, delay-injected soak)
  workloads/   workload graphs (transformer layer, MoE layer, Llama, MLA, single-op cases, Mirage benchmarks),
               registry (plan JSON workload -> graph), evaluation suite
  baselines/   Mirage µGraph kernel build / launch (Mirage provider)
  tools/       command-line entry points: solve, run, evaluate, profile_plan, bound_plan, check_all, profile_subgroups,
               trace_gaps, time_lmhead; debug/ probes for hangs and races
  data/        machine models, measured library tables, sub-group NCCL tables, calibration, measured kernel prices,
               MoE routing trace (see autokernel/paths.py)
tests/
  unit/        CPU tests (pytest)
  gpu/         multi-GPU tests (torchrun)
  helpers/, fixtures/
scripts/run_plans.sh   run plan JSONs on the GPU machine
```

Not implemented parts raise `NotImplementedError`; inside the search they are `mesh.ir.Unsupported` (an `Illegal`
point that the search skips): more than one mesh-level serial loop per op, a serial axis that is also mapped, serial
ops deferring merges, serial axes inside composite axes, index-routed transfers (MoE dispatch / combine) on 2-D
meshes, fused realizations over a mesh sub-group, meshes of more than two dims, kernel-graph lowering of ops that only
have library leaves.

## Component tools and tests

Everything runs from the repository root (or after `pip install -e .`).

```
python -m pytest                                   # CPU tests (numpy, gurobipy, pytest)
AK_MACHINE=h100x8 python -m autokernel.tools.solve --workload w1 --L 1 --M 32768 --fwd_only \
    --space full --gen exec --windows convex --programs --mesh auto \
    --prices autokernel/data/prices/h100x8.jsonl --out plans/w1.json
torchrun --nproc_per_node=8 -m autokernel.tools.run --plan plans/w1.json --out runs.jsonl     # GPU machine
python -m autokernel.tools.evaluate --phase solve|batch|table                                # evaluation suite
torchrun --nproc_per_node=8 -m tests.gpu.test_xfer_nd                                        # a GPU test
```

Environment: `AK_MACHINE` (machine model, default h200x2), `AK_CUTLASS` (CUTLASS include dir), `AK_CACHE` (compiled
kernels, default ~/.cache/autokernel), `PYTHONHASHSEED=0` for reproducible solver tie-breaking.
