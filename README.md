# AutoKernel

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

## Use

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
