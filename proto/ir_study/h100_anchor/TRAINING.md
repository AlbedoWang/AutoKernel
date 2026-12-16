# Full-layer training anchor

The training case uses the AOTAutograd joint graph of the full layer. The exported graph ends at the input gradient and weight gradients. Adam, parameter updates, rematerialization, token embeddings and the loss head are outside this anchor.

## Selection

Start every search in an empty working directory. Rebuild the graph from the full model using the Torch and Transformers versions on the target. Use the declared mesh, H100 machine description, and generic library measurements including FA3. A missing training attention call is an error. For a split-host run, transfer only the newly built `SpatialSpace` to the local solver and keep the Gurobi license there. Record the source hashes and elapsed time from tracing to the frozen choice, including transfers.

The following example shows the in-process selection path for C8. Save it as a Python script so the worker processes can import it.

```python
import json
from dataclasses import replace
from pathlib import Path

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.h100_anchor.plans import _training_plan
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace

if __name__ == "__main__":
    cs = case("C8", "full")
    const = tuple(t for t in cs.params if t in cs.traced.meta["torch"]["consts"])
    cs = replace(cs, inputs=cs.inputs + const, params=tuple(t for t in cs.params if t not in const))
    machine, table = load("h100x8")
    space = SpatialSpace(coarsen(cs), MESHES[0], machine, table, procs=1)
    winner = _training_plan(space, 4, "winner")
    with Path("winner.json").open("x") as f:
        json.dump(winner, f)
```

Generate the static SPMD solution and the spatial Pareto candidates in this invocation. Only this invocation's intermediate results can seed later stages. Alongside the regular sweep, price transfers that cannot be prefetched from resident parameters separately while keeping all transfers in the copy-engine capacity bound. Explore joint time splits of eligible contractions, then expand the leading candidates with alternative contraction axes, parameter partitions, vector placements, time cuts, local reductions and convex multi-output fusions. Four workers evaluate independent proposals and return them in input order. Before pruning, compare the initial queues with a feasible list schedule ordered by resource availability and remaining path length. A neighbor can also inherit a compatible order from this invocation. Historical programs, schedules, solver state and timings are excluded from generation, tuning and ranking. Freeze the first choice and its digest before staging any historical controls for measurement.

Alongside the time splits of the first free spatial solution, the training search also proposes each eligible rotation of that solution. It pairs independent operand axes of equal extent, binds one across the mesh and shifts the other through the same ranks. It tries both orientations and both applicable fold policies. Each proposal changes one contraction and goes through the usual lowering, physical queue scoring and width-five pruning. This covers the two phases independently. It does not enumerate their Cartesian product.

For causal attention backward the paired split must form aligned squares. Masked squares disappear. A diagonal square runs causal FA3 and a fully visible square runs dense FA3 with the saved global forward output and log-normalizer for those queries. Query gradients need the visible key prefix. Key and value gradients need the visible query suffix. Forward partials keep a separate FP32 log-normalizer for downstream consumers whenever it is live.

For these backward squares S1 subtracts the launch, linear passes and output copies from the full-sequence FA3 measurement at the same head shape. It scales the remainder by visible query-key pairs, takes the maximum with the local HBM traffic bound and adds the local overhead. The full reference is required. There is no per-rotation calibration row.

The queue optimizer chooses among the shortlisted programs and nonconflicting task orders. It includes initial weight acquisition, steady regions, the change of direction and the final drain. The 120-second limit applies to Gurobi optimization, with separate time for generating and lowering candidates. A decoded order can replace its input order only when its schedule score is no worse. The solver gap describes the bounded model. It provides no certificate of minimum GPU execution time.

## Execution

Use the existing exported C8 rotary tensors and native config. Run on eight GPUs in the same environment as the TorchTitan baseline, with FA3 enabled. Use a separate empty output directory for each invocation.

```sh
torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
    "$OUT/results.jsonl" winner.json --rotary "$ROTARY" --profile --trials 12 --replays 8
```

For training, `--profile` adds a separate trace window after timed trials. The standard anchor runs the four-layer Llama stack and native TorchTitan AsyncTP8. The other native process groups and three-layer MLA comparison use the experiment-specific front ends. Plan code and CUDA graph replay use no program names to select an execution policy.

The four blocks share one plan with separate initial values. Activations flow to the following block and gradients return in reverse order. Permanent matrices are sharded over all devices. Gradients are checked against their matching parameter layouts. Local and remote regions of the current and next working sets share two alternating receive slots. Every transition waits for the required producers, including the change of direction. The first external gradient cannot move before the final activation. Profiling markers are emitted on an eager pass so measured graphs run without markers.

Validation checks every activation output, input gradient and parameter gradient against a full FP32 layer driven by the actual layer inputs and upstream gradients. The per-output relative L2 limit is 0.025. Common-input checks, continuous FP32 and BF16 references, eager and captured execution, post-timing replay and synchronization status are saved separately. For timing, the whole stack uses maximum-rank CUDA events. The middle layer statistic uses output-ready timestamps on the separate profiled graph, with both gradient types complete. Report both to guard against work moving beyond a layer boundary.

## Opt-in C8 search coverage check

Use an isolated source copy and a new output directory. Record every trial before frontier pruning. Inside the `for proposal, result` loop in `ir_c/_refine.py`, immediately before `if result is not None`, add the following observation in the parent process only.

```python
import json
from proto.ir_study.h100_anchor.plans import program_json
with open("observed.jsonl", "a") as log:
    print(json.dumps([program_json(proposal), result is not None]), file=log)
```

Run the selection example above. After saving the winner, check the trace from that invocation in the same process.

```python
from proto.ir_study.h100_anchor.check_training_coverage import _check, _witness
from proto.ir_study.h100_anchor.plans import program_from_json

with open("observed.jsonl") as log:
    trials = ((program_from_json(p), ok) for p, ok in map(json.loads, log))
    missing = _check(cs, space.mesh, trials, program_from_json(winner["program"]))
unresolved = [name for name in sorted(missing) if not _witness(space, name)]
if unresolved:
    raise AssertionError(f"coverage still unverified for {unresolved}")
```

The check re-lowers the joint programs and inspects forward and backward rotations separately. Any priced trial establishes coverage for the pattern it contains, including trials pruned before selection.

- AsyncTP requires an entire attention or MLP projection block split over model axes, with multi-step activation gathers and reduce-scatters in the corresponding compute loops.
- Ring and Pass-Q require shifted loops, actual rotation and folded partials in the normal search. The backward check requires every operand on the rotating axis to travel, all three gradients to fold and the corresponding partial gradients to return across ranks. Neither phase can be satisfied by a separate diagnostic solve.
- Ulysses requires the Q, K, V and output transfers between sequence-only and head-only layouts.

The check reports mixed sequence and model partitions separately. These do not satisfy the stricter full-mesh checks.

For unobserved AsyncTP or Ulysses, the independent check asks the pruned static MILP for one spatial layout with the relevant axes. It then uses the training generator and requires a matching lowered program to pass the four-layer scorer. These diagnostic solves run only after selection, without warm starts. Keep these witnesses out of ranking and trace counts.

A failed probe leaves coverage unresolved. Establish exclusion by checking the admissible options and every expansion that could create the missing structure. To attribute elimination to ranking, compare the candidate's score with the cutoff at the stage that discarded it. A static layout score cannot establish the score of a tiled program. This check does not execute kernels or measure overlap.
