# Full-layer training anchor

The training case uses the AOTAutograd joint graph of the full layer. The exported graph ends at the input gradient and weight gradients. Adam, parameter updates, rematerialization, token embeddings and the loss head are outside this anchor.

## Selection

Use the same H100 machine configuration and measured FA3 calls as the parent search. A missing training attention call is an error. Generate the full graph under the same Torch and Transformers builds used on the target. Keep Gurobi on the solver host. The optimizer accepts the existing `plans.py` records with a `program`, `plan` and S1 report. Parent programs must contain actual parameter placements, match the joint graph, and have been priced under the same kernel policy. For a model with a large search space, serialize the existing `SpatialSpace` on the tracing host to reuse it in the local solver.

The following is the in-process selection path on a host with both tracing and solving dependencies. Use the full-layer C8 case and full mesh of the parent files.

```python
import json
import sys
from dataclasses import replace
from pathlib import Path

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.h100_anchor.plans import _training_plan
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace

cs = case("C8", "full")
const = tuple(t for t in cs.params if t in cs.traced.meta["torch"]["consts"])
cs = replace(cs, inputs=cs.inputs + const, params=tuple(t for t in cs.params if t not in const))
machine, table = load("h100x8")
space = SpatialSpace(coarsen(cs), MESHES[0], machine, table, procs=1)
winner = _training_plan(space, sys.argv[1:], 4, "winner")
Path("winner.json").write_text(json.dumps(winner))
```

The search re-lowers each parent and checks its exact schedule under the current prices. Starting from the graph search incumbents, it expands a bounded set of alternative contraction axes, parameter partitions, vector placements, time cuts and local reductions. Only compatible plain sums may generate a partial from an existing fusion. The partial occupies the ordinary state buffer and needs an external merge. All existing member routes and fixed boundary contracts remain subject to the lowerer's checks.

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
