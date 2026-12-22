# IR C full-layer runs

Use the `e2e` module from the repository root for new experiments. It needs Linux, PyTorch, Transformers,
NumPy, a licensed Gurobi installation and the H100x8 machine and library data. GPU execution also needs
eight H100s, the matching attention libraries and, for C8, the native TorchTitan environment.
Use a new output directory for every invocation. Launch the command once on the host.

```sh
export PYTHONHASHSEED=0 AK_MACHINE=h100x8
python -m proto.ir_study.h100_anchor.e2e train --case C8 --mesh 8 --rotary "$ROTARY"
python -m proto.ir_study.h100_anchor.e2e decode --case C7 --mesh 8 --rotary "$DECODE_EXPORT"
python -m proto.ir_study.h100_anchor.e2e cpu --case C8 --mesh 8 --search-only
```

| Case | Full layer | Checked execution input |
|---|---|---|
| C4 | Llama 3 8B prefill, B1 S32768 | Optional matching native rotary export |
| C6 | DeepSeek-V3 prefill, B1 S32768 | Optional matching native rotary export |
| C7 | DeepSeek-V3 decode, B8, cache length 8192 | Native C7 export with rotary and references for X1 and both cache outputs |
| C8 (default) | Llama 3 70B, B1 S16384, four decoder blocks | Native C8 rotary file with config, cos and sin for this model and sequence |

Use `python -m proto.ir_study.h100_anchor.native_baselines.export "$DECODE_EXPORT" --case C7 --seq 8192` for C7.
The inference exporter accepts C4, C6 and C7. For C4 and C6 use `--seq 32768` with the corresponding
case. For C8 use the [training export](#prepare-c8-rotary-inputs). A missing measured
training attention call is an error. Keep the same model code, precision, inputs and library data on both hosts
when separating CPU search and GPU execution.

For C8 on mesh `8`, the spatial search needs 102 forward and 5 backward FA3 library calls. The forward
keys include both masked diagonal and fully visible pieces at the local head counts. The backward keys
use the full sequence per head layout. These are generic library measurements shared across programs.
The number of calls actually issued by the winner depends on its partitions.

The default mesh is `8`. The existing `2x4` and `4x2` choices use the same eight devices. Both modes
trace the full case, expand its e-graph, coarsen and solve from scratch. Both the declared and free producer
choices enter spatial search. The inference search sends unchunked candidates and legal temporal splits
of the free spatial program through fused scoring before budgeted neighborhood search. Training uses the
joint search below. The winner may keep the declared graph or use no time digits.

When successive reductions along different axes leave a fused group with no axis to shard,
the search keeps the original grouping and tries one additional grouping that cuts before the
reduction that removed the last axis. Each grouping receives its own spatial and temporal search
budget. Inference compares their S1 makespans. Training passes both shortlists to one 120-second
queue solve. Cases without a qualifying boundary search only the original grouping.

- `search.log` records the source model, input overrides, machine and library hashes, e-graph alternatives,
  candidate counts, winner decisions, plan digest and elapsed time from graph construction through freeze.
  `with_choice` counts programs with producer or resident overrides. `with_time` counts programs with time
  digits. The counts can overlap. A time digit alone does not establish measured overlap.
- `winner.json` appears only after read-back, boundary and sharding checks, task coverage and CPU replay.
  `--search-only` stops here. CPU replay checks the plan structure and cannot certify device numerics.
- A full run passes only this winner to `execute` with checks enabled and writes `results.jsonl`.
  Historical programs, spatial-only sweeps and explicit plan replay belong to separate diagnostic runs.

## Prepare C8 rotary inputs

The training harness reads a PyTorch file with the 70B Hugging Face `config` dictionary and matching
`cos` and `sin` tables of shape `[sequence, 128]`. It uses the first 16384 rows. The harness generates
the four blocks' weights, activations and upstream gradient from fixed seeds. The export needs no weights.

To create the file from the checkout, run this once on a CUDA host. It uses the same one-layer Llama
builder as the inference exporter with the C8 dimensions and computes the tables in FP32.

```sh
mkdir -p results
python - <<'PY'
import torch
from proto.ir_study.common.cases import CONFIGS
from proto.ir_study.h100_anchor.native_baselines.export import hf_module

with torch.no_grad():
    cfg, model = hf_module("llama_prefill", CONFIGS["llama_layer_train"]["full"])
    seq = cfg.max_position_embeddings
    x = torch.empty((1, seq, cfg.hidden_size), device="cuda", dtype=torch.float32)
    positions = torch.arange(seq, device="cuda").unsqueeze(0)
    cos, sin = model.rotary_emb.float().cuda()(x, positions)
    torch.save(dict(config=cfg.to_dict(), cos=cos[0].cpu(), sin=sin[0].cpu()), "results/c8-rotary.pt")
PY
export ROTARY=results/c8-rotary.pt
```

## C8 selection

The training case uses the AOTAutograd joint graph of the full layer. The exported graph ends at the input
gradient and weight gradients. Adam, parameter updates, rematerialization, token embeddings and the loss head
are outside this anchor.

Generate the static SPMD solution and the spatial Pareto candidates in this invocation. Only this invocation's intermediate results can seed later stages. Alongside the regular sweep, price transfers that cannot be prefetched from resident parameters separately while keeping all transfers in the copy-engine capacity bound. Explore joint time splits of eligible contractions, then expand the leading candidates with alternative contraction axes, parameter partitions, vector placements, time cuts, local reductions and convex multi-output fusions.

The training scorer batches independent proposals across spatial seeds and consumes results in input order.
It uses at most 48 workers, bounded by CPU affinity on Linux. The parent retains the spatial MILP data.
Before pruning, compare the initial queues with a feasible list schedule ordered by resource availability and remaining path length. A neighbor can also inherit a compatible order from this invocation. Historical programs, schedules, solver state and timings are excluded from generation, tuning and ranking. Freeze the first choice and its digest before staging any historical controls for measurement.

Alongside the time splits of the first free spatial solution, the training search also proposes each eligible rotation of that solution. It pairs independent operand axes of equal extent, binds one across the mesh and shifts the other through the same ranks. It tries both orientations and both applicable fold policies. Each proposal changes one contraction and goes through the usual lowering, physical queue scoring and width-five pruning. This covers the two phases independently. It does not enumerate their Cartesian product.

For causal attention backward the paired split must form aligned squares. Masked squares disappear. A diagonal square runs causal FA3 and a fully visible square runs dense FA3 with the saved global forward output and log-normalizer for those queries. Query gradients need the visible key prefix. Key and value gradients need the visible query suffix. Forward partials keep a separate FP32 log-normalizer for downstream consumers whenever it is live.

For these backward squares S1 subtracts the launch, linear passes and output copies from the full-sequence FA3 measurement at the same head shape. It scales the remainder by visible query-key pairs, takes the maximum with the local HBM traffic bound and adds the local overhead. The full reference is required. There is no per-rotation calibration row.

The queue optimizer chooses among the shortlisted programs and nonconflicting task orders. It includes initial weight acquisition, steady regions, the change of direction and the final drain. The 120-second limit applies to Gurobi optimization, with separate time for generating and lowering candidates. A decoded order can replace its input order only when its schedule score is no worse. The solver gap describes the bounded model. It provides no certificate of minimum GPU execution time.

## Separate execution of a frozen C8 plan

Use the existing exported C8 rotary tensors and native config. Run on eight GPUs in the same environment as the TorchTitan baseline, with FA3 enabled. Use a separate empty output directory for each invocation.

```sh
torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
    "$OUT/results.jsonl" "$SEARCH/winner.json" --rotary "$ROTARY" --profile --trials 12 --replays 8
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

Run the C8 command with `--search-only`. For this diagnostic only, check the trace in `e2e._search` after
the plan is frozen. Use `record` for the winning record.

```python
from proto.ir_study.h100_anchor.check_training_coverage import _check, _witness
from proto.ir_study.h100_anchor.plans import program_from_json

with open("observed.jsonl") as log:
    trials = ((program_from_json(p), ok) for p, ok in map(json.loads, log))
    missing = _check(cs, space.mesh, trials, program_from_json(record["program"]))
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
