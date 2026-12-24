# Five-workload comparison

This is the run kit for `compare-five-eef3978-20261222-1750` and its timing, native expert
and absorbed MLA runs. The [protocol](../../proto/ir_study/h100_anchor/COMPARISON.md)
describes the intended comparisons. The commands below describe what actually ran.
They require separate search and execution stages. The root `e2e` command alone covers
only part of this experiment.

| Experiment | AutoKernel input and timing boundary | Other systems |
|---|---|---|
| Llama 3 8B | 32 layers, B1 S16384, two consecutive training steps including loss and Adam | Meta AutoParallel (AP), TorchTitan TP and AsyncTP |
| Llama 3 70B | First four blocks, B1 S16384, forward and backward without rematerialization or Adam | AP, TorchTitan TP, AsyncTP and CP |
| 70B LoRA | Four blocks, same sequence, rank 8, alpha 16 | AP, TorchTitan LoRA |
| DeepSeek-V3 MLA decode | One layer, B8, 8191 tokens plus one new position | AP, Megatron Core |
| DeepSeek-V3 MLA chunked prefill | One layer, B1, 65536 tokens plus 512 new positions | AP attempts, Megatron Core |

## What is frozen

- `checkpoint/five-workloads-20261222` points to `8ec3addd7b993a72c962f9710cba51ec6ce56226`.
  Its parent is `eef3978742922ae9fe7ceabf5c182036f523f831`. The seven working-tree
  changes from the run are in the commit. The later sliding-window commit is outside this snapshot.
- `artifact/five-workloads` adds this directory and the README link. Use the whole branch
  or a full checkout of the development branch. A source ZIP or shallow checkout missing the
  snapshot cannot supply the base for `prepare.sh`.
- [prepare.sh](prepare.sh) extracts the pinned tree and applies the [overlays](overlays/).
  These preserve the 8B CPU and GPU variants, accumulated execution, LoRA, chunk position
  handling, per-rank event collection, mesh sizes and the existing library measurements.
  The 4-GPU launchers are reconstructed from the 2-GPU files plus `runners-4.patch`.
  No previous winners, objective values or solver state are provided.
- [workspace](workspace/) contains the actual drivers. Portability changes cover the
  active Python environment, relative paths, lock location and verification scratch space.
  The LoRA missing-key check reads the included table. The original run imported zero
  extra LoRA rows. Absolute source fields in calibration records are relative here.
  Measurement values and keys are preserved. No upstream checkout, model weights, GPU
  traces or historical execution outputs are bundled.

## Start with an empty directory

Use Linux, Bash, Git, GNU patch, coreutils and util-linux. Run each block from the new
workspace root unless a subshell changes directory. Use the same fresh files across CPU
and GPU stages. If the hosts differ, transfer only the required source and current-run
outputs between them. Pickles must come from a trusted run.

```bash
git clone --branch artifact/five-workloads https://github.com/AlbedoWang/AutoKernel.git
kit=$PWD/AutoKernel/artifacts/five-workloads
mkdir five-run && cd five-run
bash "$kit/prepare.sh"
bash upstream.sh
expert=expert-20261222-2335
study=absorbed-20261223-0131
timing=timing-20261222-2029
```

[upstream.sh](workspace/upstream.sh) retrieves unmodified source archives for
[TorchTitan](https://github.com/pytorch/torchtitan/tree/d517bb37168456950619f2b8c302a3447721f6e6),
[Meta AutoParallel](https://github.com/meta-pytorch/autoparallel/tree/2bac0ef59652abf5204f3b72502398bff7ffcb54)
and [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/4d0b5b50bcb0eb9e07cf677fbadd605a750faade).
The launchers add those roots to `PYTHONPATH`. Activate the appropriate existing environment
before each stage. They do not create environments or install the framework dependencies.

- Search ran with Python 3.11.14, Torch 2.15.0+cpu, Transformers 5.22.2, NumPy 2.4.6
  and Gurobi 13.0.3 with a valid license. The original job used CPU affinity partitions.
  The scripts here leave host CPU allocation to the caller.
  CPU launchers prepend the selected source tree to the existing `PYTHONPATH`.
  Use it only for dependencies, never another AutoKernel checkout.
- Execution used one 8×H100 80 GB node, driver 620.70.10, Python 3.12, Torch 2.15.0+cu132,
  cuDNN 9.26.0.51, NCCL 2.30.7, Transformers 5.22.2, Transformer Engine 2.21.0 and the
  Hopper FA3 build registered with Torch. See the [package inventory](gpu-environment.txt).
  It records the original layers of packages. FA3 was built locally and its exact source
  revision is not specified in that inventory. Supply a compatible build.
- `queue.sh` assumes exclusive access to the node, checks for running GPU clients, and
  logs each invocation and status under `logs/`. The lock is local to this workspace.
  Keep the same physical GPUs, inputs, precision and settings across paired arms.
  The 2/4-GPU runs use the first 2/4 devices of this node.

## Inputs and graph capture

In the GPU environment, supply the original Llama 3 tokenizer as `eight/tokenizer.json`.
Check [data.sha256](workspace/eight/data.sha256) before proceeding. The C4 test data
in the pinned TorchTitan tree matches the original data file. Its test tokenizer differs.
The 32769 token IDs have SHA-256 `54dd9a700f062177ae519c58de44d6b76a0ab3c295285c44cd6753f17430d60c`
over the contiguous int64 bytes. The generated weights are seeded initializations.

```bash
cp titan/tests/assets/c4_test/data.json eight/data.json
bash eight-data.sh
(source env.sh && python tt_export.py)
bash tt_shard.sh
(source env.sh && python tt_data.py)
bash exports.sh
for task in rotary decode-export chunk-export; do test "$(cat logs/$task.exit)" = 0 || exit 1; done
(source env.sh && cd four && CUDA_VISIBLE_DEVICES="" python trace.py)
bash lora.sh
cp lora/case.pkl.gz cpu/lora/
```

The CPU trace for four blocks uses `src`. The LoRA trace uses `lora/src`.
The two MLA rotary exports include the layer input and both cache references.
Keep the complete generated tensor files through verification. The 8B verification
outputs go under `verification/` relative to their runner, so allow enough scratch space.

## Fresh 8-GPU searches

Run in the CPU environment. Commands are independent once the LoRA graph is captured.
Record elapsed time from graph construction through the final freeze for each workload.

```bash
(cd cpu && bash search.sh C8 c8)
(cd cpu && bash search.sh C7 c7)
(cd cpu && bash chunk.sh C7 chunk512)
(cd cpu && bash run8.sh)
(cd cpu && bash runlora.sh >lora/search.log 2>&1)
cp cpu/c8/winner.json four/
cp cpu/c7/winner.json decode/
cp cpu/chunk512/winner.json chunk/
cp cpu/lora/winner.json lora/
(cd cpu/eight && sha256sum -c frozen.sha256)
cp cpu/eight/{full8.json,case.pkl.gz,full_graph.pkl.gz,ends.json,training-plan.json.gz,exterior.pkl.gz,frozen.sha256} eight/accumulated/
cp cpu/eight/case.pkl.gz eight/verify/
```

The [8B search](workspace/cpu/run8.sh) traces the full model and searches the decoder,
then composes the repeated layers with the embedding, loss and update graph. `full8.json`
is the decoder plan. `training-plan.json.gz` records the composition. The LoRA graph
has its own [solver entry](workspace/cpu/lora/solve.py). Both MLA cases use C7.
The chunk version includes a nonzero cache offset and a 512-token query.

## 8-GPU execution

Switch back to the GPU environment. Inspect each exit status, numerical checks and
recorded configuration before interpreting timings. The commands are grouped by
workload. Run diagnostic and failing arms separately so their failures remain visible.

### 8B

```bash
bash queue.sh ak8-accumulated bash accumulated.sh accumulated verify
bash queue.sh ak8-accumulated-ref bash accumulated.sh accumulated reference
bash queue.sh ap8-verify bash verify8.sh ap
```

The AP verifier writes `eight/verify/ap-trace.txt` and `ap-graph.txt` before its
eager/replay comparison. The historical AP verification failed that comparison.
The separate timing series below compares those graph dumps to the newly searched AP
graphs. Graph identity alone cannot establish numerical equivalence.

```bash
bash "$timing/commands.sh"
```

The order is AK, AP, TorchTitan TP, TorchTitan AsyncTP, then the reverse order.
The timing drivers use three warmup pairs and nine measured pairs. Within a pair
the second step inherits the first update. Each new pair restores the initial state.
The AK accumulated runner is used only for AK, and the timing directory's AP runner
only for AP. The TorchTitan launcher uses `-m torchtitan.train` with the supplied configs.

### 70B and LoRA

```bash
bash queue.sh tt-source bash tt_source.sh four_tp
bash queue.sh tt-raw bash tt_raw.sh four_tp
bash queue.sh ex2-export bash "$expert/tt.sh" four_tp export_tt
bash queue.sh ap-four-2 bash four.sh four ap ap2
bash queue.sh ap-lora-1 bash four.sh lora ap ap1
bash native_pair.sh
bash train_pairs.sh lora ap1
bash "$expert/tt_a.sh"
bash "$expert/tt_b.sh"
bash queue.sh ab8-A-tt-lora_tp bash "$study/n8/tt.sh" lora_tp tt_lora
bash queue.sh ab8-B-tt-lora_tp bash "$study/n8/tt.sh" lora_tp tt_lora
```

The first two TorchTitan runs capture initialization and raw gradient boundaries.
`export_tt` checks the decoder tensors and writes the native checkpoint used by
`tt_events`. The AP placement directories `ap2` and `ap1` are local to this invocation.
AK and AP use three warmups and twelve groups of eight CUDA Graph replays.
Check the full four-block time separately from the middle-block markers in `central.py`.
Native TorchTitan boundaries are observed inside Trainer. Its LoRA transform shares A
across fused projections, whereas the AK/AP adapters are separate. The number of trainable
tensors and the input-gradient boundary differ. Report that comparison separately.

### MLA

```bash
bash queue.sh ap-decode-1 bash mla.sh decode ap1
bash queue.sh ap-chunk-1 bash mla.sh chunk ap1
```

These drivers also generate `cache.pt` and compare the prefix and inputs against the
export. The historical decode AP launch was interrupted after writing its graph.
`restore_mla.sh` requires the current run's graph and solution. The chunk AP arm hit a
metadata assertion. Inspect the failure and retain it. AK timing can run independently.

```bash
bash mla_pairs.sh decode
bash queue.sh A-chunk-ak bash mla_measure.sh chunk A
bash queue.sh B-chunk-ak bash mla_measure.sh chunk B
bash queue.sh ex2-fa3-hf bash "$expert/hf.sh" decode fa3-hf
bash queue.sh ex2-B-fa3-hf bash "$expert/hf_b.sh" decode B-fa3-hf
bash queue.sh ex2-chunk-meta bash "$expert/ap.sh" chunk chunk-meta
bash queue.sh ex2-chunk-hf bash "$expert/chunk_hf.sh" chunk chunk-hf
```

AK and AP use three warmups and seven groups of twenty replays. Inspect the output,
both cache writes and the untouched prefix. The AP FA3 chunk trace encountered dynamic
control flow. Neither failed AP arm supplies a valid chunk timing.

For Megatron use the GPU environment without the optional FlashMLA extension first.
The saved checkpoint allows the fused projection arm to reload the same model.

```bash
bash queue.sh ex2-mg-save bash "$expert/mg_save.sh" decode --no-gradient-accumulation-fusion --inference-dynamic-batching-buffer-size-gb 1
bash "$expert/capacity.sh"
```

For the absorbed decode series, the original build scripts fetch pinned FlashMLA
`b7643bd54521f563b839b98289b5cd048c062ba2` and use `uv` to install its wheel under
the run directory. This step requires the CUDA toolkit and compiler. `go8.sh` also
requests a separate Nsight Systems trace.

```bash
bash "$study/fetch.sh"
bash "$study/build_cccl.sh"
bash "$study/go8.sh"
```

Megatron uses the native dynamic inference engine and latent KV cache. Keep replicated
and fused down-projection rows separate. Megatron request processing, initialization
and physical cache layout differ from the isolated layer harness. These rows describe
a system reference and cannot establish an identical-input kernel comparison.

## 2 and 4 GPUs

Use the shared exports and native checkpoints from above. Capture fresh graphs with
the GPU software environment, then switch to the CPU environment.

```bash
bash "$study/traces.sh"
(cd "$study" && for n in 2 4; do
    for task in four lora eight decode chunk; do
        bash search.sh "$n" "$task" || exit 1
    done
    for task in decode chunk; do
        cp "n$n/$task/search/winner.json" "n$n/$task/"
    done
done)
```

In the GPU environment run the original groups below. They create links for the shared
inputs, and the TT group also includes the 8-GPU LoRA jobs. When running all GPU counts,
omit the two standalone 8-GPU TT LoRA commands above to avoid reusing their log names.

```bash
bash "$study/go-four.sh"
bash "$study/go-eight.sh"
bash "$study/go-mla.sh"
bash "$study/go-mg.sh"
bash "$study/go-tt.sh"
```

Several original batch scripts deliberately continue after individual errors.
Read the per-job `logs/*.exit` and matching `.log`, including any missing second arm.
The original 2-GPU full 8B runs and 4-GPU AK 8B run exhausted memory.
A missing result, failed verification or OOM is never a timing sample.
The 1B/3B scaling study and later motivation experiments are separate from these five workloads.
