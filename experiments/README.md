# AutoKernel experiments

## Evaluation

| Workload | Entry points |
|---|---|
| Weak scaling, full training step | [1B · 2 GPUs](llama3/1b/training/), [3B · 4 GPUs](llama3/3b/training/), [8B · 8 and 16 GPUs](llama3/8b/training/) |
| Llama 3 70B, four training blocks | [training/eval.sh](llama3/70b/training/eval.sh) · [setup](llama3/70b/README.md) |
| Llama 3 70B, four LoRA blocks | [lora/eval.sh](llama3/70b/lora/eval.sh) · [setup](llama3/70b/README.md) |
| DeepSeek-V3 MLA, chunked prefill | [chunked_prefill](deepseek_v3/mla/chunked_prefill/) |
| Mistral 7B, sliding-window attention | [swa](mistral/7b/swa/) |

Use `python experiments/evaluate.py LOG_OR_JSONL [...]` from the repository root. Each input is summarized separately. Full steps use nine pairs from `timed` or `TT timing`, four-block runs use 12 groups from `samples_ms`, and inference JSONL uses seven groups of 20 replays. Check input equality, validation status and physical GPU allocation before comparing any rows. The summary never pairs runs across batches automatically.

## AutoKernel plan reproduction

See [Motivation experiments](motivation/README.md) for the fixed Llama 3 comparisons, archived measurements, figures and reproduction commands. These experiments run independently of plan search.

Each row has a CPU `search.sh` and an 8-GPU `execute.sh`. Launch either script with Bash from the run directory. The search uses the current working tree, including local source edits, and the checkout's H100 measurements. Each experiment has its own copy of the source. The [pinned comparison kit](../artifacts/five-workloads/README.md) supplies the shared drivers and the original expert and AutoParallel baselines. The two entry points here run AutoKernel only.

| Directory | Original workload | Frozen output |
|---|---|---|
| [llama3/8b/training](llama3/8b/training/) | Llama 3 8B, B1 × 16,384, all 32 blocks, embedding, loss, backward, Adam | `full8.json` (decoder and schedule), `ends.json`, `training-plan.json.gz` |
| [llama3/70b/training](llama3/70b/training/) | Llama 3 70B, B1 × 16,384, four blocks forward and backward including dX and dW | `search/winner.json` |
| [llama3/70b/lora](llama3/70b/lora/) | Same four blocks with frozen base, seven independent adapter pairs per block, rank 8, alpha 16 | `search/winner.json` |
| [mistral/7b/swa](mistral/7b/swa/) | Mistral 7B v0.1, B1 × 32,768, causal window 4096, first block forward | `winner.json`, selection log and all three mesh winners |
| [deepseek_v3/mla/decode](deepseek_v3/mla/decode/) | DeepSeek-V3 layer 0, B8, 8,191 cached positions and one new token | `search/winner.json` |
| [deepseek_v3/mla/chunked_prefill](deepseek_v3/mla/chunked_prefill/) | DeepSeek-V3 layer 0, B1, 65,536 cached positions and 512 new tokens | `search/winner.json` |

## Rebuild plans

Use a full Linux checkout with `autokernel/data`, an active Python environment, GNU tar, patch, coreutils and a working Gurobi license. The CPU runs used Python 3.11.14, PyTorch 2.15.0+cpu, Transformers 5.22.2, NumPy 2.4.6 and Gurobi 13.0.3. Keep other AutoKernel checkouts off PYTHONPATH. LoRA also needs the original TorchTitan source and its Python dependencies. Use the [kit's upstream revisions](../artifacts/five-workloads/workspace/upstream.sh). In particular the trace imports TorchTitan's linear LoRA transform.

Start at the repository root. Choose a new output path on the compute host. The following example runs one workload.

```bash
exp=$PWD/experiments
runs=/path/to/new/run
mkdir -p "$runs/dense"
(cd "$runs/dense" && bash "$exp/llama3/70b/training/search.sh")
```

For the entire set use a fresh parent and the same directory names as the table.

```bash
set -e
exp=$PWD/experiments
runs=/path/to/another/new/run
for script in "$exp"/*/*/*/search.sh; do
    task=$(dirname "${script#"$exp"/}")
    mkdir -p "$runs/$task"
    (cd "$runs/$task" && bash "$script")
done
```

Each search writes `inputs.sha256`, its source tree under `src/`, `run.log`, `run.exit` and the final `frozen.sha256`. Inspect `decoder.log` for 8B and `search.log` next to each other candidate plan. The logs record solver progress, the selected time splits and elapsed time. A zero exit requires successful graph construction and the existing CPU plan checks. Rerun failed jobs in new empty directories.

The workload patches restore the inputs of the original experiments within their private source copies. The 8B overlay also supplies six library records. The chunked MLA patch carries the original cache offset through causal attention on the current sliding-window implementation. SWA searches 8, 2×4 and 4×2 and selects the lowest predicted makespan within this run. None of the searches reads an archived candidate, checkpoint, winning plan or timing result.

## Compare only after freezing

Use the directory that contains the historical `winner.json`, or the three original 8B plan files. The comparison prints Markdown. It verifies the current file checksums before opening the archive, compares JSON fields and reports SHA-256 over decompressed bytes for gzip. For 8B check all three rows, including the decoder's physical schedule. A changed program, task list or schedule should be described separately. The same number of temporal splits can occur in different programs.

```bash
python "$exp/compare.py" "$runs/dense" /path/to/archived/c8
```

The five-workload archive maps 8B to `eight`, dense 70B to `c8`, LoRA to `lora`, decode to `c7` and chunked prefill to `chunk512`. SWA has a separate archive with the root winner. Time-limited searches can return different candidate pools across machines or CPU loads. Keep all independent results when repeating a run.

## Execute a frozen plan

Transfer the completed run including `src/` and its manifests to the GPU node. Bring the drivers with `cp -RL experiments /path/to/stage/` or `rsync -aL experiments/ HOST:stage/experiments/` to resolve links to the shared source files. Use trusted, newly generated pickles only. Activate the [GPU environment](../artifacts/five-workloads/gpu-environment.txt) with Hopper FA3, eight available H100s and the original PyTorch CUDA version. The SWA build needs local attention enabled. Training needs backward support. The MLA kernels require the original QV support.

Prepare the following files under the individual run directory before launching.

- **8B** uses `inputs/tokenizer.json` and `inputs/data.json`. The [recorded checksums](llama3/8b/training/data.sha256) cover the source files and the seeded weights, tokens and rotary tensors generated on the GPU host. Reserve space for the two-step verification dumps.
- **70B dense** reads `inputs/tt-raw/` containing the four original layers' `base-model.layers.*.pt`, `X0-*.pt` and `dX4-*.pt`. Use the original input export or reproduce it with the [TorchTitan raw boundary driver](../artifacts/five-workloads/workspace/tt_raw.sh) following the kit's input preparation. No search consumes these tensors.
- **70B LoRA** needs `inputs/titan/torchtitan/` and the matching dependencies. Its driver initializes the adapters and frozen weights independently.
- **SWA and MLA** generate the Hugging Face reference and rotary inputs for the specified context during execution.

```bash
(cd "$runs/dense" && bash "$exp/llama3/70b/training/execute.sh")
```

Run one job per node at a time. The script checks the plan and source manifests before creating `gpu/`. Preserve `gpu/run.log`, `gpu/run.exit` and the workload-specific outputs. 8B runs verification, reference checks and step timing in `gpu/accumulated/`. The four-block drivers record eager, captured and post-timing checks plus `samples_ms` and a separate marked replay. Inference writes `gpu/results.jsonl`. Record the exact GPU allocation with each result. Compare performance only within a matched allocation and input contract. CPU plan identity by itself establishes neither numerical equivalence nor step latency.

## Aggregate runs

Pass each run directory containing `gpu/`. The table keeps each measurement boundary separate. Missing or failed runs are reported on stderr and cause a nonzero exit. Keep the logs and GPU IDs alongside the table.

```bash
python "$exp/summarize.py" "$runs"/*/*/* >"$runs/timings.md"
```

For 8B each sample is one of two consecutive steps in a pair. Each step uses the maximum event time over ranks. The four-block and inference drivers use the maximum rank time per replay in a group of 8 or 20 replays. The range is the observed minimum and maximum across samples. The four-block `ready_ms` markers come from a separate replay and are excluded from the table.

## Baseline drivers

The 8B [verification](llama3/8b/training/verify) and [timing](llama3/8b/training/timing) drivers, the [70B](llama3/70b) AP and TorchTitan files, and the [MLA](deepseek_v3/mla) AP and Megatron files are relative links to shared sources. Keep the checkout intact. Use the [original setup and launch commands](../artifacts/five-workloads/README.md) for their working directories, exported inputs and dependencies.

The [SWA baselines](mistral/7b/swa/baselines) use the same `rotary.pt` and private Mistral source as the AutoKernel run. With the upstream AutoParallel and TorchTitan packages in the environment, run from the SWA `gpu/` directory. Set `exp` to the absolute path of the staged experiments directory. Each output directory must be new.

```bash
source ./env.sh
drivers="$exp/mistral/7b/swa/baselines"
launch=(python -m torch.distributed.run --standalone --nproc-per-node=8)
mkdir ap-results
"${launch[@]}" "$drivers/ap_run.py" ap-results
for mode in tp_sp async_tp allgather ulysses; do
    mkdir "$mode"
    "${launch[@]}" "$drivers/titan_swa.py" "$mode/results.jsonl" rotary.pt \
        --mode "$mode" --attn varlen_default --action time
done
```
