# AutoKernel examples

Follow the [installation guide](../README.md#getting-started) and use a complete checkout with the H100 data tables. The shell drivers need Bash, GNU tar, Git and Gurobi. LoRA tracing also imports TorchTitan. For GPU replay, prepare a matching CUDA and PyTorch environment with FlashAttention-3 (FA3) and any workload-specific dependencies. See [upstream.sh](../baselines/upstream.sh) for the baseline revisions.

| Workload | Directory | GPUs | Measured boundary |
|---|---|---|---|
| Llama 3.2 1B | [1b](llama3/1b/training/) | 2 | 16 layers, loss, backward, Adam |
| Llama 3.2 3B | [3b](llama3/3b/training/) | 4 | 28 layers, loss, backward, Adam |
| Llama 3 8B | [8b](llama3/8b/training/) | 8, 16 | 32 layers, loss, backward, Adam |
| Llama 3 70B | [dense](llama3/70b/training/) | 2, 4, 8, 16 | Four blocks, forward and backward |
| Llama 3 8B LoRA | [LoRA](llama3/8b/lora/) | 16 | Four blocks, seven independent adapters per block |
| Llama 3 70B LoRA | [LoRA](llama3/70b/lora/) | 2, 4, 8, 16 | Four blocks, seven independent adapters per block |
| DeepSeek V3 MLA | [decode](deepseek_v3/mla/decode/) | 8 | One layer, batch 8 and cache length 8,192 |
| DeepSeek V3 MLA | [chunked prefill](deepseek_v3/mla/chunked_prefill/) | 2, 4, 8, 16 | One layer, 65,536 cached plus 512 new tokens |
| Mistral 7B | [SWA](mistral/7b/swa/) | 2, 4, 8, 16 | One layer, 32,768 tokens, window 4,096 |

## CPU freeze

Start at the repository root. Use a new empty run directory outside the checkout for each search. This example selects a two-host training mesh and runs the search on the CPU.

```bash
exp=$PWD/examples
runs=$(mktemp -d)
run=$runs/llama-70b
w=$exp/llama3/70b/training
mkdir -p "$run"
(cd "$run" && bash "$w/search.sh" 16)
```

[common.sh](common.sh) stages tracked working-tree code and measured tables. A workload overlay can change only model definitions, model dimensions, input sizes and the reference export. Solver, cost, lowering, runtime and measured library files come from the checkout. The log records the revision, effective input sources and elapsed time. A complete run has a zero `run.exit`, `inputs.sha256`, `drivers.sha256` and `frozen.sha256`. The GPU entry checks those files and the workload identity. Use `compare.py` only for independent checks after freezing.

The layer drivers use [e2e.py](e2e.py). They share the spatial solver, lowering, cost and executor. A repeated forward/backward stack uses joint queue refinement and prefetch. A forward-only layer uses the inference search. Full training also traces and binds the exterior graph in [full_step](full_step/). The solver and executor are shared by all variants.

## GPU replay

Transfer the checked run and this revision of `examples/` to the worker. Keep relative driver paths intact and use trusted pickles. Stage dependencies and data under `$run/inputs`. Set `exp`, `w` and `run` to the worker paths. Training takes one engine per invocation. Use `ak` for AutoKernel, `ap` for AutoParallel and `tt` for TorchTitan. For inference, use `execute.sh` for AutoKernel alone. The chunked prefill and sliding-window examples also have an `eval.sh` for comparisons.

```bash
(cd "$run" && bash "$w/eval.sh" ak)
(cd "$run" && bash "$w/eval.sh" ap)
(cd "$run" && bash "$w/eval.sh" tt)
```

[launch.sh](llama3/launch.sh) derives the worker count from the freeze. The supported physical meshes are a single H100 host with 2, 4 or 8 ranks and two hosts with 8 ranks each. A local 2×4 or 4×2 logical mesh stays on one host. For 16 ranks, run the same command on each host from separate copies of one freeze. Set `NODE_RANK` to 0 or 1, identical `MASTER_ADDR` and `MASTER_PORT`, and the appropriate `NCCL_SOCKET_IFNAME` on each host.

Local groups use peer copies and local NCCL. Cross-host groups use the EFA table. NCCL send/receive is available only for a measured movement type, peer pattern and byte count. Native collectives compete in the same search. There is no P2P switch. The [inference launcher](inference.sh) reads the same physical mesh and uses the same rendezvous settings.

Use the same allocation, inputs and environment for all arms of a comparison. Preserve the logs, checksums, hardware UUIDs, timing samples, versions and exit codes. Use [evaluate.py](evaluate.py) on rank-zero logs or inference JSONL files. Report reference failures separately.

For a paired full-step AK replay, set `AK_FA3_DETERMINISTIC=0` (default) or `1` on each worker before launching `eval.sh ak`. This selects the existing FA3 backward argument at execution time. It does not change the search or the native baselines. Replay each mode in its own copy of the same freeze. The independent timer writes `eval/ak/step/time.log`. Check the enclosing arm exit and reference logs before reporting validation status.
