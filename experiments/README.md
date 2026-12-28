# AutoKernel experiments

Use the `cleanup/experiments` checkout for new evaluation runs. The CPU host needs a full Linux checkout with the H100 data tables, GNU tar, Git, an activated project environment and Gurobi. The LoRA trace also imports TorchTitan. For GPU execution use the matching PyTorch build, FA3 and upstream baseline dependencies. Keep the same physical allocation, input data and environment for every arm of a comparison.

| Workload | Directory | GPUs | Measured boundary |
|---|---|---|---|
| Llama 3.2 1B | [1b](llama3/1b/training/) | 2 | 16 layers, loss, backward, Adam |
| Llama 3.2 3B | [3b](llama3/3b/training/) | 4 | 28 layers, loss, backward, Adam |
| Llama 3 8B | [8b](llama3/8b/training/) | 8, 16 | 32 layers, loss, backward, Adam |
| Llama 3 70B | [dense](llama3/70b/training/) | 2, 4, 8, 16 | Four blocks, forward and backward |
| Llama 3 70B LoRA | [LoRA](llama3/70b/lora/) | 2, 4, 8, 16 | Four blocks, seven independent adapters per block |
| DeepSeek V3 MLA | [chunked prefill](deepseek_v3/mla/chunked_prefill/) | 2, 4, 8, 16 | One layer, 65,536 cached plus 512 new tokens |
| Mistral 7B | [SWA](mistral/7b/swa/) | 2, 4, 8, 16 | One layer, 32,768 tokens, window 4,096 |

The [fixed motivation experiments](motivation/) do not invoke the planner. [MLA decode](deepseek_v3/mla/decode/) remains a separate extension.

## CPU freeze

From this checkout set `exp=$(realpath experiments)` and choose an empty run directory on the CPU host outside the checkout. Each invocation builds a new graph and solves from scratch.

```bash
w=$exp/llama3/70b/training
mkdir -p "$run"
(cd "$run" && bash "$w/search.sh" 16)
```

[common.sh](common.sh) stages tracked working-tree code and measured tables. A workload overlay can change only model definitions, model dimensions, input sizes and the reference export. Solver, cost, lowering, runtime and measured library files come from the checkout. The log records the revision, effective input sources and elapsed time. A complete run has a zero `run.exit`, `inputs.sha256`, `drivers.sha256` and `frozen.sha256`. The GPU entry checks those files and the workload identity. Use `compare.py` only for independent checks after freezing.

All workloads enter [e2e.py](../proto/ir_study/h100_anchor/e2e.py). They share the spatial solver, lowering, cost and executor. A repeated forward/backward stack uses joint queue refinement and prefetch. A forward-only layer uses the inference search. Full training also traces and binds the exterior graph in [full_step](../proto/ir_study/h100_anchor/full_step/). No experiment applies a solver or executor patch.

## GPU replay

Transfer the checked run and this revision of `experiments/` to the worker. Keep relative driver paths intact and use trusted pickles. Stage dependencies and data under `$run/inputs`. Set `exp`, `w` and `run` to the worker paths. Training takes one engine per invocation. Inference runs its comparison through `eval.sh`. For AK alone use `execute.sh`.

```bash
(cd "$run" && bash "$w/eval.sh" ak)
(cd "$run" && bash "$w/eval.sh" ap)
(cd "$run" && bash "$w/eval.sh" tt)
```

[launch.sh](llama3/launch.sh) derives the worker count from the freeze. The supported physical meshes are a single H100 host with 2, 4 or 8 ranks and two hosts with 8 ranks each. A local 2×4 or 4×2 logical mesh stays on one host. For 16 ranks, run the same command on each host from separate copies of one freeze. Set `NODE_RANK` to 0 or 1, identical `MASTER_ADDR` and `MASTER_PORT`, and the appropriate `NCCL_SOCKET_IFNAME` on each host.

Local groups use peer copies and local NCCL. Cross-host groups use the EFA table. NCCL send/receive is available only for a measured movement type, peer pattern and byte count. Native collectives compete in the same search. There is no P2P switch. The [inference launcher](inference.sh) reads the same physical mesh and uses the same rendezvous settings.

Preserve the logs, checksums, hardware UUIDs, timing samples, versions and exit codes. Use [evaluate.py](evaluate.py) on rank-zero logs or inference JSONL files. Report reference failures separately. A historical timing belongs to its original code revision and hardware allocation.

For a paired full-step AK replay, set `AK_FA3_DETERMINISTIC=0` (default) or `1` on each worker before launching `eval.sh ak`. This selects the existing FA3 backward argument at execution time. It does not change the search or the native baselines. Replay each mode in its own copy of the same freeze. The independent timer writes `eval/ak/step/time.log`. Check the enclosing arm exit and reference logs before reporting validation status.
