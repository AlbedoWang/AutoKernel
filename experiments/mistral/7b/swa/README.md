# Mistral 7B v0.1 sliding-window attention

Measure the first decoder block forward on one BF16 document of 32,768 tokens with a causal window of 4,096 including the current token. There is no KV cache. AK, AutoParallel and TorchTitan use the same seed-0 weights, token order, rotary inputs and reference. AK uses fixed-length FA3. AP and TorchTitan use the variable-length FA3 interface.

Start at the checkout root using the [shared setup](../../../README.md) and a new external directory for each GPU count. For 8 GPUs (default) the CPU search considers 8, 2×4 and 4×2, then freezes the lowest predicted makespan from this run. For 2 or 4 GPUs it searches one flat mesh. For 16 GPUs, pass 16 to the search script to select the 2×8 mesh.

```bash
exp=$PWD/experiments
w=$exp/mistral/7b/swa
run=$runs/swa4
mkdir -p "$run"
(cd "$run" && bash "$w/search.sh" 4)
```

Transfer the completed run and drivers to each host, preserving the shared links. For 16 GPUs, use the rendezvous settings in the shared setup and run the same command on both hosts. Set `exp`, `w` and `run` on that host. Stage [pinned stock AP and TorchTitan](../../../../artifacts/five-workloads/workspace/upstream.sh) at `$run/inputs/ap/autoparallel` and `$run/inputs/titan/torchtitan`. Use Hopper FA3 built with local attention.

```bash
(cd "$run" && bash "$w/eval.sh")
python "$exp/evaluate.py" "$run"/gpu/{,ap/,tp_sp/,async_tp/,allgather/,ulysses/}results.jsonl
```

`eval.sh` runs AK once from `winner.json`, solves AutoParallel placement from scratch and evaluates the four expert TorchTitan candidates on the same first N devices. For AK alone use `execute.sh` in a fresh frozen run. TorchTitan uses its Llama 3 block with Mistral dimensions, RoPE and sliding-window attention. The original comparison is documented under `archive/runs/swa-perf-eef3978-20261222/METHOD.md` on pro6000.

Keep `selection.log`, `gpu/rotary.sha256` and `run.log`, `run.exit`, `results.jsonl` in `gpu/` for AK and each baseline subdirectory. A failed baseline leaves a nonzero status and the others still run. Each sample uses the slowest rank's mean over 20 CUDA Graph replays, with seven samples per system. Keep all four TT records and identify the fastest valid median at each scale. Report missing candidates alongside the selection.
