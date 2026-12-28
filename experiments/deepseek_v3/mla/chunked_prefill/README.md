# DeepSeek-V3 chunked prefill

Time dense decoder layer 0 on one BF16 request with 65,536 cached tokens and 512 new tokens. The forward includes the new KV writes and FFN. Building the prefix, initializing weights and compiling the graph are outside the timer.

Use the [shared setup](../../../README.md) and a new external run directory per GPU count. Start at the checkout root. The default is 8. For 16 GPUs, pass 16 to the search script to select the 2×8 mesh.

```bash
exp=$PWD/experiments
w=$exp/deepseek_v3/mla/chunked_prefill
run=$runs/chunk4
mkdir -p "$run"
(cd "$run" && bash "$w/search.sh" 4)
```

Transfer the completed run and drivers to each host, preserving the shared driver links. For 16 GPUs, use the rendezvous settings in the shared setup and run the same command on both hosts. Set `exp`, `w` and `run` on that host. Stage the [pinned sources](../../../../artifacts/five-workloads/workspace/upstream.sh) at `$run/inputs/ap/autoparallel` and `$run/inputs/mcore/megatron`. Use an environment with Transformer Engine and Hopper FA3 built for QV, paged KV and split attention.

The archived 8-GPU comparison used **AutoParallel with a metadata fix**. Record the exact upstream AP revision and any metadata changes. Keep stock AP failures separate.

```bash
(cd "$run" && bash "$w/eval.sh")
python "$exp/evaluate.py" "$run"/gpu/{,ap/,mg/}results.jsonl
```

`eval.sh` runs AK once from `search/winner.json`, rebuilds and verifies the seed-0 KV prefix, solves AP placement from scratch, then runs native Megatron Core tensor parallelism with paged KV. For AK alone use `execute.sh` in a fresh frozen run. Both commands derive the device count from the plan and use the first N devices.

Keep `gpu/rotary.sha256`, `gpu/cache.log` and the three sets of `run.log`, `run.exit` and `results.jsonl`. AP and Megatron use `gpu/ap/` and `gpu/mg/`. A baseline failure leaves a nonzero status and the next baseline still runs. Compare successful matched runs only. Each sample uses the slowest rank's mean over 20 CUDA Graph replays, with seven samples per system. The attention implementation and physical KV layout can differ by system.
