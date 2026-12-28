# DeepSeek-V3 chunked prefill

Time dense decoder layer 0 on one BF16 request with 65,536 cached tokens and 512 new tokens. The forward includes the new KV writes and FFN. Building the prefix, initializing weights and compiling the graph are outside the timer.

Use the [shared setup](../../../README.md) and a new external run directory per GPU count. Start at the checkout root. The default is 8. The 2 and 4 GPU launch paths still need hardware verification. The inference executor rejects multi-node plans, so 16 GPUs is pending.

```bash
exp=$PWD/experiments
w=$exp/deepseek_v3/mla/chunked_prefill
run=$runs/chunk4
mkdir -p "$run"
(cd "$run" && bash "$w/search.sh" 4)
```

Transfer the completed run and drivers to one idle H100 host, resolving the shared driver links. Set `exp`, `w` and `run` on that host. Stage the [pinned sources](../../../../artifacts/five-workloads/workspace/upstream.sh) at `$run/inputs/ap/autoparallel` and `$run/inputs/mcore/megatron`. Use an environment with Transformer Engine and Hopper FA3 built for QV, paged KV and split attention.

The archived 8-GPU comparison used **AutoParallel with a metadata fix**. To reproduce this variant, stage the `meta/autoparallel` copy in `archive/runs/cost-fix-828b3b6-20261222/mla-512-e2e` on pro6000. Its four-line FakeTensor change is recorded in `archive/runs/ak-mla-compare-20261216/metadata.patch`. The launcher leaves AP unchanged and logs the loaded `graph_utils.py` digest. Keep stock AP failures separate.

```bash
(cd "$run" && bash "$w/eval.sh")
python "$exp/evaluate.py" "$run"/gpu/{,ap/,mg/}results.jsonl
```

`eval.sh` runs AK once from `search/winner.json`, rebuilds and verifies the seed-0 KV prefix, solves AP placement from scratch, then runs native Megatron Core tensor parallelism with paged KV. For AK alone use `execute.sh` in a fresh frozen run. Both commands derive the device count from the plan and use the first N devices.

Keep `gpu/rotary.sha256`, `gpu/cache.log` and the three sets of `run.log`, `run.exit` and `results.jsonl`. AP and Megatron use `gpu/ap/` and `gpu/mg/`. A baseline failure leaves a nonzero status and the next baseline still runs. Compare successful matched runs only. Each sample uses the slowest rank's mean over 20 CUDA Graph replays, with seven samples per system. The attention implementation and physical KV layout can differ by system.
