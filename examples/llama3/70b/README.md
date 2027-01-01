# Llama 3 70B four-block training

Use the [shared setup](../../README.md). Set `w=$exp/llama3/70b/training` for dense or `w=$exp/llama3/70b/lora` for LoRA. Pass 2, 4, 8 or 16 to `search.sh`. The default is 8. Both models use one sequence of 16,384 tokens. The timer covers forward and backward through four blocks, excluding the optimizer.

Dense training uses the original eight-part TorchTitan input export in `inputs/tt-raw/`. It contains four layers of `base-model.layers.*.pt`, `X0-*.pt` and `dX4-*.pt`. The eight source files per boundary describe one fixed input at every GPU count. To prepare that export, stage [tt_raw.py](tt_raw.py) alongside [tt_cases.py](../tt_cases.py) and the input assets under `eight/`. Use its `four_tp` recipe with TorchTitan on eight ranks. LoRA generates frozen weights and seven independent rank-8, alpha-16 adapters per layer for Q, K, V, O, Gate, Up and Down. The matching TorchTitan adapter splits its fused projections.

Provide the matching dependencies under `inputs/deps`, `inputs/titan/torchtitan` and `inputs/ap/autoparallel`. The TT-only patches affect the native baseline. All arms read the same traced case and check the per-layer input digests. The AK arm reads `search/winner.json`. The launch topology comes from this freeze, including for baseline replay.

```bash
python "$exp/evaluate.py" "$run"/eval/{ak,ap,tt}.log
```

Keep the twelve eight-replay groups and the separate output-ready measurements. Exclude fused four-adapter LoRA baselines when comparing with the seven-adapter model.
