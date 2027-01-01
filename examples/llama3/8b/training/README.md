# Full training step

Follow the [shared setup](../../../README.md). Choose `llama3/1b/training` for 2 GPUs, `llama3/3b/training` for 4 or `llama3/8b/training` for 8 or 16. The only optional search argument is the GPU count. Each size uses one 16,384-token sequence, BF16 weights and FP32 Adam state. The smaller models tie the embedding and LM head. The 8B model has a separate head.

Place the original `tokenizer.json` and `data.json` under `inputs/`. Stage `inputs/ap/autoparallel`, `inputs/titan/torchtitan` and matching dependencies for the baselines. The three arms regenerate the same seed-zero weights, RoPE and adjacent token sequences. Check their hashes before pairing results. The AK run needs space for the two-step reference dumps.

The CPU freeze includes `full8.json` for the repeated layer at every size, `ends.json`, `training-plan.json.gz`, the traced case and the exterior bindings. The GPU entry takes one of `ak`, `ap` or `tt`. AK and AP verify and then time the frozen execution. TorchTitan uses TP and asynchronous TP, with CP across hosts. Keep the per-mode logs separate. The timer covers forward, loss, backward and the subsequent optimizer update.

```bash
python "$exp/evaluate.py" "$run"/eval/{ak,ap}.log "$run"/eval/tt/eight_{tp,async}.log
```

Check each exit code, including the independent reference stage, before using a result.
