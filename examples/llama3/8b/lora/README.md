# Llama 3 8B LoRA on two H100 hosts

Use the [CPU freeze and GPU replay procedure](../../../README.md#cpu-freeze) with `w=$exp/llama3/8b/lora` and 16 workers. The model overlay combines the 8B dimensions with the same LoRA transform as the 70B workload. The linked scripts share the four-block runner and checks with [70B LoRA](../../70b/lora/).

The timed region covers forward and backward through four consecutive blocks at batch 1 and sequence length 16,384. The model has width 4,096, MLP width 14,336, 32 query heads and 8 KV heads. Freeze the base model and train a separate rank-8 adapter with alpha 16 on each of Q, K, V, O, Gate, Up and Down. Inputs, frozen weights and adapters come from the shared seeded initializer. The run excludes embeddings, vocabulary projection, loss and optimizer updates.

Use separate copies of the same freeze on the same two hosts for `ak`, `ap` and `tt`. Keep FA3 at the default backward setting. For AP use CP2 × TP8 with [GraphTrainer](../../../graph_trainer.py). For TT use the native seven-adapter transform with CP2 × TP8 and `reshard_after_forward=never`. On each host preserve `eval/<engine>.log`, `eval/<engine>.exit`, the placement files and network logs. Compare the per-layer input digests and GPU UUIDs before comparing timings.
