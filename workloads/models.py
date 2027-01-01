# small: the same upstream modules at reduced widths (head counts divisible by 8); the MLA widths keep the orderings
# the e-graph's eps-Pareto choice depends on at full size (nope (q_lora + kv_lora) < q_lora kv_lora: q_nope W_UK beats
# W_UQ W_UK in FLOPs; v (kv_lora + hidden) < kv_lora hidden: O_lat W_UV then o_proj beats W_UV W_O; nope, v < kv_lora),
# so small and full have the same alternatives (NOTES_check.md).  full: the models' dimensions, prefill 32768 tokens,
# decode batch 8 at an 8192-token cache
_MLA = dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=32, q_lora_rank=128, kv_lora_rank=64,
            qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, intermediate_size=512)
CONFIGS = {"llama_prefill": {"small": dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8,
                                           intermediate_size=512, max_position_embeddings=256),
                             "full": dict(max_position_embeddings=32768)},
           "deepseek_v3_prefill": {"small": dict(_MLA, max_position_embeddings=256),
                                   "full": dict(max_position_embeddings=32768)},
           "deepseek_v3_decode": {"small": dict(_MLA, max_position_embeddings=64), "full": {}},
           # Meta-Llama-3-70B's widths over llama_torch.CONFIG (Llama-3-8B's: the same norm epsilon, RoPE theta and
           # vocabulary), a training sequence of 16384 tokens
           "llama_layer_train": {"small": dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8,
                                               intermediate_size=512, max_position_embeddings=256),
                                 "full": dict(hidden_size=8192, intermediate_size=28672, num_attention_heads=64,
                                              num_key_value_heads=8, max_position_embeddings=16384)}}
BATCH = {"llama_prefill": 1, "deepseek_v3_prefill": 1, "deepseek_v3_decode": 8, "llama_layer_train": 1}
