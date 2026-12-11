## C4 2x4 tpsp_tpsp (fused), S1 7.548 ms
| op | kind | split (axis x n @ mesh dim) | weights read: start | operand movement into the op | output |
|---|---|---|---|---|---|
| rowwise2 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum9 | einsum | k_proj_weight00 x2 @a / k_proj_weight00 x4 @b | self_attn_q_proj_weight: k_proj_weight00x2/k_proj_weight00x4 | E_000010_e962e10dd9: 56 CE copies, 224.0 MiB per device | complete |
| einsum10 | einsum | k_proj_weight00 x2 @a / k_proj_weight00 x4 @b | self_attn_k_proj_weight: k_proj_weight00x2/k_proj_weight00x4 | E_000010_e962e10dd9: 56 CE copies, 224.0 MiB per device | complete |
| einsum11 | einsum | k_proj_weight00 x2 @a / k_proj_weight00 x4 @b | self_attn_v_proj_weight: k_proj_weight00x2/k_proj_weight00x4 | E_000010_e962e10dd9: 56 CE copies, 224.0 MiB per device | complete |
| attention26 | attention | k_proj_weight00 x2 @a / k_proj_weight00 x4 @b | - | none | complete |
| einsum27 | einsum | k_proj_weight00 x2 @a / k_proj_weight00 x4 @b | self_attn_o_proj_weight: k_proj_weight00x2/k_proj_weight00x4 | none | E_000036_a1684ef83d partial -> nccl:reduce-scatter |
| rowwise31 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum38 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_gate_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | E_000047_fc13bc0c76: 56 CE copies, 224.0 MiB per device | complete |
| einsum40 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_up_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | E_000047_fc13bc0c76: 56 CE copies, 224.0 MiB per device | complete |
| einsum42 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_down_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | none | E_000055_2c0f3c62a4 partial -> nccl:reduce-scatter |

CE copies per moved tensor (all ops): input_layernorm_weight 56, E_000010_e962e10dd9 56, cos 56, sin 56, post_attention_layernorm_weight 56, E_000047_fc13bc0c76 56
## C6 2x4 tpsp_tpsp (fused), S1 21.261 ms
| op | kind | split (axis x n @ mesh dim) | weights read: start | operand movement into the op | output |
|---|---|---|---|---|---|
| rowwise2 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum9 | einsum | s x2 @a / s x4 @b | self_attn_q_a_proj_weight: q_a_proj_weight0x2/q_a_proj_weight0x4 | self_attn_q_a_proj_weight: 56 CE copies, 18.4 MiB per device | complete |
| einsum23 | einsum | s x2 @a / s x4 @b | self_attn_kv_a_proj_with_mqa_weights0: ex2/ex4 | self_attn_kv_a_proj_with_mqa_weights0: 56 CE copies, 6.1 MiB per device | complete |
| einsum24 | einsum | s x2 @a / s x4 @b | self_attn_kv_a_proj_with_mqa_weights1: ex2/ex4 | self_attn_kv_a_proj_with_mqa_weights1: 56 CE copies, 0.8 MiB per device | complete |
| rowwise12 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum19 | einsum | q_b_proj_weight00 x2 @a / q_b_proj_weight00 x4 @b | self_attn_q_b_proj_weight: q_b_proj_weight00x2/q_b_proj_weight00x4 | E_000022_dc899db26a: 56 CE copies, 84.0 MiB per device | complete |
| rowwise27 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum49 | einsum | q_b_proj_weight00 x2 @a / q_b_proj_weight00 x4 @b | self_attn_kv_b_proj_weight: q_b_proj_weight00x2/q_b_proj_weight00x4 | E_000042_2a632d494e: 56 CE copies, 28.0 MiB per device | complete |
| attention53 | attention | q_b_proj_weight00 x2 @a / q_b_proj_weight00 x4 @b | - | none | complete |
| einsum54 | einsum | q_b_proj_weight00 x2 @a / q_b_proj_weight00 x4 @b | self_attn_o_proj_weight: q_b_proj_weight00x2/q_b_proj_weight00x4 | none | E_000072_434a25ce32 partial -> nccl:reduce-scatter |
| rowwise58 | rowwise:sum | s x2 @a / s x4 @b | - | none | complete |
| einsum65 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_gate_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | E_000085_9de7d2fa1e: 56 CE copies, 392.0 MiB per device | complete |
| einsum67 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_up_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | E_000085_9de7d2fa1e: 56 CE copies, 392.0 MiB per device | complete |
| einsum69 | einsum | gate_proj_weight0 x2 @a / gate_proj_weight0 x4 @b | mlp_down_proj_weight: gate_proj_weight0x2/gate_proj_weight0x4 | none | E_000093_445bbbd4eb partial -> nccl:reduce-scatter |

CE copies per moved tensor (all ops): input_layernorm_weight 56, self_attn_q_a_proj_weight 56, self_attn_kv_a_proj_with_mqa_weights0 56, self_attn_kv_a_proj_with_mqa_weights1 56, self_attn_q_a_layernorm_weight 56, E_000022_dc899db26a 56, cos 56, sin 56, self_attn_kv_a_layernorm_weight 56, E_000042_2a632d494e 56, E_000058_c2e7c2005a 56, post_attention_layernorm_weight 56, E_000085_9de7d2fa1e 56
