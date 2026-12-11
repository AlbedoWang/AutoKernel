# P4 native-baseline audit: execute.py (fused) vs TorchTitan and DeepSpeed-Ulysses, C4 / C6, S=32768

Measured 2026-12-10 in one batch (`box_p4.sh`; outputs in `box/out/`) on one 8xH100 box with NVLS on.  The user's P3 rules apply:
- same model and shapes (HF configs matched field for field, `native_baselines/out/summary.txt`);
- numeric gate before timing;
- both weight conventions;
- both attention backends.

This page reports the measurements; it does not choose the next step.

**Fairness notes**
- **Weights.**
  - Ours: every weight starts 1/8-sharded (the plans' weight starts) and is moved inside the timed iteration.
  - TorchTitan: 1/8 by tensor parallelism.
  - DeepSpeed-Ulysses 1/N: FSDP2 `fully_shard`, with the all-gathers inside each forward.
  - DeepSpeed-Ulysses Replicated: full weights resident. It is the ideal upper bound, not a same-convention arm.
- **Attention backend.**
  - Ours: cuDNN SDPA (execute.py's leaf).
  - Matched: Ulysses uses `sdpa_kernel(CUDNN_ATTENTION)`; TorchTitan uses varlen with `sdpa_backends=["CUDNN_ATTENTION"]`.
  - C6 TorchTitan matched = n/a. Torch's varlen cuDNN forward accepts (q, v) head dims above 128 only on SM100 (`torch/nn/attention/varlen.py:91-105`), and MLA here is (192, 128).
  - Native defaults, as recorded from the kernels that ran: TorchTitan varlen tries cuDNN first, then FA3 (c3d14b2, built for titan_env, `native_baselines/env/fa3_titan.txt`). That resolves to cuDNN on C4 and FA3 on C6. Ulysses' SDPA default is cuDNN in both cases.
  - So the C6 pairs (2) and (3) set cuDNN against FA3. Pair (1) is cuDNN against cuDNN.
- **cos / sin.** Every arm runs the upstream rotary tables, our execute.py included (`--rotary`). There is one fp32 reference: execute.py's reference vs the export's = 0.000e+00.
- **Flavor cap.** TorchTitan's DeepSeek-V3 671B flavor caps context at 16384 (`deepseek_v3/flavors.py:785`). S=32768 calls the flavor function directly (accepted). The flavors' RoPE scaling is turned off to match the HF configs.
- **NCCL.** execute.py sets NCCL_GRAPH_REGISTER=0 and NCCL_GRAPH_MIXING_SUPPORT=0 (`autokernel/runtime/nccl_env.py`). The natives run under both:
  - the same two settings (used for the tax);
  - NCCL defaults (side column; within 0.7% of the same-settings numbers).
- **Compile.**
  - Ulysses: `torch.compile` of the HF layer.
  - TorchTitan main: its local_compile regions only.
  - Ours: the fused groups, compiled by Inductor.
  - Every arm runs under inference mode.
- **Timing.** Every arm uses `runtime/harness.time_graph`: CUDA graph, 3 warm-up replays, 7 trials x 20 replays, each trial taken as the slowest of the 8 ranks. Reported: median (fastest-slowest of the 7 trials). Every arm captured cleanly, so no eager timing was needed.
- **nsys.**
  - Each iteration's wall is split exclusively by priority: attention > GEMM + relayout > elementwise / fused > unclassified > communication + sync. Time with no GPU work is idle.
  - "Communication" therefore counts only its exposed part.
  - Kernel name → bucket: `h100_anchor/nsys_split.py` `BUCKET_RULES` and `bucket()`. Peer-to-peer memcpy → communication; other memcpy → relayout; memset → sync.
  - Unclassified is 0.000 ms in all 12 traces. The per-kernel lists are in `box/out/buckets_*.txt`.


### Table A: C4, S=32768, B=1, bf16, 8xH100 (mesh 2x4 for ours)

| arm | backend (attention kernel) | ms median (min-max of 7 trials) | ms, NCCL defaults | rel_err vs fp32 ref | weights resident / rank | timed as |
|---|---|---|---|---|---|---|
| execute.py fused Search #1 | cuDNN (execute.py leaf) | 5.375 (5.232-5.396) | - | 4.37e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused ulysses|sp | cuDNN (execute.py leaf) | 5.728 (5.629-5.790) | - | 4.37e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused tpsp|sp | cuDNN (execute.py leaf) | 6.802 (6.766-7.283) | - | 4.43e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused static SPMD | cuDNN (execute.py leaf) | 6.647 (6.571-6.693) | - | 4.45e-03 | 1/8 (weight starts) | CUDA graph |
| DeepSpeed-Ulysses 1/N (FSDP2) | matched cuDNN (cuDNN) | 6.372 (6.285-6.882) | 6.382 (6.307-6.833) | 3.67e-03 | 27,264,000 params | cuda_graph |
| DeepSpeed-Ulysses 1/N (FSDP2) | native default (SDPA) (cuDNN) | 6.365 (6.307-6.768) | 6.372 (6.300-6.674) | 3.67e-03 | 27,264,000 params | cuda_graph |
| DeepSpeed-Ulysses Replicated | matched cuDNN (cuDNN) | 5.016 (4.857-5.066) | 5.036 (4.865-5.068) | 3.67e-03 | 218,112,000 params | cuda_graph |
| DeepSpeed-Ulysses Replicated | native default (SDPA) (cuDNN) | 5.022 (4.878-5.054) | 5.049 (4.857-5.077) | 3.67e-03 | 218,112,000 params | cuda_graph |
| TorchTitan AsyncTP | matched cuDNN (varlen) (cuDNN) | 6.791 (6.723-7.362) | 6.789 (6.725-7.253) | 4.08e-03 | 27,271,168 params | cuda_graph |
| TorchTitan AsyncTP | native default (varlen) (cuDNN) | 6.789 (6.726-7.333) | 6.782 (6.736-7.282) | 4.08e-03 | 27,271,168 params | cuda_graph |
| TorchTitan TP+SP | matched cuDNN (varlen) (cuDNN) | 7.739 (7.707-7.742) | 7.749 (7.729-7.758) | 4.23e-03 | 27,271,168 params | cuda_graph |
| TorchTitan TP+SP | native default (varlen) (cuDNN) | 7.738 (7.715-7.762) | 7.746 (7.721-7.768) | 4.23e-03 | 27,271,168 params | cuda_graph |

pure runtime tax per same-strategy pair, (execute - native) / native, NCCL as execute.py sets it:
- execute.py fused ulysses|sp 5.728 ms vs DeepSpeed-Ulysses 1/N (FSDP2), matched cuDNN 6.372 ms: -10.1%
- execute.py fused tpsp|sp 6.802 ms vs TorchTitan TP+SP, matched cuDNN (varlen) 7.739 ms: -12.1%
- (cross-strategy, not a tax) Search #1 5.375 ms vs the fastest native, DeepSpeed-Ulysses Replicated, matched cuDNN 5.016 ms: +7.2%

### Table B: C6, S=32768, B=1, bf16, 8xH100 (mesh 2x4 for ours)

| arm | backend (attention kernel) | ms median (min-max of 7 trials) | ms, NCCL defaults | rel_err vs fp32 ref | weights resident / rank | timed as |
|---|---|---|---|---|---|---|
| execute.py fused Search #1 | cuDNN (execute.py leaf) | 19.320 (18.708-20.788) | - | 3.68e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused ulysses|sp | cuDNN (execute.py leaf) | 21.148 (21.066-21.801) | - | 3.63e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused tpsp|sp | cuDNN (execute.py leaf) | 20.108 (19.742-21.479) | - | 3.63e-03 | 1/8 (weight starts) | CUDA graph |
| execute.py fused static SPMD | cuDNN (execute.py leaf) | 21.348 (20.953-21.557) | - | 3.68e-03 | 1/8 (weight starts) | CUDA graph |
| DeepSpeed-Ulysses 1/N (FSDP2) | matched cuDNN (cuDNN) | 22.882 (22.333-23.229) | 22.955 (22.315-23.256) | 3.01e-03 | 72,935,424 params | cuda_graph |
| DeepSpeed-Ulysses 1/N (FSDP2) | native default (SDPA) (cuDNN) | 22.839 (22.320-23.286) | 22.946 (22.336-23.276) | 3.01e-03 | 72,935,424 params | cuda_graph |
| DeepSpeed-Ulysses Replicated | matched cuDNN (cuDNN) | 19.471 (18.850-20.880) | 19.388 (18.837-20.950) | 3.01e-03 | 583,483,392 params | cuda_graph |
| DeepSpeed-Ulysses Replicated | native default (SDPA) (cuDNN) | 19.435 (18.850-20.950) | 19.417 (18.858-21.021) | 3.01e-03 | 583,483,392 params | cuda_graph |
| TorchTitan AsyncTP | native default (varlen) (FA3) | 19.159 (18.632-21.165) | 19.142 (18.619-21.133) | 3.51e-03 | 86,196,224 params | cuda_graph |
| TorchTitan TP+SP | native default (varlen) (FA3) | 21.519 (20.828-22.434) | 21.651 (20.898-22.317) | 3.68e-03 | 86,196,224 params | cuda_graph |
| TorchTitan TP+SP / AsyncTP | matched cuDNN (varlen) | n/a: torch varlen cuDNN forward takes (q, v) head dims > 128 on SM100 only (torch/nn/attention/varlen.py:91-105); (192, 128) here | - | - | - | - |

pure runtime tax per same-strategy pair, (execute - native) / native, NCCL as execute.py sets it:
- execute.py fused ulysses|sp 21.148 ms vs DeepSpeed-Ulysses 1/N (FSDP2), matched cuDNN 22.882 ms: -7.6%
- execute.py fused tpsp|sp 20.108 ms vs TorchTitan TP+SP, native default (varlen) 21.519 ms: -6.6%
- (cross-strategy, not a tax) Search #1 19.320 ms vs the fastest native, TorchTitan AsyncTP, native default (varlen) 19.159 ms: +0.8%

### Four-bucket breakdowns (nsys --cuda-graph-trace=node, graph replays, critical rank = the rank with the longest median iteration, ms per iteration)

C4: (1) ulysses|sp vs ulysses_C4_fsdp_cudnn; (2) tpsp|sp vs titan_C4_tp_sp_varlen_cudnn; (3) Search #1 vs ulysses_C4_replicated_cudnn (the case's fastest native); critical ranks 6 / 3, 7 / 4, 5 / 2

| bucket | (1) ours | native | diff | (2) ours | native | diff | (3) ours | native | diff |
|---|---|---|---|---|---|---|---|---|---|
| attention kernels | 1.822 | 1.840 | -0.018 | 1.850 | 1.979 | -0.129 | 1.885 | 1.849 | +0.036 |
| GEMM + relayout | 2.370 | 2.713 | -0.343 | 2.875 | 2.478 | +0.397 | 2.412 | 2.397 | +0.015 |
| elementwise / fused MacroOp | 0.255 | 0.244 | +0.011 | 0.297 | 0.272 | +0.025 | 0.270 | 0.237 | +0.033 |
| communication (CE / NCCL / symm_mem) + sync | 0.962 | 1.423 | -0.461 | 1.666 | 2.976 | -1.311 | 0.560 | 0.181 | +0.378 |
| idle (no GPU work) | 0.207 | 0.039 | +0.168 | 0.126 | 0.038 | +0.087 | 0.186 | 0.032 | +0.154 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| iteration wall | 5.625 | 6.260 | -0.635 | 6.811 | 7.737 | -0.926 | 5.299 | 4.698 | +0.600 |

C6: (1) ulysses|sp vs ulysses_C6_fsdp_cudnn; (2) tpsp|sp vs titan_C6_tp_sp_varlen_default; (3) Search #1 vs titan_C6_async_tp_varlen_default (the case's fastest native); critical ranks 3 / 5, 6 / 5, 4 / 3

| bucket | (1) ours | native | diff | (2) ours | native | diff | (3) ours | native | diff |
|---|---|---|---|---|---|---|---|---|---|
| attention kernels | 9.512 | 8.686 | +0.825 | 9.456 | 7.001 | +2.455 | 9.779 | 7.003 | +2.776 |
| GEMM + relayout | 7.231 | 7.654 | -0.423 | 7.570 | 7.690 | -0.119 | 7.177 | 8.146 | -0.969 |
| elementwise / fused MacroOp | 0.441 | 0.498 | -0.057 | 0.478 | 0.628 | -0.150 | 0.538 | 0.627 | -0.089 |
| communication (CE / NCCL / symm_mem) + sync | 4.083 | 5.144 | -1.062 | 2.192 | 5.104 | -2.912 | 1.005 | 2.233 | -1.228 |
| idle (no GPU work) | 0.542 | 0.054 | +0.488 | 0.226 | 0.055 | +0.172 | 0.717 | 0.146 | +0.571 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| iteration wall | 21.635 | 22.047 | -0.411 | 19.939 | 20.480 | -0.541 | 18.919 | 18.169 | +0.751 |

### TorchTitan varlen gates at S=1024 (band C4 2.5e-2, C6 1.0e-2)

- torchtitan_tp_sp C4 varlen_cudnn: rel_err 6.240e-03, graph captured (cuDNN)
- torchtitan_tp_sp C4 varlen_default: rel_err 6.240e-03, graph captured (cuDNN)
- torchtitan_async_tp C4 varlen_cudnn: rel_err 5.987e-03, graph captured (cuDNN)
- torchtitan_async_tp C4 varlen_default: rel_err 5.987e-03, graph captured (cuDNN)
- torchtitan_tp_sp C6 varlen_default: rel_err 3.748e-03, graph captured (FA3)
- torchtitan_async_tp C6 varlen_default: rel_err 3.589e-03, graph captured (FA3)
