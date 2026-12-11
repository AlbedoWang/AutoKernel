
### C4, S=32768: timing (CUDA graph, 7 trials x 20 replays, each trial the slowest of 8 ranks; median, min-max of the trials, ms)

| arm | ms | trials min-max | rel_err | attention | weights / rank |
|---|---|---|---|---|---|
| ours fused tpsp_tpsp | 8.553 | 8.530-8.632 | 4.55e-03 | cuDNN | 1/8 starts |
| ours fused tpsp_sp | 6.806 | 6.761-7.107 | 4.43e-03 | cuDNN | 1/8 starts |
| ours fused ulysses_sp | 5.762 | 5.555-5.797 | 4.37e-03 | cuDNN | 1/8 starts |
| ours fused ulysses_sp_replicated | 5.225 | 5.107-5.242 | 4.37e-03 | cuDNN | where read (replicated) |
| ours fused search_1 | 5.390 | 5.261-5.427 | 4.37e-03 | cuDNN | 1/8 starts |
| DeepSpeed-Ulysses 1/N (FSDP2) cudnn | 6.368 | 6.287-6.680 | 3.67e-03 | cuDNN | 27,264,000 params |
| DeepSpeed-Ulysses Replicated cudnn | 5.022 | 4.843-5.049 | 3.67e-03 | cuDNN | 218,112,000 params |
| TorchTitan AsyncTP varlen_cudnn | 6.779 | 6.736-7.258 | 4.08e-03 | cuDNN | 27,271,168 params |
| TorchTitan AsyncTP varlen_default | 6.782 | 6.715-7.436 | 4.08e-03 | cuDNN | 27,271,168 params |
| TorchTitan TP+SP varlen_cudnn | 7.738 | 7.718-7.772 | 4.23e-03 | cuDNN | 27,271,168 params |
| TorchTitan TP+SP varlen_default | 7.728 | 7.715-7.755 | 4.23e-03 | cuDNN | 27,271,168 params |

strictly matched pairs, (execute - native) / native:
- tpsp_tpsp 8.553 vs TorchTitan TP+SP varlen_cudnn (cuDNN) 7.738: +10.5%
- ulysses_sp_replicated 5.225 vs DeepSpeed-Ulysses Replicated cudnn (cuDNN) 5.022: +4.0%
labelled comparisons (not a tax):
- ulysses_sp 5.762 vs DeepSpeed-Ulysses 1/N (FSDP2) cudnn 6.368: -9.5% (L=1, FSDP2 without cross-layer prefetch -- upper bound on the native's cost)
- tpsp_sp 6.806 vs TorchTitan TP+SP varlen_cudnn 7.738: -12.0% (mixed strategy vs TP+SP (not a tax))

### C6, S=32768: timing (CUDA graph, 7 trials x 20 replays, each trial the slowest of 8 ranks; median, min-max of the trials, ms)

| arm | ms | trials min-max | rel_err | attention | weights / rank |
|---|---|---|---|---|---|
| ours fused tpsp_tpsp | 22.921 | 22.687-23.393 | 3.83e-03 | cuDNN | 1/8 starts |
| ours fused tpsp_sp | 20.095 | 19.710-21.522 | 3.63e-03 | cuDNN | 1/8 starts |
| ours fused ulysses_sp | 21.303 | 21.032-21.698 | 3.63e-03 | cuDNN | 1/8 starts |
| ours fused ulysses_sp_replicated | 20.403 | 20.148-21.382 | 3.63e-03 | cuDNN | where read (replicated) |
| ours fused search_1 | 19.233 | 18.806-20.864 | 3.68e-03 | cuDNN | 1/8 starts |
| DeepSpeed-Ulysses 1/N (FSDP2) cudnn | 22.950 | 22.280-23.237 | 3.01e-03 | cuDNN | 72,935,424 params |
| DeepSpeed-Ulysses Replicated cudnn | 19.437 | 18.915-21.038 | 3.01e-03 | cuDNN | 583,483,392 params |
| TorchTitan AsyncTP varlen_default | 19.207 | 18.625-20.990 | 3.51e-03 | FA3 | 86,196,224 params |
| TorchTitan TP+SP varlen_default | 21.588 | 20.914-22.338 | 3.68e-03 | FA3 | 86,196,224 params |

strictly matched pairs, (execute - native) / native:
- tpsp_tpsp 22.921 vs TorchTitan TP+SP varlen_default (FA3) 21.588: +6.2%
- ulysses_sp_replicated 20.403 vs DeepSpeed-Ulysses Replicated cudnn (cuDNN) 19.437: +5.0%
labelled comparisons (not a tax):
- ulysses_sp 21.303 vs DeepSpeed-Ulysses 1/N (FSDP2) cudnn 22.950: -7.2% (L=1, FSDP2 without cross-layer prefetch -- upper bound on the native's cost)
- tpsp_sp 20.095 vs TorchTitan TP+SP varlen_default 21.588: -6.9% (mixed strategy vs TP+SP (not a tax))

### C4: closed buckets (nsys, the critical rank's median-wall iteration, ms) -- strictly matched pairs

| bucket | tpsp|tpsp | TT TP+SP varlen_cudnn | diff | ulysses|sp repl. | DS-U Replicated | diff |
|---|---|---|---|---|---|---|
| attention | 1.851 | 1.981 | -0.130 | 1.838 | 1.836 | +0.002 |
| GEMM + relayout | 3.105 | 2.485 | +0.620 | 2.370 | 2.386 | -0.016 |
| elementwise / fused | 0.333 | 0.272 | +0.061 | 0.241 | 0.242 | -0.000 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| comm (CE / NCCL / symm_mem) + sync kernels | 3.066 | 2.956 | +0.111 | 0.329 | 0.218 | +0.111 |
| idle (no GPU work; our flag waits) | 0.280 | 0.039 | +0.242 | 0.180 | 0.031 | +0.148 |
| comm + sync + idle (merged) | 3.347 | 2.995 | +0.352 | 0.509 | 0.249 | +0.259 |
| iteration wall | 8.637 | 7.733 | +0.904 | 4.958 | 4.713 | +0.245 |

### C6: closed buckets (nsys, the critical rank's median-wall iteration, ms) -- strictly matched pairs

| bucket | tpsp|tpsp | TT TP+SP varlen_default | diff | ulysses|sp repl. | DS-U Replicated | diff |
|---|---|---|---|---|---|---|
| attention | 9.442 | 6.920 | +2.522 | 9.454 | 8.775 | +0.679 |
| GEMM + relayout | 7.918 | 7.586 | +0.331 | 7.047 | 6.754 | +0.293 |
| elementwise / fused | 0.529 | 0.631 | -0.102 | 0.406 | 0.497 | -0.091 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| comm (CE / NCCL / symm_mem) + sync kernels | 4.633 | 5.342 | -0.709 | 2.698 | 2.281 | +0.417 |
| idle (no GPU work; our flag waits) | 0.405 | 0.055 | +0.351 | 1.050 | 0.043 | +1.007 |
| comm + sync + idle (merged) | 5.039 | 5.397 | -0.358 | 3.748 | 2.324 | +1.424 |
| iteration wall | 22.927 | 20.535 | +2.393 | 20.654 | 18.349 | +2.305 |

### C4: the P4 pairs re-split (closed; P4 traces)

| bucket | ulysses|sp | DS-U 1/N | diff | tpsp|sp | TT TP+SP | diff | Search #1 | ulysses_C4_replicated_cudnn | diff |
|---|---|---|---|---|---|---|---|---|---|
| attention | 1.820 | 1.840 | -0.020 | 1.848 | 1.975 | -0.127 | 1.885 | 1.849 | +0.036 |
| GEMM + relayout | 2.364 | 2.713 | -0.350 | 2.875 | 2.475 | +0.400 | 2.424 | 2.398 | +0.026 |
| elementwise / fused | 0.250 | 0.245 | +0.005 | 0.297 | 0.272 | +0.025 | 0.270 | 0.238 | +0.032 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| comm (CE / NCCL / symm_mem) + sync kernels | 0.962 | 1.423 | -0.461 | 1.666 | 2.976 | -1.311 | 0.595 | 0.181 | +0.413 |
| idle (no GPU work; our flag waits) | 0.230 | 0.039 | +0.191 | 0.126 | 0.038 | +0.087 | 0.125 | 0.032 | +0.093 |
| comm + sync + idle (merged) | 1.192 | 1.462 | -0.270 | 1.791 | 3.015 | -1.223 | 0.720 | 0.214 | +0.507 |
| iteration wall | 5.625 | 6.260 | -0.635 | 6.811 | 7.737 | -0.926 | 5.299 | 4.698 | +0.600 |

### C6: the P4 pairs re-split (closed; P4 traces)

| bucket | ulysses|sp | DS-U 1/N | diff | tpsp|sp | TT TP+SP | diff | Search #1 | titan_C6_async_tp_varlen_default | diff |
|---|---|---|---|---|---|---|---|---|---|
| attention | 9.464 | 8.696 | +0.768 | 9.172 | 7.001 | +2.171 | 9.787 | 7.015 | +2.772 |
| GEMM + relayout | 7.181 | 7.654 | -0.473 | 7.603 | 7.693 | -0.091 | 7.182 | 8.146 | -0.964 |
| elementwise / fused | 0.446 | 0.500 | -0.054 | 0.478 | 0.627 | -0.150 | 0.538 | 0.629 | -0.091 |
| unclassified | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 | 0.000 | 0.000 | +0.000 |
| comm (CE / NCCL / symm_mem) + sync kernels | 4.083 | 5.144 | -1.062 | 2.492 | 5.104 | -2.611 | 0.651 | 2.233 | -1.581 |
| idle (no GPU work; our flag waits) | 0.462 | 0.053 | +0.409 | 0.194 | 0.055 | +0.139 | 0.761 | 0.146 | +0.616 |
| comm + sync + idle (merged) | 4.544 | 5.197 | -0.653 | 2.686 | 5.158 | -2.472 | 1.413 | 2.378 | -0.966 |
| iteration wall | 21.635 | 22.047 | -0.411 | 19.939 | 20.480 | -0.541 | 18.919 | 18.169 | +0.751 |

### Clocks during the C6 runs (nvidia-smi every 100 ms; samples with power > 300 W = under load)

| run | samples (loaded) | SM MHz min / median / max (loaded) | power W max | temp C max | event reasons seen while loaded (share of loaded samples) |
|---|---|---|---|---|---|
| ours_C6_tpsp_tpsp | 6104 (312) | 1320 / 1650 / 1830 | 716 | 66 | SW power cap 91% |
| ours_C6_tpsp_sp | 6000 (277) | 1230 / 1560 / 1830 | 725 | 67 | SW power cap 92% |
| ours_C6_ulysses_sp | 6064 (290) | 1290 / 1635 / 1830 | 715 | 67 | SW power cap 90% |
| ours_C6_ulysses_sp_replicated | 6336 (278) | 1260 / 1605 / 1830 | 722 | 68 | SW power cap 91% |
| ours_C6_search_1 | 6184 (271) | 1215 / 1560 / 1830 | 718 | 68 | SW power cap 90% |
| titan_C6_tp_sp_varlen_default | 2416 (278) | 1215 / 1545 / 1830 | 719 | 68 | SW power cap 92% |
| titan_C6_async_tp_varlen_default | 2576 (258) | 1170 / 1455 / 1830 | 723 | 69 | SW power cap 91% |
| ulysses_C6_fsdp_cudnn | 3192 (294) | 1275 / 1635 / 1830 | 712 | 69 | SW power cap 93% |
| ulysses_C6_replicated_cudnn | 3120 (261) | 1230 / 1545 / 1830 | 719 | 70 | SW power cap 90% |

### Micro calls (one GPU, CUDA events around single calls, median of 10, ms; per-call samples in the JSON)

- D ours (lib._sdpa_cudnn, LSE): 9.461 (9.452-9.623)
- D ours layout, no LSE: 9.191 (8.658-9.278)
- D native (F.sdpa cuDNN, inference): 9.214 (8.656-9.284)
- D native layout, LSE: 9.605 (8.947-9.636)
- F wq_a M=32768 N=1536: 0.960 (0.958-0.967)
- F wq_a M=4096 N=1536: 0.145 (0.144-0.153)
- F wkv_a M=32768 N=576: 0.372 (0.368-0.382)
- F wkv_a M=4096 N=576: 0.071 (0.070-0.076)
ours layout: E_000059_d81360caf2 storage ['q_b_proj_weight00', 's', 'cat2'] [16, 32768, 192] -> view [16, 1, 32768, 192] stride [6291456, 6291456, 192, 1]; E_000066_a7cb353c49 storage ['q_b_proj_weight00', 's_k', 'cat2'] [16, 32768, 192] -> view [16, 1, 32768, 192] stride [6291456, 6291456, 192, 1]; E_000065_9405ddcacb storage ['s_k', 'q_b_proj_weight00', 'kv_b_proj_weight01c1'] [32768, 16, 128] -> view [16, 1, 32768, 128] stride [128, 67108864, 2048, 1]
native layout: view [1, 16, 32768, 192] stride [100663296, 192, 3072, 1]; view [1, 16, 32768, 192] stride [100663296, 192, 3072, 1]; view [1, 16, 32768, 128] stride [67108864, 128, 2048, 1]
