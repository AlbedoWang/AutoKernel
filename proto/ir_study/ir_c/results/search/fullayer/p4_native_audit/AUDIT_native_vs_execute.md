# P4 native-baseline audit, v2: execute.py (fused) vs TorchTitan and DeepSpeed-Ulysses, C4 / C6, S=32768

Measured 2026-12-10/11 in one batch (`followup/box_followup.sh`, outputs `followup/box/out/`) on the same 8xH100 box, NVLS on. The snapshot is HEAD fefdf97 plus this follow-up's own files; another agent's uncommitted FA3 work was not included. ak_env's flash_attn_3 is 3.0.1 (`_C.abi3.so` sha256 1704bb7c…, `followup/box/out/records.txt`); our attention ran on its cuDNN path. v1 of this page is `AUDIT_v1_native_vs_execute.md`. This page reports; it does not choose the next step.

**Pairing (v2).**
- **Strictly matched pairs (the only tax):**
  - ours `tpsp|tpsp` vs TorchTitan TP+SP;
  - ours `ulysses|sp` with every weight starting where it is read (replicated) vs DeepSpeed-Ulysses Replicated.
- **`tpsp|sp` vs TorchTitan TP+SP:** mixed strategy, not a tax. Our MLP is `sp`: sequence-split with its weights gathered by CE (`m0b_baseline/5_summary/summary.log:101`; plan families einsum38/40/42 = s x2 / s x4, 56 CE copies of each MLP weight).
- **`ulysses|sp` (1/N) vs DeepSpeed-Ulysses 1/N:** L=1, FSDP2 without cross-layer prefetch, so it is an upper bound on the native's cost. In the trace, FSDP2's one all-gather of the whole layer blocks the start of the iteration: C4 [+0.04, +1.22] ms, then a 0.30 ms copy-out; C6 [+0.11, +3.07] ms, then a 0.81 ms copy-out (`followup/item2_fsdp_start.out`).
- **C6 `tpsp|tpsp` vs TorchTitan TP+SP has a backend mismatch.** Ours runs cuDNN; TorchTitan runs FA3, because its cuDNN varlen path is n/a for (192, 128) head dims on SM90 (`torch/nn/attention/varlen.py:91-105`).
- **The replicated ulysses plan** is `twostage/export_plans.py` with empty weight starts. `lower.place_params` places a weight without a start where its readers read it (`lower.py:224-229`), which for `ulysses|sp` is the whole weight on every device (`followup/plans/*ulysses_sp_replicated*`: every weight box is full, on all 8 devices). S1 is 4.780 ms (C4) and 19.011 ms (C6).

**Fairness notes (unchanged from v1 unless stated).**
- **cos / sin:** every arm uses the upstream rotary tables. execute.py takes them through `--rotary`, and its reference matches the export's exactly (0.000e+00).
- **Flavor cap:** the 671B flavor's 16384-token cap is bypassed to run S=32768 (accepted).
- **NCCL:** the natives run with execute.py's two settings (NCCL_GRAPH_REGISTER=0, NCCL_GRAPH_MIXING_SUPPORT=0).
- **Timing:** `harness.time_graph`, CUDA graph, 7 trials x 20 replays, each trial the slowest of the 8 ranks.
- **Clocks (new):**
  - Clocks are not locked. The power limit is 700 W (default = max).
  - Every timing phase ran under the SW power cap, at SM 1170-1830 MHz under load, against 1830 MHz idle and a 1980 MHz max.
  - Trial spread is therefore a property of the box. See E.
- **nsys context (new):**
  - The natives are profiled as a 5-replay burst right after an idle gate.
  - Their nsys walls fall 2.5-7% below their own timing trials, while ours fall inside (see C).
  - The bucket tables therefore favour the natives. Use the timing tables for any ratio.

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


### A. Per-op layout: ours `tpsp|tpsp` vs TorchTitan TP+SP

Our side comes from the plan JSONs (`followup/A_ours_tpsp_tpsp_layout.md`). TorchTitan's side comes from its sharding configs plus the NCCL kernel order in its traces (`followup/A_titan_collectives.out`: C4 = AG, attention, RS, AG, MLP, RS; C6 = AG, MLA, RS, AG, MLP, RS).

| op | ours (2x4) | TorchTitan (TP=8, SP) | differs |
|---|---|---|---|
| attention_norm / ffn_norm | sequence-split; norm weight starts 1/8 and is all-gathered by CE every iteration | sequence-split; weight replicated and resident (`decoder_sharding.py:210-221`) | **weight movement** |
| RoPE tables | cos / sin are layer inputs (sequence-sharded contract), all-gathered by CE every iteration | from a replicated cache (`rope_cache_sharding_config`, `decoder_sharding.py:246`) | **table movement** |
| C4 q/k/v, o | head-split (8 ways); input all-gathered by **CE** (56 copies, 224 MiB/device); o partial, NCCL reduce-scatter | wqkv column-parallel, input all-gathered by **NCCL** (`config_utils.py:269-278`, `linear.py:311-312`); wo row-parallel, reduce-scatter (`config_utils.py:288-292`) | all-gather realization (CE vs NCCL) |
| C4 / C6 MLP | gate/up/down split on intermediate; input all-gathered by CE (C4 224, C6 392 MiB/device); down partial, NCCL reduce-scatter | w13 column, input AG (`config_utils.py:317-322`); w2 row, RS (`:324-328`) | all-gather realization |
| **C6 q_a / kv_a (+ q_a / kv_a norms)** | **sequence-split** (S/8 tokens per rank); weights start 1/8 and are all-gathered by CE every iteration (18.4 + 6.1 + 0.8 MiB/device) | **replicated weights, computed on the full S on every rank**: `flavors.py:170-171` ("keep replicated weights on TP"), `flavors.py:206, 218, 238, 244` (replicated_state_sharding_config), `attention.py:116` (x gathered once before all projections) | **yes: compute 8x redundant vs weight gather** |
| C6 q_b, kv_b | head-split; inputs = the gathered latents (q latent 84, kv latent 28 MiB/device, plus k_pe), by CE | column-parallel on the replicated input (`flavors.py:212`; `:179` + `decoder_sharding.py:316`) | what is gathered: our latents (1536 + 512 + 64 wide) vs TorchTitan's x (7168 wide, one NCCL AG of 392 MiB/device) |
| C6 attention, o | head-split; o partial, NCCL reduce-scatter | heads; wo row-parallel, RS (`flavors.py:246`) | backend (cuDNN vs FA3) |

### B. Fair Replicated pair

Built with the existing where-read placement: `price.Space` accepts a None placement (`price.py:198-202`), and `place_params` falls back to it (`lower.py:224-229`). The only change is two `SOURCES` rows plus a 2-line branch in `export_plans.py`. Results are in the tables above.

### C. nsys_split closure

- **Root cause.** P4's split took an upper median per bucket independently across the 4 iterations (`nsys_split.py:315` at fefdf97), so the buckets came from different iterations.
- **Counterfactual on the saved traces** (`followup/closure_check.out`):
  - Every single iteration closes exactly (sum − wall = 0.000000 ms).
  - The per-key medians sum to 19.216 vs a wall of 18.919 (C6 Search #1), and 21.808 vs 21.635 (C6 ulysses|sp).
- **Fix** (`nsys_split.py` buckets):
  - It now picks the critical rank's median-wall iteration and partitions it in integer ns.
  - It asserts `sum == hi - lo` and adds `comm_sync_idle`.
  - All 12 P4 traces are re-split (`followup/resplit_p4/`), plus the 8 new ones.
- **Why an nsys wall can fall below the timing minimum** (`followup/nsys_vs_timing.out`):
  - The ranks agree within 1-2% in the traces (C6 TorchTitan TP+SP: 20.37-20.54 ms across all ranks), so per-rank vs max-over-ranks does not explain it.
  - The gap appears only for the natives: C4 DS-U Replicated nsys 4.68-4.71 vs trials 4.84-5.05; C6 TorchTitan 20.37-20.54 vs 20.91-22.34. Ours fall inside: C4 tpsp|tpsp 8.58-8.64 vs 8.53-8.63; C6 20.31-20.76 vs 20.15-21.38.
  - The natives' profile is 5 graph replays right after an idle gate. Ours follows execute.py's 2 eager iterations, so our GPUs are already loaded.
  - Under the 700-W SW power cap, a short burst after idle runs at higher clocks. Supporting this: the first trial is the fastest in 7 of the 9 C6 runs (E), and the per-replay attention-kernel durations rise across the 5 profiled replays (C6 TorchTitan dev 0: 6.914 → 6.944 ms).
  - UNVERIFIED: no clock log was taken during the nsys runs themselves.
- **Merged column.** Our flag waits are `cuStreamBatchMemOp_v2` (`execute.py:400-421` at fefdf97). They are stream memory ops, not kernels, so CUPTI shows them as idle, whereas NCCL's waits show as kernels. Compare comm + sync + idle merged.

### D. C6 pair (1): attention +0.77-0.83 ms with both sides on cuDNN

- **Same kernel, same shape** (`followup/D_attention_kernels.out`, `D_attention_per_device.out`):
  - One call per side, identical kernel `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x192_4x1x1`, grid (132,1,1), block 384, 168 regs, 232448 B smem.
  - Per call: ours 9.41-9.59 ms, native 8.56-8.91 ms.
  - Per-device shape is identical (16 heads x 32768, causal). Ours passes the heads as the library batch (B 16, H 1), with contiguous [h, s, d] q/k and an [s, h, d] v.
  - So the gap is not from piece splitting, a different engine, or extra copies.
- **Counterfactual micro** (`followup/box/micro_v2/`, the same library call per side's layout and shape, 10 calls each). The calls fall into two clock regimes, so compare within a regime:
  - **Layout: no effect.** Without LSE, ours 8.66-8.71 (fast) / 9.19-9.28 (slow) vs native 8.66-8.71 / 9.21-9.28.
  - **The log-sum-exp costs +0.2-0.35 ms per call.** With LSE, ours 8.90-8.92 (fast, batch run) / 9.45-9.62 (slow); native layout with LSE 8.95-8.98 / 9.51-9.64. Our call always computes it: `runtime/lib.py:1238` passes `compute_log_sumexp=True` even when the statistic is unread (`omit_lse` only drops the return, `lib.py:1135`).
  - **The remaining ~0.5 ms** coincides with the clock regime the two runs were in (E), consistent with C. No fix made; report only.

### E. Clocks

- **Not locked.**
  - The application clocks are deprecated.
  - SM is 1830 MHz idle, against a 1980 MHz max.
  - The power limit is 700 W (current = requested = default = max), per `followup/box/out/nvidia_smi_q_start.txt`.
- **Every C6 run's timing phase ran under the SW power cap.**
  - Power ramps to 695-725 W.
  - The cap flag is set in 100% of the samples of the first 6 of the 7 trial slices, at SM 1330-1670 MHz.
  - Source: `followup/clock_trials.out`, `followup/box/out/clocks_C6.csv`; per run in the tables above.
- **The slow trials sit at the same positions across systems:**
  - Trials 2 and 4 are the two slowest in 6 of the 9 C6 runs, ours and natives alike: Search #1 20.86 / 20.08; AsyncTP 20.99 / 20.21; DS-U Replicated 21.04 / 20.36; ours replicated 21.38 / 21.19. Trials 4 and 6 are the two slowest in 2 runs, trials 1 and 6 in 1.
  - Trial 0 is the fastest in 7 of 9 runs.
  - This is consistent with power-cap clock cycling. The per-trial clock attribution is approximate: `time_graph` does not timestamp trials, and power.draw lags by about 1 s.
- Locking clocks is the user's call; I did not lock them.

### F. TorchTitan C6 q_a / kv_a

- **From the code:** x is gathered to full S once (`attention.py:116`). wq_a and wkv_a and their norms have replicated weights (`flavors.py:206, 218, 238, 244`; docstring `:170-171`). So both projections run on all S = 32768 tokens on every rank.
- **From the nsys GEMM order** (`followup/F_gemm_sequence.out`):
  - TorchTitan: 0.952 ms (wq_a) and 0.358 ms (wkv_a). The micro at M=32768 gives 0.960 / 0.372, the shard size M=4096 gives 0.145 / 0.071 (`micro_v2`).
  - Ours, tpsp|sp: 0.125 + 0.042 + 0.026 ms. Search #1: 0.128 + 0.015 + 0.024 ms (sequence-split).
- **Result:** TorchTitan spends about +1.1 ms per iteration on these two GEMMs, plus q_norm / kv_norm on full S (0.073 + 0.034 ms). That matches its +0.97 ms GEMM bucket against our Search #1. Our counter-cost is the per-iteration CE gather of those weights (25 MiB/device) and of the latents.
