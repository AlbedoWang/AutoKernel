# Why is C6 new #1 faster than TorchTitan AsyncTP (and C4 faster than the 1/N natives)?

- **Data.**
  - M5 batch (1a390f6), same 8xH100, NVLS on.
  - nsys: critical device, median-wall iteration, the same iteration `nsys_split.py buckets` chose for REPORT_m5_fa3.md §4.
  - Ours: device 7, [191786856, 208401146), 16.614 ms. TorchTitan AsyncTP (FA3): device 4, [86279847, 104229943), 17.950 ms.
- **Scripts.** Run on the box, CPU only, against `~/m5_out/h100/*.sqlite`.
  - `why.py`: per-event listing and phase buckets → `why_*.txt`.
  - `bytes_by_phase.py`: memcpy bytes by phase → `bytes_by_phase.txt`.
  - `plan_flops.py`: contraction FLOPs of our plan from its compute tasks and the traced graph → `plan_flops_C6_new_1_dev7.txt`.
  - All three use nsys_split.py sha256 18034f7d….
- **Phases.** Phases split at the first and last attention kernel of the iteration. Each phase is partitioned exclusively, by the same bucket rules as the main report, so the phases sum to the wall.

## 1. C6: the measured gap and how much nsys explains
- **Timing medians** (CUDA graph 7×20, slowest rank): 17.087 vs 19.208 ms, a gap of 2.121 ms (−11.0%).
- **nsys same-iteration walls:** 16.614 vs 17.950 ms, a gap of 1.336 ms. This document decomposes these 1.336 ms.
- **Not decomposed: the remaining 0.785 ms.**
  - TorchTitan's profiled iterations (17.67 / 17.71 / 17.95, plus a first one at 22.02) are all below its fastest timing trial (18.702).
  - Ours (16.26–17.36) lie inside our own trial range (16.750–19.379).
  - Hypothesis, UNVERIFIED for M5 (no clock log in this batch): the 700 W power cap during the long timing runs (`p4_native_audit/followup` item E).

## 2. Where the 1.336 ms comes from (ms; ours − TorchTitan)

| phase | ours wall | TorchTitan wall | diff |
|---|---|---|---|
| before attention (MLA projections) | 2.014 | 3.823 | **−1.809** |
| attention span | 7.096 | 6.966 | +0.130 |
| after attention (o_proj + MLP) | 7.505 | 7.161 | +0.344 |
| iteration | 16.614 | 17.950 | −1.336 |

The whole advantage sits before attention. After attention we are behind.

### 2.1 Before attention: −1.809 ms

| bucket | ours | TorchTitan | diff |
|---|---|---|---|
| GEMM + relayout | 1.327 | 2.209 | −0.882 |
| elementwise | 0.133 | 0.310 | −0.177 |
| comm + sync (exposed) | 0.395 | 1.268 | −0.873 |
| idle | 0.159 | 0.037 | +0.122 |

**(a) TorchTitan computes q_a / kv_a on the full sequence on every rank. Our plan does not.**
- Contraction FLOPs per device before attention:
  - ours 570.8 GFLOP, exactly 1/8 of every projection; the sum over devices divided by the full op is 1.000 for every einsum (`plan_flops_C6_new_1_dev7.txt`);
  - TorchTitan 1,438.8 GFLOP: q_a 721.6 + kv_a 270.6 in full, plus q_b and kv_b at 1/8 (309.2 + 137.4).
  - That makes 2.52× ours.
  - The replication is in code: `deepseek_v3` flavors replicate wq_a / wkv_a, and `attention.py:116` gathers x first (`p4_native_audit/followup/A_ours_tpsp_tpsp_layout.md`, item F).
- GEMM kernels, in order (`why_titan_C6_async_tp.txt`):
  - wq_a 0.947 ms and wkv_a 0.354 ms. These match the full-S micro calls of the follow-up (M=32768: 0.960 / 0.372 ms) and its GEMM sequence (0.952 / 0.358).
  - Then wq_b 0.405 and wkv_b 0.212.
- Ours (`why_ours_C6_new_1.txt`):
  - 0.119 + 0.041 ms. These match 0.947/8 and 0.354/8; the mapping is inferred from order and duration ratio.
  - Then about 0.656 ms over 9 calls for q_b / kv_b, plus 0.027 ms in a small split-K pair.
- Raw GEMM time before attention: 0.844 vs 1.918 ms (−1.074).
  - The q_a / kv_a calls alone: −1.11 ms. q_b / kv_b: +0.04 ms.
  - TorchTitan's GEMMs run faster per FLOP (750 vs 676 TFLOP/s), but it does 2.52× the FLOPs. At its own rate, its non-redundant share would take 0.761 ms, so the redundancy costs it about 1.16 ms.
- Relayout before attention: ours 0.483 vs 0.291 ms (+0.19). These are our copies, cat/permute kernels and local memcpy.

**(b) TorchTitan's blocking all-gather of x against our overlapped CE moves.**
- TorchTitan: `ncclDevKernel_AllGather_RING_LL` at +0.198 ms, 1.263 ms long, all of it exposed. It is the first op, so nothing runs beside it. It gathers x: S × 7168 bf16, 392 MiB received per rank (follow-up A).
- Ours: 83 peer-to-peer copy-engine copies, 315.8 MiB in total (`bytes_by_phase.txt`). Only 0.395 ms is exposed; the rest runs under the projection GEMMs.

**(c) Elementwise −0.177 ms.**
- TorchTitan runs its q / kv RMSNorms (`vectorized_layer_norm_kernel`, 0.222 ms in the iteration) on the replicated full-S latents.
- Ours runs on S/8, inside Inductor-fused groups.
- The per-norm split is UNVERIFIED: the kernel totals cover every norm in the iteration.

### 2.2 Attention span: +0.130 ms
- Same FA3 kernel on both sides. Ours is 2 calls (heads split ×2 in time), 7.024 ms; TorchTitan is 1 varlen call, 6.966 ms; so +0.058.
- The other +0.072 is our relayout and idle inside the span.

### 2.3 After attention: +0.344 ms (we lose here)

| bucket | ours | TorchTitan | diff |
|---|---|---|---|
| GEMM + relayout | 5.648 | 5.800 | −0.152 |
| elementwise | 0.376 | 0.314 | +0.062 |
| comm + sync (exposed) | 0.812 | 0.913 | −0.101 |
| idle | 0.668 | 0.134 | +0.534 |

- **GEMM efficiency is in our favour.**
  - Both sides do the same contraction FLOPs per device here: 4,209.1 GFLOP, 1/8 of o_proj and the MLP (`plan_flops_*`; TorchTitan is plain TP).
  - Raw GEMM time: ours 5.380 ms in 13 calls, 782 TFLOP/s. TorchTitan 5.878 ms in 24 AsyncTP chunk calls of 0.16–0.40 ms, 716 TFLOP/s. That is −0.498 ms.
  - The exclusive bucket difference is smaller (−0.152 ms) because ours carries 0.27 ms more relayout.
- **Our executor gives it back.**
  - Right after attention, ours has ~0.73 ms of exposed peer-to-peer copies (+9.2 to +10.2 ms; the attention output moving back to sequence layout for o_proj), plus a 0.284 ms idle gap between them.
  - A further 0.146 ms idle gap sits near the end.
  - TorchTitan's o_proj starts on its local heads right after attention.
  - Its exposed communication here is barriers (0.30 ms) and `reduce_partials` (0.345 ms).
  - Total idle after attention: 0.668 vs 0.134 ms.

### 2.4 Summary of the C6 decomposition (nsys, ms)

| cause | type | ms |
|---|---|---|
| TorchTitan computes q_a / kv_a on the full sequence on all ranks | plan (TorchTitan recipe) | −1.11 |
| TorchTitan's blocking NCCL all-gather of x vs our overlapped CE moves | plan + overlap | −0.87 |
| norms on full S | plan | −0.18 |
| our unchunked GEMMs vs AsyncTP's 8-way chunked GEMMs (after attention) | library-call shape | −0.50 |
| our relayout (before + after attention) | our executor | +0.46 |
| our idle / flag waits and the exposed post-attention all-to-all | our executor | +0.66 (idle) and part of comm |
| remainder: attention kernels +0.058, q_b / kv_b GEMMs +0.04, post elementwise +0.062, exclusive-vs-raw overlap and the rest | — | +0.21 |
| **total** | | **−1.336** |

The rows use rounded numbers; the exact per-phase sums are in §2.1–2.3.

## 3. C4: why ours beats the 1/N natives but not DeepSpeed-Ulysses Replicated
There is no nsys trace of C4 new #1 in M5. The causes below come from the committed P4 follow-up traces of the same strategies.
- **vs DeepSpeed-Ulysses 1/N, 6.380 ms (ours 5.155).**
  - FSDP2 at L=1 has no previous layer to prefetch from. It blocks on one all-gather of the whole layer at the start of the iteration, C4 [+0.04, +1.22] ms, followed by a 0.30 ms copy-out (`followup/item2_fsdp_start.out`).
  - Our weight gathers are CE copies that overlap compute.
  - This is an L=1 artifact; with cross-layer prefetch, FSDP2 would hide most of it.
- **vs TorchTitan AsyncTP 6.780 / TP+SP 7.742 ms.**
  - The difference is strategy, not execution.
  - Under TP, every block all-gathers and reduce-scatters the S × 4096 activations: TorchTitan TP+SP exposes 2.956 ms of comm + sync (followup C4 bucket table).
  - Our own encoding of the same strategy (`tpsp|tpsp`) is slower than TorchTitan's (8.553 vs 7.738 ms, +10.5%).
  - The search picks a head-parallel attention block (1 whole-sequence FA3 block per device), so only q / k / v / o and the weights move.
- **vs DeepSpeed-Ulysses Replicated, 5.026 ms (ours +2.6%).**
  - Replicated keeps every weight resident; ours starts each weight at 1/8 and gathers it inside the iteration.
  - The strictly matched replicated-vs-replicated tax is +4.0% (followup), of which +0.259 ms is merged comm + sync + idle.

## 4. Conclusion
- **Where our wins come from:** the plan and the library choice, not execution efficiency.
  - **C6:** per-op layouts keep the MLA down-projections on sequence shards, with no redundant compute and no blocking gather of x, and use FA3 through the table.
  - **C4:** head-parallel attention instead of TP.
- **Our executor:**
  - Our larger unchunked GEMMs run more efficiently than AsyncTP's 8-way chunked ones.
  - The executor itself still pays a tax: relayout and idle / flag waits, plus the exposed all-to-all after attention.
  - Strictly matched, it is 4–10.5% slower than the natives on C4 (followup).
- **Caveat.** The C6 win over AsyncTP depends on TorchTitan's DeepSeek-V3 TP recipe replicating q_a / kv_a. A TP recipe that sequence-shards those projections would remove about 1.1 ms of the 1.336 ms. That is an estimate from this decomposition, not measured.
