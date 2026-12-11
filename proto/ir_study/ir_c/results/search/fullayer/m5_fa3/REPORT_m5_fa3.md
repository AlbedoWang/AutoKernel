# M5: FA3 table — expert baseline under the same table, two-stage re-search, one H100 batch (C4 / C6 2x4, S=32768)

This is the last round of the single-node 32K prefill full-layer work (user-ordered, 2026-12-11). Everything below is measured. The implementing agent wrote this report; the main session saved it, because subagents are not allowed to write it. Paths are relative to `fullayer/m5_fa3/` unless they start with a repository path.

## 1. Code and data
- **Snapshot.** `git archive 6bb7fc2 | tar` into pro6000 `~/aksolve/ir-c-search/m5_fa3_src_6bb7fc2`, made the same way as m3_final's `m3_final_src_f0ca5d0`.
  - Tar sha256 2dc6749c35940c32a984f46f40687d62a5c75efa2151326df9ae3dff2c30cf06.
  - Leaf table sha256 796349a7… (114,853 lines, including the FA3 rows of 6bb7fc2).
  - One file added: `VERSION`, which M0c's `header.sh` reads.
- **Run copy (option A).** `~/aksolve/ir-c-search/m5_fa3_run_6bb7fc2` is the snapshot with exactly four data files replaced by the M0c rerun of section 2.
  - The list is in `commands/REPLACED_M0C.txt` and is printed in every search log header.
  - `diff -rq` of snapshot vs run copy shows only these four files plus `REPLACED_M0C.txt`.
  - Nothing was committed over the repository's `fullayer/m0c/out`.

| file (under `proto/ir_study/ir_c/results/search/fullayer/m0c/out/`) | old sha256 (committed, old table) | new sha256 (rerun, new table) |
|---|---|---|
| `2_baseline/b_baseline_C4_2x4.json` | f416aff460c7239598e9633c3d51cd9b8ae978cec8e8857a214c5e47c287f0ac | fa97f5c7ec4c42586a8365a09a822aaf3966bb971df5a16f7ceca511e53ddf91 |
| `2_baseline/b_baseline_C6_2x4.json` | 58a103ee62d5cfc0139d01eda1437f02f8a58af1e30209b26886a2ee1c5a1925 | 50e311ed7dd0b6c2a7e4f8bb9d4ebe9b0db2fde97609d7701c95457dc2705c61 |
| `3_fence/fence_C4_2x4.json` | e028e47ad4e8d88773055e9860e2446545ac01ed855b4afadb823d424cd8d27e | da1dc52c7b8899f4dd28ad9b33ac9aa2a3f0d4b8ea5fe8482badcaeff2a1502f |
| `3_fence/fence_C6_2x4.json` | a983878079f323ab8ce53becd51918db75b2630ee4b64262aad6a026642448cb | 0641bb2e16b2a10cc01b572c7cf380bdfb638d5521cdaba6fd6943e15a6992a9 |

- **Why the replacement is needed.** `twostage/run_twostage.py` reads M0c's outputs from a fixed path:
  - line 59: `M0C = <script dir>/../fullayer/m0c/out`;
  - lines 132–147: `m0c_experts` reads `2_baseline/b_baseline_*` and `3_fence/fence_*` (strict ranking, fence-free flag, M0c's final weight starts);
  - lines 251–261 use these for "expert best" (`ranked[0]`), the 2-D expert, and the expert-coincidence pricing at M0c starts.

  The run's own `--emit-fused` export (`twostage/export_plans.records`) ran in the same run copy.
- **Code changes f0ca5d0..6bb7fc2 on the search / S1 path:**
  - `ir_c/lns.py`: `fused=True` default and `own_kernels`; the default path is `milp.fuse` as before.
  - `twostage/run_twostage.py`: `--objective` (default fused) and `--emit-fused` (exports only).
  - `twostage/export_plans.py`: new file.
  - `common/cost.py`: `Blocks._regional_calls`, `attention_impl`, `piece_key(…, impl)`.
  - `runtime/dispatch.py` (`fa3_fits`; `capable_impls` adds `fa3`) and `runtime/lib.py` (the FA3 call).
  - `autokernel/data/tables/h100/leaf_measured.jsonl`: +57,405 `|impl:fa3` rows.
  - Nothing else changed under `proto/ir_study/ir_c/*.py`, `common/`, or the machine file.
- **With the old table, the code behaves as it did at f0ca5d0.**
  - The m3_final records (computed at f0ca5d0) have the same tasks and S1 nodes as the P2 exports.
  - The FA3 re-pricing under the old table reproduced 18 earlier exports exactly (tasks equal, S1 within 1e-6 ms), and it never chose a non-default implementation (`p4_native_audit/fa3/logs/compare_reprice.log`, `REPORT_fa3.md` §5).
  - So the only variables relative to M3 final are the table and the M0c baseline priced with it. No confirmation rerun on the old table was made.

## 2. Expert baseline under the same table (M0c rerun)
- **Command.** `commands/run_m0c.sh` is `fullayer/m0c/m0c_run.sh` with only the output directory changed (the `O=` line plus a header comment). It runs from the snapshot with M0c's `header.sh`.
  - The loop is unchanged, so mesh 8 was also produced as a by-product (the script's summary step needs all four configs).
- **Cost estimate.** The previous complete run of the same commands took 3.7 min (05:39:06–05:42:48Z on 12-10; b_baseline wall 82.5 s for C4 2x4 and 60.0 s for C6 2x4).
- **This run.** 01:49:54–01:53:43Z, 13 steps, all `exit: 0`, zero roofline fallbacks (`m0c_out/`).
- **The expert ranking changed under the new table** (strict S1, ms):

| | old table (committed M0c) | new table (this rerun) |
|---|---|---|
| C4 2x4 rank 1 | ulysses\|sp group, 4.992 | **head_chunked_ulysses 4.628** (ulysses group next, 4.653) |
| C6 2x4 rank 1 | tpsp\|fsdp / tpsp\|sp 18.934 | **tpsp\|fsdp / tpsp\|sp 16.848** |

## 3. Search: the Hard Scope Gate contract
- **Settings.** Exactly M3 final's (`fullayer/m3_final/commands/run_m3f.sh`) plus `--emit-fused`: `run_twostage.py --budget 240 --procs 16 --seed 0`, Stage 1 live, Gurobi 13.0.3 on pro6000, `timeout 3000`.
- **Scripts.** `commands/run_m5.sh` and `header_m5.sh` are m3_final's, with only the snapshot path, the two configs, and the replaced-file lines changed. Ran 01:55:09–02:13:04Z.
- **Outputs.**
  - Logs: `C4_2x4/run_twostage_C4_2x4.log`, `C6_2x4/run_twostage_C6_2x4.log`.
  - Results: `twostage_*_full.json`.
  - Summary: `m3f_summary_m5.log` (from `fullayer/m3f_summary.py`).

### C4 2x4 (S1 ms; breakdown: compute / merge / NCCL / CE / wait comm / wait devices)
| row | S1 | vs expert best | compute | merge | nccl | ce | wait comm | wait dev |
|---|---|---|---|---|---|---|---|---|
| (a) search #1, no expert warm start | **4.486** | −3.08% | 4.127 | 0.000 | 0.000 | 1.758 | 0.358 | 0.000 |
| (b) static SPMD (default G') | 5.597 | +20.95% | 4.119 | 0.000 | 0.363 | 1.112 | 1.116 | 0.000 |
| (b) static SPMD (free G') | 5.597 | +20.95% | 4.119 | 0.000 | 0.363 | 1.112 | 1.116 | 0.000 |
| (c) expert best: head_chunked_ulysses | 4.628 | 0 | 4.184 | 0.059 | 0.000 | 1.911 | 0.385 | 0.000 |
| (c) 2-D expert: usp\|sp {head_dim: b} | 5.492 | +18.66% | 3.537 | 0.000 | 0.000 | 1.695 | 0.663 | 1.292 |

- #1 is 19.8% below static SPMD.
- Unfused S1 of the plan records: #1 5.033, static 6.016, expert best 4.941, 2-D expert 5.879.
- T4 of #1 is ok (max error 6.0e-17, no violations); Blocks.fallback 0.
- Search run:
  - Stage 1: 9 skeletons (M3 final: 15).
  - Stage 2: 8,085 evaluations over 10 rounds, stopped on budget. Best per round (ms): 4.743, 4.689, 4.626, 4.558, 4.536, 4.536, 4.519, 4.515, 4.486, 4.486.
  - Wall seconds: build 52.9, Stage 1 176.0, Stage 2 234.6, report 39.9.
- Expert coincidence: none. #1's macro program is not an expert's, and its signature matches no expert's.
- The M3 #1 re-priced under the new table is 4.472 ms (FA3 re-pricing). The new #1 (4.486) is 0.3% above it, so this search did not rediscover the M3 #1 within its budget.

### C6 2x4
| row | S1 | vs expert best | compute | merge | nccl | ce | wait comm | wait dev |
|---|---|---|---|---|---|---|---|---|
| (a) search #1, no expert warm start | **15.160** | −10.02% | 14.525 | 0.105 | 0.000 | 3.445 | 0.530 | 0.000 |
| (b) static SPMD (default G') | 17.917 | +6.34% | 14.881 | 0.204 | 0.000 | 3.029 | 2.472 | 0.360 |
| (b) static SPMD (free G') | 17.853 | +5.96% | 14.892 | 0.204 | 0.000 | 2.965 | 2.397 | 0.360 |
| (c) expert best: tpsp\|sp | 16.848 | 0 | 15.212 | 0.000 | 1.244 | 2.836 | 0.392 | 0.000 |
| (c) 2-D expert: mercury | 22.957 | +36.26% | 11.796 | 0.095 | 0.000 | 5.729 | 3.158 | 7.908 |

- #1 is 15.4% below static SPMD with the default G' and 15.1% below with a free G'.
- Unfused S1 of the plan records: #1 16.486, static 18.985, expert best 18.098, 2-D expert 23.551.
- T4 of #1 is ok (max error 0.0, no violations); Blocks.fallback 0.
- Search run:
  - Stage 1: 9 skeletons (M3 final: 16).
  - Stage 2: 5,558 evaluations over 7 rounds, stopped on budget. Best per round (ms): 15.970, 15.860, 15.643, 15.427, 15.349, 15.288, 15.160.
  - Wall seconds: build 79.5, Stage 1 166.3, Stage 2 259.3, report 55.8.
- Expert coincidence: none.
- #1 is 4.5% below the M3 #1 re-priced under the new table (15.871).

### New #1 vs M3 #1 at the macro level (`macro_diff.log`, from the run copy, new table)
- **C4.** 10 of 15 families are equal, and the fence is still on attention26.
  - einsum10 adds an `s` ×4 time digit.
  - einsum27's time digit moves from `s` to `e`, with a hoisted route.
  - einsum42 has one route fewer.
  - The two RoPE groups are now split on `s` instead of the K/V head.
  - Attention is unchanged: one whole-sequence block per device (8 tasks), all FA3.
- **C6.** 19 of 24 families are equal. **Attention is no longer split into regional pieces:**
  - M3 #1, attention53 digits: heads ×2 (a), heads ×4 (b), plus an `s` ×8 time digit. That gives 64 regional blocks (8 per device) and 120 pieces plus LSE merges.
  - New #1: heads ×2 (a), heads ×4 (b), plus a heads ×2 time digit. That gives 16 whole-sequence blocks (2 per device) and 16 FA3 calls with no merges.
  - Other changes: einsum19 gains an `s` ×8 time digit; einsum23 drops its time digits (chain → consumer); einsum67 gains `s` time digits and a relay route; elementwise70 gains an `e` ×2 time digit.

## 4. H100, one batch (`box/out/h100/`, `box/box_m5.sh`, driver `box/run_box.sh`)
- **Setup.**
  - The same 8 H100s, NVLS on (NCCL defaults plus execute.py's two settings).
  - GPU lock held 02:15:12–02:33:36Z; results pulled back.
  - Code: worktree at HEAD 6bb7fc2 (`box/h100.version.txt`: only this directory untracked).
  - The FA3 `_C.abi3.so` is the same build in ak_env and titan_env (1704bb7c…, `box/out/h100/tables.txt`).
- **Timing.** CUDA graph, 7 trials × 20 replays, slowest rank. Each entry is the median, with the fastest–slowest trial in parentheses.
- **Rotary tables.** `--rotary` uses the upstream tables. The fp32 reference differs from the export's reference by 0.000e+00.
- **Numeric gate.** For each of our plans, the unfused and fused records ran in one process. The tables show the fused rows.

| C4 arm | S1 fused | H100 ms | rel_err fused | fused − unfused |
|---|---|---|---|---|
| new #1 | 4.486 | 5.155 (5.029–5.187) | 4.375e-03 | 1.230e-03 |
| M3 #1, new table (FA3) | 4.472 | 5.113 (5.077–5.194) | 4.375e-03 | 1.230e-03 |
| new expert best (head_chunked_ulysses) | 4.628 | 5.168 (5.054–5.211) | 4.391e-03 | 1.276e-03 |
| static SPMD | 5.597 | 6.234 (6.200–6.265) | 4.446e-03 | 1.538e-03 |
| DeepSpeed-Ulysses Replicated (cuDNN) | – | 5.026 (4.877–5.045) | 3.667e-03 | – |
| DeepSpeed-Ulysses 1/N (cuDNN) | – | 6.380 (6.306–6.866) | 3.667e-03 | – |
| TorchTitan AsyncTP (default: cuDNN on C4) | – | 6.780 (6.719–7.326) | 4.076e-03 | – |
| TorchTitan TP+SP (cuDNN) | – | 7.742 (7.714–7.773) | 4.225e-03 | – |

| C6 arm | S1 fused | H100 ms | rel_err fused | fused − unfused |
|---|---|---|---|---|
| new #1 | 15.160 | **17.087** (16.750–19.379) | 3.682e-03 | 1.094e-03 |
| M3 #1, new table (FA3) | 15.871 | 17.631 (17.241–19.478) | 3.682e-03 | 1.071e-03 |
| new expert best (tpsp\|sp) | 16.848 | 18.261 (18.006–20.230) | 3.627e-03 | 1.142e-03 |
| static SPMD | 17.917 | 19.355 (18.891–20.407) | 3.682e-03 | 1.170e-03 |
| TorchTitan AsyncTP (FA3) | – | 19.208 (18.702–21.016) | 3.513e-03 | – |
| DeepSpeed-Ulysses Replicated (cuDNN) | – | 19.488 (18.916–20.929) | 3.008e-03 | – |
| TorchTitan TP+SP (FA3) | – | 21.369 (20.856–22.382) | 3.678e-03 | – |
| DeepSpeed-Ulysses 1/N (cuDNN) | – | 22.908 (22.304–23.319) | 3.008e-03 | – |

- **Numeric gate.** Every arm uses the same fp32 reference. The fused − unfused relative difference is 1.07–1.54e-3, below 2⁻⁸ = 3.9e-3. The bounded-spin error flag is 0 on every fused row.
- **C6 comparisons.**
  - New #1 vs M3 #1 (FA3): −0.544 ms (−3.1%). The trial ranges overlap at the slow end.
  - New #1 vs TorchTitan AsyncTP, the fastest native: −11.0%.
  - New #1 vs the new expert best: −6.4%.
- **C4 comparisons.**
  - New #1, M3 #1 and the new expert best are within 1.1% of each other, with overlapping ranges.
  - The fastest native is DeepSpeed-Ulysses Replicated at 5.026 ms, with all weights resident on every rank. The new #1 is 2.6% above it and the M3 #1 is 1.7% above it.
- **nsys, C6 new #1 vs TorchTitan AsyncTP.** Closed buckets from `nsys_split.py buckets` (sha256 18034f7d…, the ead924e version, unchanged up to 6bb7fc2). Critical rank, median-wall iteration, ms (`box/out/h100/buckets_*.{txt,json}`):

| bucket | ours new #1 | TorchTitan AsyncTP | diff |
|---|---|---|---|
| attention | 7.024 | 6.966 | +0.058 |
| GEMM + relayout | 7.018 | 8.009 | −0.991 |
| elementwise / fused | 0.509 | 0.624 | −0.115 |
| comm + sync | 1.209 | 2.181 | −0.972 |
| idle | 0.855 | 0.170 | +0.685 |
| wall | 16.614 | 17.950 | −1.336 |

  - In the FA3 batch, the M3 #1's attention gap was +0.715 ms (`p4_native_audit/fa3/box/out/h100/buckets_*`). It is now closed, because the whole-sequence FA3 calls have no regional pieces and no LSE merges.
  - The native nsys wall falls below its timing range (burst clocks after idle; `p4_native_audit/followup` item E). Use the timing tables for ratios.

## 5. Open items (not investigated)
- **Bounded-spin error flag, unfused rows only.**
  - In this batch: the unfused records of C6 new #1, new expert best and static SPMD.
  - In the FA3 batch: 7 unfused rows per arm. In P2 (9a2d139), C6 tpsp|sp unfused was clear.
  - Every fused row has the flag at 0, and the unfused outputs match the reference (same rel_err as the fused records). Cause not investigated.
- **C4 re-search.** It returned a #1 0.3% above the re-priced M3 #1; on hardware the two are within the trial spread. Stage 1 yielded 9 skeletons under the new table (15 / 16 before). A wider search budget is the user's call.

## 6. Closing summary: the single-node 32K prefill campaign (committed results only)
- **P2 (9a2d139).** Inductor-compiled fused groups. For each of the eight plans in one batch, the measured fused-vs-unfused saving was 1.73–2.71× S1's prediction (e.g. C6 #1 22.560 → 19.302 ms).
- **P4 follow-up (ead924e).** Strictly matched runtime tax:
  - C4: tpsp|tpsp vs TorchTitan TP+SP +10.5% (both cuDNN); replicated ulysses|sp vs DeepSpeed-Ulysses Replicated +4.0%.
  - C6: +6.2% (backend mismatch) and +5.0% for the same two pairs.
- **FA3 arms (b5f1efa).** TorchTitan's FA3 binary, offered to our executor as a table-priced implementation:
  - same-batch gains of 0.28–0.44 ms on C4 and 1.64–2.33 ms on C6;
  - backend-matched C6 tpsp|tpsp vs TorchTitan TP+SP: 20.942 vs 21.691 ms (−3.5%);
  - C6 #1 vs AsyncTP: 17.534 vs 19.271 ms (−9.0%).
- **This re-search with the FA3 table (6bb7fc2).**
  - C6: the new #1 drops the regional attention split. S1 is 15.160 ms, −10.0% vs the re-priced expert best and −15.4% vs static SPMD. On the H100 it measures 17.087 ms, −11.0% vs TorchTitan AsyncTP in the same batch.
  - C4: stays at parity with the expert best and the M3 #1, 2.6% above DeepSpeed-Ulysses Replicated.

## 7. Commands, versions, raw logs
- **pro6000** (CPU; Python 3.11.14, gurobipy 13.0.3):
  - M0c rerun: `commands/run_m0c.sh` → `commands/run_m0c.out`, `m0c_out/`.
  - Search: `commands/run_m5.sh` with `commands/header_m5.sh`; logs in each case directory.
  - `commands/REPLACED_M0C.txt`.
  - `macro_diff.py` → `macro_diff.log`.
  - `fullayer/m3f_summary.py` → `m3f_summary_m5.log`.
- **H100 box** (torch 2.15.0+cu132, CUDA 13.2, cuDNN 9.26.0, NCCL 2.30.7, FA3 c3d14b2 TorchTitan build):
  - Scripts: `box/run_box.sh` → `box/box_m5.sh`.
  - Version and diff: `box/h100.version.txt`, `box/h100.code.diff` (HEAD 6bb7fc2; only this directory untracked).
  - Raw logs: `box/out/h100/*.log`, `ours.jsonl`, `natives.jsonl`, `profile_runs.jsonl`, `nsys_*.nsys-rep` (sqlite exports not kept).
  - Summary: `box/out/h100/h100_summary.{log,json}`, produced by `h100_summary.py`.
