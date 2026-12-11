# T0.3 — NCCL + GEMM concurrency contention α (library micro-benchmark)

The implementing agent wrote this report; the main session saved it (subagents may not write report files). Paths are relative to `training/t0/3_alpha_micro/`.

## Batch
- **Run.** Batch `t03`, GPU lock held 03:58:44–04:10:09Z on 2026-12-11 (`box_t03.sh`; output `box/out/t03/`).
- **Order of steps.**
  1. NVLS gate: HEALTHY.
  2. Background clock log: `nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu --format=csv -lms 200` → `clocks.csv` (26,624 samples).
  3. Smoke test: `bench_alpha.py --quick` (2 GEMM shapes × 2 collective configs), 0 errors.
  4. Full run: `bench_alpha.log`.
  5. Summaries: `summarize_alpha.py` → `summary.log`; `aggregate_alpha.py` → `aggregate.log`.

## Configuration
Library calls only; nothing is fitted. NVLS on, NCCL defaults plus execute.py's two settings.

- **GEMMs.** bf16 `torch.mm(out=)`, 21 shapes:
  - M ∈ {1024, 2048, 4096, 8192} × (N, K) ∈ {(8192, 8192), (28672, 8192), (8192, 28672), (7168, 8192), (8192, 7168)};
  - plus the dW shape (M 8192, N 28672, K 2048).
- **Collectives.** `all_gather_into_tensor` and `reduce_scatter_tensor`, issued on their own CUDA stream. Size is the per-rank total (all-gather output, reduce-scatter input).

| group | ranks per group (all groups run together) | sizes (MiB) |
|---|---|---|
| 8 | the world | 64, 256, 512, 856 |
| 4 (FSDP4 × TP2, TP inner) | {0,2,4,6}, {1,3,5,7} | 64, 256, 428 |
| 2 (FSDP2 × TP4) | {0,4}, {1,5}, {2,6}, {3,7} | 64, 256, 428 |

  This gives 20 collective configs × 21 GEMM shapes = 420 rows.
- **Protocol per row.**
  - Solo GEMM and solo collective: 5 warm-ups, then 7 trials × 20 back-to-back calls, timed with CUDA events.
  - Concurrent GEMM and concurrent collective: 7 trials × 20 calls of the measured side.
  - Each trial runs after `cuda.synchronize` and a barrier. Its time is the per-call mean on the slowest rank.
  - α = concurrent trial / median solo trial. Each row reports the median and p10–p90 over its 7 trials.

### How steady-state overlap is guaranteed and checked
- **Cover.** The other stream runs a cover of `ceil(1.5 × 20 · t_measured / t_cover) + 2` calls.
- **Start.** The measured stream waits on an event recorded after the cover's first call, so the measured calls start while the cover is already running.
- **Check.** An event recorded before the cover's last call must come after the measured calls' end event (`Event.elapsed_time ≥ 0`, required on all ranks). This proves the measured calls lie fully inside the cover's running window.
- **Redo.** A trial that fails the check is redone with the cover doubled.
  - 2,472 redos occurred in 241 rows; all then passed.
  - They come from collectives slowing down far beyond the 1.5× margin.

## Results (`summary.log`: all 420 rows; `aggregate.log`: groupings)

**Overall.** 0 errors, 0 failed collective result checks.

| | median | p10 | p90 |
|---|---|---|---|
| α_gemm | 1.101 | 0.941 | 1.531 |
| α_comm | 1.795 | 1.322 | 7.570 |

**By collective config.** Median over the 21 GEMM shapes (min–max), for example all_gather on group 8:

| all_gather, group 8 | α_gemm | α_comm |
|---|---|---|
| 64 MiB | 1.071 (0.889–1.677) | 3.545 (1.533–22.9) |
| 256 MiB | 1.158 | 1.800 |
| 512 MiB | 1.199 | 1.575 |
| 856 MiB | 1.099 | 1.510 (1.292–2.664) |

- reduce_scatter and the group 4 / group 2 configs follow the same pattern.
- 64 MiB is the worst case in every group: α_comm median 3.5–4.5, maximum about 30.

**By GEMM shape.**
- Small GEMMs (M=1024) slow down the most: α_gemm 1.35–1.75.
- The largest GEMMs (8192×28672×8192 and 8192×8192×28672) slow collectives the most: α_comm median ~8.0, maximum 30.3. The collectives are starved of SMs.

## Clocks (acceptance item: not met as stated)
- **Setup.** Clocks are unlocked; power limit 700 W (`nvidia_smi_q.txt`).
- **Run-wide medians per phase:**

| phase | SM clock (MHz) | power (W) |
|---|---|---|
| gemm_solo | 1418 | 684 |
| comm_solo | 1530 | 657 |
| gemm_conc | 1702 | 623 |
| comm_conc | 1455 | 637 |

- **No time drift.** Per phase, the first and last 10% of rows differ by −4.4% to +2.7%.
- **Flagged windows.** 52 phase windows ran below 0.90 × the run-wide median of their phase type.
- **Rows with α_gemm < 1.**
  - There are 124 of 420, mostly the large GEMMs.
  - Their clocks: solo 1380 MHz vs concurrent 1672 MHz.
  - Across rows, α_gemm barely correlates with the clock ratio (−0.074; median clock ratio 1.191).
  - These rows therefore mix contention with power-cap clock behaviour. The two effects have not been separated.
- **Verdict.** Zero errors ✅. Clock acceptance is not met as stated: there is no drift over time, but the SM clock differs systematically between phases. The option is a rerun with clocks locked (`nvidia-smi -lgc`). That needs sudo and changes the state of a shared box, so it is the user's decision and was not done.

## Records
- Versions: `box/t03.version.txt`, `box/t03.code.diff` (HEAD 73be442; torch 2.15.0+cu132, NCCL 2.30.7).
- Raw data:
  - `alpha_table.jsonl`: every row with its trials, cover counts, retries and the UTC window of each phase;
  - `clocks.csv`.
- Summaries: `summary.log`, `aggregate.log`.
