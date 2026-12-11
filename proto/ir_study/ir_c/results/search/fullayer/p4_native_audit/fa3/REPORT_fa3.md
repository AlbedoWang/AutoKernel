# FA3 for execute.py: TorchTitan's FlashAttention-3 build as a table-driven attention implementation

The implementing agent wrote this report; the main session saved it, because subagents are not allowed to write it. Paths are relative to this directory (`fullayer/p4_native_audit/fa3/`).

**Main result.** Same 8xH100 box, one batch, NVLS on. Running every attention block on TorchTitan's FA3 binary instead of cuDNN takes C6 Search #1 from 19.178 ms to **17.534 ms** (fastest–slowest of 7 trials: 17.186–19.406).
- The user's theoretical estimate of ~16.6 ms is not reached.
- That is 9.0% below TorchTitan AsyncTP in the same batch (19.271 ms, also on FA3).

## 0. The aborted first attempt (`box/out/h100_failed_omit_lse`)
- The FA3 arm crashed on its first plan with `RuntimeError: shape '[8, 4, 32768]' is invalid for input of size 131072`.
- Cause: the new FA3 branch in `attention_fwd4` returned the attention statistic (LSE) even when execute.py asks for it to be skipped (`omit_lse=True`, used for whole-sequence blocks). `_attention_batched` then tried to write it into a buffer sized from the full graph.
- Fix: `return o, None if omit_lse else lse`.
- `box/out/h100_smoke` then ran C4 and C6 Search #1 before the batch was rerun from scratch as `box/out/h100`.
- No number from the aborted attempt or the smoke run is used below.

## 1. Installing the binary into ak_env
- **Source:** titan_env's flash_attn_3 build, commit c3d14b2.
  - Built with ak_env's flags plus VARLEN, HDIM192 and HDIMDIFF192, forward only.
  - Still disabled: BACKWARD, FP16, FP8, SM80, HDIM96, HDIM256, LOCAL, PAGEDKV, SPLIT, APPENDKV, CLUSTER.
- **No rebuild.** uv's cached copy of that build matched titan_env's installed files byte for byte (6/6 files). It was re-zipped into its wheel and installed with `uv pip install --no-deps --reinstall` under the GPU lock (23:46:15–23:47:55Z).
- **`_C.abi3.so` sha256:** before 86fa6fe4… (20.8 MB), after 1704bb7c… (50.9 MB, the same as titan_env's). Re-checked inside the H100 batch.
  - Evidence: `box/out/install/{install.log,fa3_before.txt,fa3_after.txt}`, `box/out/h100/tables.txt`.
- **Rollback:** the old install is kept on the box in `~/fa3_rollback/ak_env_before_titan_fa3/` (files plus a wheel). Restore with `uv pip install --python ~/ak_env/bin/python --no-deps --reinstall <that wheel>`.
- **fa3_qv `--check`:** 20/20 pass before and after the swap, with identical numbers (`box/out/install/check_{before,after}_summary.log`). These are the existing numerics-only check calls (C5-shaped); no C5 timing was done.
- `scripts/box_setup.sh` now builds FA3 with the same flags.

## 2. Code changes (`code.diff`, against ead924e)
- **`autokernel/runtime/dispatch.py`**
  - `fa3_head_dims_fit` (:297): the head dims this build runs, citing `hopper/flash_api.cpp`.
  - `fa3_fits` (:310): the general capability rule.
    - Plain softmax attention: no score parts, soft-cap or position mask.
    - bf16 q, k and v.
    - Local query heads a multiple of local K/V heads.
    - Head dims fit the build.
    - Causal only where the call is square. FA3's causal mask is aligned bottom-right and cuDNN's top-left; they agree only on square calls, which excludes the context-parallel leaf.
    - There is no case name, op name or shape threshold.
  - `capable_impls` (:407) offers `fa3` wherever `fa3_fits` holds. `fa3` joins the tagged implementations, so its rows are keyed `|impl:fa3`.
- **`autokernel/runtime/lib.py`**
  - `_fa3_softcap` became `_fa3(…, cap=None)` (:991), reusing the existing FA3 path.
  - `attention_fwd4` has a new `fa3` branch (:1120): K/V heads go in grouped, and the statistic is returned unless omitted.
  - `_attention_region` passes grouped heads for `fa3`.
- **`proto/ir_study/common/cost.py`**
  - `piece_key(…, impl)`.
  - `Blocks._regional_calls` (:242) prices each regional attention block at its cheapest capable implementation.
    - The default implementation uses its measured row or the roofline.
    - Any other implementation is used only if every piece has its own measured row.
    - Ties go to the default.
  - `Blocks.attention_impl` (:146) returns that choice.
- **`execute.py`:** `Executor.impl` (:781) uses `attention_impl`, so the executor runs exactly what S1 priced.
- **`calib_micro.py`:** an attention call may carry an `impl` field, and is timed and keyed with it.
- **`attn_calls.py`:** enumerates C4 and C6 on the 8 and 2x4 meshes (previously C2 and C5).
- No new CLI flag, config field or schema. With the repository table (no FA3 rows) every choice falls back to the default, so behaviour equals HEAD.

## 3. Tests (existing only; HEAD copy vs changed copy, on pro6000)
- `test_cost.py`: 8 failed / 15 passed on both, with all 41 assertion lines identical (`logs/test_cost_{HEAD_all,all}.log`). The 8 failures already exist at HEAD: the tests expect model values, but the table now holds measured rows.
- `tests/unit`: 42 passed on both (`logs/test_unit{_HEAD,}.log`).
- No test added or changed.

## 4. FA3 table rows
- **Calls:** C4 and C6 on 8 and 2x4 give 57,405 distinct regional attention calls. FA3 can run all of them (`logs/attn_calls.log`, `logs/prepare_calls.log`).
- **Sampled first:** 160 calls, projecting 294 s for the full set (`box/out/measure_sample/sample_estimate.log`).
- **Full run:** 420 s, 0 errors. Re-measuring the 160 sampled keys gives a median ratio of 0.998.
- **FA3 vs the table's cuDNN row for the same key:** median ratio 0.875 (p10 0.791, p90 1.163). FA3 is cheaper on 40,161 of 57,405 keys.
- **Not yet in the repository table.** The rows are staged in `rows/fa3_rows.jsonl.gz` (sha256 f0da4841…). Each run here appended them to its own copy of the table only. Appending them to `autokernel/data/tables/h100/leaf_measured.jsonl` makes FA3 the default choice wherever it is cheaper; **that decision is the user's.**

## 5. S1 re-pricing (no search; `logs/compare_reprice.log`)
Every causal attention task in all 12 plans switches to FA3. The old-table records reproduce the earlier exports exactly.

S1 of the fused plans, old table → new (ms):

| plan | C4 | C6 |
|---|---|---|
| Search #1 | 4.810 → 4.472 | 17.122 → 15.871 (−1.251) |
| tpsp\|sp | 6.167 → 5.829 | 18.934 → 16.848 |
| tpsp\|tpsp | 7.548 → 7.209 | 21.261 → 19.175 |
| ulysses\|sp | 4.992 → 4.653 | 19.212 → 17.126 |
| cm_asynctp | 8.694 → 8.356 | 20.578 → 18.491 |
| static SPMD | 5.936 → 5.597 | 20.003 → 17.917 |

- **C4** (head dim 128): every plan gains 0.338 ms.
- **C6:** Search #1 gains less than the experts (−1.251 vs −2.086 ms).
  - Search #1 splits attention into 64 blocks of regional pieces. That layout was the cheaper one under cuDNN (9.225 vs 9.523 ms per device) but is the dearer one under FA3 (7.974 vs 7.437 ms).
  - Its S1 lead over tpsp|sp shrinks from 1.812 to 0.977 ms.
  - A re-search with FA3 available was not run; that is the user's decision.

## 6. H100 batch (`box/out/h100/fa3_summary.log`)
**Setup**
- Same 8 GPUs, NVLS on.
- CUDA graph, 7 trials × 20 replays, slowest rank.
- Two copies of the same code that differ only in the leaf table; each log header records the table hash.
- `--rotary` true tables throughout.

**Numeric gate**
- Both arms use the same fp32 reference.
- FA3 fused error equals cuDNN fused error to 4 significant digits (C4 4.37–4.55e-3, C6 3.63–3.83e-3).
- Fused − unfused, relative: 0.95–1.84e-3 in both arms. That is below 2⁻⁸ = 3.9e-3, the threshold used for "within bf16 rounding".
- The spin error flag is 0 on all 24 fused rows.

**Open issue:** the spin error flag (a bounded flag wait timed out on some rank; `autokernel/runtime/sync.py:84-90`, `execute.py:1307`) is set on 7 **unfused** rows per arm.
- The same 7 plans in both arms: C4 tpsp|tpsp and cm_asynctp; C6 all except Search #1. So FA3 is not the cause.
- In P2 (9a2d139), C6 tpsp|sp unfused had the flag clear. This is therefore a change since P2; the cause is not identified.
- Unfused timings are not used for any conclusion.

**C4, fused, median ms (fastest–slowest trial)**

| plan | cuDNN arm | FA3 arm | FA3 − cuDNN | S1 predicted |
|---|---|---|---|---|
| Search #1 | 5.400 (5.243–5.420) | 5.124 (5.045–5.152) | −0.276 | −0.338 |
| tpsp\|sp | 6.800 | 6.463 | −0.337 | −0.338 |
| tpsp\|tpsp | 8.563 | 8.213 | −0.350 | −0.338 |
| ulysses\|sp | 5.743 | 5.308 | −0.435 | −0.338 |
| cm_asynctp | 8.649 | 8.293 | −0.356 | −0.338 |
| static SPMD | 6.618 | 6.236 | −0.382 | −0.338 |

- C4 natives, same batch: DeepSpeed-Ulysses Replicated 5.034, Ulysses 1/N 6.372, TorchTitan AsyncTP 6.780, TorchTitan TP+SP 7.736. TorchTitan's default resolves to cuDNN on C4.
- Search #1 FA3 is +1.8% vs Ulysses Replicated. ulysses|sp FA3 is −16.7% vs Ulysses 1/N.

**C6, fused, median ms**

| plan | cuDNN arm | FA3 arm | FA3 − cuDNN | S1 predicted |
|---|---|---|---|---|
| Search #1 | 19.178 (18.873–20.962) | 17.534 (17.186–19.406) | −1.644 | −1.251 |
| tpsp\|sp | 20.001 | 18.261 | −1.739 | −2.086 |
| tpsp\|tpsp | 22.902 | 20.942 | −1.960 | −2.086 |
| ulysses\|sp | 21.298 | 18.971 | −2.327 | −2.086 |
| cm_asynctp | 20.717 | 18.743 | −1.973 | −2.086 |
| static SPMD | 21.310 | 19.230 | −2.080 | −2.086 |

- C6 natives, same batch: TorchTitan AsyncTP 19.271 (FA3), DeepSpeed-Ulysses Replicated 19.412, TorchTitan TP+SP 21.691 (FA3), Ulysses 1/N 23.017.
- With FA3 on both sides:
  - Search #1 is −9.0% vs AsyncTP.
  - tpsp|tpsp is −3.5% vs TP+SP (20.942 vs 21.691).
  - tpsp|sp is −15.8% vs TP+SP (mixed strategy, not a tax).
  - cm_asynctp is −2.7% vs AsyncTP.

**nsys: C6 Search #1 (FA3 arm) vs TorchTitan AsyncTP.** Closed buckets on the critical device's median-wall iteration, using `nsys_split.py` as of ead924e (`box/out/h100/buckets_*.txt`):

| bucket (ms) | ours | TorchTitan | ours − TorchTitan |
|---|---|---|---|
| attention | 7.714 | 6.999 | +0.715 |
| GEMM + relayout | 7.231 | 8.163 | −0.932 |
| elementwise | 0.542 | 0.633 | −0.091 |
| communication + sync | 0.762 | 2.232 | −1.470 |
| idle | 0.594 | 0.149 | +0.445 |
| wall | 16.843 | 18.176 | −1.333 |

- Attention kernels per iteration (`attn_kernels.py`):
  - ours: 30 kernels (FA3 6.35 + 1.07 ms, LSE merges 0.41 ms);
  - TorchTitan: 2 (one varlen FA3 kernel of 7.00 ms).
- The remaining attention gap is therefore Search #1's regional pieces plus their merges.
- The native nsys wall falls below its timing range; see `../followup` E on the burst clocks. Use the timing tables for ratios.

## GPU lock times (UTC, 2026-12-11)
- measure_sample: requested 00:09:39, acquired 00:18:33, ended 00:20:30.
- measure_full: 00:21:43–00:29:07.
- Failed attempt: 00:32:30, aborted ~00:35.
- Smoke: 00:37:39–00:40:23.
- h100: 00:41:15–01:20:50.
- Buckets post-processing: ~01:21–01:22.

## Versions
- torch 2.15.0+cu132, triton 3.9.0, NCCL 2.30.7, cuDNN 9.26.0, driver 620.70.10, FA3 c3d14b2 built with the titan flags.
- Per batch: `box/*.version.txt`, `box/*.code.diff`. The box diffs are against fefdf97, so they also contain the follow-up changes now committed in ead924e. The top-level `code.diff` holds only this task's changes against ead924e.
