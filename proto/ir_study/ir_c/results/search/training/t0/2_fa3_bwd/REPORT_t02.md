# T0.2 — FA3 backward: build and numeric gate

The implementing agent wrote this report; the main session saved it, because subagents may not write report files. Paths are relative to `training/t0/2_fa3_bwd/`.

## Batches

The driver is `../run_t0.sh`, with a single waiter. Batches are `box_t02.sh build|check`, each run under the GPU lock and pulled back afterwards.

| batch | GPU lock (UTC, 2026-12-11) | output |
|---|---|---|
| `t02_build` | 03:51:33–03:54:53 | `box/out/t02_build/` |
| `t02_check` | 03:56:15–03:57:43 | `box/out/t02_check/` |

Both batches start with `../nvls_gate.sh`, which runs `fullayer/p0/nvls_probe.py` with NCCL_DEBUG=INFO. The gate requires:
- correct results: all_reduce 36.0, reduce_scatter 8.0, all_gather 7.0;
- NVLS multicast available on all 8 devices.

Both runs were HEALTHY.

## Backups (`build.log`)

The 1704bb7c… binary in both environments was backed up before installing:
- ak_env → `~/fa3_rollback/ak_env_before_fa3_bwd/` (files plus a wheel, sha256 4d9de088…);
- titan_env → `~/fa3_rollback/titan_env_before_fa3_bwd/` (wheel sha256 8fdb787a…).

Each directory contains a `rollback.txt` with a single command: `uv pip install --python ~/<env>/bin/python --no-deps --reinstall <wheel>`.

## Build (`build_fa3_bwd.sh`; `build.log`, `box/out/t02_build/fa3_build_full.log`)
- **Source.** Commit c3d14b2d2a112236824c13106848dbfb73d10087, built in a separate copy `~/flash-attention-bwd` (`cp -a ~/flash-attention`; submodule cutlass 71275920). No other FA3 source copy was touched.
- **Flags.** FA3_FLAGS disables FP16, FP8, SM80, HDIM96, HDIM256, LOCAL, PAGEDKV, SPLIT, APPENDKV and CLUSTER. This is TorchTitan's set with only BACKWARD removed.
  - Built: BACKWARD, HDIM64, HDIM128, HDIM192, HDIMDIFF64, HDIMDIFF192, VARLEN.
  - Build command: `pip wheel --no-build-isolation`, nvcc 13.5, MAX_JOBS 96.
- **Result.**
  - FA3_BUILD_SECONDS 171, exit 0. The full build succeeded, so no split build was needed.
  - Wheel sha256 03d689da….
  - `_C.abi3.so` sha256 576910ab26ffcce60545966dd5b89bee93389f300c45c7524b97c89ad86b951f (74,493,056 bytes).
- **Install.** Installed into ak_env and titan_env with `uv pip install --no-deps --reinstall`. Both installed `.so` files hash to 576910ab…, and both report BACKWARD, HDIM192 and HDIMDIFF192 as enabled.
- `scripts/box_setup.sh` and the library tables were not changed.

## Numeric gate (`check_fa3_bwd.py`; `box/out/t02_check/check_fa3_bwd.{json,log}`; `check_summary.log`)

**Setup.**
- Runs under torchrun on 8 ranks, with the points spread across ranks.
- Library path: FA3 `flash_attn_func(causal=True, return_attn_probs=True)`, gradients by autograd from a seeded dO, bf16 inputs, B=1.

**Reference, per point.**

| S | reference path |
|---|---|
| ≤ 4096 | Math path in fp64 with autograd (scores, causal mask, softmax, P·V), computed one K/V head at a time |
| 8192 | Same math path in fp32 |
| 16384 | fp32 torch SDPA on the EFFICIENT_ATTENTION backend with autograd; K/V repeated to the query heads; LSE from the same backend's aten op |

The "pt" path, which FA3's own test uses as its comparison baseline, is the bf16 math path without upcast: query scaled first, one K/V head at a time.

**Pass rules.**
- out, dQ, dK and dV use FA3's own test rule (`hopper/test_flash_attn.py:256-257, 286, 344-349` at c3d14b2): max|lib − ref| ≤ 2·max|pt − ref| + atol, where atol = 2·max|(bf16(ref) + 0.3 − 0.3) − bf16(ref)|.
- LSE: |lse − ref| ≤ 1e-3 + 1e-3·|ref|, the same rule as the fa3_qv check.

**Results.**

| points | result |
|---|---|
| Required: hdim 128; (Hq, Hkv) ∈ {(8,1), (16,2), (64,8)}; S ∈ {1024, 4096, 8192, 16384} | **12 / 12 pass** |
| Probe: (D_qk, D_v) = (192, 128); (Hq, Hkv) ∈ {(16,16), (32,32)}; S ∈ {1024, 4096} | **4 / 4 pass** |

- Tightest margin: lib error = 0.33 × bound (dV, Hq/Hkv 16/2, S=16384).
- Maximum LSE error: 3.8e-6.
- FA3 forward + backward takes from 0.43 ms (16/2, S=1024) to 24.4 ms (64/8, S=16384).
- **(192, 128) backward on FA3: Yes.** No fallback backend is needed.

## Regression
fa3_qv `--check` (`calib_micro leaf --check` on `mla_leaf/calls/check_calls.json`) gives **20 / 20**. All 20 rows are identical to the summary from before this build (`fullayer/p4_native_audit/fa3/box/out/install/check_after_summary.log`). This is the explicitly requested C5-shaped regression and checks numerics only.

## Deliverables and acceptance
- Deliverables: `build.log`, `check_summary.log`, `fa3_bwd_support.json`.
- `fa3_bwd_support.json` records `required_all_pass: true`, `fa3_qv_20_of_20: true` and `mla_verdict_explicit: true`.

## Notes
- **Forward kernels in ak_env now come from the new binary.** The FA3 rows committed in the leaf table were measured with 1704bb7c…. The commit is the same and BACKWARD is the only flag difference. Forward numerics are unchanged (fa3_qv identical); forward timing with the new binary was not re-measured.
- **Version records.** `box/t02_*.version.txt` and `box/t02_*.code.diff`, at HEAD 73be442; only the `training/` directory is untracked.
