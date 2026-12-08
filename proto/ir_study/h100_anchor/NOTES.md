# H100 anchor calibration: S1's ranking of seven C2 plans against an 8xH100 box

The approved plan (user, 2026-12-08), executed as written except where marked **deviation**.  C2 full size (the traced HF
Llama-3-8B prefill layer's attention block, 32768 tokens), flat mesh of 8, bf16, 1/N weight starts (the gathers are timed),
unfused.  Worktree `AutoKernel/ir-c-search`, branch `prototype/ir-c-search`: S1 priced at HEAD db5963b, the GPU runs at
HEAD c08db05 (the concurrent agent's D4 / D5 commits in between touch only `ir_c/factored.py`, `ir_c/milp.py` and
`results/search/step3/`, none imported here); nothing committed, no existing file edited.  Evidence below is under
`proto/ir_study/ir_c/results/search/h100_anchor/` (`R/`); every log starts with date, host, the worktree version recorded
before the sync (`R/version.txt`: HEAD, `git status`, `git diff --stat HEAD`), the sha256 of every file used as found on that
machine, env, Python / torch / cuDNN / NCCL versions, GPUs, the command (`run.sh`).  The tables are `R/summary.log`
(`summary.py`).  **Every S1 number is a model value; every measured number is from the 8xH100 box.**

## 1. Outcome (acceptance outputs)

- **Spearman(measured, S1) over the seven plans: 0.393** (`R/summary.log` section 1).
- Measured order **d < c < e < b < a < f < g** (3.705 / 3.879 / 3.915 / 3.942 / 4.139 / 4.792 / 4.870 ms); S1 order
  b < a < c < d < e < g < f (2.312 / 2.342 / 2.364 / 2.444 / 2.566 / 3.245 / 3.572 ms).  Measured / S1 = 1.34 (ring) ...
  1.77 (a).
- **"(a) < (c) < (d) < ring / mercury" does not hold**: it is reversed among a, c, d (d 3.705 < c 3.879 < a 4.139 ms);
  a, c, d < ring (4.792) < mercury (4.870) does hold, but ring and mercury swap relative to S1 (S1: mercury 0.33 ms
  faster; measured: ring 0.08 ms faster).
- **Where it breaks, by component** (nsys, S1's critical device, `R/summary.log` sections 2-5):
  1. *Attention efficiency of small head chunks* (a, b, c vs d).  S1 prices two 2-query-head chunks the same as one
     4-head block (2 x 0.633 = 1.266 vs 1.260 ms); on the box the chunked cuDNN leaf is 2 x 0.956 = 1.912 vs 1.712 ms
     (micro, section 4), +0.20 ms; in the graph replays attention is 1.97 ms in a / b / c vs 1.79 ms in d.  The
     cuDNN leaf is 1.20-1.51x S1's roofline on every block, worst on the 2-head chunks (1.51) and Mercury's diagonal half
     (1.48), best on full rectangles (1.20-1.24); FA3 takes 0.71-0.92x cuDNN's time on the same pieces.
  2. *Communication that S1's per-receiver CE sum cannot see* (a, b, c; also e, g): the head-chunked o_proj weight
     gather is 4096 rows of 512 B per move (56 copy-engine 2-D ops per receiver): 230 us vs S1 65.4 us per group (x3.5,
     twice per plan); hot-source gathers (several receivers pulling one source: X0 / output relayouts of e, f; Mercury's
     all-gather and K / V moves) 1.75-1.95x; all-to-alls staggered by source 1.17-1.32x; a's Q / K / V weight gathers in
     28-move chunk groups 1.74-2.41x (section 5).  On the critical device CE busy is 1.11-1.16 ms in a / b / c vs
     0.71 ms in d, and the compute stream idles 0.59-0.89 ms (a / b / c) vs 0.54 ms (d), where S1 expects the chunk loop
     to hide the all-to-alls (S1 idle 0.02-0.08 vs 0.24 ms).
  3. *Launch / layout overhead of the chunk loops*: elementwise (RoPE chains written heads-major) and GEMMs: "other" SM
     time 0.96-1.00 ms (a, b, c) vs 0.84 ms (d); eager per node class, einsum 0.63-0.68 ms (a, b, c) vs 0.50 ms (d)
     against S1's 0.442 ms for all (section 3).  The elementwise ops (mostly the RoPE chains) cost 1.57-1.67x S1 in every
     plan (0.74-0.77 vs 0.46-0.48 ms), so they shift all plans alike.
  4. *Ring vs Mercury*: Mercury's attention blocks run at 1.21 / 1.48x S1 against the ring's 1.20-1.35x, its 8 MiB
     all-to-all / all-gather groups at 1.32 / 1.75x against the ring's rotations at 1.34-1.41x and merges at 1.06x
     (0.529 vs 0.500 ms); S1's 1.30 ms of "wait devices" on Mercury's critical device grows to 2.53 ms of idle.
- Not the cause: NCCL (the one NCCL group, 8 KiB, and every NCCL option S1 priced is within 0.84-1.00x of the table,
  section 6), library GEMM tables at the unchunked shapes (eager: einsum9 172 vs 177 us, einsum10 / 11 42.5 vs 44.2 us,
  `R/nsys/d_ulysses_split.json`), the RMSNorm chain (254 vs 228 us in d; 0.9-1.3x per large op, elementwise8 1.9x),
  merges (ring 1.06x).

## 2. The seven plans and S1 (`plans.py`; `R/s1_plans.log`, run on pro6000; plan JSONs `R/plans/`)

| plan | program | S1 ms | compute | merge | NCCL | CE | wait comm | wait devices | launches | computes / moves / merges | move groups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | D3 S1 winner (`step3/d3/C2_8_factored.json` rows_[0]), unfused | 2.342 | 2.210 | 0.059 | 0.014 | 0.707 | 0.058 | 0.000 | 45 | 344 / 728 / 8 | 17 |
| b | CP3c rank 1, K RoPE after the all-to-all (`cp3c/C2_8_experts.json` rows_[0]), unfused | 2.312 | 2.215 | 0.059 | 0.014 | 0.799 | 0.024 | 0.000 | 41 | 312 / 840 / 8 | 15 |
| c | head_chunked_ulysses | 2.364 | 2.210 | 0.059 | 0.014 | 0.707 | 0.081 | 0.000 | 41 | 312 / 728 / 8 | 13 |
| d | ulysses | 2.444 | 2.186 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 232 / 504 / 0 | 9 |
| e | agkv zigzag | 2.566 | 2.187 | 0.000 | 0.014 | 0.727 | 0.286 | 0.080 | 31 | 232 / 448 / 7 | 11 |
| f | ring zigzag | 3.572 | 2.877 | 0.500 | 0.014 | 0.896 | 0.181 | 0.000 | 44 | 288 / 448 / 56 | 23 |
| g | mercury (catalog) | 3.245 | 1.630 | 0.000 | 0.014 | 0.646 | 0.305 | 1.296 | 30 | 236 / 424 / 8 | 13 |

(S1 breakdown on its critical device, ms.)  Weight starts: a its own D3 params; c-g the `step3/b/b_baseline.json` best
placement (RMSNorm e/8, q / k / v KV-heads/8, o e/8); b enumerated as b_baseline does over its unfused program: **all 16
combinations price 2.3125 ms in S1** (listed in `R/s1_plans.log`), so the first in enumeration order is taken (b_baseline's
`min` does the same on ties): RMSNorm e/8, q / k / v / o KV-heads/8.  S1 chose CE for every move group except the RMSNorm
weight's (NCCL all-to-all, 13.8 us).

## 3. Correctness (`R/timing/timing.jsonl`, `R/timing/timing.log`)

The case output (the residual sum, traced name `add30`) gathered from the 8 ranks' output boxes against `runtime/lib.reference`
of the traced layer on one GPU (fp32), the same seeded inputs and weights (`runtime/harness.seeded_values(traced, 0)`):
relative error (norm) 1.63e-2 (d, g) / 1.64e-2 (a, b, c, e, f), eager and graph replay alike; the bf16 single-GPU
reference itself is 2.054e-2 from the fp32 one.  No bounded-spin error flag (`err` false) on any plan.

## 4. Timing (`R/timing/timing.jsonl`, `R/timing/timing.log`; one run, all seven plans, the same 8 GPUs, nothing else on them)

| plan | S1 ms | measured ms (median [min, max] of 7 trials x 20 replays, slowest rank) | measured / S1 | S1 rank | measured rank |
|---|---|---|---|---|---|
| a | 2.342 | 4.139 [4.117, 4.145] | 1.77 | 2 | 5 |
| b | 2.312 | 3.942 [3.923, 3.953] | 1.70 | 1 | 4 |
| c | 2.364 | 3.879 [3.861, 3.889] | 1.64 | 3 | 2 |
| d | 2.444 | 3.705 [3.686, 3.720] | 1.52 | 4 | 1 |
| e | 2.566 | 3.915 [3.903, 3.921] | 1.53 | 5 | 3 |
| f | 3.572 | 4.792 [4.780, 4.804] | 1.34 | 7 | 6 |
| g | 3.245 | 4.870 [4.821, 4.892] | 1.50 | 6 | 7 |

The empty iteration (join, flag reset, barrier) is 8.1-8.3 us of each measured iteration.

## 5. nsys per plan vs S1, component by component (`R/nsys/<plan>.nsys-rep`, `<plan>_split.{log,json}`)

One nsys session per plan (`--cuda-graph-trace=node`, capture range = 2 eager iterations with an NVTX range per S1 node,
then 5 graph replays); `nsys_split.py`.  Graph-node tracing changes the wall by -1% to +7% (d 3.682 vs 3.705 untraced, a
4.423 vs 4.139), so walls here are for attribution only.  Critical device per S1; ms:

| plan | dev | S1: compute / merge / NCCL / idle (wait comm, wait dev) / CE | graph replay: wall = SM busy (GEMM / attention / other / merge / NCCL) + local memcpy + idle (barrier) / CE busy (overlapping SM) |
|---|---|---|---|
| a | 0 | 2.210 / 0.059 / 0.014 / 0.058 (0.058, 0.000) / 0.707 | 4.423 = 3.437 (0.461 / 1.972 / 0.999 / 0.000 / 0.007) + 0.100 + 0.888 (0.089) / 1.114 (0.656) |
| b | 0 | 2.215 / 0.059 / 0.014 / 0.024 (0.024, 0.000) / 0.799 | 4.230 = 3.368 (0.437 / 1.969 / 0.956 / 0.000 / 0.008) + 0.108 + 0.759 (0.085) / 1.161 (0.765) |
| c | 0 | 2.210 / 0.059 / 0.014 / 0.081 (0.081, 0.000) / 0.707 | 4.068 = 3.383 (0.438 / 1.971 / 0.970 / 0.000 / 0.009) + 0.101 + 0.587 (0.093) / 1.150 (0.836) |
| d | 0 | 2.186 / 0.000 / 0.014 / 0.244 (0.244, 0.000) / 0.603 | 3.682 = 3.062 (0.428 / 1.789 / 0.836 / 0.000 / 0.009) + 0.081 + 0.539 (0.022) / 0.710 (0.423) |
| e | 7 | 2.187 / 0.000 / 0.014 / 0.365 (0.286, 0.080) / 0.727 | 3.949 = 3.084 (0.433 / 1.662 / 0.866 / 0.111 / 0.015) + 0.061 + 0.807 (0.020) / 1.063 (0.577) |
| f | 1 | 2.877 / 0.500 / 0.014 / 0.181 (0.181, 0.000) / 0.896 | 4.862 = 3.997 (0.431 / 1.770 / 0.889 / 0.899 / 0.014) + 0.061 + 0.802 (0.022) / 1.271 (0.847) |
| g | 5 | 1.630 / 0.000 / 0.014 / 1.601 (0.305, 1.296) / 0.646 | 4.865 = 2.270 (0.435 / 0.934 / 0.837 / 0.055 / 0.010) + 0.060 + 2.533 (0.005) / 0.826 (0.381) |

"merge" on the box = the `_lse_merge_k` kernels (the regional attention leaf's piece merges too, hence f 0.899 vs S1's
0.500 for the Merge tasks alone); "other" = elementwise / reduction / copy kernels; local memcpy = device-to-device copies on
the compute stream (library output copies).  Eager iteration, GPU time per S1 node class on the critical device (S1 /
measured, ms; NCCL eager includes waiting for the peers):

| plan | CE | attention | einsum | elementwise | rowwise | merge |
|---|---|---|---|---|---|---|
| a | 0.707 / 0.869 | 1.266 / 1.994 | 0.442 / 0.678 | 0.476 / 0.761 | 0.025 / 0.033 | 0.059 / 0.034 |
| b | 0.799 / 0.977 | 1.266 / 1.987 | 0.442 / 0.626 | 0.482 / 0.755 | 0.025 / 0.034 | 0.059 / 0.035 |
| c | 0.707 / 0.862 | 1.266 / 1.988 | 0.442 / 0.628 | 0.476 / 0.761 | 0.025 / 0.034 | 0.059 / 0.034 |
| d | 0.603 / 0.536 | 1.260 / 1.806 | 0.442 / 0.496 | 0.459 / 0.765 | 0.025 / 0.035 | - |
| e | 0.727 / 0.800 | 1.261 / 1.799 | 0.442 / 0.499 | 0.459 / 0.750 | 0.025 / 0.034 | 0.000 / 0.036 |
| f | 0.896 / 0.922 | 1.951 / 2.435 | 0.442 / 0.498 | 0.459 / 0.741 | 0.025 / 0.035 | 0.500 / 0.529 |
| g | 0.646 / 0.697 | 0.704 / 1.013 | 0.442 / 0.502 | 0.459 / 0.764 | 0.025 / 0.036 | - |

Per node (`R/nsys/d_ulysses_split.json`, device 0): einsum9 172.2 vs 176.8 us, einsum10 / 11 42.5 vs 44.2, einsum27
218.6 + 18.4 memcpy vs 176.8 (the library einsum permutes the heads-major input), attention26 1784.4 + 20.5 vs 1259.8, the
RoPE ops elementwise12-18 35-75 vs 14-37 us each (heads-major outputs written from a sequence block), the RMSNorm chain
elementwise0-8 / rowwise2 1-57 vs 3-48 us, each CE node 0.79-0.92x S1 in the (unsynchronized) eager iteration.

## 6. Library-op microbenchmarks (`micro.py`; `R/micro/micro.json`, `R/micro/micro.log`; nothing fitted, no table changed)

- **Attention** (section 4 of `R/summary.log`; every distinct block of the seven plans, as the harness runs it, its pieces
  as bare cuDNN calls and as FA3, S1's block price and per-piece roofline): leaf / S1 block 1.20-1.51; bare cuDNN pieces /
  S1 pieces 1.27-1.76 (the 2048-row ring / agkv pieces worst: 0.274 vs 0.156 ms for 2048 x 2048 diag + full + diag);
  FA3 pieces / cuDNN pieces 0.71-0.92.  The regional leaf's own overhead (clear, LSE merges) over its bare pieces:
  0.05-0.10 ms on ring steps (0.373 vs 0.274).
- **CE groups** (section 5; all receivers at once, one barrier kernel starts each replay, its own time subtracted): the
  harness's staggered order / S1: all-to-alls 1.17-1.32, weight gathers in whole 1/N blocks 1.11-1.23, ring rotations
  1.34-1.41 (8 MiB, one pull each), Mercury's 66 MiB partial moves 0.96-0.97, hot-source groups 1.75-1.95, the 512-B-row
  o_proj chunk gathers 3.51-3.53.  Plan order (every receiver pulling the sources in rank order) 1.4-2.5x the staggered
  time on the all-to-alls and whole-block gathers.  The same bytes as plain contiguous copies take the same time as the
  2-D copies except on the o_proj chunk gathers (77-81 vs 229-231 us): 2-D copies cost only where the rows are 512 B.
- **NCCL** (section 6): all-to-all and all-gather at every message size S1 priced for the plans (8 KiB-64 MiB):
  0.84-1.00x the h100x8 table.  The NCCL rotation (send / receive pair, 8 MiB, CUDA graph): 120.4 us vs S1's 50.5 us
  (`steps.piece_time` prices it as an all-to-all of n / (n - 1) the bytes); S1 chose CE for every rotation, so it does not
  enter the plans.
- **Concurrency** (section 7; GEMM 4096 x 4096 x 4096 bf16, 178.6 us alone): with a concurrent NCCL all-to-all (32 MiB per
  rank, 137.6 us alone) the GEMM runs 1.21x slower and the all-to-all 1.16x slower, i.e. 216 / 160 us overlapped against
  S1's serialized 316 us; with concurrent CE pulls (7 x 4 MiB, staggered, 149.2 us alone) the GEMM runs 1.045x and the
  pulls 1.033x slower: S1's "CE fully parallel" holds to ~5%.  (`R/micro/micro_run1_superseded.*`: the first run, whose CE
  interferer pulled in rank order -- 576.7 us alone, a pairing artefact; replaced, everything else in it agrees within
  noise.)

## 7. Cross-check through the existing executor (plan step 3) -- partly possible

- **Ulysses: run, but not the same decomposition.**  No C2-only workload exists in the registry, so no IR-0 plan of the
  attention block alone; the one IR-0 plan of this workload (`ak/results/local_review/layer-headroom-20261206/pro/free/
  llama_prefill_32768.json` in the main checkout, copied to `R/ir0/ulysses_layer_32768_free.json`, sha256 b7f211ec...)
  is a free MILP optimum of the *whole layer*: Ulysses (attention KV-heads/8, every other op sequence/8) but with
  replicated weights (no gathers), Lamport all-to-alls (SM, not CE) and generated fused kernels, plus the MLP.  It
  assembles and runs with the current code through `scripts/run_plans.sh`: status OK (check 9.7e-4 against the declared
  reference), 5.106 ms [5.051, 5.114] for the whole layer vs its own prediction 4.115 ms (`R/ir0/run_plans.log`,
  `R/ir0/ulysses_layer.jsonl`).  Component cross-check of the shared library leaf (nsys, graph replays,
  `R/ir0/ulysses_layer_split.log`): the IR-0 runtime's cuDNN attention kernel on the same block (4 query heads, 1 KV head,
  32768 causal) takes 1.95-2.02 ms (median per device) vs 1.79 ms in this harness's graph replays (d, device 0) and 1.71 ms
  in the microbenchmark; both executors put the leaf 1.4-1.6x above S1's 1.26 ms.  The ~10% difference between the two
  executors on the same library call is not explained (operand layouts / strides are a candidate; not investigated).
- **Ring: not produced.**  No IR-0 plan of a zigzag ring exists for this workload's trace (the
  `llama-traced-index-20261130/causal-relay` ones predate it and carry no `workload`).  `autokernel/tools/solve.py` cannot
  pin a tiling: `search/problem.build` takes no tiling filter (its `tiling_filter` hooks in `search/repeated.py` /
  `boundary.py` are unused since 4199a1b), so a pinned ring plan would need either replacing `mesh.candidates.tilings` at
  run time in a solve script (a monkey patch, which needs your approval under the code rules) or a new script that picks
  one candidate per op and transfer by hand and exports it through `export.from_solution` (new code outside this
  directory's scope).  Either would still be a whole-layer plan with IR-0's serial ring (`runtime/serial_exec`), not the
  C2 cut with these moves.  Not done; awaiting your decision.

## Code (new files only, `proto/ir_study/h100_anchor/`)

| file | what |
|---|---|
| `plans.py` | the seven programs -> unfused -> 1/N starts -> `ir_c/lower.py` -> S1 (`common/cost.price`); writes each plan JSON (tasks, inputs, outputs, S1 report with every move group's chosen realization and every timeline node) |
| `execute.py` | the one harness for all seven plans (torchrun, 8 ranks): replay, buffers, schedule, execution, check, CUDA-graph timing |
| `micro.py` | library-op microbenchmarks at the plans' own shapes (attention blocks, CE groups, NCCL, concurrency) |
| `nsys_split.py` | splits an nsys trace of `execute.py --profile` into components next to S1 |
| `summary.py` | the tables below from the result files |
| `run.sh` | log header (date, host, version file, sha256 of every file used on that machine, env, versions, command) + run |

## How the harness executes a plan (`execute.py`), and how 1:1 was checked

- **Tasks and order.** Per device, S1's own timeline nodes (read from the plan JSON): the device's compute / merge / NCCL
  nodes on its compute stream, the CE nodes into it on one copy stream, each queue in S1's (step, plan position) order.
  Every plan task belongs to exactly one S1 node (checked: the node task lists partition `range(len(tasks))`), and a node
  runs its tasks once.  Rank 0 issued 61 / 55 / 53 / 38 / 40 / 66 / 42 nodes for a-g (`timing.jsonl` `nodes_here`) = the
  S1 nodes with a device-0 resource (counted from the plan JSONs).
- **Dependences.** A replay of the plan's step semantics written here (`Replay`, the rules of `cost._Run.replay`: moves
  read the end of the previous step, a device's computes / merges of a step in list order, merges fold the unfolded
  partials, S1's accumulator piece) gives every task's read pieces; their creator nodes are checked **equal to S1's node
  dependences for every node of every plan** before anything runs (`Executor.check_deps` raises otherwise; it passed for
  all seven).  Same stream: stream order; other stream of the device: CUDA event; other device: a flag word in symmetric
  memory (`runtime/sync.write_value` into the consumer's flags after the creator, `wait_value` before the consumer).
- **Computes.** `runtime/lib._run_bound_op` (the library leaves): einsum / elementwise / rowwise on the graph sliced to the
  block's extents by `cost.Blocks._tiling` (S1's own slicing); attention: the runtime's choice for the block -- the batched
  cuDNN call (`lib._attention_batched`, unread LSE omitted as `runtime/interp` does, output `_put` copy) when the block
  cuts neither sequence axis (a-d), else the regional leaf (`lib._attention_region`: one cuDNN call per causal piece, LSE
  merges) into an fp32 state (e-g; a complete regional block then copies its values out).  `dispatch` = cuDNN for every
  C2 block (FA3 is the runtime's leaf only for soft-capped attention; it is timed in the microbenchmarks for reference).
- **Moves.** S1's chosen realization per group (every group but the RMSNorm weight's is "ce"):
  - `ce`: the receiver pulls from the source's symmetric buffer on its copy stream; a box contiguous on both sides is one
    `copy_` (cudaMemcpyAsync: the copy engine, as `runtime/serial_exec`'s CE fetch); **deviation (new mechanism)**: a
    strided box is one `cuMemcpy2DAsync` per regular 2-D block (driver API via ctypes, as `runtime/sync` reaches
    `cuStreamWaitValue32`): the runtime's `copy_` of a strided peer view runs an SM copy kernel, not the copy engine S1
    chose.  Strided boxes come from the storage layouts (V `[s, kv, d]` cut by KV head: 4096 rows of 256 B per move; the
    o_proj weight cut by head chunk in a-c: 8 2-D copies per move).
  - **deviation (order inside a CE node)**: a receiver pulls its moves staggered by source (receiver r from r+1, r+2, ...).
    S1 prices the sum of the moves; the plan leaves their order open; plan order (every receiver pulling the sources in
    rank order) makes all receivers hit one source at once and is 1.4-2.5x slower than staggered on the all-to-alls and
    whole-block gathers (section 6, CE groups).
  - `nccl:all-to-all` (the RMSNorm weight, 56 x 1 KiB): one `all_to_all_single` on the compute stream, send buffer packed,
    received blocks unpacked into the tile (S1 prices the re-pack).
- **Merges.** LSE partials: `runtime/merge.lse_merge` into S1's accumulator piece; sum partials (o_proj chain): one add into
  the values; a complete result written in the tensor's dtype.
- **Buffers.** Per (device, tensor): dense tiles over the boxes the device holds or reads (grouped by overlap), storage order,
  composite axes split into leaf axes; an axis cut into several intervals ordered so the most timed accesses are one run.
  Partial pieces: a dense buffer each (LSE state: fp32 values + fp32 LSE, adjacent).  One symmetric arena per device
  (1.39 GiB, shared by the plans of a run).  Accesses that stay several runs go through a temporary: only in plan e (4
  layout copies per iteration on rank 0: the zigzag own K / V blocks into the all-gathered tiles; counts in
  `timing.jsonl` `stats_rank0_iteration`).  Leaf inputs whose composite dims cannot be merged into a view are reshaped
  (a copy) in a-c (4 per iteration: the head-chunked Q / O weight blocks).
- **Iteration.** fork the copy stream, every node, join, zero the own flag words, `runtime/symm.KernBarrier` (a device
  overwrites nothing a peer still reads in the previous replay).  The empty iteration (join + reset + barrier) is timed on
  its own: 8.1-8.3 us.
- **Timing.** `runtime/harness.time_graph` (the existing timer): one CUDA graph of one iteration, 3 warm replays, 7 trials of
  20 back-to-back replays, each trial the slowest rank; median, min, max of the trials.

## Environment and reproduction

- Box: AWS 8x H100 80GB HBM3 SXM, NV18 all-to-all, driver 620.70.10, max SM clock 1980 MHz; set up with
  `scripts/box_setup.sh` (repo rsynced to `~/ak` without `.git`).  **Deviation (environment only)**: torch pinned to
  2.15.0+cu132 before running it (pro6000's tracing torch is 2.15.0; box_setup skips an installed torch), and
  `transformers==5.22.2` installed into `~/ak_env` (pro6000's `pylib_tf` version; the registry traces HF Llama).  The C2
  trace on the box has the same op and tensor names as on pro6000 (checked: inputs, outputs, every class).  cuDNN
  9.26.0, NCCL 2.30.7, FA3 3.0.1 built by box_setup.
- Every run: `unset LD_LIBRARY_PATH`, `PYTHONHASHSEED=0 AK_MACHINE=h100x8`.  Under nsys only, `LD_LIBRARY_PATH` = the
  env's `nvidia/cudnn/lib` (else cuDNN fails to load `libcudnn_engines_runtime_compiled` under the profiler).
- S1 (pro6000, `/home/kaijian/ak_solve_env/bin/python`, README section 5 environment):
  `proto/ir_study/h100_anchor/run.sh R/s1_plans.log python -P -m proto.ir_study.h100_anchor.plans R/plans`
- Box, from the repo root: timing `run.sh R/timing/timing.log torchrun --nproc_per_node=8 -m
  proto.ir_study.h100_anchor.execute R/timing/timing.jsonl R/plans/{a..g}_*.json --replays 20 --trials 7`; nsys per plan
  `run.sh R/nsys/<p>.log nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi
  --capture-range-end=stop -o R/nsys/<p> torchrun ... execute R/nsys/profile_runs.jsonl R/plans/<p>.json --profile
  --no-check`, then `nsys export --type sqlite` (the .sqlite files are not kept: regenerate from the .nsys-rep) and
  `python -m proto.ir_study.h100_anchor.nsys_split R/nsys/<p>.sqlite R/plans/<p>.json R/nsys/<p>_split.json`;
  microbenchmarks `run.sh R/micro/micro.log torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.micro
  R/micro/micro.json R/plans/{a..g}_*.json`; IR-0 `run.sh R/ir0/run_plans.log scripts/run_plans.sh R/ir0/ulysses_layer.jsonl
  R/ir0/ulysses_layer_32768_free.json` (and under `nsys profile -t cuda --cuda-graph-trace=node`, split with
  `nsys_split ir0`); tables `run.sh R/summary.log python -m proto.ir_study.h100_anchor.summary R`.  The exact commands
  are in each log's header.
- Box time: setup, development runs (not kept), one timing run, 7 nsys runs, 2 microbenchmark runs, 2 IR-0 runs.  No
  GPU process left running; the instance was not stopped.

## Not verified

- Fused kernels (every plan ran unfused), 2-D meshes, C5 and whole layers (the IR-0 run is a whole layer but a different
  plan), absolute error of S1 (only its ranking was the question; the absolute gaps above are reported, not modelled).
- Alternative executors of the same plans: a CE realization of the strided boxes by pack / copy / unpack, an SM-copy
  realization, NCCL realizations of the CE groups, and plan-order CE issue were measured only per group (micro), not
  end to end.  The harness's layout (storage-order tiles) is one choice; S1 assumes no layout cost at all.
- The equivalent IR-0 ring plan (section 7) and the cause of the ~10% attention-kernel difference between the two
  executors.
- Run-to-run variance across separate runs: each plan was timed in one run (A/B, no repeat); the spread reported is
  within that run (7 trials).
