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

## 8. Calibration (2026-12-09): library-op tables into S1, harness fixes, re-price, held-out check

Coordinator steps 1-4.  Evidence under `proto/ir_study/ir_c/results/search/h100_calib/` (`R2/`); every log starts with the
`run.sh` header (date, host, `R2/version.txt` = HEAD 29b5e5e + `git status` + diff stat, sha256 of the files used,
env, command).  Nothing committed.  The plans are unchanged (`R/plans/*.json`); S1 numbers are model values; measured
numbers are from the 8xH100 box (one run per timing set, 7 trials x 20 replays, slowest rank, median; p10-p90 in the
jsonl).  No coefficient is derived from a plan timing: every new number is a standalone library microbenchmark
(`calib_micro.py`), the plan timings are only the acceptance check.

### 8.1 Outcome

| plan | S1 old | S1 new | measured anchor (909c70d) | measured corrected | measured v2 | v2 / S1 new |
|---|---|---|---|---|---|---|
| a d3_winner | 2.342 | 3.342 | 4.139 | 3.762 | 3.704 | 1.11 |
| b cp3c_k_rope_after_a2a | 2.312 | 3.114 | 3.942 | 3.707 | 3.644 | 1.17 |
| c head_chunked_ulysses | 2.364 | 3.113 | 3.879 | 3.733 | 3.653 | 1.17 |
| d ulysses | 2.444 | 3.050 | 3.705 | 3.607 | 3.599 | 1.18 |
| e agkv_zigzag | 2.566 | 3.294 | 3.915 | 3.862 | 3.862 | 1.17 |
| f ring_zigzag | 3.572 | 4.255 | 4.792 | 4.785 | 4.775 | 1.12 |
| g mercury | 3.245 | 4.129 | 4.870 | 4.749 | 4.738 | 1.15 |

ms.  S1 new = frozen S1 in the move realizations the harness executed (`R2/reprice/reprice_anchor.log`); measured
corrected / v2 = `R2/timing_corrected/`, `R2/timing_v2/` (8.2).

- **Spearman(measured v2, S1 new) = 0.929** (target >= 0.85).  S1 new order d < c < b < e < a < g < f; measured
  d < b < c < a < e < g < f.  **d first: yes; a, b, c above d: yes.**  Attention pieces priced by the roofline on the
  seven plans: **0** (`Blocks.fallback`, same log).
- For reference: Spearman(v2, S1 old) = 0.750; (anchor, S1 old) = 0.393 (section 1).  S1 new with the copy source
  resource removed (8.5): 0.857, order d < a < c < b < e < g < f (`R2/reprice/reprice_anchor_no_copy_src.log`, a patched
  copy).  S1 new choosing its own realizations: 0.679 -- it moves some groups the harness ran on the copy engine to NCCL
  (listed in the log); not measured end to end (8.9).
- S1 new components on its critical device (compute / merge / NCCL / idle (wait comm, wait devices) / CE busy, ms):
  a 2.947 / 0.059 / 0.014 / 0.322 (0.322, 0) / 0.888; b 2.937 / 0.059 / 0.014 / 0.104 / 1.003; c 2.932 / 0.059 / 0.014 /
  0.108 / 0.888; d 2.744 / 0 / 0.014 / 0.292 / 0.722; e 2.771 / 0 / 0.014 / 0.509 (0.492, 0.016) / 0.969; f 3.447 / 0.500 /
  0.014 / 0.295 (0.243, 0.051) / 1.075; g 1.937 / 0 / 0.014 / 2.178 (0.458, 1.721) / 0.757.  Measured (v2 nsys, S1's
  critical device; wall / SM busy (GEMM, attention, other) / local copies / idle / barrier / CE busy, ms): a 3.785 / 3.377
  (0.461, 1.983, 0.931) / 0.101 / 0.308 / 0.056 / 0.908; b 3.726 / 3.294 (0.443, 1.975, 0.865) / 0.107 / 0.329 / 0.050 /
  0.919; c 3.693 / 3.290 (0.438, 1.971, 0.875) / 0.102 / 0.304 / 0.059 / 0.803; d 3.613 / 3.070 (0.434, 1.792, 0.838) /
  0.082 / 0.462 / 0.042 / 0.722; e 3.899 / 3.089 (0.434, 1.663, 0.870) / 0.061 / 0.750 / 0.056 / 1.132; f 4.832 / 4.013
  (0.433, 1.783, 0.887; merge 0.901) / 0.061 / 0.759 / 0.009 / 1.257; g 4.744 / 2.274 (0.436, 0.936, 0.838) / 0.060 / 2.411
  / 0.005 / 0.814 (`R2/nsys_v2/<plan>_split.{log,json}`).
- **Held-out (step 4)**, S1 frozen (`R2/freeze.txt`: sha256 of cost.py and the h100 tables), the same harness and method:
  Spearman on the five 0.900, on all twelve **0.944** (`R2/heldout/spearman.log`).  8.8.

### 8.2 Step 2: the idle on a / b / c is a harness artifact (iii) plus copy-queue order (i); not NCCL (ii)

`idle_trace.py` labels every graph-replay activity with its S1 node and finds, per compute-queue node, the gap before it
and the dependence that bound it.  Anchor trace, device 0: gaps 475.4 us + barrier 74.5 (c), 761.4 + 93.5 (a), 460.3 +
26.3 (d) (`R2/step2/<plan>_anchor_idle0.log`).  Causes in c:
- (iii) every producer with remote consumers wrote 7 peer flags with one `cuStreamWriteValue32` each on the compute
  stream (3.28 us each, slowest rank; ~24 us per producer, 6 producers), and every CE node waited with 7 single waits
  (2.85 us each, ~19 us per node) (`R2/memop_probe.log`: batched, 1.37 / 0.92 us per op);
- (iii) the 2-D copy decomposition did not merge nested dims: the head-chunked o_proj weight gather was 56 copies per
  group, 354-415 us against S1's 65.4;
- (i) the FIFO copy queue delays q-weight chunk 2 (gap before einsum9 204.5 us) and the K all-to-all (gap before the
  attention 151.9 us); (ii) does not apply: the only NCCL op is the small RMSNorm-weight all-to-all.
Fixes in `execute.py` (all plans use flags and CE, so all seven were re-timed): waits batched per node
(`cuStreamBatchMemOp`, `mem_ops`), flag writes on a separate signal stream after the node's event (one batched write),
nested dims merged in `ce_blocks` -> `R2/timing_corrected`, `R2/nsys_corrected`; then tiles grouped by timed accesses
(the chunked Q / O weight blocks are views: `leaf_input_reshape_copies` 4 -> 0 in a-c) -> `R2/timing_v2`, `R2/nsys_v2`
(the measurement of record).  v2 device-0 idle: a 0.308, c 0.304, d 0.462 ms; what c still waits for is the attention
waiting on the Q / K all-to-alls (156.7 us), which S1 prices.  These are corrected measurements, not changes of the plans.

### 8.3 Step 1(a): attention calls

- Enumeration (`attn_calls.py`, pro6000, 48 processes, 2120 s; `R2/attention/attn_calls.log`, calls in
  `attn_calls.json.gz`): over the IR C spaces (`ir_c/space.py` skeletons with local digits and zigzag, `ir.check_family`)
  of C2 and C5 on 8, 2x4, 4x2: **57,405 distinct library calls** (C2 37,682, C5 19,723; 195 diagonal, 57,210 full) from
  5,045 / 31,746 / 31,746 (C2) and 1,858 / 7,678 / 7,678 (C5) skeletons.
- **Sampled estimate** (`R2/attention/attention_sample.log`): 160 random calls (seed 0; 98 C2, 62 C5) took 36.5 s on the 8
  GPUs; a run's fixed cost is ~15 s (the 10- and 21-call runs both took 15 s), so ~1.1 s per call per GPU -> **~2.1 h for
  the full space (3.6 h without subtracting the fixed cost): over 1 h, so it was not measured.**  Measured instead: the
  21 distinct calls of the seven plans (`R2/attention/attention_plans.*`) and the 4 of the held-out plans not among them
  (`attention_heldout.*`) -> 25 rows appended to `tables/h100/leaf_measured.jsonl` (`tables.py`).  The 160 sampled rows
  are kept in `attention_sample.json`, not in the table.
- C5 (MLA prefill, D_qk 192, D_v 128): `dispatch` picks cuDNN; all 62 sampled C5 calls ran (no error), and
  `runtime/lib._sdpa_cudnn` at 1 x 16 x 2048 x 192 / 128 has rel. error 2.0e-3 (causal) / 2.3e-3 vs fp32 SDPA
  (`R2/attention/c5_cudnn_check.log`).  No C5 row is in the table.
- `cost.py`: each piece = one library call (diagonal piece = causal square leaf of its rows; full piece = non-causal rows
  x keys leaf; heads / head dims from the block; key format `piece_key` = `leaf_key`), its measured row, else the
  roofline line (counted).  Kernels the runtime launches separately, kept as `stream_time` terms: regional leaf
  (`lib._attention_region`): the region clear (3 kernels with cuDNN), per piece the LSE merge (1 kernel; a single
  non-causal piece: 2 copies), the copy of each live output out of the fp32 state when the block writes values; batched
  leaf (`lib._attention_batched`, a block cutting neither sequence axis and writing values): the `_put` copy of each live
  output (an unread statistic is not copied, as `runtime/interp`).

### 8.4 Step 1(b): GEMM

- The chunked projections (N 512 / 1024 / 2048 at K 4096; o_proj K 2048) had no legacy `leaf_tables` row; LeafTable
  scales the nearest (N, K) row by FLOPs (the `NK_transpose` grid covers only M 1-32).  Added 165 legacy-schema rows
  (N, K in {512, 1024, 2048, 4096}^2 without (4096, 4096), M 16-32768; `torch.mm` timed as `libtables.v3_gtime`)
  (`R2/gemm/gemm.{json,log}`).
- Per call, standalone (`gemm.json` "leaves": `Executor.compute` of the plan task vs bare `torch.mm` of its (M, N, K) vs S1
  when measured): bare GEMM 0.98-1.14x S1 (N 512: 25.2 vs 22.1 us); the leaves as run 0.91-1.27x the bare GEMM, except
  **einsum27 (o_proj): +41 us (a, K 2048) / +52 us (d, K 4096) per call over the bare GEMM**: in the eager nsys nodes it is the GEMM + an SM elementwise kernel + a 32 MiB
  device-to-device copy (d: 219.9 us kernels + 18.5 us memcpy vs S1 176.8; a: 117.5 + 19.3 vs 88.4, twice per device;
  `R2/nsys_v2/{d_ulysses,a_d3_winner}_split.json` "nodes").
- Answer to "0.63-0.68 vs 0.50 ms": not the GEMM kernels -- in graph replay the GEMM kernels on the critical device sum
  to 0.461 / 0.443 / 0.438 ms (a / b / c) vs 0.434 (d) (v2 split), S1 0.442.  The eager excess was launch gaps of the
  chunk loops plus einsum27's operand / output relayout.  That relayout depends on the operand's storage layout, which
  the legacy (M, N, K) schema cannot express, so no row was added for it: **proposal, not implemented** (8.9).

### 8.5 Step 1(c): copy engine

- **Table 1** `tables/h100/peer_ce_2d.jsonl` (schema in its header): 125 rows, row bytes {contiguous, 256 B ... 1 MiB} x
  bytes 4 KiB ... 64 MiB, each a `cuMemcpy2DAsync` (row bytes 0: `copy_`) pulled by every rank from the 7 others,
  staggered, barrier subtracted (`R2/ce/ce2d.{json,log}`).  Row width hardly matters (every row class within 7% of
  contiguous from 1 MiB up, within 14% at 64 KiB); contiguous vs the fitted `peer_ce` (bidir) curve: 8.2 vs 6.6 us at 1 MiB, 17.7 vs 15.0 at 4 MiB,
  51.4 vs 48.7 at 16 MiB, 186.2 vs 183.6 at 64 MiB.  `cost.py`: `ce_copies` cuts a move into the harness's copies (dense
  storage layout, innermost contiguous run = row, nested dims merged), `ce_time` prices each from the table
  (`peer_ce` curve when a host has no table); the CE time of a group is per move (`Group.move_s`).
- **Source contention** (approved): CE node per move on `("copy", dst)` and `("copy_src", src)`.  Validation
  (`R2/ce/fan.{json,log}`, k = 1..7, 1 / 4 / 16 MiB): one receiver pulling k sources matches the receiver queue (k x t1
  is 1.01-1.19x measured at k = 2, 4, 7).  k receivers pulling one source at once: a serialized source queue **over-penalizes below 16
  MiB** -- k = 7: 80.4 vs 23.9 us measured at 1 MiB (3.4x), 121.3 vs 82.5 at 4 MiB (1.47x), 331.3 vs 306.2 at 16 MiB
  (1.08x).  It is in the frozen S1 (Spearman 0.929; without it 0.857).  **Proposal: replace it by the measured
  per-fan-out table** (fan.json's "into one source" rows, k x bytes) -- not implemented.
- **Pull order**: a general rule of the S1 timeline, `cost.py` `_Run.transfers`: one CE node per move, ordered by
  `(step, group's first task, (src - dst) mod W, plan position)` -- receiver r pulls from r+1, r+2, ... (mod W); the harness
  issues the same order (`execute.ce_order`).

### 8.6 What changed in code

- `common/cost.py`: 8.3-8.5 (`piece_key`, `_regional_time`, `Blocks._call`, `Blocks.live`, `Blocks.fallback`,
  `peer_ce_2d`, `ce_copies`, `ce_time`, `Group.move_s`, `copy_src`, pull order), module docstring updated.  **Deviation
  (not approved): `price(..., realized=None)`**, a new optional argument that prices named move groups in a given
  realization; used only by `reprice.py` to price the seven plans as executed (their JSONs carry old S1's choices).
- `autokernel/data/tables/h100/`: `leaf_measured.jsonl` +25 attention rows, `leaf_tables.jsonl` +165 GEMM rows,
  `peer_ce_2d.jsonl` new.  **Side effects on everything that prices h100 through `price/leaf.py`** (IR-0, and `ir_c/price.py`
  / `factored.py` / `search.py` through `Blocks` / `price`): (1) `op_time` takes an exact-shape measured row first, so IR-0's
  price of the whole-sequence 4-head C2 causal leaf is now 1791.74 us (was the roofline, 1222.4); (2)
  `noncausal_attention_eff` (FLOP-weighted mean over the non-causal attention rows) goes from 1.0 (no such rows before) to
  0.7721 with the 18 non-causal rows added, so every non-causal attention priced by the roofline is 1.30x slower
  (`R2/tests/nc_eff.log`).
- `h100_anchor/`: `execute.py` (8.2 fixes; NCCL all-gather / reduce-scatter for step 4), `plans.py` (`--held-out`),
  `run.sh` (version file, more sha256), new `idle_trace.py`, `attn_calls.py`, `calib_micro.py`, `tables.py`, `reprice.py`.

### 8.7 Tests (`common/test_cost.py`, pro6000)

HEAD: 23 passed (`R2/tests/test_cost_head.log`).  Now: 17 passed, 6 failed (`R2/tests/test_cost.log`); T2 (timeline
semantics, fusion savings) all pass, as do `test_piece_compute_plus_regional_terms` and the score-part ring fold.  The six
T1 failures are the calibrated inputs, shown by switching each back in-process (`R2/tests/t1_diff.{py,log}`): with
the roofline pieces, all output copies and the `peer_ce` curve, S1 equals HEAD's S1 exactly (rel. diff 0):
- `test_spmd_blocks_equal_ir0[C2-ulysses, C2-tpsp]`: the measured 4-head leaf (+559.6 us over the roofline) and the
  unread LSE copy (-2.5 us); the expectation itself moved because IR-0's `op_time` now takes that row (1791.74 us);
- `[C5-ulysses, C5-tpsp]`: only the unread LSE copy (-3.9 us; C5 has no measured row);
- `test_ring_steps_equal_ir0[C2]`: measured pieces (worst: device 1 step 0, 409.45 vs 313.32 us); C5 passes;
- `test_move_groups_equal_ir0`: CE from `peer_ce_2d` (122.6 vs 104.7 us; 57.8 / 56.4 vs 46.0 us).
The test file was not changed (outside the allowed files); T1's equality with IR-0 no longer holds by design for these
checks.

### 8.8 Step 4: held-out plans (S1 frozen; `R2/heldout/`)

| plan | S1 ms | measured ms (p10-p90) | measured / S1 | S1 compute / merge / NCCL / CE / wait comm |
|---|---|---|---|---|
| h fsdp_ulysses | 3.142 | 3.907 (3.882-3.920) | 1.24 | 2.744 / 0 / 0.217 / 0.492 / 0.181 |
| i passq_zigzag | 4.133 | 5.829 (5.798-5.940) | 1.41 | 3.467 / 0.341 / 0.109 / 2.520 / 0.216 |
| j tpsp | 4.396 | 5.356 (5.352-5.359) | 1.22 | 2.890 / 0 / 0.833 / 0.674 / 0.674 |
| k asynctp_chunks4 | 4.553 | 6.228 (6.216-6.269) | 1.37 | 2.917 / 0 / 1.109 / 0.806 / 0.527 |
| l d4_winner (C2_8_factored.json) | 3.693 | 4.341 (4.314-4.350) | 1.18 | 3.015 / 0 / 0.014 / 0.824 / 0.630 |

- Plans: `plans.py --held-out` (unfused, 1/N; `R2/heldout/s1_heldout.log`, `plans/`); timing `R2/heldout/timing/` (one
  run, all five).  Correct: rel. error vs fp32 reference 1.63-1.65e-2 for all twelve plans (bf16 reference vs fp32:
  2.05e-2).  S1 chose the realizations the harness ran (no override).  h has d's tasks (checked equal) with NCCL
  all-gathers for the weights.
- Harness additions: `nccl:all-gather` (one `all_gather_into_tensor`, each source's piece packed, moves unpacked) and
  `nccl:reduce-scatter` of sum partials (one `reduce_scatter_tensor`, own slot zero; the merges skip the folded pieces).
  **k ran with 224 layout copies per iteration on rank 0** (the harness's storage tiles, not the plan), so its time
  includes executor work S1 does not see; Spearman without k: 0.800 on four, 0.927 on eleven.
- Spearman (measured, S1): five 0.900 (S1 h < l < i < j < k; measured h < l < j < i < k), twelve 0.944 (S1 d < c < b < h
  < e < a < l < g < i < f < j < k; measured d < b < c < a < e < h < l < g < f < j < i < k).

### 8.9 Not verified / proposals awaiting a decision

- Full-space attention rows (2.1-3.6 h estimated; C5 rows: none).  Pieces outside the twelve plans are still the roofline.
- GEMM operand relayout (einsum27): options (a) exact-shape rows in `leaf_measured.jsonl` (existing schema; `op_time`
  already prefers them) for the relayouting leaves; (b) an operand-layout field in `leaf_tables.jsonl` rows.  Needs a
  decision.
- Source contention: per-fan-out table instead of the serialized `copy_src` queue (8.5).
- S1 new's own realization choice (0.679) differs from the executed CE on several groups; whether the NCCL alternative
  is faster on the box was not measured end to end.
- No nsys of the held-out plans; i (1.41x) and k (1.37x) were not broken down.  Each timing set is one run.

### 8.10 Review (main session, 2026-12-09)

- **The roofline fallback does not transfer to the search space** (`R2/review/fallback_check.{py,log}`: the roofline
  line of `cost._piece_compute` re-evaluated on calls already measured, nothing new timed).  On the 160 calls sampled
  from the full C2 / C5 space (all three meshes; all full pieces), measured / roofline is median 1.57 on C2 (p90 4.53,
  max 8.46; calls > 100 us: median 1.90) and 1.31 on C5 (p90 2.14, max 4.34); on the twelve plans' full pieces it is
  1.00-1.04, because `noncausal_attention_eff` (0.772) is the FLOP-weighted mean of exactly those rows.  Diagonal pieces
  keep eff 1 and measure 1.44-2.21x the roofline.  Wired into the MILP as is, every attention block outside the 25
  measured calls would be priced 1.3-1.9x (up to 8x) too low, which favors unmeasured decompositions -- the same kind
  of artifact as the head-chunked winners of D3 / D4.  The full-space rows (8.9) are a precondition for the search,
  not an option.
- **The realization choice was measured end to end, by h vs d**: h's plan JSON equals d's except for its name (checked:
  only `"name"` differs), and h ran S1's own per-group choice (NCCL for several groups) while d ran CE.  Measured
  3.907 vs 3.599 ms (+8.6%); S1 3.142 vs 3.050 ms.  S1 itself prices its own choice slower than all-CE on b (3.631 vs
  3.114), c (3.491 vs 3.113) and d: the per-group "faster in isolation" rule picks NCCL, which then sits on the compute
  stream.  The defect is the isolated choice (the known approximation in the plan), not the NCCL tables.  Held-out
  therefore holds four new programs plus one realization variant of d.
- `price(realized=)` is a new keyword (an executed plan's realizations, used by `reprice.py` only); not approved yet.

### 8.11 Full-space attention table, step 1 (2026-12-09): the 128-rounding check fails; the exact space is ~11 min

Results under `R2/attention/` (each log with the `run.sh` header: HEAD e4a478a + `git status` / diff stat).  The runs
from 01:59 (`phase_*`, `fixed_cost`, `cases_check`, `c5_attention_ops`) ran with the other agent's in-progress
`common/cost.py` (sha256 05cd4f2c...; its diff vs HEAD is in the Moves docstring, `_group`, `_Run`, `schedule` only), not
in `piece_key`, `Blocks._tiling` or `_regional`, which these runs use; the re-measured calls found their table keys.
- **Tile-quantization check: fails** (`quant_check.py`; calls `quant_calls.{json,log}`, raw `quant_measured.{json,log}`,
  summary `quant_summary.{json,log}`).  200 full pieces with rows or keys not a multiple of 128 (seed 0; C2 130, C5 70 of
  40,892 such calls), each measured exact and rounded up to 128 on the same rank one after the other.  rounded / exact:
  median 0.972, p10 0.898, p90 1.006, min 0.893, max 1.115; within 3%: 104 / 200.  By subset: C2 keys unaligned: rounded is
  ~10% faster (keys >= 128: 46 / 46 fail, ratio 0.895-0.954; keys < 128: 33 / 68 fail); C2 rows unaligned with keys aligned:
  16 / 16 pass (0.998-1.006); C5: 17 / 70 fail in both directions -- rows 32 / 64 -> 128 at small work slower (up to 1.115,
  e.g. 64 heads, rows 32, keys 800 -> 896: 21.6 -> 24.1 us), long rows with keys 16-64 -> 128 faster (0.939-0.968); C5 rows
  unaligned with keys aligned: 11 / 12 pass (fail: rows 32 -> 128, keys 896, 1.082).  Not used; no other rounding tried.
- **Per-call cost** (`calib_micro.py attention` now records per-phase wall time; method of `us` unchanged): over the 160
  sampled calls, per call 0.085 s mean (setup 0.003, the shape's first call = cuDNN plan build 0.047, reps_for 0.001, the
  5 graph-timed samples 0.034) (`phase_sample.{json,log}`); a run's fixed cost is loading the cases (C2 10.3 s, C5 14.4 s,
  imports 1.3 s; `fixed_cost.log`).  The earlier "1.1 s per call" divided the C5 load by the 20 calls per GPU.  Estimate
  for the exact 57,405 calls on 8 GPUs: 57,405 / 8 x 0.085 s + ~35 s ~= 11 min.  Same method re-measured against the table:
  the 25 rows' calls (`phase_plans`, `phase_heldout`) 0.978-1.015 of the rows, the 160 sampled 0.972-1.065 (median 0.998).
- **Whole layers** (`cases_check.{py,log}`, `c5_attention_ops.log`): C4 and C6 have the same regional attention op as C2 /
  C5 on the same graph object, the same skeletons on all three meshes, and equal calls on 3 sampled skeleton chunks per
  mesh: no calls outside the C2 / C5 set.  C3 has no attention; C7 (decode) has no regional attention.  Not covered by the
  regional table: the non-regional attention ops -- C5 / C6's four 5-input causal alternatives (`N_ff0c413e3c8cba84`,
  `N_1705ab9181c38fe6`, `N_32bde52c5310b992`, `N_9d65473e956e3366`) and C7's seven decode attentions -- which S1 prices by
  `op_time` (an exact measured row, else op_model).

### 8.12 Full-space attention rows (2026-12-09)

- **Batch** (`R2/attention/space.{log,json.gz}`): all 57,405 calls of `attn_calls.json` at their exact shapes, 8 GPUs,
  the `phase_*` method; 691 s, 0 errors.  Staged as `R2/attention/space_rows.jsonl` (`tables.py staging`; 57,405 rows,
  57,405 distinct keys; `space_rows.log`); integrated by the main session in 317c844.
- **Fallback** (`R2/attention/fallback_space.{py,log}`; a temporary copy on pro6000 with the rows appended to its table):
  all 57,405 calls through `Blocks._call`: `Blocks.fallback` 0; end to end, 24 sampled skeleton chunks (4 per case and
  mesh), 4,844,959 blocks priced by `Blocks.compute`: fallback 0 (C2 1,995,013, C5 2,849,946 blocks).
  `noncausal_attention_eff` (h100): 0.7721 with the 28-row table, 0.7200 with the rows.  The 25 calibration rows (8.3)
  were all measured again: new / old median 0.9994, min 0.9786, max 1.0137.
- **Non-regional attention** (`nonregional.py`; `R2/attention/nonregional_calls.{json,log}`, pro6000, 96 processes, all
  11,168 skeleton chunks, 883 s): op_time calls (op at the block's extents; causal: both sequence axes whole) over the
  three meshes: C5 / C6's four score-part causal alternatives 32 distinct (8 per op), C7's seven decode attentions 868
  distinct (124 per op); 900 distinct leaf keys, none with an exact row.  The enumeration's last step (the keys) ran with
  the 76397da `cost.py` (its `Blocks._tiling` equals e4a478a's).
- **Non-regional measurement** (`calib_micro.py leaf`: the op on `Blocks._tiling`'s graph at the call's extents, inputs in
  storage layout, every output into a buffer, `runtime/lib._run_bound_op` with the runtime's own dispatch; same timer as
  `attention`; `init_process_group` now has a 4 h watchdog and each rank writes its rows as it goes -- the first sample
  died in the final gather after the 10 min default, `nonregional_measure_sample_try1_timeout.log`).  Sample (32 calls:
  8 C5, 24 C7; `nonregional_measure_sample.{json,log}`, 564 s): every C7 call raises in the runtime's leaf -- cuDNN SDPA
  `IndexError` on a 3-D query (attention55: the decode query axis is elided from storage and `_attention_batched` adds it
  back only for position-masked ops) and `ValueError: not enough values to unpack (expected 4, got 3)` in the score-part
  path (`sdpa_math_parts` / `flashinfer_mla`): **the runtime does not run C7's decode attentions at these shapes; not
  measured, nothing added.**  C5's alternatives dispatch to `sdpa_math_parts` (`lib.attention_chunked`, fp32 torch over
  key chunks): 45 ms (1 query head) to 22.6 s (128 heads) per call.  Estimate for the 32 C5 calls ~13.5 min
  (`nonregional_c5_calls.log`); measured all 32 (`nonregional_c5.{json,log}`, 712 s, 0 errors; the 8 sampled calls again:
  0.9988-1.0002 of the sample) -> `R2/attention/nonregional_rows.jsonl` (32 rows, leaf_key keys as op_time looks them up).

### 8.13 Re-timing under the committed realization rule (76397da; `R2/realization_retime/`)

- Plans regenerated by `plans.py` (S1's own choice, no `realized=`) at 76397da (`plans_timed/`, timed) and again at
  317c844 with the integrated table (`plans/`, the S1 of record); in both, programs and every plan field equal the
  JSONs timed before (`compare.log`), and the two generations have the same S1 nodes (name, kind, resources, dependences,
  order, tasks) and realizations (`compare_timed*.log`), so the one timing applies to both.  h not regenerated for
  timing (generated by `--held-out`, unused).
- Realization changes vs the earlier timing: every plan's `layer_input_layernorm_weight` group nccl:all-to-all -> ce;
  i: k / v weight all-gathers NCCL -> ce; j: cos / sin all-gathers NCCL -> ce (its reduce-scatter stays NCCL); k: cos / sin
  NCCL -> ce and its 4 reduce-scatter groups NCCL -> ce.
- Timing: one run, all 11 plans, the same 8 GPUs, v2 harness (`timing/timing.{jsonl,log}`; 02:36:31-02:38:24 UTC; the
  estimate beforehand: earlier 7- and 5-plan runs took ~2 min each).  All correct (rel. error 1.63-1.65e-2).
- Summary (`summary.{py,log}`): S1 / measured ms -- a 3.400 / 3.742, b 3.171 / 3.667, c 3.126 / 3.642, d 3.027 / 3.640,
  e 3.301 / 3.865, f 4.227 / 4.759, g 4.078 / 4.762, i 4.107 / 5.821, j 4.278 / 5.199, k 4.183 / 6.009, l 3.710 / 4.381.
  Spearman: anchor 7 0.929, held-out 4 0.400, all 11 0.891 (without k: 0.927; held-out without k 0.500).  d first in S1
  and measured (d 3.640 vs c 3.642 ms: within the trial spread, d 3.600-3.656, c 3.607-3.668); a, b, c above d in S1.  k ran
  with 224 harness layout copies per iteration on rank 0 (8.8).  The held-out misorder is i (S1 4.107, measured 1.42x)
  and k (1.44x) against j (1.22x).
- **13-plan run with D6's n and o** (`timing13/timing.{jsonl,log}`, one run 03:20:12-03:22:17 UTC, the same 8 GPUs;
  `summary13.log`): n = `step3/d6/plans/n_d6_best_outside.json` (D6's best plan outside the experts: d with einsum9 and
  einsum27 split in two time steps and the k_proj weight start on `e`), o = `o_d6_milp_optimum.json` (the MILP optimum,
  written unfused: d with the first six RMSNorm-chain ops in two time steps); m (= d) not run.  S1 / measured ms: d 3.027 /
  3.655 (3.597-3.667), n 3.105 / 3.812 (3.793-3.820), o 3.167 / 3.975 (3.951-3.988): **measured d < n and d < o**, as S1
  says (S1 +0.078 / +0.140 ms, measured +0.157 / +0.320 ms).  S1 components on the critical device (compute / idle / CE
  busy): d 2.735 / 0.292 / 0.753, n 2.725 / 0.381 / 0.753, o 2.744 / 0.423 / 0.887.  Spearman in this run: anchor 7 0.964,
  held-out 4 0.400, the 11 0.918 (without k 0.952), all 13 0.868 (without k 0.867).  The 11 plans in both runs differ by
  -0.1% to +0.4% (c / d swap places: 3.642 / 3.640 then 3.657 / 3.655 ms).

### 8.14 Why held-out i is 1.42x S1 (diagnosis only; `R2/i_diag/`)

nsys of i and d (the CE-first JSONs of `realization_retime/plans/`, the timing13 realizations) in the anchor's profile
mode, one box run 03:56-03:59 UTC (`run_nsys.sh`; estimate beforehand ~5 min from the earlier nsys runs).  Harness
change for counting only (`execute.py`: per-rank counters of flag waits / writes and event waits, and a log of every CE
copy issued, in `profile_runs.jsonl`; execution unchanged); `idle_trace.py` refactored (`spans`), same output (checked by
diff on i's trace).  Analyses run on the Mac on the pulled traces: `cpath.py`, `whatif.py`, `signal_hol.py`,
`ce_groups.py`, `i_s1_copy_src_wait.log`.
- **Split** (`i_passq_zigzag_split.log`, `d_ulysses_split.log`; graph replays, S1's critical device): i dev 3 wall 5.817
  ms, SM busy 4.124 (GEMM 0.440, attention 1.839, other 0.896, LSE merge kernels 0.948), idle 1.651, barrier 0.203, CE busy
  3.305 (2.215 under SM work) vs S1 compute 3.441 + merge 0.341, idle 0.324, CE 2.666; d dev 0 wall 3.602, SM 3.058, idle
  0.484, barrier 0.027, CE 0.751 vs S1 2.735 / 0.292 / 0.753.  Eager per node class on i dev 3: attention 2.501 vs S1 2.514,
  einsum 0.509 / 0.443, elementwise 0.741 / 0.459 (d: 0.765 / 0.459), merge nodes 0.533 / 0.341, CE 2.511 / 2.666.
- **Attribution** (`*_whatif.log`: S1's own schedule replayed with measured node durations, one component at a time;
  without `copy_src`, since measured copy durations already carry source sharing): all durations measured 5441 us vs S1
  4107 and measured 5807; with only CE measured 4802 (+695), only elementwise 4318 (+211), only merge 4227 (+120), only
  attention 4215 (+108), only einsum 4080 (-27); 366 us of the measured makespan is not node time (waits).  So the extra
  1.70 ms is mostly **CE (~0.6-0.7 ms)**, then **waits between nodes (~0.37 ms)**, elementwise (~0.2-0.3 ms, the same as
  d's +0.33 ms in every plan), merges (~0.12-0.15 ms; merge node time 2728 -> 4512 us over all devices, 1.65x), attention
  (~0.1 ms).  d: all measured 3451 vs measured 3593 (90 us waits), the gap mostly elementwise (+0.33 ms).
  Critical path (`*_cpath.log`): S1's runs through device 3's compute (attention 2514 us, CE only at the ends); the
  measured one through the copies -- startup weight gathers on device 2 (512 us before einsum9 vs S1 ~260), then the
  pass-Q chain 2 -> 1 -> 6 -> 3 of partial-state returns (E_000033, 752 us on the path) and Q forwards (E_000025, 460 us),
  484 us of waits and 580 us of merges on it.
- **Hygiene** (`profile_runs.jsonl` per rank; sqlite counts per replay): i has no harness layout copies, reshape copies or
  output copies (k had 224); CE ops 53-57 per rank, one contiguous copy per plan move (d: 63, 21 of them 2-D); flag waits
  15-16 ops in 15-16 calls, flag writes 15-16 ops in 15 calls, event waits 55-61 (d: 28 / 28, 28 ops in 4 calls, 63);
  device-local memcpys 10 per replay, 72.6 MiB, 48 us (d: 10, 104 MiB, 66 us); memsets 35 per replay, 516 MiB, 267 us = the
  regional leaf's fp32 state clears that S1 prices inside the attention nodes (d: 4, ~0 B).  One harness effect not in
  the plan (`*_hol.log`): flags go out on one in-order signal stream per device, so 5 of i's 126 remote dependences are
  signalled 40-108 us after their producer ended (sum 423 us; d: 0).  The largest wait on i's critical path (291 us
  before `ce E_000033 2->1` on device 1, whose producer's flag the replay of the signal stream puts at the producer's end)
  is not explained by these counts.
- **CE groups** (`i_passq_zigzag_ce.log`): into device 3 the copies take 3304 us vs S1 2666 (E_000033 1576 / 1323 us,
  1.19x; E_000025 914 / 719, 1.27x; X0 1.74x; E_000037 1.64x).  Every copy is one contiguous 64.5 MiB (E_000033) / 32 MiB
  (E_000025) copy, as S1's `ce_copies` assumes (no strided rows).  The three groups with the longest copy into device 3
  are E_000033 rotation steps 24, 21, 22 (S1 189.0 us per receiver): measured 194-405 us, 167-349 GB/s vs the table's
  187.6 us (360 GB/s), with 2.3-6.4 other copies active.  Over all devices, copies >= 16 MiB with no other copy on their
  source run at 1.05-1.06x the table (n 66) whether or not compute runs beside them; with another copy on the same source
  1.65x median (up to 2.74x, n 74).  Each source's aggregate outgoing bandwidth stays at the table's (313-334 vs 320 GB/s
  at the mean copy size).  So concurrent pulls share a source's bandwidth rather than lose it; S1's `copy_src` FIFO gets
  the total right but expects little sharing here (S1's source-queue waits: E_000025 328 us, E_000033 119 us over 56
  nodes each, `i_s1_copy_src_wait.log`), and its schedule hides these copies behind compute, whereas on the box they
  overlap on shared sources, both slow down, and the Q forwards wait behind the partial returns in the receivers' FIFO
  copy queues -- the copies become the critical path.
