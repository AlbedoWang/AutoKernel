# IR C search: design and report (CP1 = S1 pricer + T1 / T2 with the review fixes; CP2 = S2 expert table; CP2b = the non-causal ablation; CP3 = S3 MILP on C2 flat 8; CP3b = fusion fix + fused baseline + serial-stream MILP; CP3c = op-level big-M MILP; step 3 = CE tie-breaker, 1/N weights, factored encoding)

Plan: `/Users/wangkaijian/.claude/plans/prancy-juggling-bentley.md` (S1, S2, T1, T2).  Worktree `AutoKernel/ir-c-search`,
branch `prototype/ir-c-search` at d1c3e6a; no existing file edited (`git status`: only the new files below).  Python ran
only on pro6000 (`~/aksolve/ir-c-search/cp1/source`, rsync of the worktree without .git; README §5 env line, one thread
except `-n 8` development runs).  No GPU work, no Gurobi, no MILP.  **Every time below is a model value** (h100x8 library
tables and models), for ranking plans; CP2b is an ablation, not a workload result.

| file | lines (code, no blank / comment / docstring) |
|---|---|
| `proto/ir_study/common/cost.py` (S1) | 661 (492) |
| `proto/ir_study/common/test_cost.py` (T1, T2) | 324 (257) |
| `proto/ir_study/common/noncausal.py` (CP2b cases) | 50 (26) |
| `proto/ir_study/common/test_noncausal.py` (CP2b validation) | 85 (69) |
| `proto/ir_study/ir_c/experts.py` (CP2 / CP2b driver) | 182 (135) |

Evidence under `proto/ir_study/ir_c/results/search/`, all from the final code (cost.py sha256 d6e54957...,
noncausal.py ff46e3a4..., experts.py 29df6bb1..., test_cost.py afcfc9fb..., test_noncausal.py 71a0fc3c...; each
`version.txt` holds HEAD d1c3e6a, `git status --short` and the hashes):
- `cp1/tests.log`: both test files (header: date, Python, hashes, command); `cp1/test_cost_cp1_initial.log`: the first
  CP1 run, before the review fixes (the "before" numbers of §4); `cp1/attn_terms.log` (the terms of §2's attention
  difference), `cp1/mercury_busy.log`, `cp1/groups_c2.log`, `cp1/sweep.log` (CP1 blocker sweep), each starting with
  the cost.py hash and the full script.
- `cp2/`: `C{2,5}_{8,2x4,4x2}.json` (one row per program: knobs, family, makespan, breakdown, weight / peak bytes per
  device, move realizations), `experts.log` (the tables of §5), `version.txt`.
- `cp2b/`: the same for the non-causal cases, `compare.log` (§6's side-by-side tables), `version.txt`.

## 1. S1: what it computes

`price(case, plan, m, tab, blocks=None) -> Report` for a `common.plan.Plan` lowered on a full-size case, with
`m, tab = autokernel.price.machine.load("h100x8")`.  Report: `makespan`, `critical` (device finishing last), its
`breakdown` (compute / merge / NCCL seconds on its compute stream; idle = wait_comm + wait_devices; CE seconds on its
copy engine, overlapped; fusion savings; launches), `busy` per device and engine, `peak_bytes` and `weight_bytes` per
device, `groups` (every move group, its options and realization), `nodes` (the timeline).

| term | S1 rule | IR-0 source |
|---|---|---|
| compute block | `op_time` of the op replicated on a copy of the graph whose axes have the block's extents (`tools/check_ops.sliced_graph`); a graph axis operands read as several op axes of different extents (attention keys stored on the query axis, read as `s_k`) stays whole and those op axes are cut over mesh dims of their own on that copy (IR-0's layouts carry the rename) | `leaf.py:258-303` (measured row, else `max(op_model, launch floor)`), `op_model` `:390-564`; `check_ops.py:199` |
| = GEMM / bandwidth-bound / non-causal attention | op_model's table at the block's (M, N, K); `stream_time(block bytes) + launch` (expr: per-node passes); op_model's attention paths at the block's shape | `leaf.py:402-435`, `:417, :434, :516-525`, `:436-520` |
| causal attention, regional form (3 inputs, bf16, cuDNN / flash) | region cut into diagonal / full pieces; rates (per row, per key, instances, widths) from the block's head / batch extents with both sequence axes whole. **Block writing a partial** (ring step, key part): IR-0's regional step `_causal_piece_time` (clear + per piece compute + per piece regional LSE merge). **Block complete under the mask** (writes values: Ulysses, TP, AG-KV query blocks, ring device 0): per-piece compute lines only (`_piece_compute`) + the leaf's output copies of the block | `dispatch.py:125`; `serial.py:56-62, :65-104`; `leaf.py:318-326` |
| causal attention, score-part forms | whole leaf at the block's heads per visible pair x the block's visible pairs + a launch per piece | `serial.py:124-127` |
| merge | folds every piece but one (an own piece is the accumulator); pieces an NCCL reduction delivered are already folded. Sum partials: `stream_time(b + 8 b / esize) + launch`, b = box bytes. Derived (online-softmax) partials are fp32 states, `state = 4 (n + 2 n / inner)`: a received piece `stream_time(2 state) + launch`; an own step result IR-0's accumulate fold, `stream_time(3 x 4 x n_acc) + launch` after a regional causal call (n_acc = the elements of every output accumulated over the axis, the statistic included), else `stream_time(sum(5 state + out bytes)) + 3 launch` | `serial.py:348-351`, `:152-159`, `:301-306`, `:307-309` |
| move group | Moves of one (tensor, step, values / partials), one connected component of src -> dst; n = its devices; bytes per move: values and sum partials in the tensor's dtype (lib_time's convention), derived partials their state bytes | `transfer.py` |
| rotation / all-to-all / reduce-scatter, all-reduce (sum partials; fold their deliveries) / all-gather (>= 2 sources, one box each, disjoint, equal; covers a causal gather) / copy engine | `piece_time`; `mover_time` + re-pack rules; `copy_time` | `steps.py:43`; `transfer.py:68, :126-158, :161-180` |
| realization | faster per group, partial groups counted with the folds they leave | approximation (plan §已知近似) |
| kernel | several tasks: contraction-free computes of distinct ops only (else ValueError: carry is off); sum minus (k-1) launches + flow-edge bytes / hbm.peak | `search/fusion.py:12-17, :162-220` |
| timeline | per device a compute stream (computes, merges, NCCL) and a copy engine (CE into the receiver), in-order by (step, plan position); start = max(resources free, creators of the pieces read finished); NCCL waits for every member; a cycle raises | `steps.py:81`; `common/plan.py` |
| idle split | the critical device's compute-stream gaps followed back along the chain of predecessors that ended them (each finishes when the next starts): time a move ran -> `wait_comm`, time another device's launch ran -> `wait_devices`; they sum to idle exactly | follows from the timeline |
| bookkeeping | pieces live from creation to last read (output dtype, as check.py), inputs and output values throughout; weight bytes from `Plan.inputs` of the parameters | `common/plan.py` V3 |

### 1.1 Decisions that differ from the brief's wording (reasons)

1. **Blocks through `op_time` on a sliced graph copy** instead of `op_model(sizes=...)` + own byte counts: the same
   formulas through IR-0's code (expr passes, measured rows, launch floor come with it); exact against `op_time` (§2).
   A rename clash (non-causal attention with rows != keys, CP2b) is resolved by cutting those op axes over mesh dims;
   slicing stays the rule because IR-0 layouts cannot shard a non-leading part of a composite axis (head-chunked
   Ulysses cuts the query heads inside `prod7`), which slicing can.
2. **n = the devices of a group** (on the flat mesh every move crosses `u`; a partner swap is a group of 2).
3. **Covering all-gather** for AG-KV's causal triangle (IR-0 prices AG-KV as S(s) -> R).
4. **Merges**: one complete piece costs nothing; an NCCL reduce-scatter / all-reduce folds its deliveries; copy_time's
   receiver merge pass is not used (the Merge tasks carry the folds).
5. **Score-part causal attention**: IR-0's serial pair-rate rule with the whole square at the block's heads as base.
6. **Fusion along flow edges only** (the plan's MILP fuses per flow edge; IR-0 also saves sibling reads).
7. **Group kernels across steps** allowed for distinct contraction-free ops (a lowered chain always spans steps).
8. **Derived partial collectives get no NCCL reduction** (IR-0's state all-gather rule `transfer.py:135-137` not mirrored).
9. **One fold per extra piece**: on device r of a causal ring S1 folds r times (its first block is the accumulator);
   IR-0's serial ring folds r + 1 times (it also folds its first step into an initialized state).

## 2. Agreement with IR-0 (T1)

| check | cases / families | result |
|---|---|---|
| every non-attention block == `op_time(g, op, Tiling(u -> digit axis))` | C2: ulysses, agkv, tpsp; C5: ulysses, tpsp, tpsp[absorb], agkv[absorb] (flat 8, all devices) | exact `==` |
| complete heads-split causal attention == `op_time` - 0.5 x flops / tc + the exact per-piece compute (S(S+1)/2 pairs, attn_waves), both compute-bound, the memory term identical (recomputed in the test) | C2 / C5 naive (ulysses, tpsp) | rel 1e-12 |
| complete score-part attention (one diagonal piece) == `op_time` + 1 launch | C5 tpsp[absorb] | exact `==` |
| `_piece_compute` (S1's copy of `serial.py:69-81, :92-97`) + region clear + regional merges (recomputed in the test from `serial.py:85-101`) == `_causal_piece_time` on every ring step's pieces | C2, C5 naive, 36 steps each | rel 1e-12 |
| every ring step writing a partial: S1 step compute + its accumulate fold == IR-0 `_library_compute(...)[r][s]` of the serial ring (u -> s, serial s_k); partial state bytes == `state_bytes` | C2, C5 naive (28 partial steps each) | rel 1e-12; `==` |
| score-part ring fold == `serial.py:307-309` from IR-0's `state_bytes` | C5 ring[absorb] | rel 1e-12 |
| Ulysses Q / K / V / output all-to-all; AG-KV K / V all-gather; TP O-projection reduce-scatter | C2 flat | NCCL == `lib_time`; CE == `copy_time` (without its 93.6 us merge pass) |
| non-causal attention block == `op_time` on the IR-0 Tiling (heads-split and query-sharded) | CP2b cases C2 ulysses / agkv, C5 ulysses / agkv[absorb] | exact `==` |

Named differences (`cp1/tests.log`, `cp1/attn_terms.log`):
- Complete heads-split attention: C2 `attention26` S1 1259.8 us vs `op_time` 1222.4 us; C5 `attention53` 6254.8 vs
  6068.1 us -- only the compute term (exact pairs + attn_waves 0.9697: +37.3 / +186.7 us).  Before Fix 1 S1 also
  charged the region clear and regional merge and dropped the output copies (+96.9 / +417.8 us).
- Ring device 0 (its one block is complete): S1 182.4 us (values) vs IR-0's regional step + fold 313.3 us (C2);
  868.1 vs 1376.4 us (C5).  Per partial ring step S1 = IR-0 exactly, with the accumulate fold 71.38 us (C2) /
  277.27 us (C5).
- Not mirrored: IR-0's 1-D zigzag all-to-all re-pack (`transfer.py:103-123`); h100 has no attention table (roofline)
  and 3 measured leaf rows (launch floor 2.387 us).

## 3. Tests

`cp1/tests.log`: **35 passed in 124.58 s** (`python -P -m pytest -v -s -p no:cacheprovider
proto/ir_study/common/test_cost.py proto/ir_study/common/test_noncausal.py`, README §5 env, pro6000, Python 3.11.14).

| test | n | asserts |
|---|---|---|
| test_cost::test_spmd_blocks_equal_ir0 | 7 | §2 rows 1-3 |
| test_cost::test_piece_compute_plus_regional_terms | 2 | §2 row 4 (the copied lines cannot drift) |
| test_cost::test_ring_steps_equal_ir0 | 2 | §2 row 5, fold counts per device (r on device r, none on device 0) |
| test_cost::test_score_part_ring_fold_equals_ir0 | 1 | §2 row 6 |
| test_cost::test_move_groups_equal_ir0 | 1 | §2 row 7 |
| test_cost::test_timeline_semantics | 9 | every task in one node; dependences and resource order respected; makespan >= longest dependence path, >= busiest compute stream; wait_comm + wait_devices == idle |
| test_cost::test_group_kernel_saves_the_fusion_savings | 1 | RMSNorm (9 ops) in one kernel: savings == recomputed fusion savings, makespan drops by exactly them (3.4478 -> 3.2661 ms) |
| test_noncausal::test_transform_is_complete | 2 | no mask / causal spec / causal axis left in either graph, classify derives non-causal, the causal case untouched, same inputs and different outputs in check's reference |
| test_noncausal::test_catalog_programs_check | 6 | small C2 / C5 x 3 meshes: 14 / 18 / 18 (C2) and 14 / 14 / 14 (C5) catalog programs + Mercury lower, pass check (V1-V4, error vs the non-causal reference) and get their family; 6 (C2) / 5 (C5) zigzag variants raise `Illegal C2` |
| test_noncausal::test_noncausal_attention_block_equals_op_time | 4 | §2 last row |

Pricing one full-size plan: 0.01-0.24 s (median 0.02 s, `cp1/sweep.log`, 118 plans); CP2's 160 plans + CP2b's 127
including lowering and classification ran in under a minute each.

## 4. Effect of the review fixes (C2 flat 8 preview, full size, model values)

Before: `cp1/test_cost_cp1_initial.log` (CP1 code); after: `cp1/tests.log` (final code).  Fix 1 = complete causal
blocks without the regional clear / merge, with output copies; Fix 2 = fp32 states for online-softmax partials and
IR-0's accumulate fold; Fix 3 = the idle split (no effect on makespan).

| program | makespan before | after | change | why |
|---|---|---|---|---|
| ulysses | 2.490 ms | 2.431 ms | -0.059 | Fix 1: complete heads-split attention -59.5 us |
| agkv | 3.567 ms | 3.448 ms | -0.119 | Fix 1 on device 7's complete query block |
| ring | 3.961 ms | 4.284 ms | +0.323 | Fix 2: accumulate fold 71.4 us x 7 on device 7 (was 2 B / element lse fold) |
| mercury | 3.267 ms | 3.231 ms | -0.036 | Fix 1 (key-half-0 blocks of the first query chunk are complete) vs Fix 2 (partner partials in fp32 state bytes) |
| tpsp | 3.750 ms | 3.691 ms | -0.059 | Fix 1 |
| usp (2x4, head_dim a) | 3.292 ms | 3.431 ms | +0.139 | Fix 2 (merges 0.075 -> 0.214 ms) |
| C5 tpsp | 11.752 ms | 11.521 ms | -0.231 | Fix 1 |
| C5 ring | 17.903 ms | 19.189 ms | +1.286 | Fix 2 (merges 0.655 -> 1.941 ms) |
| C5 agkv[absorb] | 42.249 ms | 42.249 ms | 0 | score-part form: unchanged |

Mercury's 1.601 ms idle (after) splits into wait_comm 0.305 + wait_devices 1.296 ms: devices 0, 2, 4, 6 run two
attention blocks (busy 2.952 ms), devices 1, 3, 5, 7 one (busy 1.630 ms) and device 5 waits for its partner
(`cp1/mercury_busy.log`).  Ranking on the five: before ulysses < mercury < agkv < tpsp < ring; after ulysses < mercury <
agkv < tpsp < ring (unchanged order, ring further behind).

## 5. CP2: the expert table (causal, full size)

`experts.py run cp2 causal` (`cp2/experts.log`, `cp2/*.json`).  Programs: every catalog family of
`catalog.families` with the catalog generators' knobs (zigzag for agkv / aglatent / ring / passq, chunks 2 and 4 for
asynctp / domino, USP per head dim; carried ring excluded: carry is off), Mercury (and its absorbed MLA form on C5),
the precomputed-resident absorbed families of the e-graph tests (tpsp[absorb], agkv[absorb], started where read /
heads-sharded), and the out-of-catalog programs heads_x_agkv, tp_x_sp, head_chunked_ulysses, cm_asynctp,
ring_merged_qkv, column_split, split_kv.  `family` = the catalog family with the plan's signature (exact match: a
G' rewrite -- precomputed residents, merged QKV -- reads as outside).  160 programs priced; not applicable: heads_x_agkv
and tp_x_sp on the flat mesh (2-D programs), head_chunked_ulysses on C5 (one head axis: `programs.py:232` `heads[1]`).

| case | mesh | programs | best | best catalog family | Mercury (rank) | slowest family (its best knob) | family spread |
|---|---|---|---|---|---|---|---|
| C2 | 8 | 25 | head_chunked_ulysses 2.351 ms (outside) | ulysses 2.431 | 3.231 (6) | domino chunks=4 9.377 | x3.86 |
| C2 | 2x4 | 31 | head_chunked_ulysses 2.351 | ulysses 2.431 | 3.223 (8) | domino chunks=4 9.377 | x3.86 |
| C2 | 4x2 | 31 | head_chunked_ulysses 2.351 | ulysses 2.431 | 3.231 (9) | domino chunks=4 9.377 | x3.86 |
| C5 | 8 | 23 | ulysses 11.069 | ulysses 11.069 | 15.169 (7) | ring[absorb] zigzag 38.586 | x3.49 |
| C5 | 2x4 | 25 | ulysses 11.069 | ulysses 11.069 | 15.092 (7) | ring[absorb] zigzag 38.586 | x3.49 |
| C5 | 4x2 | 25 | ulysses 11.069 | ulysses 11.069 | 15.169 (9) | ring[absorb] zigzag 38.586 | x3.49 |

Readings (model values): the 1-D families (written with `over(mesh, ...)` over every dim) price the same on all three
meshes; the 2-D-specific programs (USP, heads_x_agkv, tp_x_sp, Mercury 2x4) are the ones that differ.  Zigzag order
helps every causal context-parallel family (C2 agkv 3.448 -> 2.566, ring 4.284 -> 3.572 ms; C5 ring 19.189 -> 14.751).
On C5 the absorbed prefill forms are 2-4x slower than the naive ones (the absorbed attention's 576 / 512 widths per
head over 32K keys), as expected for prefill.  The full per-mesh tables follow (§8).

## 6. CP2b: the non-causal ablation

`common/noncausal.py`: `case(name, size)` = the causal case with both graphs replaced by `uncausal(g)` -- every Mask
node of every op expression (roots and statistics) replaced by its operand, every op spec's `causal` cleared, every
axis's `causal` flag dropped; a copy (memos dropped, `_prod` rebuilt), the cached causal case untouched.  What causal
touches and how it is covered: the expression mask (check's reference and compute evaluation; classify derives the
spec flag from it: `classify.py:172, :267`), the spec flag (builders `needed` / `masked`, ir_c `clip`, signature's
causal fill, the pricer), the axis flag (ir_c zigzag rule `ir.py:101`, space.py).  No existing file edited, no model
class patched.  Validation: §3 (test_noncausal, 12 tests).  Not applicable: C7 (decode, one query position, no mask);
the zigzag variants (illegal without a causal axis).  The catalog's own domino generator (`catalog.py:453-468`) reads
each chunk's key prefix only, so it cannot build a non-causal C2 plan; families are classified against the generators
that can (`experts.catalog_keys`), and IR C's domino (dataflow lowering) still lowers and is priced (as "outside").

`experts.py run cp2b noncausal`, `experts.py compare cp2 cp2b` (`cp2b/`): 127 programs priced (CP2's 160 minus the 33
zigzag variants).  Ranks in the comparison are among the programs priced in both variants.

| case | mesh | best (non-causal) | best family | Mercury (rank) | slowest family (its best) | family spread | causal spread |
|---|---|---|---|---|---|---|---|
| C2 | 8 | head_chunked_ulysses 3.582 ms | agkv 3.601 | 3.809 (6) | asynctp chunks=4 4.983 | x1.38 | x3.86 |
| C2 | 2x4 | head_chunked_ulysses 3.582 | agkv 3.601 | 3.825 (9) | asynctp 4.983 | x1.38 | x3.86 |
| C2 | 4x2 | head_chunked_ulysses 3.582 | agkv 3.601 | 3.809 (9) | asynctp 4.983 | x1.38 | x3.86 |
| C5 | 8 | ulysses 17.225 | ulysses 17.225 | 18.107 (4) | ring[absorb] 61.179 | x3.55 | x3.49 |
| C5 | 2x4 | ulysses 17.225 | ulysses 17.225 | 18.121 (4) | ring[absorb] 61.179 | x3.55 | x3.49 |
| C5 | 4x2 | ulysses 17.225 | ulysses 17.225 | 18.107 (6) | ring[absorb] 61.179 | x3.55 | x3.49 |

(C2's non-causal domino, 10.315 ms, is unclassified, so the C2 non-causal family spread excludes it.)

Rank changes when the mask is removed (C2 flat, among the 19 programs priced in both; full tables in §8):
- the context-parallel families rise: agkv 5 -> 2, passq 11 -> 7, ring 13 -> 9 (block order: their causal versions
  pay the load imbalance the mask creates -- AG-KV's last device does ~1.9x the average -- which full attention
  removes);
- the head / tensor-parallel families fall: ulysses 2 -> 4, Mercury 4 -> 6, tpsp 7 -> 12, asynctp 9 / 10 -> 14 / 15;
  on 2-D also USP (-3 to -5): their attention work doubles on every device;
- head-chunked Ulysses stays first, cm_asynctp / domino / split_kv keep their places;
- C5 (MLA prefill) keeps its top three (ulysses, cm_asynctp, tpsp); Mercury (+1) and aglatent (+2) rise, the
  precomputed absorbed tpsp variants fall 5 places.
(The comparison's family column falls back to the causal classification where the non-causal one is missing: the
non-causal domino rows are unclassified, see above.)

## 7. What blocks CP3 / not verified

- Nothing blocks CP3 in S1.  Rows to decide before CP3 uses CP2 as its baseline: G' rewrites read as outside the
  catalog (exact signature match); split_kv is a decode program priced on prefill.
- Model values only; no GPU execution (most IR C plans need runtime support that does not exist, NOTES.md §7).
- Realization (NCCL vs CE) per group, not with the timeline; Lamport / multicast off; NCCL 2-D subgroup tables take
  the slower group shape of a size.
- Derived partial collectives: no NCCL reduction (decision 8).
- Peak bytes count partial pieces in the output dtype (as check.py) and a piece folded in part whole until its last
  read; no memory constraint (user, 12-06).
- The resident (memory) term of the attention rates is not exercised by the exact-price tests (every tested block is
  compute-bound); a bug in it (K per-key bytes after the query axis was sliced) was found by reading the code during
  the CP2 rework and fixed; CP2's numbers are identical before and after (`cp2/experts.log` vs the first run).
- C4 / C6 / C7 not priced (CP5).

## 8. Tables

Generated by `experts.py` (copied verbatim from the logs).  Times in ms (model values, h100x8); compute / merge / NCCL / wait comm / wait devices on the critical device's compute stream, CE on its copy engine (overlapped); weights and peak: GiB, the maximum over devices; rank by makespan.

### 8.1 CP2 (causal) -- `cp2/experts.log`


#### C2 {'u': 8} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 2.351 | 2.210 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.431 | 2.186 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.444 | 2.186 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.566 | 2.187 | 0.000 | 0.000 | 0.425 | 0.299 | 0.080 | 30 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.566 | 2.187 | 0.000 | 0.014 | 0.727 | 0.286 | 0.080 | 31 | 0.010 | 0.31 |
| 6 | mercury | - | outside | 3.231 | 1.630 | 0.000 | 0.000 | 0.344 | 0.305 | 1.296 | 29 | 0.078 | 0.31 |
| 7 | agkv | - | agkv | 3.448 | 3.264 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.31 |
| 8 | fsdp+agkv | - | fsdp+agkv | 3.462 | 3.264 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.27 |
| 9 | ring | zigzag=True | ring | 3.572 | 2.877 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 43 | 0.078 | 0.33 |
| 10 | fsdp+ring | zigzag=True | fsdp+ring | 3.572 | 2.877 | 0.500 | 0.014 | 0.896 | 0.181 | 0.000 | 44 | 0.010 | 0.29 |
| 11 | passq | zigzag=True | passq | 3.639 | 2.895 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 38 | 0.078 | 0.47 |
| 12 | fsdp+passq | zigzag=True | fsdp+passq | 3.639 | 2.895 | 0.341 | 0.014 | 2.490 | 0.389 | 0.000 | 39 | 0.010 | 0.43 |
| 13 | tpsp | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 14 | column_split | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 15 | asynctp | chunks=4 | asynctp | 3.752 | 2.291 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 16 | asynctp | chunks=2 | asynctp | 3.759 | 2.314 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 17 | passq | - | passq | 4.174 | 3.411 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 36 | 0.078 | 0.39 |
| 18 | fsdp+passq | - | fsdp+passq | 4.187 | 3.411 | 0.049 | 0.014 | 1.149 | 0.186 | 0.528 | 37 | 0.010 | 0.35 |
| 19 | ring | - | ring | 4.284 | 3.784 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 20 | fsdp+ring | - | fsdp+ring | 4.298 | 3.784 | 0.500 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 21 | ring_merged_qkv | - | outside | 4.349 | 3.850 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 22 | cm_asynctp | - | outside | 4.917 | 2.307 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | domino | 9.377 | 4.164 | 0.000 | 0.000 | 1.482 | 1.956 | 3.256 | 119 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | domino | 11.452 | 4.052 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 59 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 17.625 | 5.281 | 0.341 | 0.000 | 3.524 | 8.439 | 3.563 | 30 | 0.010 | 2.51 |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |

#### C2 {'a': 2, 'b': 4} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 2.351 | 2.210 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.431 | 2.186 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.444 | 2.186 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.566 | 2.187 | 0.000 | 0.000 | 0.425 | 0.299 | 0.080 | 30 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.566 | 2.187 | 0.000 | 0.014 | 0.727 | 0.286 | 0.080 | 31 | 0.010 | 0.31 |
| 6 | usp | head_dim=b | usp | 3.173 | 2.927 | 0.071 | 0.000 | 0.267 | 0.174 | 0.000 | 31 | 0.078 | 0.24 |
| 7 | fsdp+usp | head_dim=b | fsdp+usp | 3.187 | 2.927 | 0.071 | 0.014 | 0.569 | 0.174 | 0.000 | 32 | 0.010 | 0.24 |
| 8 | mercury | - | outside | 3.223 | 1.670 | 0.026 | 0.000 | 0.440 | 0.320 | 1.208 | 31 | 0.078 | 0.26 |
| 9 | heads_x_agkv | - | outside | 3.399 | 2.495 | 0.000 | 0.000 | 0.374 | 0.274 | 0.631 | 30 | 0.078 | 0.26 |
| 10 | usp | head_dim=a | usp | 3.431 | 3.113 | 0.214 | 0.000 | 0.293 | 0.104 | 0.000 | 35 | 0.078 | 0.31 |
| 11 | fsdp+usp | head_dim=a | fsdp+usp | 3.445 | 3.113 | 0.214 | 0.014 | 0.594 | 0.104 | 0.000 | 36 | 0.010 | 0.27 |
| 12 | agkv | - | agkv | 3.448 | 3.264 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.31 |
| 13 | fsdp+agkv | - | fsdp+agkv | 3.462 | 3.264 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.27 |
| 14 | ring | zigzag=True | ring | 3.572 | 2.877 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 43 | 0.078 | 0.33 |
| 15 | fsdp+ring | zigzag=True | fsdp+ring | 3.572 | 2.877 | 0.500 | 0.014 | 0.896 | 0.181 | 0.000 | 44 | 0.010 | 0.29 |
| 16 | tp_x_sp | - | outside | 3.616 | 2.488 | 0.059 | 0.000 | 0.506 | 0.427 | 0.642 | 31 | 0.039 | 0.23 |
| 17 | passq | zigzag=True | passq | 3.639 | 2.895 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 38 | 0.078 | 0.47 |
| 18 | fsdp+passq | zigzag=True | fsdp+passq | 3.639 | 2.895 | 0.341 | 0.014 | 2.490 | 0.389 | 0.000 | 39 | 0.010 | 0.43 |
| 19 | tpsp | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 20 | column_split | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 21 | asynctp | chunks=4 | asynctp | 3.752 | 2.291 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 22 | asynctp | chunks=2 | asynctp | 3.759 | 2.314 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 23 | passq | - | passq | 4.174 | 3.411 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 36 | 0.078 | 0.39 |
| 24 | fsdp+passq | - | fsdp+passq | 4.187 | 3.411 | 0.049 | 0.014 | 1.149 | 0.186 | 0.528 | 37 | 0.010 | 0.35 |
| 25 | ring | - | ring | 4.284 | 3.784 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 26 | fsdp+ring | - | fsdp+ring | 4.298 | 3.784 | 0.500 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 27 | ring_merged_qkv | - | outside | 4.349 | 3.850 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 28 | cm_asynctp | - | outside | 4.917 | 2.307 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 29 | domino | chunks=4 | domino | 9.377 | 4.164 | 0.000 | 0.000 | 1.482 | 1.956 | 3.256 | 119 | 0.010 | 1.52 |
| 30 | domino | chunks=2 | domino | 11.452 | 4.052 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 59 | 0.010 | 2.39 |
| 31 | split_kv | - | outside | 15.855 | 4.536 | 0.146 | 0.000 | 2.368 | 7.301 | 3.871 | 30 | 0.010 | 2.51 |

#### C2 {'a': 4, 'b': 2} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 2.351 | 2.210 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.431 | 2.186 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.444 | 2.186 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.566 | 2.187 | 0.000 | 0.000 | 0.425 | 0.299 | 0.080 | 30 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.566 | 2.187 | 0.000 | 0.014 | 0.727 | 0.286 | 0.080 | 31 | 0.010 | 0.31 |
| 6 | usp | head_dim=a | usp | 2.964 | 2.718 | 0.071 | 0.000 | 0.267 | 0.174 | 0.000 | 31 | 0.078 | 0.24 |
| 7 | fsdp+usp | head_dim=a | fsdp+usp | 2.978 | 2.718 | 0.071 | 0.014 | 0.569 | 0.174 | 0.000 | 32 | 0.010 | 0.24 |
| 8 | heads_x_agkv | - | outside | 3.067 | 1.571 | 0.000 | 0.000 | 0.284 | 0.236 | 1.260 | 30 | 0.078 | 0.26 |
| 9 | mercury | - | outside | 3.231 | 1.630 | 0.000 | 0.000 | 0.344 | 0.305 | 1.296 | 29 | 0.078 | 0.31 |
| 10 | agkv | - | agkv | 3.448 | 3.264 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.31 |
| 11 | fsdp+agkv | - | fsdp+agkv | 3.462 | 3.264 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.27 |
| 12 | ring | zigzag=True | ring | 3.572 | 2.877 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 43 | 0.078 | 0.33 |
| 13 | fsdp+ring | zigzag=True | fsdp+ring | 3.572 | 2.877 | 0.500 | 0.014 | 0.896 | 0.181 | 0.000 | 44 | 0.010 | 0.29 |
| 14 | passq | zigzag=True | passq | 3.639 | 2.895 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 38 | 0.078 | 0.47 |
| 15 | fsdp+passq | zigzag=True | fsdp+passq | 3.639 | 2.895 | 0.341 | 0.014 | 2.490 | 0.389 | 0.000 | 39 | 0.010 | 0.43 |
| 16 | usp | head_dim=b | usp | 3.685 | 3.367 | 0.214 | 0.000 | 0.293 | 0.104 | 0.000 | 35 | 0.078 | 0.31 |
| 17 | tpsp | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 18 | column_split | - | tpsp | 3.691 | 2.311 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 19 | fsdp+usp | head_dim=b | fsdp+usp | 3.699 | 3.367 | 0.214 | 0.014 | 0.594 | 0.104 | 0.000 | 36 | 0.010 | 0.27 |
| 20 | asynctp | chunks=4 | asynctp | 3.752 | 2.291 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 21 | asynctp | chunks=2 | asynctp | 3.759 | 2.314 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 22 | tp_x_sp | - | outside | 3.789 | 1.603 | 0.178 | 0.000 | 0.802 | 0.749 | 1.258 | 31 | 0.020 | 0.33 |
| 23 | passq | - | passq | 4.174 | 3.411 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 36 | 0.078 | 0.39 |
| 24 | fsdp+passq | - | fsdp+passq | 4.187 | 3.411 | 0.049 | 0.014 | 1.149 | 0.186 | 0.528 | 37 | 0.010 | 0.35 |
| 25 | ring | - | ring | 4.284 | 3.784 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 26 | fsdp+ring | - | fsdp+ring | 4.298 | 3.784 | 0.500 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 27 | ring_merged_qkv | - | outside | 4.349 | 3.850 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 28 | cm_asynctp | - | outside | 4.917 | 2.307 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 29 | domino | chunks=4 | domino | 9.377 | 4.164 | 0.000 | 0.000 | 1.482 | 1.956 | 3.256 | 119 | 0.010 | 1.52 |
| 30 | domino | chunks=2 | domino | 11.452 | 4.052 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 59 | 0.010 | 2.39 |
| 31 | split_kv | - | outside | 14.718 | 3.449 | 0.049 | 0.000 | 1.785 | 6.730 | 4.490 | 30 | 0.010 | 2.51 |

#### C5 {'u': 8} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 11.069 | 9.960 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 11.284 | 9.914 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tpsp | - | tpsp | 11.521 | 10.020 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 4 | column_split | - | outside | 12.944 | 10.315 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 14.316 | 13.986 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 56 | 0.349 | 4.78 |
| 6 | ring | zigzag=True | ring | 14.751 | 12.480 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 69 | 0.349 | 1.77 |
| 7 | mercury | - | outside | 15.169 | 7.113 | 0.000 | 0.000 | 2.042 | 1.473 | 6.583 | 55 | 0.349 | 1.64 |
| 8 | agkv | zigzag=True | agkv | 16.071 | 9.960 | 0.000 | 0.000 | 3.550 | 2.961 | 3.150 | 56 | 0.349 | 3.31 |
| 9 | ring | - | ring | 19.189 | 17.248 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 10 | ring_merged_qkv | - | outside | 19.204 | 17.263 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 11 | aglatent | - | aglatent | 19.371 | 19.371 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 12 | agkv | - | agkv | 21.128 | 15.347 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 13 | agkv[absorb] | zigzag=True | agkv[absorb] | 24.462 | 24.171 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 55 | 0.349 | 2.07 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 25.683 | 24.182 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 15 | tpsp[absorb] | precomputed=where read | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 16 | tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 17 | ring[absorb] | zigzag=True | ring[absorb] | 38.586 | 24.181 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 68 | 0.349 | 3.05 |
| 18 | mercury[absorb] | - | outside | 39.383 | 13.838 | 0.000 | 0.000 | 4.401 | 4.148 | 21.397 | 54 | 0.349 | 3.42 |
| 19 | agkv[absorb] | - | agkv[absorb] | 42.249 | 42.249 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 2.02 |
| 20 | agkv[absorb] | precomputed=where read | outside | 46.630 | 46.630 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.81 |
| 21 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 46.630 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.65 |
| 22 | split_kv | - | outside | 49.891 | 20.832 | 1.311 | 0.000 | 12.252 | 20.448 | 7.301 | 56 | 0.068 | 4.44 |
| 23 | ring[absorb] | - | ring[absorb] | 56.368 | 42.254 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

#### C5 {'a': 2, 'b': 4} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 11.069 | 9.960 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 11.284 | 9.914 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tpsp | - | tpsp | 11.521 | 10.020 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 4 | column_split | - | outside | 12.944 | 10.315 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 14.316 | 13.986 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 56 | 0.349 | 4.78 |
| 6 | ring | zigzag=True | ring | 14.751 | 12.480 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 69 | 0.349 | 1.77 |
| 7 | mercury | - | outside | 15.092 | 7.238 | 0.095 | 0.000 | 2.645 | 1.705 | 6.053 | 57 | 0.349 | 1.56 |
| 8 | agkv | zigzag=True | agkv | 16.071 | 9.960 | 0.000 | 0.000 | 3.550 | 2.961 | 3.150 | 56 | 0.349 | 3.31 |
| 9 | tp_x_sp | - | outside | 17.226 | 11.502 | 0.102 | 0.000 | 2.273 | 1.636 | 3.985 | 57 | 0.188 | 1.87 |
| 10 | heads_x_agkv | - | outside | 18.124 | 11.500 | 0.000 | 0.000 | 3.658 | 3.089 | 3.535 | 56 | 0.349 | 2.22 |
| 11 | ring | - | ring | 19.189 | 17.248 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 12 | ring_merged_qkv | - | outside | 19.204 | 17.263 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 13 | aglatent | - | aglatent | 19.371 | 19.371 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 14 | agkv | - | agkv | 21.128 | 15.347 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 15 | agkv[absorb] | zigzag=True | agkv[absorb] | 24.462 | 24.171 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 55 | 0.349 | 2.07 |
| 16 | tpsp[absorb] | - | tpsp[absorb] | 25.683 | 24.182 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 17 | tpsp[absorb] | precomputed=where read | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 18 | tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 19 | ring[absorb] | zigzag=True | ring[absorb] | 38.586 | 24.181 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 68 | 0.349 | 3.05 |
| 20 | mercury[absorb] | - | outside | 39.021 | 13.840 | 0.367 | 0.000 | 5.871 | 5.595 | 19.218 | 56 | 0.349 | 2.70 |
| 21 | split_kv | - | outside | 41.927 | 17.381 | 0.562 | 0.000 | 6.997 | 15.193 | 8.792 | 56 | 0.068 | 4.44 |
| 22 | agkv[absorb] | - | agkv[absorb] | 42.249 | 42.249 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 2.02 |
| 23 | agkv[absorb] | precomputed=where read | outside | 46.630 | 46.630 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.81 |
| 24 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 46.630 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.65 |
| 25 | ring[absorb] | - | ring[absorb] | 56.368 | 42.254 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

#### C5 {'a': 4, 'b': 2} (causal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 11.069 | 9.960 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 11.284 | 9.914 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tpsp | - | tpsp | 11.521 | 10.020 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 4 | column_split | - | outside | 12.944 | 10.315 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 14.316 | 13.986 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 56 | 0.349 | 4.78 |
| 6 | tp_x_sp | - | outside | 14.580 | 6.991 | 0.306 | 0.000 | 0.918 | 0.789 | 6.493 | 57 | 0.108 | 1.16 |
| 7 | ring | zigzag=True | ring | 14.751 | 12.480 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 69 | 0.349 | 1.77 |
| 8 | heads_x_agkv | - | outside | 15.025 | 6.881 | 0.000 | 0.000 | 1.859 | 1.289 | 6.854 | 56 | 0.349 | 1.72 |
| 9 | mercury | - | outside | 15.169 | 7.113 | 0.000 | 0.000 | 2.042 | 1.473 | 6.583 | 55 | 0.349 | 1.64 |
| 10 | agkv | zigzag=True | agkv | 16.071 | 9.960 | 0.000 | 0.000 | 3.550 | 2.961 | 3.150 | 56 | 0.349 | 3.31 |
| 11 | ring | - | ring | 19.189 | 17.248 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 12 | ring_merged_qkv | - | outside | 19.204 | 17.263 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 13 | aglatent | - | aglatent | 19.371 | 19.371 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 14 | agkv | - | agkv | 21.128 | 15.347 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 15 | agkv[absorb] | zigzag=True | agkv[absorb] | 24.462 | 24.171 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 55 | 0.349 | 2.07 |
| 16 | tpsp[absorb] | - | tpsp[absorb] | 25.683 | 24.182 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 17 | tpsp[absorb] | precomputed=where read | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 18 | tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 28.847 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 19 | split_kv | - | outside | 36.884 | 12.213 | 0.187 | 0.000 | 4.204 | 12.514 | 11.970 | 56 | 0.068 | 4.44 |
| 20 | ring[absorb] | zigzag=True | ring[absorb] | 38.586 | 24.181 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 68 | 0.349 | 3.05 |
| 21 | mercury[absorb] | - | outside | 39.383 | 13.838 | 0.000 | 0.000 | 4.401 | 4.148 | 21.397 | 54 | 0.349 | 3.42 |
| 22 | agkv[absorb] | - | agkv[absorb] | 42.249 | 42.249 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 2.02 |
| 23 | agkv[absorb] | precomputed=where read | outside | 46.630 | 46.630 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.81 |
| 24 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 46.630 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.65 |
| 25 | ring[absorb] | - | ring[absorb] | 56.368 | 42.254 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

### 8.2 CP2b (non-causal ablation) -- `cp2b/experts.log`

#### C2 {'u': 8} (noncausal; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.582 | 3.441 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | agkv | - | agkv | 3.601 | 3.417 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.30 |
| 3 | fsdp+agkv | - | fsdp+agkv | 3.615 | 3.417 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.26 |
| 4 | ulysses | - | ulysses | 3.662 | 3.417 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 5 | fsdp+ulysses | - | fsdp+ulysses | 3.676 | 3.417 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 6 | mercury | - | outside | 3.809 | 3.446 | 0.049 | 0.000 | 0.532 | 0.305 | 0.009 | 31 | 0.078 | 0.28 |
| 7 | passq | - | passq | 3.958 | 3.617 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 38 | 0.078 | 0.44 |
| 8 | fsdp+passq | - | fsdp+passq | 3.971 | 3.617 | 0.341 | 0.014 | 2.274 | 0.000 | 0.000 | 39 | 0.010 | 0.40 |
| 9 | ring | - | ring | 4.541 | 3.617 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 10 | fsdp+ring | - | fsdp+ring | 4.555 | 3.617 | 0.925 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 11 | ring_merged_qkv | - | outside | 4.607 | 3.682 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 12 | tpsp | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 13 | column_split | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 14 | asynctp | chunks=4 | asynctp | 4.983 | 3.522 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 15 | asynctp | chunks=2 | asynctp | 4.990 | 3.545 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 16 | cm_asynctp | - | outside | 6.148 | 3.538 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 17 | domino | chunks=4 | outside | 10.315 | 5.393 | 0.000 | 0.000 | 1.482 | 1.666 | 3.256 | 116 | 0.010 | 1.52 |
| 18 | domino | chunks=2 | outside | 12.682 | 5.283 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 58 | 0.010 | 2.39 |
| 19 | split_kv | - | outside | 17.315 | 5.336 | 0.341 | 0.000 | 3.524 | 8.439 | 3.198 | 30 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |

#### C2 {'a': 2, 'b': 4} (noncausal; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.582 | 3.441 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | agkv | - | agkv | 3.601 | 3.417 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.30 |
| 3 | fsdp+agkv | - | fsdp+agkv | 3.615 | 3.417 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.26 |
| 4 | ulysses | - | ulysses | 3.662 | 3.417 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 5 | fsdp+ulysses | - | fsdp+ulysses | 3.676 | 3.417 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 6 | heads_x_agkv | - | outside | 3.706 | 3.417 | 0.000 | 0.000 | 0.404 | 0.289 | 0.000 | 29 | 0.078 | 0.26 |
| 7 | usp | head_dim=b | usp | 3.752 | 3.446 | 0.132 | 0.000 | 0.267 | 0.174 | 0.000 | 31 | 0.078 | 0.24 |
| 8 | fsdp+usp | head_dim=b | fsdp+usp | 3.766 | 3.446 | 0.132 | 0.014 | 0.569 | 0.174 | 0.000 | 32 | 0.010 | 0.24 |
| 9 | mercury | - | outside | 3.825 | 3.459 | 0.051 | 0.000 | 0.536 | 0.305 | 0.009 | 34 | 0.078 | 0.26 |
| 10 | tp_x_sp | - | outside | 3.923 | 3.411 | 0.059 | 0.000 | 0.558 | 0.453 | 0.000 | 30 | 0.039 | 0.22 |
| 11 | passq | - | passq | 3.958 | 3.617 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 38 | 0.078 | 0.44 |
| 12 | fsdp+passq | - | fsdp+passq | 3.971 | 3.617 | 0.341 | 0.014 | 2.274 | 0.000 | 0.000 | 39 | 0.010 | 0.40 |
| 13 | usp | head_dim=a | usp | 4.003 | 3.503 | 0.396 | 0.000 | 0.293 | 0.104 | 0.000 | 35 | 0.078 | 0.31 |
| 14 | fsdp+usp | head_dim=a | fsdp+usp | 4.017 | 3.503 | 0.396 | 0.014 | 0.594 | 0.104 | 0.000 | 36 | 0.010 | 0.27 |
| 15 | ring | - | ring | 4.541 | 3.617 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 16 | fsdp+ring | - | fsdp+ring | 4.555 | 3.617 | 0.925 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 17 | ring_merged_qkv | - | outside | 4.607 | 3.682 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 18 | tpsp | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 19 | column_split | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 20 | asynctp | chunks=4 | asynctp | 4.983 | 3.522 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 21 | asynctp | chunks=2 | asynctp | 4.990 | 3.545 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 22 | cm_asynctp | - | outside | 6.148 | 3.538 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | outside | 10.315 | 5.393 | 0.000 | 0.000 | 1.482 | 1.666 | 3.256 | 116 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | outside | 12.682 | 5.283 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 58 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 15.928 | 5.283 | 0.146 | 0.000 | 2.368 | 7.301 | 3.198 | 30 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |

#### C2 {'a': 4, 'b': 2} (noncausal; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.582 | 3.441 | 0.059 | 0.000 | 0.354 | 0.081 | 0.000 | 40 | 0.078 | 0.24 |
| 2 | agkv | - | agkv | 3.601 | 3.417 | 0.000 | 0.000 | 0.367 | 0.183 | 0.000 | 29 | 0.078 | 0.30 |
| 3 | fsdp+agkv | - | fsdp+agkv | 3.615 | 3.417 | 0.000 | 0.014 | 0.668 | 0.183 | 0.000 | 30 | 0.010 | 0.26 |
| 4 | ulysses | - | ulysses | 3.662 | 3.417 | 0.000 | 0.000 | 0.301 | 0.244 | 0.000 | 29 | 0.078 | 0.24 |
| 5 | fsdp+ulysses | - | fsdp+ulysses | 3.676 | 3.417 | 0.000 | 0.014 | 0.603 | 0.244 | 0.000 | 30 | 0.010 | 0.24 |
| 6 | heads_x_agkv | - | outside | 3.682 | 3.417 | 0.000 | 0.000 | 0.340 | 0.264 | 0.000 | 29 | 0.078 | 0.25 |
| 7 | usp | head_dim=a | usp | 3.752 | 3.446 | 0.132 | 0.000 | 0.267 | 0.174 | 0.000 | 31 | 0.078 | 0.24 |
| 8 | fsdp+usp | head_dim=a | fsdp+usp | 3.766 | 3.446 | 0.132 | 0.014 | 0.569 | 0.174 | 0.000 | 32 | 0.010 | 0.24 |
| 9 | mercury | - | outside | 3.809 | 3.446 | 0.049 | 0.000 | 0.532 | 0.305 | 0.009 | 31 | 0.078 | 0.28 |
| 10 | passq | - | passq | 3.958 | 3.617 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 38 | 0.078 | 0.44 |
| 11 | fsdp+passq | - | fsdp+passq | 3.971 | 3.617 | 0.341 | 0.014 | 2.274 | 0.000 | 0.000 | 39 | 0.010 | 0.40 |
| 12 | usp | head_dim=b | usp | 4.003 | 3.503 | 0.396 | 0.000 | 0.293 | 0.104 | 0.000 | 35 | 0.078 | 0.31 |
| 13 | fsdp+usp | head_dim=b | fsdp+usp | 4.017 | 3.503 | 0.396 | 0.014 | 0.594 | 0.104 | 0.000 | 36 | 0.010 | 0.27 |
| 14 | tp_x_sp | - | outside | 4.405 | 3.450 | 0.178 | 0.000 | 0.856 | 0.749 | 0.027 | 30 | 0.020 | 0.30 |
| 15 | ring | - | ring | 4.541 | 3.617 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 43 | 0.078 | 0.30 |
| 16 | fsdp+ring | - | fsdp+ring | 4.555 | 3.617 | 0.925 | 0.014 | 0.680 | 0.000 | 0.000 | 44 | 0.010 | 0.26 |
| 17 | ring_merged_qkv | - | outside | 4.607 | 3.682 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 44 | 0.078 | 0.30 |
| 18 | tpsp | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 19 | column_split | - | tpsp | 4.922 | 3.543 | 0.000 | 0.724 | 0.748 | 0.656 | 0.000 | 31 | 0.010 | 0.54 |
| 20 | asynctp | chunks=4 | asynctp | 4.983 | 3.522 | 0.000 | 1.000 | 0.826 | 0.461 | 0.000 | 49 | 0.010 | 0.54 |
| 21 | asynctp | chunks=2 | asynctp | 4.990 | 3.545 | 0.000 | 0.949 | 0.774 | 0.496 | 0.000 | 37 | 0.010 | 0.53 |
| 22 | cm_asynctp | - | outside | 6.148 | 3.538 | 0.416 | 0.000 | 2.769 | 2.193 | 0.000 | 64 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | outside | 10.315 | 5.393 | 0.000 | 0.000 | 1.482 | 1.666 | 3.256 | 116 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | outside | 12.682 | 5.283 | 0.000 | 0.000 | 1.475 | 4.182 | 3.218 | 58 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 15.213 | 5.236 | 0.049 | 0.000 | 1.785 | 6.730 | 3.198 | 30 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |

#### C5 {'u': 8} (noncausal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 17.225 | 16.116 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 17.440 | 16.070 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tpsp | - | tpsp | 17.677 | 16.176 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 4 | mercury | - | outside | 18.107 | 16.214 | 0.187 | 0.000 | 2.778 | 1.473 | 0.232 | 57 | 0.349 | 1.59 |
| 5 | column_split | - | outside | 19.100 | 16.471 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 6 | aglatent | - | aglatent | 20.140 | 20.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 7 | ring | - | ring | 20.411 | 16.804 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 8 | ring_merged_qkv | - | outside | 20.427 | 16.819 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 9 | agkv | - | agkv | 21.896 | 16.116 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 10 | agkv[absorb] | - | agkv[absorb] | 44.470 | 44.470 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 1.52 |
| 11 | tpsp[absorb] | - | tpsp[absorb] | 45.980 | 44.478 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 12 | split_kv | - | outside | 48.772 | 21.433 | 1.311 | 0.000 | 12.252 | 20.448 | 5.581 | 56 | 0.068 | 4.44 |
| 13 | agkv[absorb] | precomputed=where read | outside | 48.850 | 48.850 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.32 |
| 14 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.850 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.15 |
| 15 | mercury[absorb] | - | outside | 49.720 | 44.841 | 0.732 | 0.000 | 7.296 | 4.148 | 0.000 | 56 | 0.349 | 2.92 |
| 16 | tpsp[absorb] | precomputed=where read | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 17 | tpsp[absorb] | precomputed=heads-sharded | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 18 | ring[absorb] | - | ring[absorb] | 61.179 | 47.065 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

#### C5 {'a': 2, 'b': 4} (noncausal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 17.225 | 16.116 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 17.440 | 16.070 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tpsp | - | tpsp | 17.677 | 16.176 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 4 | mercury | - | outside | 18.121 | 16.226 | 0.190 | 0.000 | 2.782 | 1.473 | 0.232 | 60 | 0.349 | 1.56 |
| 5 | tp_x_sp | - | outside | 18.764 | 16.118 | 0.102 | 0.000 | 3.180 | 2.544 | 0.000 | 56 | 0.188 | 1.87 |
| 6 | column_split | - | outside | 19.100 | 16.471 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 7 | heads_x_agkv | - | outside | 19.662 | 16.116 | 0.000 | 0.000 | 4.115 | 3.546 | 0.000 | 55 | 0.349 | 2.22 |
| 8 | aglatent | - | aglatent | 20.140 | 20.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 9 | ring | - | ring | 20.411 | 16.804 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 10 | ring_merged_qkv | - | outside | 20.427 | 16.819 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 11 | agkv | - | agkv | 21.896 | 16.116 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 12 | split_kv | - | outside | 42.447 | 21.112 | 0.562 | 0.000 | 6.997 | 15.193 | 5.581 | 56 | 0.068 | 4.44 |
| 13 | agkv[absorb] | - | agkv[absorb] | 44.470 | 44.470 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 1.52 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 45.980 | 44.478 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 15 | agkv[absorb] | precomputed=where read | outside | 48.850 | 48.850 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.32 |
| 16 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.850 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.15 |
| 17 | mercury[absorb] | - | outside | 49.736 | 44.853 | 0.735 | 0.000 | 7.300 | 4.148 | 0.000 | 59 | 0.349 | 2.45 |
| 18 | tpsp[absorb] | precomputed=where read | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 19 | tpsp[absorb] | precomputed=heads-sharded | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 20 | ring[absorb] | - | ring[absorb] | 61.179 | 47.065 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

#### C5 {'a': 4, 'b': 2} (noncausal; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ulysses | - | ulysses | 17.225 | 16.116 | 0.000 | 0.000 | 1.678 | 1.109 | 0.000 | 55 | 0.349 | 1.47 |
| 2 | cm_asynctp | - | outside | 17.440 | 16.070 | 0.715 | 0.000 | 1.785 | 0.655 | 0.000 | 83 | 0.068 | 1.01 |
| 3 | tp_x_sp | - | outside | 17.659 | 16.225 | 0.306 | 0.000 | 1.826 | 1.090 | 0.037 | 56 | 0.108 | 1.16 |
| 4 | tpsp | - | tpsp | 17.677 | 16.176 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 57 | 0.068 | 1.01 |
| 5 | heads_x_agkv | - | outside | 18.102 | 16.116 | 0.000 | 0.000 | 2.556 | 1.986 | 0.000 | 55 | 0.349 | 1.72 |
| 6 | mercury | - | outside | 18.107 | 16.214 | 0.187 | 0.000 | 2.778 | 1.473 | 0.232 | 57 | 0.349 | 1.59 |
| 7 | column_split | - | outside | 19.100 | 16.471 | 0.000 | 1.244 | 1.699 | 1.385 | 0.000 | 57 | 0.044 | 0.99 |
| 8 | aglatent | - | aglatent | 20.140 | 20.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 55 | 0.349 | 4.72 |
| 9 | ring | - | ring | 20.411 | 16.804 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 69 | 0.349 | 1.72 |
| 10 | ring_merged_qkv | - | outside | 20.427 | 16.819 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 70 | 0.349 | 1.72 |
| 11 | agkv | - | agkv | 21.896 | 16.116 | 0.000 | 0.000 | 6.350 | 5.780 | 0.000 | 55 | 0.349 | 3.28 |
| 12 | split_kv | - | outside | 39.306 | 21.024 | 0.187 | 0.000 | 4.204 | 12.514 | 5.581 | 56 | 0.068 | 4.44 |
| 13 | agkv[absorb] | - | agkv[absorb] | 44.470 | 44.470 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 54 | 0.349 | 1.52 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 45.980 | 44.478 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 56 | 0.068 | 1.23 |
| 15 | agkv[absorb] | precomputed=where read | outside | 48.850 | 48.850 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 50 | 1.161 | 2.32 |
| 16 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.850 | 0.000 | 0.000 | 2.870 | 0.240 | 0.000 | 50 | 0.231 | 2.15 |
| 17 | mercury[absorb] | - | outside | 49.720 | 44.841 | 0.732 | 0.000 | 7.296 | 4.148 | 0.000 | 56 | 0.349 | 2.92 |
| 18 | tpsp[absorb] | precomputed=where read | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 19 | tpsp[absorb] | precomputed=heads-sharded | outside | 50.644 | 49.143 | 0.000 | 1.244 | 0.478 | 0.257 | 0.000 | 52 | 0.170 | 1.33 |
| 20 | ring[absorb] | - | ring[absorb] | 61.179 | 47.065 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 68 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

### 8.3 Causal vs non-causal ranks -- `cp2b/compare.log`

#### C2 {'u': 8}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| head_chunked_ulysses | - | outside | 2.351 | 1 | 3.582 | 1 | +0 |
| agkv | - | agkv | 3.448 | 5 | 3.601 | 2 | +3 |
| fsdp+agkv | - | fsdp+agkv | 3.462 | 6 | 3.615 | 3 | +3 |
| ulysses | - | ulysses | 2.431 | 2 | 3.662 | 4 | -2 |
| fsdp+ulysses | - | fsdp+ulysses | 2.444 | 3 | 3.676 | 5 | -2 |
| mercury | - | outside | 3.231 | 4 | 3.809 | 6 | -2 |
| passq | - | passq | 4.174 | 11 | 3.958 | 7 | +4 |
| fsdp+passq | - | fsdp+passq | 4.187 | 12 | 3.971 | 8 | +4 |
| ring | - | ring | 4.284 | 13 | 4.541 | 9 | +4 |
| fsdp+ring | - | fsdp+ring | 4.298 | 14 | 4.555 | 10 | +4 |
| ring_merged_qkv | - | outside | 4.349 | 15 | 4.607 | 11 | +4 |
| tpsp | - | tpsp | 3.691 | 7 | 4.922 | 12 | -5 |
| column_split | - | tpsp | 3.691 | 8 | 4.922 | 13 | -5 |
| asynctp | chunks=4 | asynctp | 3.752 | 9 | 4.983 | 14 | -5 |
| asynctp | chunks=2 | asynctp | 3.759 | 10 | 4.990 | 15 | -5 |
| cm_asynctp | - | outside | 4.917 | 16 | 6.148 | 16 | +0 |
| domino | chunks=4 | domino | 9.377 | 17 | 10.315 | 17 | +0 |
| domino | chunks=2 | domino | 11.452 | 18 | 12.682 | 18 | +0 |
| split_kv | - | outside | 17.625 | 19 | 17.315 | 19 | +0 |

priced in one variant only: agkv {"zigzag": true}; fsdp+agkv {"zigzag": true}; fsdp+passq {"zigzag": true}; fsdp+ring {"zigzag": true}; passq {"zigzag": true}; ring {"zigzag": true}

#### C2 {'a': 2, 'b': 4}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| head_chunked_ulysses | - | outside | 2.351 | 1 | 3.582 | 1 | +0 |
| agkv | - | agkv | 3.448 | 10 | 3.601 | 2 | +8 |
| fsdp+agkv | - | fsdp+agkv | 3.462 | 11 | 3.615 | 3 | +8 |
| ulysses | - | ulysses | 2.431 | 2 | 3.662 | 4 | -2 |
| fsdp+ulysses | - | fsdp+ulysses | 2.444 | 3 | 3.676 | 5 | -2 |
| heads_x_agkv | - | outside | 3.399 | 7 | 3.706 | 6 | +1 |
| usp | head_dim=b | usp | 3.173 | 4 | 3.752 | 7 | -3 |
| fsdp+usp | head_dim=b | fsdp+usp | 3.187 | 5 | 3.766 | 8 | -3 |
| mercury | - | outside | 3.223 | 6 | 3.825 | 9 | -3 |
| tp_x_sp | - | outside | 3.616 | 12 | 3.923 | 10 | +2 |
| passq | - | passq | 4.174 | 17 | 3.958 | 11 | +6 |
| fsdp+passq | - | fsdp+passq | 4.187 | 18 | 3.971 | 12 | +6 |
| usp | head_dim=a | usp | 3.431 | 8 | 4.003 | 13 | -5 |
| fsdp+usp | head_dim=a | fsdp+usp | 3.445 | 9 | 4.017 | 14 | -5 |
| ring | - | ring | 4.284 | 19 | 4.541 | 15 | +4 |
| fsdp+ring | - | fsdp+ring | 4.298 | 20 | 4.555 | 16 | +4 |
| ring_merged_qkv | - | outside | 4.349 | 21 | 4.607 | 17 | +4 |
| tpsp | - | tpsp | 3.691 | 13 | 4.922 | 18 | -5 |
| column_split | - | tpsp | 3.691 | 14 | 4.922 | 19 | -5 |
| asynctp | chunks=4 | asynctp | 3.752 | 15 | 4.983 | 20 | -5 |
| asynctp | chunks=2 | asynctp | 3.759 | 16 | 4.990 | 21 | -5 |
| cm_asynctp | - | outside | 4.917 | 22 | 6.148 | 22 | +0 |
| domino | chunks=4 | domino | 9.377 | 23 | 10.315 | 23 | +0 |
| domino | chunks=2 | domino | 11.452 | 24 | 12.682 | 24 | +0 |
| split_kv | - | outside | 15.855 | 25 | 15.928 | 25 | +0 |

priced in one variant only: agkv {"zigzag": true}; fsdp+agkv {"zigzag": true}; fsdp+passq {"zigzag": true}; fsdp+ring {"zigzag": true}; passq {"zigzag": true}; ring {"zigzag": true}

#### C2 {'a': 4, 'b': 2}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| head_chunked_ulysses | - | outside | 2.351 | 1 | 3.582 | 1 | +0 |
| agkv | - | agkv | 3.448 | 8 | 3.601 | 2 | +6 |
| fsdp+agkv | - | fsdp+agkv | 3.462 | 9 | 3.615 | 3 | +6 |
| ulysses | - | ulysses | 2.431 | 2 | 3.662 | 4 | -2 |
| fsdp+ulysses | - | fsdp+ulysses | 2.444 | 3 | 3.676 | 5 | -2 |
| heads_x_agkv | - | outside | 3.067 | 6 | 3.682 | 6 | +0 |
| usp | head_dim=a | usp | 2.964 | 4 | 3.752 | 7 | -3 |
| fsdp+usp | head_dim=a | fsdp+usp | 2.978 | 5 | 3.766 | 8 | -3 |
| mercury | - | outside | 3.231 | 7 | 3.809 | 9 | -2 |
| passq | - | passq | 4.174 | 17 | 3.958 | 10 | +7 |
| fsdp+passq | - | fsdp+passq | 4.187 | 18 | 3.971 | 11 | +7 |
| usp | head_dim=b | usp | 3.685 | 10 | 4.003 | 12 | -2 |
| fsdp+usp | head_dim=b | fsdp+usp | 3.699 | 13 | 4.017 | 13 | +0 |
| tp_x_sp | - | outside | 3.789 | 16 | 4.405 | 14 | +2 |
| ring | - | ring | 4.284 | 19 | 4.541 | 15 | +4 |
| fsdp+ring | - | fsdp+ring | 4.298 | 20 | 4.555 | 16 | +4 |
| ring_merged_qkv | - | outside | 4.349 | 21 | 4.607 | 17 | +4 |
| tpsp | - | tpsp | 3.691 | 11 | 4.922 | 18 | -7 |
| column_split | - | tpsp | 3.691 | 12 | 4.922 | 19 | -7 |
| asynctp | chunks=4 | asynctp | 3.752 | 14 | 4.983 | 20 | -6 |
| asynctp | chunks=2 | asynctp | 3.759 | 15 | 4.990 | 21 | -6 |
| cm_asynctp | - | outside | 4.917 | 22 | 6.148 | 22 | +0 |
| domino | chunks=4 | domino | 9.377 | 23 | 10.315 | 23 | +0 |
| domino | chunks=2 | domino | 11.452 | 24 | 12.682 | 24 | +0 |
| split_kv | - | outside | 14.718 | 25 | 15.213 | 25 | +0 |

priced in one variant only: agkv {"zigzag": true}; fsdp+agkv {"zigzag": true}; fsdp+passq {"zigzag": true}; fsdp+ring {"zigzag": true}; passq {"zigzag": true}; ring {"zigzag": true}

#### C5 {'u': 8}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| ulysses | - | ulysses | 11.069 | 1 | 17.225 | 1 | +0 |
| cm_asynctp | - | outside | 11.284 | 2 | 17.440 | 2 | +0 |
| tpsp | - | tpsp | 11.521 | 3 | 17.677 | 3 | +0 |
| mercury | - | outside | 15.169 | 5 | 18.107 | 4 | +1 |
| column_split | - | outside | 12.944 | 4 | 19.100 | 5 | -1 |
| aglatent | - | aglatent | 19.371 | 8 | 20.140 | 6 | +2 |
| ring | - | ring | 19.189 | 6 | 20.411 | 7 | -1 |
| ring_merged_qkv | - | outside | 19.204 | 7 | 20.427 | 8 | -1 |
| agkv | - | agkv | 21.128 | 9 | 21.896 | 9 | +0 |
| agkv[absorb] | - | agkv[absorb] | 42.249 | 14 | 44.470 | 10 | +4 |
| tpsp[absorb] | - | tpsp[absorb] | 25.683 | 10 | 45.980 | 11 | -1 |
| split_kv | - | outside | 49.891 | 17 | 48.772 | 12 | +5 |
| agkv[absorb] | precomputed=where read | outside | 46.630 | 15 | 48.850 | 13 | +2 |
| agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 16 | 49.090 | 14 | +2 |
| mercury[absorb] | - | outside | 39.383 | 13 | 49.720 | 15 | -2 |
| tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 11 | 50.644 | 16 | -5 |
| tpsp[absorb] | precomputed=where read | outside | 30.348 | 12 | 50.644 | 17 | -5 |
| ring[absorb] | - | ring[absorb] | 56.368 | 18 | 61.179 | 18 | +0 |

priced in one variant only: agkv {"zigzag": true}; agkv[absorb] {"zigzag": true}; aglatent {"zigzag": true}; ring {"zigzag": true}; ring[absorb] {"zigzag": true}

#### C5 {'a': 2, 'b': 4}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| ulysses | - | ulysses | 11.069 | 1 | 17.225 | 1 | +0 |
| cm_asynctp | - | outside | 11.284 | 2 | 17.440 | 2 | +0 |
| tpsp | - | tpsp | 11.521 | 3 | 17.677 | 3 | +0 |
| mercury | - | outside | 15.092 | 5 | 18.121 | 4 | +1 |
| tp_x_sp | - | outside | 17.226 | 6 | 18.764 | 5 | +1 |
| column_split | - | outside | 12.944 | 4 | 19.100 | 6 | -2 |
| heads_x_agkv | - | outside | 18.124 | 7 | 19.662 | 7 | +0 |
| aglatent | - | aglatent | 19.371 | 10 | 20.140 | 8 | +2 |
| ring | - | ring | 19.189 | 8 | 20.411 | 9 | -1 |
| ring_merged_qkv | - | outside | 19.204 | 9 | 20.427 | 10 | -1 |
| agkv | - | agkv | 21.128 | 11 | 21.896 | 11 | +0 |
| split_kv | - | outside | 41.927 | 16 | 42.447 | 12 | +4 |
| agkv[absorb] | - | agkv[absorb] | 42.249 | 17 | 44.470 | 13 | +4 |
| tpsp[absorb] | - | tpsp[absorb] | 25.683 | 12 | 45.980 | 14 | -2 |
| agkv[absorb] | precomputed=where read | outside | 46.630 | 18 | 48.850 | 15 | +3 |
| agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 19 | 49.090 | 16 | +3 |
| mercury[absorb] | - | outside | 39.021 | 15 | 49.736 | 17 | -2 |
| tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 13 | 50.644 | 18 | -5 |
| tpsp[absorb] | precomputed=where read | outside | 30.348 | 14 | 50.644 | 19 | -5 |
| ring[absorb] | - | ring[absorb] | 56.368 | 20 | 61.179 | 20 | +0 |

priced in one variant only: agkv {"zigzag": true}; agkv[absorb] {"zigzag": true}; aglatent {"zigzag": true}; ring {"zigzag": true}; ring[absorb] {"zigzag": true}

#### C5 {'a': 4, 'b': 2}: causal vs non-causal (ablation)

| program | knobs | family | causal ms | rank | non-causal ms | rank | rank change |
|---|---|---|---|---|---|---|---|
| ulysses | - | ulysses | 11.069 | 1 | 17.225 | 1 | +0 |
| cm_asynctp | - | outside | 11.284 | 2 | 17.440 | 2 | +0 |
| tp_x_sp | - | outside | 14.580 | 5 | 17.659 | 3 | +2 |
| tpsp | - | tpsp | 11.521 | 3 | 17.677 | 4 | -1 |
| heads_x_agkv | - | outside | 15.025 | 6 | 18.102 | 5 | +1 |
| mercury | - | outside | 15.169 | 7 | 18.107 | 6 | +1 |
| column_split | - | outside | 12.944 | 4 | 19.100 | 7 | -3 |
| aglatent | - | aglatent | 19.371 | 10 | 20.140 | 8 | +2 |
| ring | - | ring | 19.189 | 8 | 20.411 | 9 | -1 |
| ring_merged_qkv | - | outside | 19.204 | 9 | 20.427 | 10 | -1 |
| agkv | - | agkv | 21.128 | 11 | 21.896 | 11 | +0 |
| split_kv | - | outside | 36.884 | 15 | 39.306 | 12 | +3 |
| agkv[absorb] | - | agkv[absorb] | 42.249 | 17 | 44.470 | 13 | +4 |
| tpsp[absorb] | - | tpsp[absorb] | 25.683 | 12 | 45.980 | 14 | -2 |
| agkv[absorb] | precomputed=where read | outside | 46.630 | 18 | 48.850 | 15 | +3 |
| agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 19 | 49.090 | 16 | +3 |
| mercury[absorb] | - | outside | 39.383 | 16 | 49.720 | 17 | -1 |
| tpsp[absorb] | precomputed=heads-sharded | outside | 30.348 | 13 | 50.644 | 18 | -5 |
| tpsp[absorb] | precomputed=where read | outside | 30.348 | 14 | 50.644 | 19 | -5 |
| ring[absorb] | - | ring[absorb] | 56.368 | 20 | 61.179 | 20 | +0 |

priced in one variant only: agkv {"zigzag": true}; agkv[absorb] {"zigzag": true}; aglatent {"zigzag": true}; ring {"zigzag": true}; ring[absorb] {"zigzag": true}

## 9. CP3: the MILP (S3) on C2, flat mesh of 8

Plan S3 (including the user's review points).  Worktree `AutoKernel/ir-c-search`, branch `prototype/ir-c-search`, HEAD
760d195 + the uncommitted files below.  Python and Gurobi 13.0.3 only on pro6000 (`~/aksolve/ir-c-search/cp3/source`,
rsync of the worktree without .git; README §5 environment line; the WLS license is `~/gurobi.lic`, which gurobipy
reads by default), Gurobi at most 8 threads (4 in the tests), no GPU.  **Every time is a model value** (h100x8 library
tables and models), for ranking plans.

### 9.1 Outcome

1. **The exact encoding is far too large; the search over the generated space was not run (stop rule).**  On the
   skeleton subspace alone (no local digit, no zigzag: 30,754 of the 1,469,162 digit tuples) the exact interface classes
   give 141,251,440 (producer class, need class) pairs; pricing them takes ~4.89e6 CPU-s (~57 CPU-days) at the sampled
   per-class pair times (median 0.026 s; §9.5).  Options for the main session in §9.7; nothing was approximated.
2. **The encoding is exact on the evaluation programs.**  T3: 32 / 32 tests pass (§9.4): with x fixed to each of the
   25 evaluation programs of CP2 (4 of them again with the fusion a search-mode MILP chooses, 21 fused edges), every
   op's compute per device, the fusion savings per device, every class's transfer and fold seconds per (engine, device)
   and every device's compute-stream / copy-engine sums equal S1's (rel 1e-7), except one class of cm_asynctp (S1
   groups three readers' same-step relays into one group: +63.5 us per device in the MILP); MILP <= S1 on all 32
   (ratio 0.576-1.000); every pipelined edge satisfies F_c >= F_p + last_c.  Random programs: compute, savings, bound
   and pipelining hold; their multi-reader classes are over-counted by the MILP (up to +297 us per device).
3. **Pipeline check on a restricted, stated space** (the union of the 25 evaluation programs' families: 177 options,
   1,193 pairs; not the CP3 search): pricing + build + solve in 22 s, MIP gap 0; pool 200 -> 28 signatures; S1 re-rank
   best 2.238 ms ("outside": zigzag AG-KV attention, Q projection looping over the query heads in 2 chunks, RMSNorm
   and both RoPE chains fused), T4 check on the small instance OK.  But the MILP objective is flat at the top: all 200
   pool solutions have the same objective (1.873 ms; 5,000 pool solutions span 1.8732-1.8749 ms with only 149 distinct
   option assignments), so ulysses with the same fusion (MILP 1.940 ms, S1 2.102 ms, T3) never enters the pool although
   S1 ranks it best.  §9.6.
4. **The MILP's fusion admits kernel groups S1 cannot schedule** on random programs (S1's in-order compute stream; a
   fused kernel queued at its producer's step waits for a later input of its consumer); the post-lowering check the
   plan specifies catches them (§9.8).

### 9.2 Code

| file | lines (code, no blank / comment / docstring) | role |
|---|---|---|
| `ir_c/price.py` | 291 (215) | options (exact interface keys, per device per slot block prices, dominance), pairs (mini plans emitted by lower.py, priced by S1), `Space` |
| `ir_c/milp.py` | 364 (301) | the Gurobi model (x, use / mat / avail, z, need, y, w, pipe, f, savings, S / F / T, resources), fixed-fusion mode, pool solution -> `Program` |
| `ir_c/search.py` | 266 (220) | `sizes` (exact encoding size, sampled pricing time), `run` (build, solve with pool, lower, dedupe, S1 re-rank, labels, T4) |
| `ir_c/test_search.py` | 178 (133) | T3 |
| `ir_c/results/search/cp3/evidence.py`, `pool_depth.py` | 75 (54), 30 (24) | evidence scripts of §9.4 / §9.6 / §9.8 |
| `ir_c/lower.py` (edited) | +33 / -29 | `_Lowering.run`'s per-family body moved verbatim into `emit(op)`, so the pair mini plans (`price._Pair`, a subclass) emit with the same code; no behavior change: T3's S1 makespans of the CP2 programs equal the §8.1 table (e.g. ulysses 2.431, mercury 3.231, domino chunks=2 11.452 ms) and `test_ir_c.py` passes 91 / 91 (`results/search/cp3/test_ir_c.log`) |

### 9.3 Decisions that differ from the plan's wording (reasons)

1. **Option = a Family with kernel own** (digits incl. local digits and zigzag, routes, merge rule), not a digit tuple
   with the route on the pair.  A merge rule must be one per output across all readers' pairs, a route one per (reader,
   input); with them in the option every pair price is linear in x.  Size: 17,910,643 families vs 1,469,162 digit tuples
   on C2 flat (§9.5) -- the pairs dominate either way.
2. **Interface classes are the exact instantiated footprints** (per slot per device the boxes written / fetched, with
   coverage, replica, merge rule, route, relay successors), not `count.interface`: that key omits zigzag, a digit's
   position in its dim's mixed radix and the extents of off-axis time digits, so it does not determine the moves.
   Consequence: block and zigzag variants have different interfaces and both stay (dominance prunes only identical
   footprints: 0 of 177 options on the experts space).
3. **Pair prices from mini plans**: the producer family (or the case input / a weight placement) and one reader's
   family (or the output contract) emitted by lower.py's own `emit`, every other input on every device, priced by
   `cost.price`.  Busy per (engine, device) = S1's realization and engine attribution; lag = how long after the
   producer tasks it depends on finish the reader's first task starts (min over devices); pipelinable = the reader
   starts before the producer's last task finishes.  A chain producer's own partial passing and folds do not depend on
   the reader: counted once per selected producer class (`Space.own`), not per pair.  Relay needs are per reader
   (lower.forward moves per reader; no sharing).
4. **pipe per (class, producer, reader)**, = the w of the pairs the mini plan shows pipelining (exact per pair), instead
   of one per aligned loop entry; forcing pipe = 1 when allowed loses nothing (the pipelined rows are implied by the
   non-pipelined one) and keeps equal-T copies out of the pool.  slot_p = the producer's shortest first task, slot_c =
   the reader's shortest last task over devices (the average is not a lower bound under the causal mask).
5. **w[t, c, i, j]** (the pair reader c sees) for the precedence rows; y (shared by readers with one need class)
   carries the transfer cost once.  Rows of an optional op are Gurobi indicators on its use (they vanish when unused).
6. **Fusion**: f maximal in search mode (savings only lower T; equal-T fusion variants would fill the pool); S1 saves
   (kernel size - 1) launches per kernel, so the launch saving runs over a spanning forest of the fused edges
   (continuous l <= f, sum of l inside every vertex set S of the candidate graph's 2-core <= |S| - 1).
7. **Times in microseconds**, as IR-0's milp.py (`US`): in seconds a launch (8.27e-7 s) is below Gurobi's 1e-6
   feasibility tolerance (a development run saved a launch on every cycle edge with l = 0).

### 9.4 T3 (`ir_c/test_search.py`, `results/search/cp3/tests.log`)

`python -P -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py`: **32 passed** in 4:17 (C2 full,
flat 8; the README §5 environment).  Per program: the space holds only its options (kernel own) and its weight
placements; the fixed-fusion MILP (T first, then the savings the fixed fusion allows) is compared with S1 on the lowered
plan.

| programs | asserted | result |
|---|---|---|
| 25 evaluation programs of CP2 (catalog families with knobs, Mercury, head-chunked Ulysses, cm_asynctp, ring + merged QKV, column split, split_kv; heads x AG-KV and TP x SP do not apply on flat 8) | compute per (op, device), savings per device, transfers per (class, engine, device), engine sums per device all == S1 (rel 1e-7); MILP <= S1; F_c >= F_p + last_c on pipelined edges | pass; excluded by rule: cm_asynctp's E_000010 (three relaying readers' same-step moves = one S1 group: MILP +63.5 us per device on the copy engines) |
| ulysses, zigzag ring, zigzag AG-KV, TP+SP again with the fusion a search-mode MILP chooses (21 edges: RMSNorm 9 ops, both RoPE chains 7 ops each) | the same, fused kernels schedulable | pass; MILP / S1 ms: 1.940 / 2.102, 3.063 / 3.257, 1.879 / 2.348, 3.133 / 3.422 |
| 3 random programs (`space.sample_program`, seeds 0-2, kernel own) | compute, savings, MILP <= S1, pipelined rows; transfers reported | pass; MILP over-counts multi-reader classes (seed 0: E_000010 +142 to +285 us, seed 1: +297 us, seed 2: +79 to +105 us per device; E_000012 / E_000014 / cos / sin smaller) |

MILP / S1 per program (the relaxation gap; every program in the log): ring, fsdp+ring, ring_merged_qkv 1.000; ulysses
0.908 (2.208 / 2.431 ms); head-chunked Ulysses 0.966; Mercury 0.903; zigzag AG-KV 0.853; TP+SP 0.922; domino
0.737-0.791; cm_asynctp 0.576; random 0.725-0.783.  Where the gap comes from: the critical path sees one edge at a time,
the resource rows see the busy sums, neither sees the copy engine serializing Q, K and V's all-to-alls in front of the
attention (ulysses: S1 wait_comm 0.244 ms) or a device waiting for a partner (Mercury: wait_devices 1.296 ms).

Where the pairwise model is not exact (all found by T3; evidence `results/search/cp3/evidence_groups.log`):
- readers of one class with different need classes: lower.py lets a later reader reuse what an earlier one fetched
  (Builder.fetch checks presence); the MILP prices each need class in full (the plan's IR-0 need / satisfy shares
  identical needs only);
- S1 groups the moves of one class by plan step: several readers' same-step moves become one group (cm_asynctp: 7
  rotations of 274.44 us vs 3 x 7 of 94.50 us per device), and a relay forwards at its reader's per-device dataflow
  step, which the other edges of the full plan shift (random seed 0, E_000032: device 0 one step early splits a 4-move
  rotation of 27.03 us into a 1-move p2p and a 3-move all-gather of 26.20 us each).

### 9.5 The exact encoding's size on C2 flat 8 (`search.py sizes`, `results/search/cp3/sizes_C2_8.{json,log}`)

| quantity | value | how |
|---|---|---|
| ops (G' over the whole e-graph) / skeletons / digit tuples (cores) | 34 / 30,754 / 1,469,162 | enumerated (= count.py, NOTES.md §11.4) |
| options = families with kernel own | 17,910,643 | per skeleton `space.multiplicity`, carry removed |
| options at skeleton level (x if local digits and zigzag were resolved at pricing) | 257,750 | same, skeletons only |
| need classes, skeleton level (exact keys, every route) | 76,626 | every skeleton instantiated, keys hashed |
| (producer class, need class) pairs, skeleton level | **141,251,440** (largest: attention output -> O projection 9,721 x 8,041 = 78.2e6) | product per class, weight placements and case inputs included |
| option pricing (all 17.9e6 families share 1.47e6 digit tuples' prices) | ~4,338 CPU-s | 20 sampled families per op x their op's tuple count |
| pair pricing, skeleton-level pairs only | ~4.89e6 CPU-s (~57 CPU-days) | 20 sampled pairs per class (median 0.026 s, 5-296 ms) x pairs |

The pairs of the full space are more (local digits and zigzag multiply the classes: x29 tuples per skeleton on
2-axis ops).  Dominance is no help: equal keys mean equal footprints, hence equal blocks (§9.3 item 2).  count.py's
skeleton-level estimate the plan quotes (37,261 variables, NOTES.md §11.4) is option B of §9.7: time summed out of y,
local digits and zigzag resolved at pricing; the exact encoding is about four orders of magnitude larger.

### 9.6 Pipeline check on the experts space (`search.py run C2 0 OUT experts 1800`; `results/search/cp3/C2_8_experts.{json,log}`, `_gurobi.log`)

Restricted on purpose (stated in the JSON and here): per op the families of the 25 evaluation programs (kernel own),
per weight their placements plus "where read".  It exercises build, solve, pool, dedupe, S1 re-rank and T4 on real
prices; it is not the CP3 search and its best plan is not a CP3 result.

| item | value |
|---|---|
| options before / after dominance | 177 / 177 |
| pairs; x / need / y / w / f / pipe | 1,193; 177 / 223 / 1,193 / 508 / 27 / 36 |
| variables (binary) / rows + indicators | 2,948 (299) / 4,447 + 118 |
| pricing (options + pairs) / build / solve | 18.3 s / 0.4 s / 3.1 s (8 threads) |
| status / objective / bound / gap | optimal / 1.873 ms / 1.873 ms / 0.00% |
| pool / distinct signatures | 200 / 28 (all 200 at the optimum) |
| chosen plan (best S1 of the 20) | 2.238 ms, "outside" (einsum9 loops over the query heads; otherwise zigzag AG-KV), weights 0.078 GiB, peak 0.33 GiB per device |
| T4 (chosen program on the small instance, common.check) | ok: V1-V4 clean, error 2.1e-16 (367 tasks, 120 moves, 87 kernels) |

Top 20 after dedupe, re-ranked by S1 (ms; MILP 1.873 for all; compute / merge / NCCL / CE / wait comm / wait devices
on the critical device):

| S1 rank | MILP ms | S1 ms | MILP / S1 | label | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights GiB | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.873 | 2.238 | 0.837 | outside | 1.872 | 0.000 | 0.000 | 0.434 | 0.259 | 0.106 | 11 | 0.078 | 0.33 |
| 2 | 1.873 | 2.238 | 0.837 | outside | 1.872 | 0.000 | 0.000 | 0.526 | 0.259 | 0.106 | 11 | 0.064 | 0.32 |
| 3 | 1.873 | 2.238 | 0.837 | outside | 1.872 | 0.000 | 0.000 | 0.480 | 0.259 | 0.106 | 11 | 0.071 | 0.32 |
| 4 | 1.873 | 2.238 | 0.837 | outside | 1.872 | 0.000 | 0.000 | 0.480 | 0.259 | 0.106 | 11 | 0.071 | 0.32 |
| 5 | 1.873 | 2.251 | 0.832 | outside | 1.872 | 0.000 | 0.000 | 0.584 | 0.244 | 0.134 | 10 | 0.071 | 0.32 |
| 6 | 1.873 | 2.251 | 0.832 | outside | 1.872 | 0.000 | 0.000 | 0.630 | 0.244 | 0.134 | 10 | 0.064 | 0.32 |
| 7 | 1.873 | 2.251 | 0.832 | outside | 1.872 | 0.000 | 0.000 | 0.584 | 0.244 | 0.134 | 10 | 0.071 | 0.32 |
| 8 | 1.873 | 2.251 | 0.832 | outside | 1.872 | 0.000 | 0.000 | 0.643 | 0.244 | 0.134 | 10 | 0.051 | 0.33 |
| 9 | 1.873 | 2.282 | 0.821 | agkv | 1.872 | 0.000 | 0.000 | 0.538 | 0.288 | 0.122 | 10 | 0.078 | 0.32 |
| 10 | 1.873 | 2.284 | 0.820 | outside | 1.872 | 0.000 | 0.000 | 0.689 | 0.290 | 0.122 | 10 | 0.044 | 0.32 |
| 11 | 1.873 | 2.284 | 0.820 | outside | 1.872 | 0.000 | 0.000 | 0.689 | 0.290 | 0.122 | 10 | 0.044 | 0.32 |
| 12 | 1.873 | 2.330 | 0.804 | outside | 1.872 | 0.000 | 0.000 | 0.735 | 0.336 | 0.122 | 10 | 0.037 | 0.32 |
| 13 | 1.873 | 2.406 | 0.779 | outside | 1.872 | 0.000 | 0.000 | 0.657 | 0.429 | 0.104 | 10 | 0.051 | 0.30 |
| 14 | 1.873 | 2.406 | 0.779 | outside | 1.872 | 0.000 | 0.000 | 0.703 | 0.429 | 0.104 | 10 | 0.044 | 0.30 |
| 15 | 1.873 | 2.406 | 0.779 | outside | 1.872 | 0.000 | 0.000 | 0.749 | 0.429 | 0.104 | 10 | 0.037 | 0.29 |
| 16 | 1.873 | 2.406 | 0.779 | outside | 1.872 | 0.000 | 0.000 | 0.703 | 0.429 | 0.104 | 10 | 0.044 | 0.29 |
| 17 | 1.873 | 2.408 | 0.778 | outside | 1.872 | 0.000 | 0.000 | 0.762 | 0.431 | 0.104 | 10 | 0.023 | 0.30 |
| 18 | 1.873 | 2.454 | 0.763 | outside | 1.872 | 0.000 | 0.000 | 0.808 | 0.477 | 0.104 | 10 | 0.017 | 0.30 |
| 19 | 1.873 | 2.454 | 0.763 | outside | 1.872 | 0.000 | 0.000 | 0.808 | 0.477 | 0.104 | 10 | 0.017 | 0.29 |
| 20 | 1.873 | 2.500 | 0.749 | outside | 1.872 | 0.000 | 0.000 | 0.854 | 0.523 | 0.104 | 10 | 0.010 | 0.29 |

Flat objective: `pool_depth.py` (`results/search/cp3/pool_depth.log`) asks for 5,000 pool solutions: they span
1.8732-1.8749 ms (2,894 at the optimum), with only 149 distinct option assignments (the rest differ in weight
placements and other choices off the critical path), and none has the Ulysses attention.  So the pool of 200 cannot
reach ulysses + fusion (MILP 1.940 ms, S1 2.102 ms: the best S1 value of this CP, from T3), and the S1 re-rank only
orders plans the relaxation already ties.

Comparison with CP2 (C2 flat 8, §8.1; no fusion there): best expert head-chunked Ulysses 2.351 ms (outside), ulysses
2.431 ms.  With the RMSNorm / RoPE fusion the MILP adds (21 fused edges; 315.5 us of compute-stream time saved per
device), ulysses reaches 2.102 ms (T3) and the experts-space pick 2.238 ms: both below CP2's best.  split_kv (17.625 ms
in CP2) is a decode program priced on prefill (its families are among the experts-space options; none is chosen).

### 9.7 Options for the main session (nothing approximated here)

| option | what changes | size on C2 flat 8 | known cost |
|---|---|---|---|
| A. local digits resolved at pricing (the plan's example) | x per skeleton x zigzag (best local by compute) | x 257,750; pairs still 1.41e8 (the slot structure, not local digits, makes the pairs) | not enough alone |
| B. skeleton-level encoding of NOTES.md §6.1 | A + y per spatial layout pair (time summed out) + pipe per loop entry | 37,261 variables (count.py); 5,956 layout pairs x ~0.03 s (~3 min) | a pair's per-slot fetch structure and the zigzag / radix detail priced by a representative; T3's equality then holds only for untimed families |
| C. exact pairs priced lazily (column generation) | the MILP over a growing option set, new options from local moves of the incumbent (one digit / route / zigzag), their pairs priced exactly | starts at the experts space (177 options, 1,193 pairs, 22 s) | heuristic neighbourhood: the space reached is what the moves reach |
| D. pool diversity (independent of A-C) | a secondary objective (e.g. total transfer time) or no-good cuts on x, so equal-T placement variants do not fill the pool | - | §9.6: 5,000 pool solutions without the Ulysses attention |
| E. a tighter relaxation (independent) | copy-engine / compute-stream order on the critical path (e.g. per-device S / F with the busy of the edges in front of a reader) | +8x time variables | §9.4: the gap is mostly the serialized all-to-alls and partner waits |

### 9.8 Fusion and S1's kernel cycles (`results/search/cp3/evidence_cycles.log`)

The MILP's fusion rows (fusable pairs only, convexity along other paths) keep the op graph acyclic, but S1 runs a
device's launches in order of (step, plan position) and a fused kernel takes its first task's step: when the consumer
of a fused edge also reads a class produced on the same device at a later step, the kernel waits for a launch queued
behind it.  Random programs (seeds 0-5) with the fusion a search-mode MILP over their own options chooses: seed 0
(2 fused edges) is not schedulable ("the plan's launches wait for each other in a cycle (1114 unscheduled)"); seeds
1-5 (0-2 fused edges) schedule.  The catalog programs' fusions (RMSNorm, RoPE chains) schedule (T3).  The plan's
post-lowering check catches these (search.py reports such a plan as not schedulable); the MILP does not prevent them.

### 9.9 Reproduction, versions, not verified

Commands (pro6000, from `~/aksolve/ir-c-search/cp3/source`, README §5 environment; each log starts with date, host,
Python, gurobipy, HEAD, sha256 of price.py / milp.py / search.py / test_search.py / lower.py / cost.py and the command):
```
python -P -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py          # T3, ~4 min
python -P -m pytest -q -p no:cacheprovider proto/ir_study/ir_c/test_ir_c.py                # lower.py refactor, ~6 min
python -P proto/ir_study/ir_c/search.py sizes C2 0 OUT.json 20                             # §9.5, ~6 min, 1 thread
python -P proto/ir_study/ir_c/search.py run C2 0 OUT_DIR experts 1800                      # §9.6, ~1 min + lowering
python -P proto/ir_study/ir_c/results/search/cp3/evidence.py {groups|cycles}               # §9.4, §9.8
python -P proto/ir_study/ir_c/results/search/cp3/pool_depth.py                             # §9.6
```
`results/search/cp3/version.txt`: HEAD, `git status --short`, sha256 of every new or edited file.

Not verified: no GPU (model values only); the MILP over the generated space (not run, §9.1); the per-op S / F time
model's lower bound beyond the 32 tested programs (it holds on all of them; device skew or unaligned pipelines could
break it); C5 and the 2-D meshes (CP4); memory (no constraint, as planned; weights and peak reported per plan).
Development runs (scratch scripts, not kept) found the microsecond scaling (§9.3 item 7) and the chain attribution
(§9.3 item 3); their effects are in the final logs only through the fixed code.

## 10. CP3b: fusion fixed and in the baseline, the MILP with a serial compute stream (steps 1-2; step 3 not started)

The main session's CP3 follow-up (steps 1-3).  Worktree `AutoKernel/ir-c-search`, HEAD 5638584 + the uncommitted
changes below; pro6000 only (`~/aksolve/ir-c-search/cp3b/source`, README §5 environment, Gurobi 13.0.3, <= 8 threads,
no GPU).  **Every time is a model value** (h100x8 library tables and models).  Evidence: `results/search/cp3b/` (every
log starts with date, host, Python, gurobipy, HEAD and the sha256 of price / milp / search / test_search / lower /
experts.py, the two evidence scripts and cost.py, then the command; `version.txt`).

### 10.1 Outcome

1. **Step 1(a), fusion cycles: fixed.**  lower.py emits a fused group ("group:" kernels) as one unit, slot by slot:
   every member's external inputs fetched first, every member task of a (device, slot) placed no earlier than the last
   of them is present.  S1 orders a kernel by its first task's step, so before the fix a kernel placed at its producer's
   step could wait for a launch queued behind it (CP3 §9.8).  20 random programs x 2 fusion rules: no cycle
   (`fusion_cycles.log`; CP3: seed 0 cyclic).
2. **Step 1(b), the fused baseline.**  Every expert program with every fusable contraction-free edge fused (`milp.fuse`:
   the search-mode MILP's rule) on C2 / C5 x 3 meshes, causal and non-causal: §10.3.  Best C2 (all meshes):
   head-chunked Ulysses + fusion 1.999 ms (was 2.351), ulysses + fusion 2.102 (2.431); best C5: cm_asynctp + fusion
   10.356 ms (ulysses was best unfused, 11.069).
3. **Step 2, the serial compute stream: the 1.873 ms plateau is gone, but the stated acceptance test is not met --
   stopped before step 3.**  T3 still passes on all 32 programs (MILP <= S1 everywhere) and the relaxation is much
   tighter (ulysses 0.908 -> 0.963, ulysses + fusion 0.923 -> 0.978, zigzag AG-KV 0.853 -> 1.000, TP+SP 0.922 ->
   1.000, Mercury 0.903 -> 0.975).  In the 177-option sandbox the S1 re-rank's first plan is 1.999 ms (MILP / S1
   0.980): heads-split attention and O projection looping over the query heads in 2 chunks, all three chains fused --
   the same S1 time as the best fused baseline (head-chunked Ulysses + fusion).  Ulysses + fusion (S1 2.102) is NOT in
   the pool: the MILP ranks it (2.057) behind every pool plan (1.959-1.964) and S1 behind 17 of the 20 re-ranked plans
   (1.999-2.090 ms), so the criterion "ulysses + fusion in the top 5 after the re-rank" fails because better plans of
   the same head-parallel family exist in the sandbox, not because the relaxation hides it (details §10.4).  Pool
   diversity: the pool is still 200 solutions over 23 op-option assignments (§10.4); step 3 was not started.
4. **Fused random programs also pass the small-instance check** now that search.translate renames a program's classes
   and e-graph alternatives (they carry shape hashes): 19 of 20 seeds ok (error <= 5.8e-14); seed 13's digits do not
   divide the small sequence (C2: 256 into 4 x 8 x 4 x 4).

### 10.2 Code changes (git diff against 5638584)

| file | change |
|---|---|
| `ir_c/lower.py` | `run` emits units (`units()`: an op, or the members of one fused group, every unit after the units making its inputs); `emit(ops)` slot-interleaves a group: external fetches (`fetch`), the floor `inputs_ready`, every member task at max(floor, `earliest`); an unfused program emits exactly as before (`test_ir_c.py` 91 / 91; T3's unfused S1 values equal CP3's) |
| `ir_c/price.py` | `Pair`: per (producer device e, reader device d) dependences between the two families' first / last tasks in the mini plan, with the least gaps they force (longest chain of launch durations, `_longest` / `_lag`), and per device whether they interleave; replaces CP3's single lag and pipelinable flag; `Option.task`; `Space(..., blocks)` reuses a memo |
| `ir_c/milp.py` | per-device S / F; precedence rows per (edge, e, d) gated by the pairs they hold for; each device's compute stream in the lowering's op order with the NCCL / fold time of a consumer's inputs from its predecessor, relaxed to a capacity row where the pair interleaves; search objective T + 1e-4 x the chosen transfers' busy time; PoolIgnore on every variable but the op options and G'; `op_graph`, `grouped`, `fuse` (step 1(b)) |
| `ir_c/experts.py` | `run OUT VARIANT fused` (every program through `milp.fuse`; S1 failures recorded, not raised), a "fused edges" column, `compare` labels its two sides from the JSONs |
| `ir_c/search.py` | `translate` (a program's class / alternative names at the small size: classes and e-graph alternatives carry shape hashes; CP3's T4 passed only because its program had no routes), pool statistics (T range, distinct op-option assignments), T reported apart from the objective |
| `ir_c/test_search.py` | the four fused programs in addition to (not instead of) their unfused versions; the tail rows checked |
| `results/search/cp3b/fusion_cycles.py`, `pool_ties.py` | evidence scripts |

### 10.3 Step 1(b): the fused expert baseline (`experts_*_fused.log`, `cp2_fused/`, `cp2b_fused/`, `compare_*.log`)

| variant | case | mesh | best no fusion (CP2) | best with fusion | ulysses: no fusion -> fusion | Mercury: no fusion -> fusion |
|---|---|---|---|---|---|---|
| causal | C2 | 8 | head_chunked_ulysses 2.351 | head_chunked_ulysses 1.999 | 2.431 -> 2.102 | 3.231 -> 2.903 |
| causal | C2 | 2x4 | head_chunked_ulysses 2.351 | head_chunked_ulysses 1.999 | 2.431 -> 2.102 | 3.223 -> 2.895 |
| causal | C2 | 4x2 | head_chunked_ulysses 2.351 | head_chunked_ulysses 1.999 | 2.431 -> 2.102 | 3.231 -> 2.903 |
| causal | C5 | 8 | ulysses 11.069 | cm_asynctp 10.356 | 11.069 -> 10.705 | 15.169 -> 14.805 |
| causal | C5 | 2x4 | ulysses 11.069 | cm_asynctp 10.356 | 11.069 -> 10.705 | 15.092 -> 14.728 |
| causal | C5 | 4x2 | ulysses 11.069 | cm_asynctp 10.356 | 11.069 -> 10.705 | 15.169 -> 14.805 |
| non-causal | C2 | 8 | head_chunked_ulysses 3.582 | head_chunked_ulysses 3.231 | 3.662 -> 3.334 | 3.809 -> 3.481 |
| non-causal | C2 | 2x4 | head_chunked_ulysses 3.582 | head_chunked_ulysses 3.231 | 3.662 -> 3.334 | 3.825 -> 3.497 |
| non-causal | C2 | 4x2 | head_chunked_ulysses 3.582 | head_chunked_ulysses 3.231 | 3.662 -> 3.334 | 3.809 -> 3.481 |
| non-causal | C5 | 8 | ulysses 17.225 | cm_asynctp 16.512 | 17.225 -> 16.861 | 18.107 -> 17.743 |
| non-causal | C5 | 2x4 | ulysses 17.225 | cm_asynctp 16.512 | 17.225 -> 16.861 | 18.121 -> 17.758 |
| non-causal | C5 | 4x2 | ulysses 17.225 | cm_asynctp 16.512 | 17.225 -> 16.861 | 18.107 -> 17.743 |

The full per-program tables (fused) follow in §10.6; `compare_causal.log` / `compare_noncausal.log` give every
program's no-fusion vs fusion makespan and rank.  Fused edges per program: C2 21 (RMSNorm 9 ops, both RoPE chains 7
ops each), ring + merged QKV 27 (the merged projection's slices too); C5 42-46, ring + merged QKV 51.

### 10.4 Step 2: the serial compute stream

Model (milp.py docstring): S[o, d] / F[o, d] per device; per edge (t, p, c) and device pair (e, d) the rows
S[c, d] >= F[p, e] + lag (the reader's first task on d waits for the producer's last on e), S[c, d] >= S[p, e] +
first(p, e) + lag (it waits only for the producer's first task), F[c, d] >= F[p, e] + lag + last(c, d) (the reader's
last task waits for the producer's last: a relay's forwards, a ring's steps), each gated by the chosen pair; lags are
the longest chains of launch durations between the two tasks in the pair's mini plan (a time no schedule shortens).
Each device's compute stream in the lowering's op order: S[b, d] >= F[a, d] + the NCCL / fold time on d of b's inputs
from a, or, where the chosen pair interleaves a and b on d, F[b, d] >= S[a, d] + dur(a, d) + dur(b, d) + that time.

Three corrections found by T3 / the sandbox on the way (dev logs not kept; their effect is in the final logs):
(1) a reader's dependence on a collective comes through the other devices' producer tasks, so lags are per (e, d),
not per device (with per-device lags ulysses read 2.186 ms = its compute sum); (2) the tail row must carry the chain
of forwards (before it, the sandbox's first pick was a collective-matmul Q projection relaying E_000010 in 8 steps
of 94.5 us of copy engine against ~21 us of compute per step: MILP 1.947 / S1 2.474 ms, 0.787); (3) a fused op's
first / last task time less its fusion savings (the raw time made fused programs' MILP exceed S1: ulysses + fusion
2.298 > 2.102).

T3 (`tests.log`, 32 passed), MILP / S1 per program before (CP3, `results/search/cp3/tests.log`) and after:

| program | S1 ms | MILP ms CP3 | MILP / S1 CP3 | MILP ms now | MILP / S1 now |
|---|---|---|---|---|---|
| ulysses {} | 2.431 | 2.208 | 0.908 | 2.341 | 0.963 |
| ulysses {} fused | 2.102 | 1.940 | 0.923 | 2.057 | 0.978 |
| fsdp+ulysses {} | 2.444 | 2.208 | 0.903 | 2.341 | 0.958 |
| ring {} | 4.284 | 4.284 | 1.000 | 4.284 | 1.000 |
| ring {'zigzag': True} | 3.572 | 3.377 | 0.945 | 3.377 | 0.945 |
| ring {'zigzag': True} fused | 3.257 | 3.063 | 0.940 | 3.063 | 0.940 |
| fsdp+ring {} | 4.298 | 4.298 | 1.000 | 4.298 | 1.000 |
| fsdp+ring {'zigzag': True} | 3.572 | 3.391 | 0.949 | 3.391 | 0.949 |
| agkv {} | 3.448 | 3.264 | 0.947 | 3.448 | 1.000 |
| agkv {'zigzag': True} | 2.566 | 2.189 | 0.853 | 2.566 | 1.000 |
| agkv {'zigzag': True} fused | 2.348 | 1.879 | 0.800 | 2.252 | 0.959 |
| fsdp+agkv {} | 3.462 | 3.278 | 0.947 | 3.448 | 0.996 |
| fsdp+agkv {'zigzag': True} | 2.566 | 2.202 | 0.858 | 2.566 | 1.000 |
| passq {} | 4.174 | 3.725 | 0.892 | 3.960 | 0.949 |
| passq {'zigzag': True} | 3.639 | 3.236 | 0.889 | 3.431 | 0.943 |
| fsdp+passq {} | 4.187 | 3.739 | 0.893 | 3.960 | 0.946 |
| fsdp+passq {'zigzag': True} | 3.639 | 3.250 | 0.893 | 3.431 | 0.943 |
| tpsp {} | 3.691 | 3.401 | 0.922 | 3.691 | 1.000 |
| tpsp {} fused | 3.422 | 3.133 | 0.915 | 3.376 | 0.987 |
| asynctp {'chunks': 2} | 3.759 | 3.263 | 0.868 | 3.604 | 0.959 |
| asynctp {'chunks': 4} | 3.752 | 3.291 | 0.877 | 3.475 | 0.926 |
| domino {'chunks': 2} | 11.452 | 8.444 | 0.737 | 8.851 | 0.773 |
| domino {'chunks': 4} | 9.377 | 7.420 | 0.791 | 7.420 | 0.791 |
| mercury {} | 3.231 | 2.916 | 0.903 | 3.151 | 0.975 |
| head_chunked_ulysses {} | 2.351 | 2.270 | 0.966 | 2.316 | 0.985 |
| cm_asynctp {} | 4.917 | 2.833 | 0.576 | 2.968 | 0.604 |
| ring_merged_qkv {} | 4.349 | 4.349 | 1.000 | 4.349 | 1.000 |
| column_split {} | 3.691 | 3.401 | 0.922 | 3.691 | 1.000 |
| split_kv {} | 17.625 | 16.212 | 0.920 | 17.531 | 0.995 |
| random seed=0 | 18.992 | 13.760 | 0.725 | 13.748 | 0.724 |
| random seed=1 | 7.332 | 5.539 | 0.755 | 5.771 | 0.787 |
| random seed=2 | 9.029 | 7.071 | 0.783 | 7.985 | 0.884 |

Sandbox (`run_C2_8_experts.log`, `C2_8_experts.json`; the 177-option experts space of CP3 §9.6):

`C2 {'u': 8} space=experts: 177 options (177 after dominance), 1193 pairs, {'x': 177, 'need': 223, 'y': 1193, 'f': 27, 'w': 508, 'gates': 2481}, 5830 variables (2705 binary), 7291 rows + 6824 indicators; price 18.3 s, build 2.5 s, solve 245.2 s, status 2, T 1.959 ms, objective (T + EPS traffic) 1.959 ms, bound 1.959 ms, gap 0.00%; pool 200 (T 1.959-1.964 ms, 23 distinct op-option assignments) -> 63 signatures; T4 (small instance check) ok=True error={'E_000037_aa75ce0ac1': 2.2789706800673703e-16}`

| S1 rank | MILP ms | S1 ms | MILP / S1 | label | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights GiB | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.959 | 1.999 | 0.980 | outside | 1.900 | 0.059 | 0.000 | 0.420 | 0.039 | 0.000 | 13 | 0.078 | 0.27 |
| 2 | 1.959 | 1.999 | 0.980 | outside | 1.900 | 0.059 | 0.000 | 0.466 | 0.039 | 0.000 | 13 | 0.071 | 0.26 |
| 3 | 1.959 | 1.999 | 0.980 | outside | 1.900 | 0.059 | 0.000 | 0.512 | 0.039 | 0.000 | 13 | 0.064 | 0.25 |
| 4 | 1.959 | 1.999 | 0.980 | outside | 1.900 | 0.059 | 0.000 | 0.550 | 0.039 | 0.000 | 13 | 0.051 | 0.27 |
| 5 | 1.959 | 2.021 | 0.969 | outside | 1.900 | 0.059 | 0.000 | 0.446 | 0.062 | 0.000 | 14 | 0.078 | 0.27 |
| 6 | 1.959 | 2.021 | 0.969 | outside | 1.900 | 0.059 | 0.000 | 0.492 | 0.062 | 0.000 | 14 | 0.071 | 0.27 |
| 7 | 1.959 | 2.021 | 0.969 | outside | 1.900 | 0.059 | 0.000 | 0.538 | 0.062 | 0.000 | 14 | 0.064 | 0.26 |
| 8 | 1.959 | 2.024 | 0.967 | outside | 1.900 | 0.059 | 0.000 | 0.576 | 0.065 | 0.000 | 14 | 0.051 | 0.27 |
| 9 | 1.959 | 2.044 | 0.958 | outside | 1.900 | 0.059 | 0.000 | 0.596 | 0.085 | 0.000 | 13 | 0.044 | 0.26 |
| 10 | 1.960 | 2.052 | 0.955 | outside | 1.916 | 0.000 | 0.000 | 0.420 | 0.130 | 0.007 | 13 | 0.078 | 0.27 |
| 11 | 1.960 | 2.052 | 0.955 | outside | 1.916 | 0.000 | 0.000 | 0.466 | 0.130 | 0.007 | 13 | 0.071 | 0.27 |
| 12 | 1.960 | 2.052 | 0.955 | outside | 1.916 | 0.000 | 0.000 | 0.512 | 0.130 | 0.007 | 13 | 0.064 | 0.26 |
| 13 | 1.960 | 2.052 | 0.955 | outside | 1.916 | 0.000 | 0.000 | 0.524 | 0.130 | 0.007 | 13 | 0.051 | 0.27 |
| 14 | 1.960 | 2.066 | 0.949 | outside | 1.916 | 0.000 | 0.014 | 0.420 | 0.130 | 0.007 | 14 | 0.078 | 0.27 |
| 15 | 1.960 | 2.066 | 0.949 | outside | 1.916 | 0.000 | 0.014 | 0.466 | 0.130 | 0.007 | 14 | 0.071 | 0.27 |
| 16 | 1.959 | 2.070 | 0.946 | outside | 1.900 | 0.059 | 0.000 | 0.622 | 0.111 | 0.000 | 14 | 0.044 | 0.27 |
| 17 | 1.959 | 2.090 | 0.937 | outside | 1.900 | 0.059 | 0.000 | 0.642 | 0.131 | 0.000 | 13 | 0.037 | 0.25 |
| 18 | 1.959 | 2.103 | 0.931 | outside | 1.900 | 0.059 | 0.000 | 0.694 | 0.143 | 0.000 | 13 | 0.044 | 0.28 |
| 19 | 1.959 | 2.116 | 0.925 | outside | 1.900 | 0.059 | 0.000 | 0.668 | 0.157 | 0.000 | 14 | 0.037 | 0.26 |
| 20 | 1.959 | 2.168 | 0.903 | outside | 1.900 | 0.059 | 0.000 | 0.720 | 0.209 | 0.000 | 14 | 0.044 | 0.27 |

Pool diversity: the traffic term makes the MILP keep the placement with less traffic among equal T; PoolIgnore on
every variable but the op options and G' was meant to make pool solutions distinct in the op options.  It does not:
`pool_ties.log` (186 variables not ignored) shows pool solutions equal in every one of them -- Gurobi 13.0.3 keeps
them as separate pool entries -- and 200 entries hold 23 distinct op-option assignments (16 in
`pool_ties_without_ignore.log`, a development run where the attribute was not applied: indices read before update).
The 20 re-ranked plans are all head-parallel attention (Ulysses) variants -- attention with or without the
query-head loop, Q projection with or without it -- and differ otherwise in weight placements (k / v / o projection
weights started sharded): equal T in the MILP, 0 to 0.10 ms more in S1 for the first plan's op options (1.999 ->
2.044 / 2.090 / 2.103 ms), through copy-engine queueing.  The working alternative is no-good cuts on the op options
over repeated solves (one solve ~4 min here); not done, as the acceptance stop applies.

Why the stated test fails: ulysses + fusion (MILP 2.057, S1 2.102) is behind every pool plan in the MILP (pool T
1.959-1.964 ms) and behind 17 of the 20 re-ranked plans in S1 (1.999-2.090 ms); the S1 order differs from the MILP
order inside the pool's 5 us band (copy-engine queueing the MILP does not model).  Reaching ulysses + fusion would need
the pool to extend about 98 us above the optimum.

### 10.5 Not done / not verified

- Step 3 (the skeleton-level encoding over the full space): not started (acceptance stop).  Its x alone would be the
  257,750 skeleton-level families of §9.5 with this per-device-pair precedence, which costs 245 s to solve with 177
  options; a sampled estimate comes first if it is started.
- The lower-bound property is verified on the 32 T3 programs; the fixed stream order (case order) is S1's only when
  S1's steps follow it (interleaving by step between independent ops is not modelled).
- cm_asynctp (0.604) and domino (0.77-0.79) stay loose: copy-engine queueing and chunk interleaving across many ops.

### 10.6 Fused tables (`experts_causal_fused.log`, `experts_noncausal_fused.log`)

#### causal

##### C2 {'u': 8} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 1.999 | 1.890 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.102 | 1.872 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.161 | 1.872 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.348 | 1.872 | 0.000 | 0.000 | 0.425 | 0.317 | 0.158 | 10 | 21 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.407 | 1.872 | 0.000 | 0.014 | 0.727 | 0.362 | 0.158 | 11 | 21 | 0.010 | 0.31 |
| 6 | mercury | - | outside | 2.903 | 1.315 | 0.000 | 0.000 | 0.344 | 0.292 | 1.296 | 9 | 21 | 0.078 | 0.31 |
| 7 | agkv | - | agkv | 3.230 | 2.950 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.31 |
| 8 | ring | zigzag=True | ring | 3.257 | 2.563 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 23 | 21 | 0.078 | 0.33 |
| 9 | fsdp+agkv | - | fsdp+agkv | 3.288 | 2.950 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.27 |
| 10 | fsdp+ring | zigzag=True | fsdp+ring | 3.316 | 2.563 | 0.500 | 0.014 | 0.896 | 0.240 | 0.000 | 24 | 21 | 0.010 | 0.29 |
| 11 | passq | zigzag=True | passq | 3.324 | 2.580 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 18 | 21 | 0.078 | 0.47 |
| 12 | fsdp+passq | zigzag=True | fsdp+passq | 3.383 | 2.580 | 0.341 | 0.014 | 2.490 | 0.448 | 0.000 | 19 | 21 | 0.010 | 0.43 |
| 13 | tpsp | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 14 | column_split | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 15 | asynctp | chunks=4 | asynctp | 3.483 | 1.976 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 16 | asynctp | chunks=2 | asynctp | 3.490 | 1.999 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 17 | passq | - | passq | 3.859 | 3.096 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 16 | 21 | 0.078 | 0.39 |
| 18 | fsdp+passq | - | fsdp+passq | 3.917 | 3.096 | 0.049 | 0.014 | 1.149 | 0.231 | 0.528 | 17 | 21 | 0.010 | 0.35 |
| 19 | ring | - | ring | 3.969 | 3.470 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 20 | ring_merged_qkv | - | outside | 3.978 | 3.479 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 21 | fsdp+ring | - | fsdp+ring | 4.028 | 3.470 | 0.500 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 22 | cm_asynctp | - | outside | 4.648 | 1.992 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | domino | 7.929 | 2.574 | 0.000 | 0.000 | 1.482 | 2.099 | 3.256 | 39 | 21 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | domino | 9.898 | 2.496 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 19 | 21 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 16.066 | 3.741 | 0.341 | 0.000 | 3.524 | 8.421 | 3.563 | 10 | 21 | 0.010 | 2.51 |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |

##### C2 {'a': 2, 'b': 4} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 1.999 | 1.890 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.102 | 1.872 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.161 | 1.872 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.348 | 1.872 | 0.000 | 0.000 | 0.425 | 0.317 | 0.158 | 10 | 21 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.407 | 1.872 | 0.000 | 0.014 | 0.727 | 0.362 | 0.158 | 11 | 21 | 0.010 | 0.31 |
| 6 | usp | head_dim=b | usp | 2.845 | 2.613 | 0.071 | 0.000 | 0.267 | 0.161 | 0.000 | 11 | 21 | 0.078 | 0.24 |
| 7 | mercury | - | outside | 2.895 | 1.355 | 0.026 | 0.000 | 0.459 | 0.301 | 1.214 | 11 | 21 | 0.078 | 0.26 |
| 8 | fsdp+usp | head_dim=b | fsdp+usp | 2.903 | 2.613 | 0.071 | 0.014 | 0.569 | 0.205 | 0.000 | 12 | 21 | 0.010 | 0.24 |
| 9 | usp | head_dim=a | usp | 3.103 | 2.798 | 0.214 | 0.000 | 0.293 | 0.090 | 0.000 | 15 | 21 | 0.078 | 0.31 |
| 10 | heads_x_agkv | - | outside | 3.113 | 2.180 | 0.000 | 0.000 | 0.374 | 0.287 | 0.646 | 10 | 21 | 0.078 | 0.26 |
| 11 | fsdp+usp | head_dim=a | fsdp+usp | 3.161 | 2.798 | 0.214 | 0.014 | 0.594 | 0.135 | 0.000 | 16 | 21 | 0.010 | 0.27 |
| 12 | agkv | - | agkv | 3.230 | 2.950 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.31 |
| 13 | ring | zigzag=True | ring | 3.257 | 2.563 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 23 | 21 | 0.078 | 0.33 |
| 14 | fsdp+agkv | - | fsdp+agkv | 3.288 | 2.950 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.27 |
| 15 | tp_x_sp | - | outside | 3.302 | 2.173 | 0.059 | 0.000 | 0.506 | 0.427 | 0.642 | 11 | 21 | 0.039 | 0.23 |
| 16 | fsdp+ring | zigzag=True | fsdp+ring | 3.316 | 2.563 | 0.500 | 0.014 | 0.896 | 0.240 | 0.000 | 24 | 21 | 0.010 | 0.29 |
| 17 | passq | zigzag=True | passq | 3.324 | 2.580 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 18 | 21 | 0.078 | 0.47 |
| 18 | fsdp+passq | zigzag=True | fsdp+passq | 3.383 | 2.580 | 0.341 | 0.014 | 2.490 | 0.448 | 0.000 | 19 | 21 | 0.010 | 0.43 |
| 19 | tpsp | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 20 | column_split | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 21 | asynctp | chunks=4 | asynctp | 3.483 | 1.976 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 22 | asynctp | chunks=2 | asynctp | 3.490 | 1.999 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 23 | passq | - | passq | 3.859 | 3.096 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 16 | 21 | 0.078 | 0.39 |
| 24 | fsdp+passq | - | fsdp+passq | 3.917 | 3.096 | 0.049 | 0.014 | 1.149 | 0.231 | 0.528 | 17 | 21 | 0.010 | 0.35 |
| 25 | ring | - | ring | 3.969 | 3.470 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 26 | ring_merged_qkv | - | outside | 3.978 | 3.479 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 27 | fsdp+ring | - | fsdp+ring | 4.028 | 3.470 | 0.500 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 28 | cm_asynctp | - | outside | 4.648 | 1.992 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 29 | domino | chunks=4 | domino | 7.929 | 2.574 | 0.000 | 0.000 | 1.482 | 2.099 | 3.256 | 39 | 21 | 0.010 | 1.52 |
| 30 | domino | chunks=2 | domino | 9.898 | 2.496 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 19 | 21 | 0.010 | 2.39 |
| 31 | split_kv | - | outside | 14.296 | 2.996 | 0.146 | 0.000 | 2.368 | 7.282 | 3.871 | 10 | 21 | 0.010 | 2.51 |

##### C2 {'a': 4, 'b': 2} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 1.999 | 1.890 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 2.102 | 1.872 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | fsdp+ulysses | - | fsdp+ulysses | 2.161 | 1.872 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 4 | agkv | zigzag=True | agkv | 2.348 | 1.872 | 0.000 | 0.000 | 0.425 | 0.317 | 0.158 | 10 | 21 | 0.078 | 0.35 |
| 5 | fsdp+agkv | zigzag=True | fsdp+agkv | 2.407 | 1.872 | 0.000 | 0.014 | 0.727 | 0.362 | 0.158 | 11 | 21 | 0.010 | 0.31 |
| 6 | usp | head_dim=a | usp | 2.636 | 2.404 | 0.071 | 0.000 | 0.267 | 0.161 | 0.000 | 11 | 21 | 0.078 | 0.24 |
| 7 | fsdp+usp | head_dim=a | fsdp+usp | 2.694 | 2.404 | 0.071 | 0.014 | 0.569 | 0.205 | 0.000 | 12 | 21 | 0.010 | 0.24 |
| 8 | heads_x_agkv | - | outside | 2.742 | 1.256 | 0.000 | 0.000 | 0.284 | 0.222 | 1.263 | 10 | 21 | 0.078 | 0.26 |
| 9 | mercury | - | outside | 2.903 | 1.315 | 0.000 | 0.000 | 0.344 | 0.292 | 1.296 | 9 | 21 | 0.078 | 0.31 |
| 10 | agkv | - | agkv | 3.230 | 2.950 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.31 |
| 11 | ring | zigzag=True | ring | 3.257 | 2.563 | 0.500 | 0.000 | 0.594 | 0.195 | 0.000 | 23 | 21 | 0.078 | 0.33 |
| 12 | fsdp+agkv | - | fsdp+agkv | 3.288 | 2.950 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.27 |
| 13 | fsdp+ring | zigzag=True | fsdp+ring | 3.316 | 2.563 | 0.500 | 0.014 | 0.896 | 0.240 | 0.000 | 24 | 21 | 0.010 | 0.29 |
| 14 | passq | zigzag=True | passq | 3.324 | 2.580 | 0.341 | 0.000 | 2.188 | 0.403 | 0.000 | 18 | 21 | 0.078 | 0.47 |
| 15 | usp | head_dim=b | usp | 3.357 | 3.052 | 0.214 | 0.000 | 0.293 | 0.090 | 0.000 | 15 | 21 | 0.078 | 0.31 |
| 16 | fsdp+passq | zigzag=True | fsdp+passq | 3.383 | 2.580 | 0.341 | 0.014 | 2.490 | 0.448 | 0.000 | 19 | 21 | 0.010 | 0.43 |
| 17 | fsdp+usp | head_dim=b | fsdp+usp | 3.415 | 3.052 | 0.214 | 0.014 | 0.594 | 0.135 | 0.000 | 16 | 21 | 0.010 | 0.27 |
| 18 | tpsp | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 19 | column_split | - | tpsp | 3.422 | 1.997 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 20 | tp_x_sp | - | outside | 3.481 | 1.288 | 0.178 | 0.000 | 0.802 | 0.756 | 1.258 | 11 | 21 | 0.020 | 0.33 |
| 21 | asynctp | chunks=4 | asynctp | 3.483 | 1.976 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 22 | asynctp | chunks=2 | asynctp | 3.490 | 1.999 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 23 | passq | - | passq | 3.859 | 3.096 | 0.049 | 0.000 | 0.848 | 0.186 | 0.528 | 16 | 21 | 0.078 | 0.39 |
| 24 | fsdp+passq | - | fsdp+passq | 3.917 | 3.096 | 0.049 | 0.014 | 1.149 | 0.231 | 0.528 | 17 | 21 | 0.010 | 0.35 |
| 25 | ring | - | ring | 3.969 | 3.470 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 26 | ring_merged_qkv | - | outside | 3.978 | 3.479 | 0.500 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 27 | fsdp+ring | - | fsdp+ring | 4.028 | 3.470 | 0.500 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 28 | cm_asynctp | - | outside | 4.648 | 1.992 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 29 | domino | chunks=4 | domino | 7.929 | 2.574 | 0.000 | 0.000 | 1.482 | 2.099 | 3.256 | 39 | 21 | 0.010 | 1.52 |
| 30 | domino | chunks=2 | domino | 9.898 | 2.496 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 19 | 21 | 0.010 | 2.39 |
| 31 | split_kv | - | outside | 13.159 | 1.908 | 0.049 | 0.000 | 1.785 | 6.711 | 4.490 | 10 | 21 | 0.010 | 2.51 |

##### C5 {'u': 8} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 10.356 | 8.983 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 10.631 | 9.088 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 10.705 | 9.027 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | column_split | - | outside | 12.013 | 9.383 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 12.772 | 12.442 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 16 | 45 | 0.349 | 4.78 |
| 6 | ring | zigzag=True | ring | 13.818 | 11.547 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 28 | 46 | 0.349 | 1.77 |
| 7 | mercury | - | outside | 14.805 | 6.180 | 0.000 | 0.000 | 2.042 | 2.042 | 6.583 | 14 | 46 | 0.349 | 1.64 |
| 8 | agkv | zigzag=True | agkv | 15.708 | 9.027 | 0.000 | 0.000 | 3.550 | 3.530 | 3.150 | 15 | 46 | 0.349 | 3.31 |
| 9 | aglatent | - | aglatent | 17.827 | 17.827 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 10 | ring | - | ring | 18.256 | 16.315 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 11 | ring_merged_qkv | - | outside | 18.257 | 16.316 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 12 | agkv | - | agkv | 20.764 | 14.414 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 13 | agkv[absorb] | zigzag=True | agkv[absorb] | 23.751 | 23.461 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 18 | 42 | 0.349 | 2.07 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 25.015 | 23.472 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 15 | tpsp[absorb] | precomputed=where read | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 16 | tpsp[absorb] | precomputed=heads-sharded | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 17 | ring[absorb] | zigzag=True | ring[absorb] | 37.875 | 23.471 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 31 | 42 | 0.349 | 3.05 |
| 18 | mercury[absorb] | - | outside | 38.864 | 13.128 | 0.000 | 0.000 | 4.401 | 4.340 | 21.397 | 17 | 42 | 0.349 | 3.42 |
| 19 | agkv[absorb] | - | agkv[absorb] | 41.539 | 41.539 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 2.02 |
| 20 | agkv[absorb] | precomputed=where read | outside | 45.919 | 45.919 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.81 |
| 21 | split_kv | - | outside | 46.761 | 17.128 | 1.311 | 0.000 | 12.252 | 21.021 | 7.301 | 15 | 46 | 0.068 | 4.44 |
| 22 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 45.919 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.65 |
| 23 | ring[absorb] | - | ring[absorb] | 55.658 | 41.544 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

##### C5 {'a': 2, 'b': 4} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 10.356 | 8.983 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 10.631 | 9.088 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 10.705 | 9.027 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | column_split | - | outside | 12.013 | 9.383 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 12.772 | 12.442 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 16 | 45 | 0.349 | 4.78 |
| 6 | ring | zigzag=True | ring | 13.818 | 11.547 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 28 | 46 | 0.349 | 1.77 |
| 7 | mercury | - | outside | 14.728 | 6.305 | 0.095 | 0.000 | 2.645 | 2.275 | 6.053 | 16 | 46 | 0.349 | 1.56 |
| 8 | agkv | zigzag=True | agkv | 15.708 | 9.027 | 0.000 | 0.000 | 3.550 | 3.530 | 3.150 | 15 | 46 | 0.349 | 3.31 |
| 9 | tp_x_sp | - | outside | 16.712 | 10.570 | 0.102 | 0.000 | 2.273 | 2.055 | 3.985 | 17 | 45 | 0.188 | 1.87 |
| 10 | heads_x_agkv | - | outside | 17.760 | 10.567 | 0.000 | 0.000 | 3.658 | 3.658 | 3.535 | 15 | 46 | 0.349 | 2.22 |
| 11 | aglatent | - | aglatent | 17.827 | 17.827 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 12 | ring | - | ring | 18.256 | 16.315 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 13 | ring_merged_qkv | - | outside | 18.257 | 16.316 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 14 | agkv | - | agkv | 20.764 | 14.414 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 15 | agkv[absorb] | zigzag=True | agkv[absorb] | 23.751 | 23.461 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 18 | 42 | 0.349 | 2.07 |
| 16 | tpsp[absorb] | - | tpsp[absorb] | 25.015 | 23.472 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 17 | tpsp[absorb] | precomputed=where read | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 18 | tpsp[absorb] | precomputed=heads-sharded | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 19 | ring[absorb] | zigzag=True | ring[absorb] | 37.875 | 23.471 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 31 | 42 | 0.349 | 3.05 |
| 20 | mercury[absorb] | - | outside | 38.503 | 13.129 | 0.367 | 0.000 | 5.871 | 5.788 | 19.218 | 19 | 42 | 0.349 | 2.70 |
| 21 | split_kv | - | outside | 38.796 | 13.677 | 0.562 | 0.000 | 6.997 | 15.766 | 8.792 | 15 | 46 | 0.068 | 4.44 |
| 22 | agkv[absorb] | - | agkv[absorb] | 41.539 | 41.539 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 2.02 |
| 23 | agkv[absorb] | precomputed=where read | outside | 45.919 | 45.919 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.81 |
| 24 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 45.919 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.65 |
| 25 | ring[absorb] | - | ring[absorb] | 55.658 | 41.544 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

##### C5 {'a': 4, 'b': 2} (causal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 10.356 | 8.983 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 10.631 | 9.088 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 10.705 | 9.027 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | column_split | - | outside | 12.013 | 9.383 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 5 | aglatent | zigzag=True | aglatent | 12.772 | 12.442 | 0.000 | 0.000 | 0.491 | 0.330 | 0.000 | 16 | 45 | 0.349 | 4.78 |
| 6 | ring | zigzag=True | ring | 13.818 | 11.547 | 1.941 | 0.000 | 6.710 | 0.330 | 0.000 | 28 | 46 | 0.349 | 1.77 |
| 7 | tp_x_sp | - | outside | 14.078 | 6.059 | 0.306 | 0.000 | 0.918 | 0.816 | 6.897 | 17 | 45 | 0.108 | 1.16 |
| 8 | heads_x_agkv | - | outside | 14.661 | 5.948 | 0.000 | 0.000 | 1.859 | 1.859 | 6.854 | 15 | 46 | 0.349 | 1.72 |
| 9 | mercury | - | outside | 14.805 | 6.180 | 0.000 | 0.000 | 2.042 | 2.042 | 6.583 | 14 | 46 | 0.349 | 1.64 |
| 10 | agkv | zigzag=True | agkv | 15.708 | 9.027 | 0.000 | 0.000 | 3.550 | 3.530 | 3.150 | 15 | 46 | 0.349 | 3.31 |
| 11 | aglatent | - | aglatent | 17.827 | 17.827 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 12 | ring | - | ring | 18.256 | 16.315 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 13 | ring_merged_qkv | - | outside | 18.257 | 16.316 | 1.941 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 14 | agkv | - | agkv | 20.764 | 14.414 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 15 | agkv[absorb] | zigzag=True | agkv[absorb] | 23.751 | 23.461 | 0.000 | 0.000 | 0.485 | 0.291 | 0.000 | 18 | 42 | 0.349 | 2.07 |
| 16 | tpsp[absorb] | - | tpsp[absorb] | 25.015 | 23.472 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 17 | tpsp[absorb] | precomputed=where read | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 18 | tpsp[absorb] | precomputed=heads-sharded | outside | 29.680 | 28.136 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 19 | split_kv | - | outside | 33.639 | 8.510 | 0.187 | 0.000 | 4.204 | 12.973 | 11.970 | 15 | 46 | 0.068 | 4.44 |
| 20 | ring[absorb] | zigzag=True | ring[absorb] | 37.875 | 23.471 | 14.114 | 0.000 | 0.503 | 0.291 | 0.000 | 31 | 42 | 0.349 | 3.05 |
| 21 | mercury[absorb] | - | outside | 38.864 | 13.128 | 0.000 | 0.000 | 4.401 | 4.340 | 21.397 | 17 | 42 | 0.349 | 3.42 |
| 22 | agkv[absorb] | - | agkv[absorb] | 41.539 | 41.539 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 2.02 |
| 23 | agkv[absorb] | precomputed=where read | outside | 45.919 | 45.919 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.81 |
| 24 | agkv[absorb] | precomputed=heads-sharded | outside | 46.870 | 45.919 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.65 |
| 25 | ring[absorb] | - | ring[absorb] | 55.658 | 41.544 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

#### non-causal

##### C2 {'u': 8} (noncausal, fused; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.231 | 3.122 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 3.334 | 3.103 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | agkv | - | agkv | 3.383 | 3.103 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.30 |
| 4 | fsdp+ulysses | - | fsdp+ulysses | 3.392 | 3.103 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 5 | fsdp+agkv | - | fsdp+agkv | 3.441 | 3.103 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.26 |
| 6 | mercury | - | outside | 3.481 | 3.131 | 0.049 | 0.000 | 0.532 | 0.292 | 0.009 | 11 | 21 | 0.078 | 0.28 |
| 7 | passq | - | passq | 3.643 | 3.302 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 18 | 21 | 0.078 | 0.44 |
| 8 | fsdp+passq | - | fsdp+passq | 3.702 | 3.302 | 0.341 | 0.014 | 2.274 | 0.045 | 0.000 | 19 | 21 | 0.010 | 0.40 |
| 9 | ring | - | ring | 4.227 | 3.302 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 10 | ring_merged_qkv | - | outside | 4.236 | 3.311 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 11 | fsdp+ring | - | fsdp+ring | 4.285 | 3.302 | 0.925 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 12 | tpsp | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 13 | column_split | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 14 | asynctp | chunks=4 | asynctp | 4.715 | 3.208 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 15 | asynctp | chunks=2 | asynctp | 4.721 | 3.230 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 16 | cm_asynctp | - | outside | 5.879 | 3.224 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 17 | domino | chunks=4 | outside | 8.852 | 3.803 | 0.000 | 0.000 | 1.482 | 1.836 | 3.213 | 36 | 21 | 0.010 | 1.52 |
| 18 | domino | chunks=2 | outside | 11.129 | 3.726 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 18 | 21 | 0.010 | 2.39 |
| 19 | split_kv | - | outside | 15.756 | 3.796 | 0.341 | 0.000 | 3.524 | 8.421 | 3.198 | 10 | 21 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |

##### C2 {'a': 2, 'b': 4} (noncausal, fused; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.231 | 3.122 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 3.334 | 3.103 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | agkv | - | agkv | 3.383 | 3.103 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.30 |
| 4 | fsdp+ulysses | - | fsdp+ulysses | 3.392 | 3.103 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 5 | heads_x_agkv | - | outside | 3.420 | 3.103 | 0.000 | 0.000 | 0.404 | 0.317 | 0.000 | 9 | 21 | 0.078 | 0.26 |
| 6 | usp | head_dim=b | usp | 3.424 | 3.131 | 0.132 | 0.000 | 0.267 | 0.161 | 0.000 | 11 | 21 | 0.078 | 0.24 |
| 7 | fsdp+agkv | - | fsdp+agkv | 3.441 | 3.103 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.26 |
| 8 | fsdp+usp | head_dim=b | fsdp+usp | 3.483 | 3.131 | 0.132 | 0.014 | 0.569 | 0.205 | 0.000 | 12 | 21 | 0.010 | 0.24 |
| 9 | mercury | - | outside | 3.497 | 3.144 | 0.051 | 0.000 | 0.536 | 0.292 | 0.009 | 14 | 21 | 0.078 | 0.26 |
| 10 | tp_x_sp | - | outside | 3.609 | 3.096 | 0.059 | 0.000 | 0.558 | 0.453 | 0.000 | 10 | 21 | 0.039 | 0.22 |
| 11 | passq | - | passq | 3.643 | 3.302 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 18 | 21 | 0.078 | 0.44 |
| 12 | usp | head_dim=a | usp | 3.675 | 3.188 | 0.396 | 0.000 | 0.293 | 0.090 | 0.000 | 15 | 21 | 0.078 | 0.31 |
| 13 | fsdp+passq | - | fsdp+passq | 3.702 | 3.302 | 0.341 | 0.014 | 2.274 | 0.045 | 0.000 | 19 | 21 | 0.010 | 0.40 |
| 14 | fsdp+usp | head_dim=a | fsdp+usp | 3.733 | 3.188 | 0.396 | 0.014 | 0.594 | 0.135 | 0.000 | 16 | 21 | 0.010 | 0.27 |
| 15 | ring | - | ring | 4.227 | 3.302 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 16 | ring_merged_qkv | - | outside | 4.236 | 3.311 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 17 | fsdp+ring | - | fsdp+ring | 4.285 | 3.302 | 0.925 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 18 | tpsp | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 19 | column_split | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 20 | asynctp | chunks=4 | asynctp | 4.715 | 3.208 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 21 | asynctp | chunks=2 | asynctp | 4.721 | 3.230 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 22 | cm_asynctp | - | outside | 5.879 | 3.224 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | outside | 8.852 | 3.803 | 0.000 | 0.000 | 1.482 | 1.836 | 3.213 | 36 | 21 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | outside | 11.129 | 3.726 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 18 | 21 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 14.369 | 3.742 | 0.146 | 0.000 | 2.368 | 7.282 | 3.198 | 10 | 21 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |

##### C2 {'a': 4, 'b': 2} (noncausal, fused; catalog generators that cannot build it: domino)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | - | outside | 3.231 | 3.122 | 0.059 | 0.000 | 0.354 | 0.050 | 0.000 | 14 | 21 | 0.078 | 0.24 |
| 2 | ulysses | - | ulysses | 3.334 | 3.103 | 0.000 | 0.000 | 0.301 | 0.231 | 0.000 | 9 | 21 | 0.078 | 0.24 |
| 3 | heads_x_agkv | - | outside | 3.356 | 3.103 | 0.000 | 0.000 | 0.340 | 0.254 | 0.000 | 9 | 21 | 0.078 | 0.25 |
| 4 | agkv | - | agkv | 3.383 | 3.103 | 0.000 | 0.000 | 0.367 | 0.280 | 0.000 | 9 | 21 | 0.078 | 0.30 |
| 5 | fsdp+ulysses | - | fsdp+ulysses | 3.392 | 3.103 | 0.000 | 0.014 | 0.603 | 0.276 | 0.000 | 10 | 21 | 0.010 | 0.24 |
| 6 | usp | head_dim=a | usp | 3.424 | 3.131 | 0.132 | 0.000 | 0.267 | 0.161 | 0.000 | 11 | 21 | 0.078 | 0.24 |
| 7 | fsdp+agkv | - | fsdp+agkv | 3.441 | 3.103 | 0.000 | 0.014 | 0.668 | 0.325 | 0.000 | 10 | 21 | 0.010 | 0.26 |
| 8 | mercury | - | outside | 3.481 | 3.131 | 0.049 | 0.000 | 0.532 | 0.292 | 0.009 | 11 | 21 | 0.078 | 0.28 |
| 9 | fsdp+usp | head_dim=a | fsdp+usp | 3.483 | 3.131 | 0.132 | 0.014 | 0.569 | 0.205 | 0.000 | 12 | 21 | 0.010 | 0.24 |
| 10 | passq | - | passq | 3.643 | 3.302 | 0.341 | 0.000 | 1.972 | 0.000 | 0.000 | 18 | 21 | 0.078 | 0.44 |
| 11 | usp | head_dim=b | usp | 3.675 | 3.188 | 0.396 | 0.000 | 0.293 | 0.090 | 0.000 | 15 | 21 | 0.078 | 0.31 |
| 12 | fsdp+passq | - | fsdp+passq | 3.702 | 3.302 | 0.341 | 0.014 | 2.274 | 0.045 | 0.000 | 19 | 21 | 0.010 | 0.40 |
| 13 | fsdp+usp | head_dim=b | fsdp+usp | 3.733 | 3.188 | 0.396 | 0.014 | 0.594 | 0.135 | 0.000 | 16 | 21 | 0.010 | 0.27 |
| 14 | tp_x_sp | - | outside | 4.097 | 3.135 | 0.178 | 0.000 | 0.856 | 0.756 | 0.027 | 10 | 21 | 0.020 | 0.30 |
| 15 | ring | - | ring | 4.227 | 3.302 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 23 | 21 | 0.078 | 0.30 |
| 16 | ring_merged_qkv | - | outside | 4.236 | 3.311 | 0.925 | 0.000 | 0.378 | 0.000 | 0.000 | 22 | 27 | 0.078 | 0.30 |
| 17 | fsdp+ring | - | fsdp+ring | 4.285 | 3.302 | 0.925 | 0.014 | 0.680 | 0.045 | 0.000 | 24 | 21 | 0.010 | 0.26 |
| 18 | tpsp | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 19 | column_split | - | tpsp | 4.653 | 3.228 | 0.000 | 0.724 | 0.748 | 0.702 | 0.000 | 11 | 21 | 0.010 | 0.54 |
| 20 | asynctp | chunks=4 | asynctp | 4.715 | 3.208 | 0.000 | 1.000 | 0.826 | 0.507 | 0.000 | 29 | 21 | 0.010 | 0.54 |
| 21 | asynctp | chunks=2 | asynctp | 4.721 | 3.230 | 0.000 | 0.949 | 0.774 | 0.541 | 0.000 | 17 | 21 | 0.010 | 0.53 |
| 22 | cm_asynctp | - | outside | 5.879 | 3.224 | 0.416 | 0.000 | 2.769 | 2.239 | 0.000 | 44 | 21 | 0.010 | 0.29 |
| 23 | domino | chunks=4 | outside | 8.852 | 3.803 | 0.000 | 0.000 | 1.482 | 1.836 | 3.213 | 36 | 21 | 0.010 | 1.52 |
| 24 | domino | chunks=2 | outside | 11.129 | 3.726 | 0.000 | 0.000 | 1.475 | 4.185 | 3.218 | 18 | 21 | 0.010 | 2.39 |
| 25 | split_kv | - | outside | 13.654 | 3.696 | 0.049 | 0.000 | 1.785 | 6.711 | 3.198 | 10 | 21 | 0.010 | 2.51 |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | fsdp+passq | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |

##### C5 {'u': 8} (noncausal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 16.512 | 15.139 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 16.787 | 15.244 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 16.861 | 15.183 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | mercury | - | outside | 17.743 | 15.281 | 0.187 | 0.000 | 2.778 | 2.042 | 0.232 | 16 | 46 | 0.349 | 1.59 |
| 5 | column_split | - | outside | 18.169 | 15.539 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 6 | aglatent | - | aglatent | 18.596 | 18.596 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 7 | ring | - | ring | 19.479 | 15.871 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 8 | ring_merged_qkv | - | outside | 19.479 | 15.872 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 9 | agkv | - | agkv | 21.532 | 15.183 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 10 | agkv[absorb] | - | agkv[absorb] | 43.759 | 43.759 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 1.52 |
| 11 | tpsp[absorb] | - | tpsp[absorb] | 45.311 | 43.768 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 12 | split_kv | - | outside | 45.641 | 17.729 | 1.311 | 0.000 | 12.252 | 21.021 | 5.581 | 15 | 46 | 0.068 | 4.44 |
| 13 | agkv[absorb] | precomputed=where read | outside | 48.140 | 48.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.32 |
| 14 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.140 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.15 |
| 15 | mercury[absorb] | - | outside | 49.202 | 44.130 | 0.732 | 0.000 | 7.296 | 4.340 | 0.000 | 19 | 42 | 0.349 | 2.92 |
| 16 | tpsp[absorb] | precomputed=where read | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 17 | tpsp[absorb] | precomputed=heads-sharded | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 18 | ring[absorb] | - | ring[absorb] | 60.469 | 46.355 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | heads_x_agkv | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | tp_x_sp | - | not applicable: ValueError: not enough values to unpack (expected 2, got 1) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

##### C5 {'a': 2, 'b': 4} (noncausal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 16.512 | 15.139 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 16.787 | 15.244 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 16.861 | 15.183 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | mercury | - | outside | 17.758 | 15.293 | 0.190 | 0.000 | 2.782 | 2.042 | 0.232 | 19 | 46 | 0.349 | 1.56 |
| 5 | column_split | - | outside | 18.169 | 15.539 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 6 | tp_x_sp | - | outside | 18.250 | 15.187 | 0.102 | 0.000 | 3.180 | 2.962 | 0.000 | 16 | 45 | 0.188 | 1.87 |
| 7 | aglatent | - | aglatent | 18.596 | 18.596 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 8 | heads_x_agkv | - | outside | 19.298 | 15.183 | 0.000 | 0.000 | 4.115 | 4.115 | 0.000 | 14 | 46 | 0.349 | 2.22 |
| 9 | ring | - | ring | 19.479 | 15.871 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 10 | ring_merged_qkv | - | outside | 19.479 | 15.872 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 11 | agkv | - | agkv | 21.532 | 15.183 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 12 | split_kv | - | outside | 39.317 | 17.409 | 0.562 | 0.000 | 6.997 | 15.766 | 5.581 | 15 | 46 | 0.068 | 4.44 |
| 13 | agkv[absorb] | - | agkv[absorb] | 43.759 | 43.759 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 1.52 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 45.311 | 43.768 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 15 | agkv[absorb] | precomputed=where read | outside | 48.140 | 48.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.32 |
| 16 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.140 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.15 |
| 17 | mercury[absorb] | - | outside | 49.218 | 44.143 | 0.735 | 0.000 | 7.300 | 4.340 | 0.000 | 22 | 42 | 0.349 | 2.45 |
| 18 | tpsp[absorb] | precomputed=where read | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 19 | tpsp[absorb] | precomputed=heads-sharded | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 20 | ring[absorb] | - | ring[absorb] | 60.469 | 46.355 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

##### C5 {'a': 4, 'b': 2} (noncausal, fused; catalog generators that cannot build it: none)

| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | launches | fused edges | weights | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cm_asynctp | - | outside | 16.512 | 15.139 | 0.715 | 0.000 | 1.785 | 0.659 | 0.000 | 43 | 45 | 0.068 | 1.01 |
| 2 | tpsp | - | tpsp | 16.787 | 15.244 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 17 | 45 | 0.068 | 1.01 |
| 3 | ulysses | - | ulysses | 16.861 | 15.183 | 0.000 | 0.000 | 1.678 | 1.678 | 0.000 | 14 | 46 | 0.349 | 1.47 |
| 4 | tp_x_sp | - | outside | 17.156 | 15.293 | 0.306 | 0.000 | 1.826 | 1.514 | 0.043 | 16 | 45 | 0.108 | 1.16 |
| 5 | heads_x_agkv | - | outside | 17.738 | 15.183 | 0.000 | 0.000 | 2.556 | 2.556 | 0.000 | 14 | 46 | 0.349 | 1.72 |
| 6 | mercury | - | outside | 17.743 | 15.281 | 0.187 | 0.000 | 2.778 | 2.042 | 0.232 | 16 | 46 | 0.349 | 1.59 |
| 7 | column_split | - | outside | 18.169 | 15.539 | 0.000 | 1.244 | 1.699 | 1.386 | 0.000 | 17 | 45 | 0.044 | 0.99 |
| 8 | aglatent | - | aglatent | 18.596 | 18.596 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 15 | 45 | 0.349 | 4.72 |
| 9 | ring | - | ring | 19.479 | 15.871 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 28 | 46 | 0.349 | 1.72 |
| 10 | ring_merged_qkv | - | outside | 19.479 | 15.872 | 3.607 | 0.000 | 6.361 | 0.000 | 0.000 | 26 | 51 | 0.349 | 1.72 |
| 11 | agkv | - | agkv | 21.532 | 15.183 | 0.000 | 0.000 | 6.350 | 6.350 | 0.000 | 14 | 46 | 0.349 | 3.28 |
| 12 | split_kv | - | outside | 36.061 | 17.320 | 0.187 | 0.000 | 4.204 | 12.973 | 5.581 | 15 | 46 | 0.068 | 4.44 |
| 13 | agkv[absorb] | - | agkv[absorb] | 43.759 | 43.759 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 17 | 42 | 0.349 | 1.52 |
| 14 | tpsp[absorb] | - | tpsp[absorb] | 45.311 | 43.768 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 19 | 42 | 0.068 | 1.23 |
| 15 | agkv[absorb] | precomputed=where read | outside | 48.140 | 48.140 | 0.000 | 0.000 | 0.142 | 0.000 | 0.000 | 13 | 42 | 1.161 | 2.32 |
| 16 | agkv[absorb] | precomputed=heads-sharded | outside | 49.090 | 48.140 | 0.000 | 0.000 | 2.870 | 0.950 | 0.000 | 13 | 42 | 0.231 | 2.15 |
| 17 | mercury[absorb] | - | outside | 49.202 | 44.130 | 0.732 | 0.000 | 7.296 | 4.340 | 0.000 | 19 | 42 | 0.349 | 2.92 |
| 18 | tpsp[absorb] | precomputed=where read | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 19 | tpsp[absorb] | precomputed=heads-sharded | outside | 49.976 | 48.433 | 0.000 | 1.244 | 0.478 | 0.299 | 0.000 | 15 | 42 | 0.170 | 1.33 |
| 20 | ring[absorb] | - | ring[absorb] | 60.469 | 46.355 | 14.114 | 0.000 | 0.153 | 0.000 | 0.000 | 31 | 42 | 0.349 | 2.99 |
| n/a | agkv | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | aglatent | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | agkv[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | ring[absorb] | zigzag=True | not applicable: Illegal: C2 elementwise0: zigzag only on the first digit of a causal axis (s) |
| n/a | head_chunked_ulysses | - | not applicable: IndexError: tuple index out of range |

## 11. CP3c: the op-level timeline with big-M rows and no indicators (step 3 not started)

The main session's CP3c request: re-encode the MILP timeline at op level (S_o / F_o per op, no per-device S / F, no
per-(e, d) gate), every indicator replaced by a linear big-M row with a tight per-edge M, then rerun the CP3b sandbox
with only the encoding changed.  Worktree `AutoKernel/ir-c-search`, HEAD 1dc33cd (CP3b) + the uncommitted changes
below; pro6000 only (`~/aksolve/ir-c-search/cp3c/source`, README §5 environment, Gurobi 13.0.3, 8 threads in the
sandbox and 4 in T3 / the evidence scripts, no GPU).  S1 (`common/cost.py`) unchanged (sha256 d6e54957... as in
CP3b); lower.py unchanged (sha256 7add9a2c... as in CP3b), so `test_ir_c.py` was not rerun; no copy-engine
serialization added.  **Every time is a model value** (h100x8 library tables and models).  Evidence:
`results/search/cp3c/` (every log starts with date, host, Python, gurobipy, HEAD and the sha256 of price / milp /
search / test_search / lower / experts.py, the evidence scripts and cost.py, then the command; `version.txt`).

### 11.1 Outcome

1. **Encoding: 0 indicators, every gate gone.**  2,481 gate binaries -> 0 (100% removed); binaries 2,705 -> 224 (the
   224 CP3b already had besides the gates: x 177, f 27, use / z / mat 20); the per-adjacent-pair overlap binary is
   never created on C2 (no two ops adjacent in the lowering order are joined by more than one edge); general
   constraints 6,824 -> 0 (JSON `general_constraints`; CP3b's Gurobi log line 22 "Model has 6824 simple general
   constraints", CP3c's log has no such line).
2. **Solve: 245.2 s -> 3.6 s** on the same 177-option sandbox, root bound 1866.6 -> 1919.9 us (4.7% -> 1.8% below the
   optimum), nodes 75,188 -> 7,975, simplex iterations 49,786,172 -> 142,243 (§11.4).
3. **T3: 32 / 32 pass with the final lag rule** (MILP <= S1 on every program, max MILP / S1 1.000, no M_e enlarged).
   Against CP3b: 19 programs equal, 12 lower (looser: agkv 1.000 -> 0.947, zigzag agkv 1.000 -> 0.981, domino chunks=2
   0.773 -> 0.711, the random programs 0.724 / 0.787 / 0.884 -> 0.716 / 0.755 / 0.866, ...), 1 higher (cm_asynctp
   0.604 -> 0.779); §11.5.  **The first lag aggregation I wrote failed T3 on 3 programs** (MILP > S1: passq +28.7%,
   fsdp+passq +28.3%, Mercury +3.3%; `t3_first_rule.log`).  The cause is the lag aggregation, not M_e: a tail lag
   measured from a producer device that ends before the latest one was added to F_p, the latest device's end
   (§11.3).  I changed the
   aggregation (item (e) of the request: the rule is mine to choose) to measure lags only from the producer devices
   that end last in the pair's mini plan, instead of stopping.  This is the "synchronized-op model exceeds S1" risk the
   request names, so the main session may read it as the stop case: the first rule's evidence is kept, and the final
   rule is a relaxation only under an assumption T3 checks on 32 programs but that is not proved (§11.3, §11.7).
4. **Sandbox (same space, PoolSearchMode 2, 200, TimeLimit 1800, S1 re-rank of the top 20 after dedupe):** MILP
   optimum T 1.954 ms (CP3b 1.959); the 20 re-ranked plans have one MILP value (1.9542 ms; CP3b 1.9585-1.9601) and S1
   1.955-2.061 ms (CP3b 1.999-2.168), MILP / S1 0.948-1.000 (CP3b 0.903-0.980).  The first plan's S1 1.955 ms is below
   both fused baselines: it is head-chunked Ulysses + fusion with the K RoPE chain on the head-parallel layout (after
   the K all-to-all) instead of the sequence-split one, and the K projection weight starting sharded (`named.log`
   lists both programs' families; §11.6).
5. **Ulysses + fusion and head-chunked Ulysses + fusion are not in the pool, and not in the top 5** (`named.log`,
   same encoding, x fixed, `milp.fuse` fusion): MILP 2.057 / S1 2.102 ms and MILP 1.979 / S1 1.999 ms, against the
   pool's MILP band 1.954-1.957 ms: the MILP puts both behind all 200 pool solutions.  S1 puts both behind the top 5
   after the re-rank (1.955-1.962 ms); head-chunked Ulysses + fusion (1.999) would sit 15th among the 20 re-ranked
   plans (ahead of the 6 at 2.012-2.061 ms) and ulysses + fusion (2.102) behind all 20.
6. Pool: 200 solutions, 37 distinct op-option assignments (CP3b 23) -> 88 signatures (CP3b 63); T4 (small-instance
   check of the best plan) ok, error 2.3e-16 (as CP3b).

### 11.2 Code changes (git diff against 1dc33cd: 4 files, +164 / -147)

| file | change |
|---|---|
| `ir_c/milp.py` | time section rewritten: one S / F per op; rows of §11.3; `edge` (overlap expression, three lag expressions, M_e), `task` (the option's first / last task less its largest saving, linear in x), `maxdur`, `smax` (largest possible fusion saving per op, option, device); `_readers`, `_lags`; removed CP3b's per-device S / F, gates (`gates`, `both`, `gate`, `when`, `_any`, `tails`) and indicators; `solve(..., callback)`; docstring |
| `ir_c/price.py` | `Pair.inter` (per-device interleave flags) replaced by `Pair.latest` (the producer devices whose last task ends last in the mini plan, within rel 1e-9) |
| `ir_c/search.py` | `tracker` (Gurobi callback: when each solution is found, when the bound first closes to MIPGap 1e-4); `solver` record (root relaxation from the log, nodes, simplex iterations, runtime, optimum found / proved, pool seconds); `overlap_binaries` count instead of `gates` |
| `ir_c/test_search.py` | the interleave assert over the edges whose overlap is 1 (F_c >= F_p + last_c); prints "interleaved edges" instead of "tail rows" |
| `results/search/cp3c/excess.py`, `named.py` | evidence scripts (§11.3 diagnosis; §11.1 item 5 placement and families) |

### 11.3 The encoding (milp.py docstring; rows by the request's items)

- (a) `F_o >= S_o + dur(o, d)` for every device d (`milp.py:97`); `T >= F_o` (`milp.py:98`); dur = the option's time
  on d less the fusion savings there.
- (b) ungated: `S_c >= S_p + first_p + lag_first` and `F_c >= F_p + lag_tail + last_c` (`milp.py:245-246`), first_p /
  last_c = the chosen option's shortest first / last task over devices less its largest possible saving there
  (`milp.py:128-133`, `smax` at `milp.py:309-317`).
- (c) `S_c >= F_p + lag_last - M_e (overlap_e + (1 - use_p) + (1 - use_c))` (`milp.py:244`), overlap_e = the sum of w
  over the edge's non-blocking pairs (linear, no binary), the use terms for an unused G' alternative.
  **M_e = max over options and devices of dur_p + the same of dur_c + the edge's largest lag of any kind over its
  pairs** (`milp.py:220-221`).  The request said "max dur_p + max comm"; dur_c is added because where p and c
  interleave on a device, c's tasks run between p's on that compute stream, so F_p - S_c can contain c's own work;
  "comm" is taken as the largest lag (chains of transfer and launch durations in the pair's mini plan).  M_e was not
  enlarged: no T3 failure came from an M_e row.  It is not proved that M_e bounds F_p + lag_last - S_c in every S1
  schedule; T3 checks it on the programs with interleaved edges (ring / agkv / passq / Mercury 1 edge each, domino
  35, head-chunked Ulysses 11, the random programs 5-12).
- (d) stream, ops in the lowering's order, adjacent a, b, every device d: `S_b >= F_a + in(b, d) - M_ab overlap_ab` and
  `F_b >= S_a + dur(a, d) + dur(b, d) + in(b, d)` (`milp.py:268-269`), in(b, d) the NCCL and fold time on d of b's
  inputs from a; overlap_ab = the edge's overlap expression (a binary only when several edges join a and b: none on
  C2; 0 when a does not feed b); M_ab = the largest M_e of those edges + the largest in(b, d).
- (e) **lag aggregation** (`_lags`, `milp.py:374-383`), from Pair's per (producer device e, reader device d) gaps,
  measured from the producer devices in `Pair.latest`:
  blocking when the reader's first task on every device it runs on waits for the last task of one of them; blocking
  lag = min over reader devices d of max over e in latest; tail lag = max over e in latest and every d; first-task
  lag = min over d of max over every e of after_first (0 when none).  Reasons: F_p is the end of the latest device, so
  only gaps from that device's last task can be added to it; min over d keeps the slowest delivery of the fastest
  reader (min over all (e, d) would be 0: the reader's own piece).
  **First rule (failed, `t3_first_rule.log`, `excess_first_rule.log`):** the same with every producer device:
  ```
  def per_reader(gaps):
      return {d: max(v for (_, d2), v in gaps.items() if d2 == d) for _, d in gaps}
  last, first = per_reader(pr.after_last), per_reader(pr.after_first)
  ... tail = max(pr.tail.values(), default=0.0); contract: max(after_last.values())
  ```
  Diagnosis (`excess_first_rule.log` vs `excess.log`): passq's attention (causal, no zigzag) has 241.9-2798.4 us of
  work per device, Mercury's 703.7-1941.3.  F(attention26) is 3511.3 us (passq) / 2783.5 us (Mercury) under both
  rules; F(einsum27), the O projection, is 5334.4 / 3300.3 us under the first rule against 3923.3 / 3113.8 under the
  final one.  F(einsum27)'s other lower-bounding rows (its duration rows, the stream row from attention) do not
  depend on the lags and allow 3923.3 us in the final run, so the tail row on attention -> O projection sets the
  first run's 5334.4 (edge overlap 1 in both runs; the tail row has no M_e).  Its first-rule lag, 1823.1 us (passq),
  is the max over every producer device; restricted to the devices that end last (the final rule) it is 412.0 us, so
  the 1823.1 is measured from a device whose last attention task ends before F_p and is added to F_p all the same.
  The final rule's 412.0 us (passq) / 330.3 us (Mercury) compare with S1's 412.1 / 330.4 us between the last
  attention task end and the last O-projection task end.
  **Validity of the final rule: an assumption, not a proof.**  The rows hold for S1's schedule (S_o = earliest task
  start, F_o = latest task end) when the producer devices that end last in the pair's mini plan also end last in the
  full plan.  The intended case is a producer whose per-device imbalance is its own work (causal attention: the mini
  plan has the same per-device work); a full plan whose earlier ops delay another device's producer tasks past them
  could make a row exceed S1.  T3 (32 programs) and the sandbox's 20 re-ranked plans (MILP / S1 <= 1.000)
  found no such case.
- (f) the contract: `T >= F_p + sum y x max over e in latest of after_last(e, e)` (`milp.py:237-240`); a case input or
  weight: `S_c >= sum w x min over reader devices d of after_last(d, d)` (`milp.py:232-235`): no M, no gate.
- (g) indicators / general constraints: 0 (`general_constraints` in `C2_8_experts.json`).

### 11.4 Sandbox side by side (`cp3b/` and `cp3c/` `run_C2_8_experts.log`, `C2_8_experts.json`, `_gurobi.log`)

Same space (C2 flat 8, experts, 177 options, 1,193 pairs), same machine, Gurobi 13.0.3, 8 threads, PoolSearchMode 2,
PoolSolutions 200, TimeLimit 1800, same S1 re-rank (top 20 after dedupe).  One run each.

| | CP3b (per-device, gates, indicators) | CP3c (op level, big-M) |
|---|---|---|
| variables / binaries | 5,830 / 2,705 | 2,873 / 224 |
| rows / indicators | 7,291 / 6,824 | 5,032 / 0 |
| gates / overlap binaries | 2,481 / - | 0 / 0 |
| root relaxation (us) | 1866.604 (4.7% below the optimum) | 1919.949 (1.8% below) |
| nodes / simplex iterations | 75,188 / 49,786,172 | 7,975 / 142,243 |
| time to the optimum | ~65 s (log: the 1958.996 incumbent first in the 65 s block, line 128) | 0.42 s (callback) |
| time to prove it | 231-235 s (log: gap 0.11% at 231 s, pool phase from 235 s) | 2.91 s (callback) |
| pool time | ~10-14 s (245.18 s - the above) | 0.69 s |
| total: Gurobi runtime; price + build + solve | 245.18 s; 18.3 + 2.5 + 245.2 = 266.0 s | 3.60 s; 18.4 + 0.3 + 3.6 = 22.3 s |
| MILP optimum: T; objective (T + EPS traffic) | 1.9585 ms; 1.958996 ms | 1.9542 ms; 1.954598 ms |
| pool T band; distinct assignments; signatures | 1.9585-1.9643 ms; 23; 63 | 1.9542-1.9573 ms; 37; 88 |
| top 20: MILP band; S1 range; MILP / S1 | 1.9585-1.9601; 1.999-2.168 ms; 0.903-0.980 | 1.9542; 1.955-2.061 ms; 0.948-1.000 |
| S1 top 5 | 1.999 x4, 2.021 | 1.955 x3, 1.962 x2 |
| ulysses + fusion (MILP / S1) | 2.057 / 2.102 (T3): not in pool | 2.057 / 2.102 (`named.log`, = T3): not in pool |
| head-chunked Ulysses + fusion (MILP / S1) | not computed / 1.999: not in pool | 1.979 / 1.999: not in pool |
| T4 | ok, 2.3e-16 | ok, 2.3e-16 |

The CP3b times to the optimum and to the proof are read from its log (CP3b had no callback); CP3c's come from the
callback (`search.tracker`): found = the first incumbent within 1e-9 of the final objective, proved = the first time
best - bound <= 1e-4 x best.  The two runs' top-20 sets share no program (compared on families and weight placements).

### 11.5 T3 (`tests.log`, 32 passed; CP3b: `cp3b/tests.log`)

S1 values and the fused edge counts are identical in both; the inexact classes (MILP - S1 per engine and device on
cm_asynctp and the random programs) are identical line for line.

| program | S1 ms | MILP ms CP3b | MILP / S1 CP3b | MILP ms CP3c | MILP / S1 CP3c | interleaved edges CP3c |
|---|---|---|---|---|---|---|
| ulysses {} | 2.431 | 2.341 | 0.963 | 2.341 | 0.963 | 0 |
| ulysses {} fused | 2.102 | 2.057 | 0.978 | 2.057 | 0.978 | 0 |
| fsdp+ulysses {} | 2.444 | 2.341 | 0.958 | 2.341 | 0.958 | 0 |
| ring {} | 4.284 | 4.284 | 1.000 | 4.284 | 1.000 | 1 |
| ring {'zigzag': True} | 3.572 | 3.377 | 0.945 | 3.377 | 0.945 | 1 |
| ring {'zigzag': True} fused | 3.257 | 3.063 | 0.940 | 3.063 | 0.940 | 1 |
| fsdp+ring {} | 4.298 | 4.298 | 1.000 | 4.298 | 1.000 | 1 |
| fsdp+ring {'zigzag': True} | 3.572 | 3.391 | 0.949 | 3.391 | 0.949 | 1 |
| agkv {} | 3.448 | 3.448 | 1.000 | 3.264 | 0.947 | 1 |
| agkv {'zigzag': True} | 2.566 | 2.566 | 1.000 | 2.517 | 0.981 | 1 |
| agkv {'zigzag': True} fused | 2.348 | 2.252 | 0.959 | 2.202 | 0.938 | 1 |
| fsdp+agkv {} | 3.462 | 3.448 | 0.996 | 3.278 | 0.947 | 1 |
| fsdp+agkv {'zigzag': True} | 2.566 | 2.566 | 1.000 | 2.517 | 0.981 | 1 |
| passq {} | 4.174 | 3.960 | 0.949 | 3.960 | 0.949 | 1 |
| passq {'zigzag': True} | 3.639 | 3.431 | 0.943 | 3.382 | 0.929 | 1 |
| fsdp+passq {} | 4.187 | 3.960 | 0.946 | 3.960 | 0.946 | 1 |
| fsdp+passq {'zigzag': True} | 3.639 | 3.431 | 0.943 | 3.382 | 0.929 | 1 |
| tpsp {} | 3.691 | 3.691 | 1.000 | 3.691 | 1.000 | 0 |
| tpsp {} fused | 3.422 | 3.376 | 0.987 | 3.376 | 0.987 | 0 |
| asynctp {'chunks': 2} | 3.759 | 3.604 | 0.959 | 3.604 | 0.959 | 0 |
| asynctp {'chunks': 4} | 3.752 | 3.475 | 0.926 | 3.475 | 0.926 | 0 |
| domino {'chunks': 2} | 11.452 | 8.851 | 0.773 | 8.139 | 0.711 | 35 |
| domino {'chunks': 4} | 9.377 | 7.420 | 0.791 | 7.420 | 0.791 | 35 |
| mercury {} | 3.231 | 3.151 | 0.975 | 3.151 | 0.975 | 1 |
| head_chunked_ulysses {} | 2.351 | 2.316 | 0.985 | 2.270 | 0.966 | 11 |
| cm_asynctp {} | 4.917 | 2.968 | 0.604 | 3.831 | 0.779 | 0 |
| ring_merged_qkv {} | 4.349 | 4.349 | 1.000 | 4.349 | 1.000 | 1 |
| column_split {} | 3.691 | 3.691 | 1.000 | 3.691 | 1.000 | 0 |
| split_kv {} | 17.625 | 17.531 | 0.995 | 17.531 | 0.995 | 0 |
| random seed=0 | 18.992 | 13.748 | 0.724 | 13.589 | 0.716 | 7 |
| random seed=1 | 7.332 | 5.771 | 0.787 | 5.539 | 0.755 | 12 |
| random seed=2 | 9.029 | 7.985 | 0.884 | 7.817 | 0.866 | 5 |

MILP > S1: none with the final rule (max relative excess 0).  With the first rule (`t3_first_rule.log`, 3 failed /
29 passed): passq {} 5.371 vs 4.174 ms (+28.7%), fsdp+passq {} 5.371 vs 4.187 (+28.3%), mercury {} 3.337 vs 3.231
(+3.3%).  The per-program causes of the 12 lower and the 1 higher value against CP3b were not diagnosed.

### 11.6 The re-ranked plans (`run_C2_8_experts.log`)

`C2 {'u': 8} space=experts: 177 options (177 after dominance), 1193 pairs, {'x': 177, 'need': 223, 'y': 1193, 'f': 27,
'w': 508, 'overlap_binaries': 0}, 2873 variables (224 binary), 5032 rows + 0 indicators; price 18.4 s, build 0.3 s,
solve 3.6 s, status 2, T 1.954 ms, objective (T + EPS traffic) 1.955 ms, bound 1.955 ms, gap 0.00%; pool 200 (T
1.954-1.957 ms, 37 distinct op-option assignments) -> 88 signatures; T4 ok`

| S1 rank | MILP ms | S1 ms | MILP / S1 | compute | merge | CE | wait comm | launches | weights GiB | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.954 | 1.955 | 1.000 | 1.896 | 0.059 | 0.492 | 0.000 | 14 | 0.071 | 0.25 |
| 2 | 1.954 | 1.955 | 1.000 | 1.896 | 0.059 | 0.538 | 0.000 | 14 | 0.064 | 0.25 |
| 3 | 1.954 | 1.955 | 1.000 | 1.896 | 0.059 | 0.576 | 0.000 | 14 | 0.051 | 0.26 |
| 4 | 1.954 | 1.962 | 0.996 | 1.896 | 0.059 | 0.494 | 0.007 | 14 | 0.078 | 0.27 |
| 5 | 1.954 | 1.962 | 0.996 | 1.896 | 0.059 | 0.494 | 0.007 | 14 | 0.078 | 0.27 |
| 6-10 | 1.954 | 1.964 | 0.995 | 1.896 | 0.059 | 0.446-0.576 | 0.009 | 13 | 0.051-0.078 | 0.26-0.27 |
| 11-12 | 1.954 | 1.966 | 0.994 | 1.896 | 0.059 | 0.622 | 0.011 | 13-14 | 0.044 | 0.25-0.26 |
| 13-14 | 1.954 | 1.976 | 0.989 | 1.896 | 0.059 | 0.540 | 0.021 | 13-14 | 0.071 | 0.25-0.27 |
| 15-16 | 1.954 | 2.012 | 0.971 | 1.896 | 0.059 | 0.668 | 0.057 | 13-14 | 0.037 | 0.25-0.26 |
| 17-18 | 1.954 | 2.022 | 0.966 | 1.896 | 0.059 | 0.586 | 0.067 | 13-14 | 0.064 | 0.25-0.27 |
| 19-20 | 1.954 | 2.061 | 0.948 | 1.896 | 0.059 | 0.625 | 0.106 | 13-14 | 0.051 | 0.26-0.27 |

(NCCL and wait-devices are 0.000 on all 20; the full table is in the log.)  All 20 are head-parallel attention looping
over the query heads in 2 chunks with the O projection chained over them, RMSNorm and both RoPE chains fused, and the K
RoPE chain on the head-parallel layout.  Against head-chunked Ulysses + fusion (`named.log`), ranks 1-3 differ only in
that K RoPE layout and one or two weights starting sharded (k; k and v; o); the others also differ in the Q
projection's loop (none), a zigzag sequence split of the K or V projection, or other weight placements.  Their S1
excess over 1.955 ms equals their "wait comm" column (7-106 us; compute and merge are equal across the 20, NCCL is
0, so the waits are on copy-engine transfers), which the MILP sees only as busy sums, not as queueing.
CP3b's first plan (S1 1.999) put the Q RoPE chain after the all-to-all (heads x a sequence loop) and the Q projection
without the loop.

### 11.7 Not done / not verified

- Step 3 (the skeleton-level encoding over the full space): not started, as instructed.
- The final lag rule is a relaxation under the assumption of §11.3 (e), verified on 32 T3 programs and 20 re-ranked
  plans only; M_e is not proved to bound every S1 schedule (no T3 failure came from it).  Whether the first rule's
  failure should have been the stop point is for the main session to decide (§11.1 item 3).
- Copy-engine serialization: not added (open question with the user).  The S1 spread of the top 20 equals their
  wait-comm column (0-106 us), which the MILP does not see; whether serialization rows would capture it is not
  tested.
- One run per arm; Gurobi times are single measurements on a shared machine.  CP3b's optimum / proof times are read
  from its log lines, CP3c's from the callback.
- `named.py` was run twice (the second adds the family listing; same MILP / S1 values); the kept `named.log` is the
  second.  The first-rule logs ran a milp.py that is not kept (sha256 f1e31551... in their headers; its `_lags` and
  contract row are quoted in §11.3).

## 12. Step 3: CE tie-breaker, 1/N weights, the factored encoding (stopped before D)

The main session's step-3 request (items A-D, in order; the CE tie-breaker as revised to 1e-3 x CE_max).  Worktree
`AutoKernel/ir-c-search`, HEAD f3b179b (CP3c) + the uncommitted changes below; pro6000 only
(`~/aksolve/ir-c-search/step3/source`, README §5 environment, Gurobi 13.0.3, at most 8 threads in total, no GPU; the
1/N baseline used 8 processes).  S1 (`common/cost.py`) and lower.py unchanged.  **Every time is a model value**
(h100x8 library tables and models).  Evidence: `results/search/step3/` (every log starts with date, host, Python,
gurobipy, HEAD and the sha256 of every ir_c module, the step-3 evidence scripts and cost.py, then the command;
`version.txt`).

**Stopped after C, D not started**: the factored encoding with x fixed to the evaluation programs shows MILP > S1 on
cm_asynctp (2.583), Mercury (1.157 against its resolved program), passq (1.04-1.26), and the cause is a rule I chose
(the producer side of a partial output priced by its untimed representative, §12.3).  Per this round's rule the rule
is not changed here; the options are in §12.4.

**D, part 5 (§12.13, on f318bd6, diagnosis only): the searched plans' wait is about one third CE issue order (a
need-ordered CE queue gives 2.136 / 2.163 / 2.317 ms instead of 2.256 / 2.276 / 2.557) and two thirds path latency the
pair lags under-state (attention output: blocking lag 0 vs 105-120 us in S1); the CE rows are not what binds late; the
rejected fused plan has a rowwise op with a chained partial output inside a fused group (its Merge joins the kernel).**

**D, part 4 (§12.12, on db5963b): CE interval lower bounds (shared timeline) and slots-aware dominance; T3 32
passed, c_experts all <= 1; solved with the starts (optimal within 1% in 429 s) and without (time limit, gap 1.4%):
neither re-ranked pool beats 2.065 ms (2.256 / 2.276 ms, searched plans); Spearman 0.50 / -0.12; the CE rows leave
the root bound and the CE-heavy MILP / S1 (0.61-0.87) where D3 had them.**

**D, part 3 (§12.11, on c278900): the full space solved (expert starts, MIPFocus 1, 600 s, MIPGap 1%): status
optimal within the gap after 503 s (MILP T 1.900 ms, bound 1.881); the S1 winner is the head-chunked Ulysses start
itself (S1 2.081 ms), 16 us slower than the 1/N expert baseline 2.065 ms; the new plans the search found are
0.20-0.65 ms slower than the baseline in S1.**

**D, part 2 (§12.10, on fc82c0e): the full space priced with 16 processes in 4.8 min (62,633 options, 113,099
pairs) and its MILP built (230,894 variables, 63,162 binary, 328,720 rows, 0 general constraints); MIP starts from all
25 applicable 1/N experts are feasible; not solved.**

**Third round (§12.8-12.9, on cb432af): the check passes, D stopped at its estimate.**  Chain merges keep a one-sided
term with one local fold as their tail; consumer merges over a mesh dim are back on y with one slot's tail.  Every
evaluation program is <= 1.00 in both columns; a defect the D sample found (forced fusion across time classes) is
fixed; the sampled estimate of the full space is 55 min ... 3.2 h before the full solve, so the full run was not
started (§12.9).

**Second round (§12.7, on a100e10): stopped again before D.**  The user's decisions: the CE tie-breaker and the EPS
traffic term removed (search objective min T), the merge tail rule for timed partial outputs.  cm_asynctp and every
passq variant now pass (0.914, 0.812-0.979); Mercury's resolved program stays above 1 (1.062) and asynctp chunks 2 / 4
rise to 1.978 / 1.963, from the fold site I chose for consumer merges and the step I measured as the tail (§12.7).

### 12.1 A: the CE tie-breaker (`results/search/step3/a/`; removed in the second round, §12.7)

Search mode: objective T + 1e-3 x CE_max + EPS x traffic, CE_max >= every device's copy-engine busy sum (8 rows, one
continuous variable, us); fixed mode (T3) unchanged.  search.run now dedupes and ranks the pool by that objective
(`PoolObjVal`; CP3c ranked by T alone, which would leave the tie-breaker no say in which 20 plans S1 re-ranks) and
reports T and the objective per row.  The CP3c sandbox rerun once, nothing else changed (`run_C2_8_experts.log`):

| | CP3c | A |
|---|---|---|
| variables / binaries / rows / indicators | 2,873 / 224 / 5,032 / 0 | 2,874 / 224 / 5,040 / 0 |
| root bound; nodes; Gurobi runtime | 1919.949 us; 7,975; 3.60 s | 1920.327 us; 10,536; 4.37 s |
| T; objective | 1.9542 ms; 1.954598 (T + EPS traffic) | 1.9542 ms; 1.955044 |
| pool T band; distinct assignments; signatures | 1.9542-1.9573; 37; 88 | 1.9542-1.9573; 37; 96 |
| top 20: S1 range; S1 1.955 plans | 1.955-2.061; ranks 1-3 | 1.955-2.114; ranks 1-4 |
| Spearman (objective, S1) in the top 20 (`a_rank.log`) | undefined (objective constant) | -0.047 |
| T4 | ok | ok |

`a_rank.log` lists both top 20s (T, objective to 1e-4 us, S1, the critical device's CE busy and wait comm).  The
weakness the main session expected is there: the objective does not order S1 inside the top 20.  The lowest objective
(1955.0439 us) is shared by S1 rank 1 (1.955 ms) and rank 7 (1.964 ms), both with 445.7 us of CE on the critical
device; ranks 14-20 enter with T 0.076 us above the optimum and 419.5-546.8 us of CE on the critical device but wait
79-152 us for communication in S1 (2.043-2.114 ms).  CE busy sums do not see the queueing (which transfer waits
behind which), so a smaller CE_max can come with longer waits.  The 1.955 ms plans stay first (ranks 1-4, MILP / S1
1.000); every re-ranked plan has MILP / S1 <= 1.000 (monitor: none above 1).  The weight was not tuned.

### 12.2 B: 1/N weights (`space.py`, `results/search/step3/b/`)

`space.param_options` now returns only 1/N starts: per mesh dim one digit of its size on a non-inner axis of the
weight, so the extents multiply to the device count; no replicated start, no "where read" (None).  factored.FSpace
takes it as its placements by default and `search.experts_space(..., one_n=True)` for the exact space, for model
weights and derived residents alike (lower.place_params places both by name).  On C2 flat 8: the RMSNorm weight e/8;
q, k, v projections KV-heads/8 or e/8; o projection e/8 or KV-heads/8; the merged-QKV resident KV-heads/8 or e/8.
The experts space under the rule was not run (no sandbox was asked).

Fair baseline (`b_baseline.py`, `b_baseline.log`): every evaluation program fused as §10.3, then every combination of
1/N starts of the weights it reads (16 per program, 4 for ring + merged QKV), lowered and priced; 388 plans in 14 s on
8 processes.  Best combination per program next to §10.3 (fused, the program's own starts):

| program | best 1/N S1 ms | §10.3 ms | change |
|---|---|---|---|
| head_chunked_ulysses | 2.065 | 1.999 | +0.065 |
| ulysses / fsdp+ulysses | 2.161 / 2.161 | 2.102 / 2.161 | +0.059 / 0 |
| agkv zigzag / fsdp+agkv zigzag | 2.407 / 2.407 | 2.348 / 2.407 | +0.059 / 0 |
| mercury | 2.961 | 2.903 | +0.059 |
| agkv / fsdp+agkv | 3.288 / 3.288 | 3.230 / 3.288 | +0.059 / 0 |
| ring zigzag / fsdp+ring zigzag | 3.316 / 3.316 | 3.257 / 3.316 | +0.059 / 0 |
| passq zigzag / fsdp+passq zigzag | 3.383 / 3.383 | 3.324 / 3.383 | +0.059 / 0 |
| tpsp, column_split | 3.422 | 3.422 | 0 |
| asynctp chunks 2 / 4 | 3.490 / 3.483 | 3.490 / 3.483 | 0 |
| passq / fsdp+passq | 3.917 / 3.917 | 3.859 / 3.917 | +0.059 / 0 |
| ring / fsdp+ring | 4.028 / 4.028 | 3.969 / 4.028 | +0.059 / 0 |
| ring_merged_qkv | 4.076 | 3.978 | +0.098 |
| cm_asynctp | 4.648 | 4.648 | 0 |
| domino chunks 4 / 2 | 7.929 / 9.898 | 7.929 / 9.898 | 0 |
| split_kv | 16.066 | 16.066 | 0 |

(heads_x_agkv and tp_x_sp do not apply on flat 8, as in CP2.)  The 1/N rule costs the sequence-parallel programs the
weights' gather (+59 us; FSDP already paid it), and nothing to the tensor-parallel ones (their weights are read
sharded).  The 1/N expert baseline on C2 flat 8 is head-chunked Ulysses + fusion, 2.065 ms (q, k, v projections
KV-heads/8, o projection and RMSNorm weight e/8).

### 12.3 C: the factored encoding (`ir_c/factored.py`, `results/search/step3/c_experts.log`, `c_diagnose.log`)

Implemented as the factored.py docstring states; the rules, in short:
- **x** per (skeleton, merge rule, route per input), kernel own.  Local digits and zigzag resolved at pricing: every op
  but the causal attention keeps the plain skeleton (cost.Blocks keys a non-causal block by its extents, so local
  digits and zigzag never change its compute: dominance); the attention takes, per spatial digit tuple, the local /
  zigzag variant on its causal axes whose untimed family has the least compute on the busiest device (then the least
  total, then the fewest knobs), applied to every skeleton with those spatial digits.  Kernel: own (carry has been out
  of the search since CP3; fusion is f).  Dominance among options with equal keys (and, for fusable ops, equal time
  class, reads, writes, tasks): every loop entry held by the other and <= on span, busy, one-sided busy, first and last
  task per device.
- **y** per (producer key, need key) only.  Producer key: the untimed representative's interface (the resolved digits
  without time digits, the merge rule when partial).  Need key: per device the hull of the boxes the option fetches
  over all its slots (clipped for stream, nominal for hoist, the relay's first step for relay).  Priced by S1 on a mini
  plan of the representative producer (or the input, or a weight start) and a fetch of the need boxes.
- **Time structure, chosen per route**: a relay's forwards are one-sided (they move between the reader's own devices):
  priced on the option by S1 on its family alone with every input present (its span with the forwards' waits, their
  copy-engine busy); folds of partials over time on one device also one-sided (the same plan with the output fetched to
  the device's own value boxes); a stream edge gets a pipe credit, pipe[e, l] per shared loop entry l = (tensor axis,
  extent, shifted) of a producer option and a reader option, <= the x of each side, at most one per edge, replacing
  the blocking lag L by L / n after the producer's first task and after its last (busy unchanged).  I chose the pipe
  credit for stream edges because their overlap needs both ends' loops; the one-sided terms for relays and on-device
  folds because they involve one option only.
- **Timeline and objective**: CP3c's op-level rows (no indicators, tight M = max span of p + max span of c + the
  edge's largest lag), lags by the Pair.latest rule from the need pairs (blocking lag min over reader devices of max
  over the latest producer devices, 0 where nothing lands), A's objective, B's weights.  Fusion: a fusable layout pair
  and both ends' options in one time class (tg[e, k] <= the x of each side, f <= sum_k tg).
- **Sizes**: the user's 37,261 variables are count.py's skeleton-level formula on C2 flat with G' over the new
  e-graph (NOTES.md §11.4: 30,754 skeletons + 5,956 layout pairs + 482 pipe entries + 2 x 34 + 1; x per skeleton, its
  rules not in x); NOTES.md §6.1's 50,970 is the same formula on phase 1's old e-graph (43 ops, 22 optional),
  superseded; §9.5's 257,750 is x per (skeleton, merge, routes) with kernel own -- the x this implementation
  enumerates before dominance (routes stay in x because the one-sided relay term and the pipe eligibility hang on
  them).  Its y keys are
  finer than count.py's layouts (causal clipping and the route's boxes are in the need key, the resolved variant in the
  producer key), so its exact y count comes from D's counting pass, which was not run.

Fixed-program check (`c_experts.log`; x fixed to each program's options, the program's weights and fusion, FMILP in
fixed mode; S1 of the program as written and of the program the factored options stand for, `resolved`):

| program | MILP ms | S1 program | MILP / S1 | S1 resolved | MILP / S1 resolved | pipe credits |
|---|---|---|---|---|---|---|
| ulysses / fsdp+ulysses | 2.057 / 2.115 | 2.102 / 2.161 | 0.978 / 0.979 | same | same | 0 |
| ring, ring zigzag | 2.938 | 3.969, 3.257 | 0.740, 0.902 | 2.987 | 0.984 | 0 |
| fsdp+ring, zigzag | 2.997 | 4.028, 3.316 | 0.744, 0.904 | 3.045 | 0.984 | 0 |
| agkv, agkv zigzag | 2.153 | 3.230, 2.348 | 0.667, 0.917 | 2.326 | 0.926 | 0 |
| fsdp+agkv, zigzag | 2.212 | 3.288, 2.407 | 0.673, 0.919 | 2.385 | 0.927 | 0 |
| **passq, passq zigzag** | 4.179 | 3.859, 3.324 | **1.083, 1.257** | 4.003 | **1.044** | 0 |
| **fsdp+passq, zigzag** | 4.238 | 3.917, 3.383 | **1.082, 1.253** | 4.062 | **1.043** | 0 |
| tpsp, column_split | 3.376 | 3.422 | 0.987 | 3.422 | 0.987 | 0 |
| asynctp chunks 2 / 4 | 3.379 / 3.356 | 3.490 / 3.483 | 0.968 / 0.963 | 3.586 / 3.477 | 0.942 / 0.965 | 0 |
| domino chunks 2 / 4 | 7.419 / 5.812 | 9.898 / 7.929 | 0.750 / 0.733 | same | same | 19 / 16 |
| **mercury** | 2.783 | 2.903 | 0.959 | 2.404 | **1.157** | 0 |
| head_chunked_ulysses | 1.979 | 1.999 | 0.990 | 1.999 | 0.990 | 7 |
| **cm_asynctp** | 12.005 | 4.648 | **2.583** | 4.648 | **2.583** | 0 |
| ring_merged_qkv | 2.923 | 3.978 | 0.735 | 3.024 | 0.967 | 0 |
| split_kv | 14.999 | 16.066 | 0.934 | 15.043 | 0.997 | 0 |

"Resolved" differs from the program where the program has zigzag or local digits on ops other than the attention
(stripped), or the attention's variant differs from the rule's pick: the resolved attention of ring / agkv / Mercury /
ring_merged_qkv / split_kv is better balanced than the catalog's and S1 confirms it (ring 3.969 -> 2.987 ms, agkv 3.230
-> 2.326, Mercury 2.903 -> 2.404; block producers, the permutation priced in S1).

**Why MILP > S1** (`c_diagnose.log`; per op MILP S / F against S1 first start / last end, the edge pairs):
- cm_asynctp: the O projection (heads/8 spatially, partial; sequence/8 shifted in time; merge chain) -> the residual
  add.  Its producer key's representative is the untimed family: a chain over 8 devices of the whole partial output
  (blocking lag 8,262 us, chain passing 723 us), where the timed chain passes chunk by chunk during the O projection
  (S1: the add starts 666 us after the O projection's last task).  MILP 12.005 vs 4.648 ms.
- Mercury: the attention (merge chain, s_k/2 spatial, query chunks shifted in time) -> the O projection: the untimed
  chain's lag 542.8 / 569.0 us (passing 369.2 us) against 98.6 us in S1 between the attention's end and the O
  projection's start.
- passq: the attention (s_k/8 zigzag spatial, merge consumer, query chunks in time with Q relayed) -> the O projection:
  the untimed consumer merge ships every partial piece after the attention (tail lag 1,646 us); in S1 the pieces of
  each slot move during the attention and the O projection starts 791 us before the attention ends.
The rule "a producer key and its pair are priced with the untimed representative" is invalid for a partial output
merged while the producer's time digits are still running (a chain merge, or consumer-merge pieces produced over time
on the output's axes): the merge's overlap with the producer is lost and, for chains, its passing is priced on the
whole tensor.  The rest is within the expected bias of the approximation: MILP / S1 0.926-0.997 on the resolved
programs otherwise; domino (0.73-0.75) stays loose as in the exact model.

### 12.4 Options for the main session (nothing changed here)

1. Price a partial output's merge one-sidedly on the producer option, as the exact encoding already does for chain
   passing (Space.own): the timed family's own plan with the output's merge emitted gives its span and busy; its
   producer key becomes the per-device value boxes the merge leaves; y prices fetches from those boxes.  Exact for
   chains (the passing does not depend on the reader); for consumer merges the fold site depends on the reader's need,
   so it would fold at the producer's own value layout first (a choice to state).
2. Keep the producer's time digits on the output's axes in the producer key when the output is partial (crosses that
   part of the time structure into y on the producer side only; more pairs, sized by D's count).
3. Leave partial outputs as they are and rely on the S1 re-rank (the error is an over-estimate, so such plans are
   ranked too low, never too high: a search could miss Mercury-like plans).

### 12.5 Code changes (git diff against f3b179b)

| file | change |
|---|---|
| `ir_c/milp.py` | search objective T + CE x CE_max + EPS x traffic (CE = 1e-3, CE_max >= every device's CE sum); `_extra_engines` hook (no-op; FMILP adds one-sided busy); fixed mode unchanged |
| `ir_c/search.py` | pool deduped and ranked by the objective (PoolObjVal), rows report T and the objective, MILP / S1 > 1 flagged; `experts_space(one_n=True)` |
| `ir_c/space.py` | `param_options`: 1/N starts only |
| `ir_c/factored.py` (new) | FOption, resolution rules, Builder (options, representatives, one-sided plans, `count`), `prune`, `need_pair`, FSpace, FMILP |
| `results/search/step3/a_rank.py`, `b_baseline.py`, `c_experts.py`, `c_diagnose.py` | evidence scripts |

Tests: T3 (`tests/t3.log`) 32 passed, every T3 line identical to CP3c's; test_ir_c's tests that read
`param_options` (catalog families, knobs, Mercury hybrid, outside the catalog; `tests/test_ir_c_space.log`): 65 passed.

### 12.6 Not done / not verified

- D (cost estimate, full run): not started (the stop above).  A sampled estimator was written and not run; it is not
  in results.
- The factored encoding has run only with x fixed (the 25 programs); no search over its space, no pool, no sizes.
- A: one run; Gurobi times are single measurements on a shared machine.

### 12.7 Second round: min-T objective, the merge tail rule, the check (stopped before D)

On a100e10 (step 3 partial).  Evidence: `results/search/step3/c2/` (`c_experts.log`, `c_diagnose.log`),
`results/search/step3/tests/t3_min_t.log`; `version.txt` covers both rounds.

**Objective.**  milp.py search mode is min T: CE_max, its 8 rows and the EPS traffic term are gone (no other use); fixed
mode unchanged.  search.run dedupes and picks the top 20 by T again, then re-ranks by S1; its table lost the objective
column.  The search mode is on T3's path (the four "fused" programs' free MILP): T3 32 passed
(`tests/t3_min_t.log`), every T3 line identical to CP3c's.

**The merge tail rule (factored.py, as implemented).**  For an option with slots > 1 whose live output is partial (a
digit on one of its contract axes), merge chain or consumer:
- its one-sided plan is the timed family alone (every input on every device) with that output merged by the family's
  rule: chain as lowered (a device folds its contributions to a value block as they come and passes the folded block,
  at its slot's block size, to the next contributor); consumer with every value box fetched at its first contributor
  (slot order, rank on ties, per replica group) -- my choice: the rule needs a fold site that does not depend on the
  reader, and this is the lowering's site when that device is the box's reader;
- (b) busy: everything beyond its compute in that plan per (engine, device), every slot's moves and folds, on the
  engines S1 put them (a term in x[o, r] only);
- (a) tail: the smallest merge step in that plan, a fold of the class plus the longest move it depends on (my reading
  of "one step's merge or transfer at the 1/slots block size, plus that step's fold"); the class's merge seconds / slots
  when the plan has no fold;
- its producer key is (op, merged, the value pieces each device holds after the merge), and y prices only the value
  transfer from those pieces to the need boxes (still a spatial pair); the rows read S_c >= F_p + tail + the pair's
  lag, likewise the tail and contract rows; F_p ends at the producer's last compute task (every one-sided span now
  ends there; the merge after it is the tail);
- chain passing is per value block of the timed family, no longer the untimed representative's whole partial tensor.

**Check** (`c2/c_experts.log`; previous = `c/c_experts.log`, first round; MILP ms, MILP / S1 of the program as written,
MILP / S1 of the resolved program):

| program | MILP previous / now | MILP / S1 program previous / now | MILP / S1 resolved previous / now |
|---|---|---|---|
| ulysses, fsdp+ulysses | 2.057 / 2.057, 2.115 / 2.115 | 0.978, 0.979 (both) | 0.978, 0.979 (both) |
| ring, ring zigzag | 2.938 / 2.938 | 0.740, 0.902 (both) | 0.984 (both) |
| fsdp+ring, zigzag | 2.997 / 2.997 | 0.744, 0.904 (both) | 0.984 (both) |
| agkv, agkv zigzag | 2.153 / 2.153 | 0.667, 0.917 (both) | 0.926 (both) |
| fsdp+agkv, zigzag | 2.212 / 2.212 | 0.673, 0.919 (both) | 0.927 (both) |
| passq, passq zigzag | 4.179 / 3.252 | 1.083 / 0.843, 1.257 / 0.978 | 1.044 / 0.812 |
| fsdp+passq, zigzag | 4.238 / 3.310 | 1.082 / 0.845, 1.253 / 0.979 | 1.043 / 0.815 |
| tpsp, column_split | 3.376 / 3.376 | 0.987 (both) | 0.987 (both) |
| **asynctp chunks 2** | 3.379 / 6.903 | 0.968 / **1.978** | 0.942 / **1.925** |
| **asynctp chunks 4** | 3.356 / 6.839 | 0.963 / **1.963** | 0.965 / **1.967** |
| domino chunks 2 | 7.419 / 7.443 | 0.750 / 0.752 | 0.750 / 0.752 |
| domino chunks 4 | 5.812 / 7.170 | 0.733 / 0.904 | 0.733 / 0.904 |
| **mercury** | 2.783 / 2.554 | 0.959 / 0.880 | 1.157 / **1.062** |
| head_chunked_ulysses | 1.979 / 1.979 | 0.990 (both) | 0.990 (both) |
| cm_asynctp | 12.005 / 4.248 | 2.583 / 0.914 | 2.583 / 0.914 |
| ring_merged_qkv | 2.923 / 2.923 | 0.735 (both) | 0.967 (both) |
| split_kv | 14.999 / 14.999 | 0.934 (both) | 0.997 (both) |

Pass condition: cm_asynctp (0.914) and every passq variant (0.812-0.979) pass; Mercury resolved (1.062) and asynctp
(chunks 2 and 4, a program that passed in the first round) do not.  Stopped; the rule is not changed.

**Why** (`c2/c_diagnose.log`):
- asynctp: the row projection (KV-heads/8 spatial, so partial; sequence chunks 2 / 4 in time, unshifted; merge
  consumer).  All 8 partials of a chunk are computed in the same slot, so every value box's first contributor is device
  0 (rank tie): the one-sided plan folds the whole output there (values held per device [2, 0, ..., 0] / [4, 0, ...]).
  Device 0's one-sided busy: 3,217.5 / 3,256.2 us on the compute stream (folds) and 5,090.1 / 5,142.0 us on its copy
  engine, so T >= its copy-engine sum 5,837.8 / 5,889.7 us against S1's 1,403.5 us; the tail (the smallest step, 7
  pieces into device 0) is 4,153.8 / 2,099.5 us.  In S1 the pieces go to the reader's (the residual add's) sequence
  blocks on all 8 devices.  Cause: the fold site I chose for consumer merges.
- Mercury (resolved: attention KV-heads/4 x s_k/2 zigzag spatial, query chunks s/2 shifted in time, merge chain):
  tail 236.0 us (the smallest fold plus the move it waits on) plus the value transfer to the O projection 78.6 / 104.8
  us (blocking / tail lag).  MILP: attention F 2,000.0 us, O projection S 2,340.8 us; S1: 2,037.1 -> 2,135.7 us, a gap
  of 98.6 us.  A chain passes a device's folded block after that device's last contribution, which for every device but
  the last ends before the attention's last task: the step's move lies before the last slot ends, so fold + move is
  not a lower bound on what follows F_p here.  Cause: my reading of the step (fold + the move it waits on).

**Options (nothing changed).**
1. Consumer-merge site: a reader-independent site that spreads the folds, e.g. each value box split evenly over its
   partial holders (reduce-scatter semantics) with y gathering the values from there; or keep the reader's sites
   through the y pair (untimed representative -> need) for the busy and take only the tail from the timed plan.
2. Tail: in the one-sided plan, the time from the producer's last compute task to the end of the class's last merge
   (what the plan shows after the last slot), instead of the smallest fold plus its move.

D (cost estimate, full space) not started.

Code changes against a100e10:

| file | change |
|---|---|
| `ir_c/milp.py` | search objective T (CE_max, its rows, CE, EPS and the traffic expression removed) |
| `ir_c/search.py` | pool deduped and ranked by T; table without the objective column; `run ... factored` (FSpace / FMILP over the whole space; not run) |
| `ir_c/factored.py` | the merge tail rule (`merged`, `solo_key`, `lower_solo`, `first_sites`, `lowered`, `solo` returning tails, MERGED producer keys, `need_pair(held=)`, FMILP.merge_tail in the block / tail / contract rows, tails in dominance); `count(lower=False)` for D's counting |
| `results/search/step3/c_diagnose.py` | prints the merge tail and the held value layout per edge; every knob variant of a label |

### 12.8 Third round: chain fold tail, consumer merge back on y, the check passes; D

On cb432af (round 2).  Evidence: `results/search/step3/c3/` (`c_experts.log`, `c_diagnose.log`),
`results/search/step3/d/`; `version.txt` covers every round.  milp.py and search.py unchanged in this round (T3 not
rerun).

**Rules (factored.py, the user's decisions as implemented).**
- Chain merge of a timed partial output (slots > 1, merge chain): still the producer's one-sided term on x (its own
  plan passes and folds every slot's blocks; that busy, on S1's engines, stays in the engine rows) with its values'
  layout as the producer key.  Its tail in the block, tail and contract rows is one step's local fold only, the
  smallest fold of the class in that plan, no transfer.  My reading: the y pair from the chain's value layout to the
  reader's need keeps its own lag (the value transfer to the reader is not a chain step).
- Consumer merge of an output partial over a mesh dim: back on the spatial edge y.  Its producer key is the untimed
  interface again; the pair's plan moves every piece to the readers' sites and folds it there (the busy: every piece and
  fold).  With slots > 1 its blocking lag is one slot's tail: the pair's smallest merge step (a fold at a reader plus
  the move it waits on) / n, n the option's time extent on the output's axes (one slot's piece), the pair's lag / n when
  its plan has no fold (my reading of "the last slot's piece move + fold ... measured in the pair's mini plan").
  Linear: per n one block row and one tail row (and the contract row) selected by the x of the producer's options
  with that n, the ordinary rows relaxed by the same x; no variable.  The first-contributor fold site is gone.
- A consumer merge of an output partial over time only (time digits on its contract axes, no mesh dim there) has no
  partial in its untimed interface, so y cannot carry its folds: it stays on x as local folds (each device folds its own
  contributions, the even spread for it), tail = the smallest local fold; the user's fallback, used only here.  A
  consumer merge partial over a mesh dim and over time: y carries the mesh-dim merge, its folds over time are not priced
  (an under-estimate; no evaluation program has one).

**Check** (`c3/c_experts.log`; round 2 = `c2/c_experts.log`): every program <= 1.00 in both columns.

| program | MILP ms round 2 / 3 | MILP / S1 program round 2 / 3 | MILP / S1 resolved round 2 / 3 |
|---|---|---|---|
| ulysses, fsdp+ulysses | 2.057, 2.115 (both) | 0.978, 0.979 (both) | 0.978, 0.979 (both) |
| ring, ring zigzag | 2.938 (both) | 0.740, 0.902 (both) | 0.984 (both) |
| fsdp+ring, zigzag | 2.997 (both) | 0.744, 0.904 (both) | 0.984 (both) |
| agkv, agkv zigzag | 2.153 (both) | 0.667, 0.917 (both) | 0.926 (both) |
| fsdp+agkv, zigzag | 2.212 (both) | 0.673, 0.919 (both) | 0.927 (both) |
| passq, passq zigzag | 3.252 / 2.874 | 0.843 / 0.745, 0.978 / 0.864 | 0.812 / 0.718 |
| fsdp+passq, zigzag | 3.310 / 2.932 | 0.845 / 0.749, 0.979 / 0.867 | 0.815 / 0.722 |
| tpsp, column_split | 3.376 (both) | 0.987 (both) | 0.987 (both) |
| asynctp chunks 2 | 6.903 / 3.379 | 1.978 / 0.968 | 1.925 / 0.942 |
| asynctp chunks 4 | 6.839 / 3.356 | 1.963 / 0.963 | 1.967 / 0.965 |
| domino chunks 2 | 7.443 / 7.196 | 0.752 / 0.727 | 0.752 / 0.727 |
| domino chunks 4 | 7.170 / 5.812 | 0.904 / 0.733 | 0.904 / 0.733 |
| mercury | 2.554 / 2.367 | 0.880 / 0.815 | 1.062 / 0.985 |
| head_chunked_ulysses | 1.979 (both) | 0.990 (both) | 0.990 (both) |
| cm_asynctp | 4.248 / 4.154 | 0.914 / 0.894 | 0.914 / 0.894 |
| ring_merged_qkv | 2.923 (both) | 0.735 (both) | 0.967 (both) |
| split_kv | 14.999 (both) | 0.934 (both) | 0.997 (both) |

`c3/c_diagnose.log` (Mercury, asynctp, passq, cm_asynctp): Mercury's chain tail is now 48.7 us (the smallest fold)
plus the value transfer 78.6 / 104.8 us; cm_asynctp's 59.5 us plus 94.5 us; asynctp's row projection and passq's
attention are consumer merges on y again (their pairs' whole-tensor lags 723.6 us and 341.1 / 1,646.2 us are what the
ordinary rows would use; the slot rows divide the pairs' smallest step by 2 / 4 and 8).  The passq ratios fell to
0.72-0.87 (round 2: 0.81-0.98), a looser bound; not diagnosed further.

**A defect the D sample found (fixed; an implementation error, not a rule).**  The first estimate's sampled MILP was
infeasible (`d/first_estimate_infeasible_sample/`, IIS in `iis_dev.txt` from `iis_dev.py`): milp.MILP's search mode
forces f = 1 on an edge whose chosen pair is fusable (CP3b's maximal-fusion row), and FMILP's time-class row allows f =
1 only when both ends share a time class; with elementwise4 and elementwise5 each sampled to options of different time
classes on a fusable layout pair, the two rows contradict.  Fix: milp.py keeps the search-mode row's handle
(`self.forced`); FMILP replaces it by f >= (the same right side) + sum_k tg[e, k] - 1, tg[e, k] linearized both ways (>=
the x of both ends in class k - 1), so the forced fusion applies only to pairs in one time class.  Fixed mode and the
exact MILP are unchanged; T3 32 passed after it (`tests/t3_round3.log`, every line identical to CP3c's); c_experts
rerun after it with identical numbers (`c3/c_experts.log` is that run).

### 12.9 D: the cost estimate (`results/search/step3/d/`) -- over 1 h, stopped

`d_estimate.py` (C2 flat 8, 1/N weights, objective min T; one process, Gurobi 8 threads): sizes counted over every
skeleton without pricing; a 2% random sample of every op's skeletons (seed 0: 624 skeletons, 5,141 options, 1,650
after dominance, 9,016 pairs) priced, every pair timed; per op the sample's option seconds x its skeleton ratio, per
class the mean pair seconds x its pair count.  A chained output's producer key is its values' layout after the chain,
which needs the plan's lowering: the count bounds it from above by its one-sided plans (23,826) and from below by the
distinct layouts the sample's plans gave (311), so the pairs and their time come as an interval.

| quantity | value |
|---|---|
| skeletons / options before dominance / after (estimated: the sample's kept fraction 1,650 / 5,141) | 30,754 / 257,750 / ~82,700 |
| one-sided plans (relays, chains, local folds) | 37,798 |
| producer keys: exact (untimed interfaces, weight starts, input) + chained (bounds) / need keys | 462 + 311...23,826 / 980 |
| pairs | 22,350 ... 821,591 |
| counting (every skeleton instantiated) | 96 s |
| option pricing | 2,669 s (attention26 1,103, einsum27 603, einsum9 455, einsum11 167, einsum10 150, N_58339 137; one-sided plans are 82-97% of those ops' sample time) |
| pair pricing (mean 7.7 ms per pair in the sample) | 179 ... 8,379 s |
| build (sample 2.8 s, scaled by options + pairs) | 27 ... 236 s |
| rough solve: the sample's MILP (15,653 variables, 1,938 binaries, 21,020 rows, 0 indicators) | 300 s limit hit: root bound 2.305 ms, 120,954 nodes, incumbent 2.490 ms, bound 2.429 ms, gap 2.47% |
| **total** (counting + options + pairs + build + the sample's 300 s solve) | **3,271 ... 11,681 s (55 min ... 3.2 h)** |

The lower end already counts the full space's solve as the sample's 300 s, which is a floor: the 2% sample did not
close its gap in 300 s and the full model has ~50x its options, so the full run would use its 3,600 s limit, and the
total is over 1 h at either end.  Stopped; the full space was not run.  Where the time goes and what would change it
(options for the main session, nothing done):
1. One-sided plans (37,798 lowerings + S1 prices) are most of the option pricing: they are independent and would run in
   parallel (e.g. 16 processes on pro6000: ~3 min for options); pairs likewise (16 processes: 11 s ... 9 min).
2. The chained producer keys: lowering every chained plan (no S1 price) before the pairs fixes their count (between
   311 and 23,826) and so the pair time (the 2% sample's plans gave 311 distinct layouts).
3. The solve: the 2% sample's MILP left a 2.5% gap after 300 s; a full-space solve within 3,600 s is not established.

Code changes against cb432af (round 3):

| file | change |
|---|---|
| `ir_c/factored.py` | merge kinds per output (`Builder.kind`: chain, local, pair); one-sided plans for chains and time-only consumer partials (`own_boxes`, `solo` tails = the smallest fold); consumer merges over a mesh dim on y (`FOption.cm`, `need_pair` records the pair's smallest merge step, FMILP `consumer_merged` / `step` rows per time extent n); the first-contributor site removed; `prune` hashes reads / writes and groups by cm; the forced-fusion row replaced for time classes; per-op pricing times (`op_seconds`, `skeletons`, variants time) |
| `ir_c/milp.py` | the search-mode maximal-fusion row's handle kept (`self.forced`); nothing else |
| `results/search/step3/d_estimate.py` | the sampled estimate (new) |

### 12.10 D, part 2: the full space priced (16 processes) and built, not solved (`results/search/step3/d2/`)

On fc82c0e.  The user approved 8-16 pricing processes on pro6000; its load average was 0.15-2.4 before the runs (192
cores, 1.47 TB of memory available), so 16.  No restriction of the contraction-free ops (the main session's call).

**Parallel pricing (factored.py).**  `FSpace(..., procs=n)`: a forked pool prices options (chunks of 16 skeletons of
one op, each worker with its own Builder per op; representatives' instantiated slots dropped from the returned
options, only their family is read later) and pairs (need_pair per pair key), results taken in the order one process
produces them; dominance and everything after run in the main process.  `prune` is now a skyline per group (options in
order of vector sum, more loop entries first, listing order; dropped when a kept option dominates: same kept set as the
pairwise definition, which dominance's transitivity guarantees and the check below confirms; the quadratic one stays as
`prune_quadratic`).  `save` / `load` pickle the priced space without the case, the machine, the memo and the builders.

**Identity** (`d2_identity.log`; the 2% sample of §12.9, seed 0): procs = 1 (121.4 s) and procs = 16 (14.3 s) give
5,141 options before dominance, 1,650 after, 9,016 pairs, every option field and every pair field equal (==), and the
skyline keeps exactly the pairwise definition's options on every op: 0 differences.

**The full space** (`d2_price.log`, `.json`; pickle `~/aksolve/ir-c-search/step3/d2/space_C2_8.pkl` on pro6000, 173 MB):

| quantity | value |
|---|---|
| skeletons / options before dominance / after | 30,754 / 257,750 / 62,633 |
| producer keys: untimed interfaces, weight starts, case input / chained value layouts | 462 / 2,905 |
| need keys / pairs (exact) | 980 / 113,099 |
| wall time: enumerate / options / dominance / pairs / save / total | 0.5 / 182.2 / 6.5 / 93.5 / 4.1 / 288.3 s |
| worker seconds on options (sum over workers) | attention26 1,076, einsum9 601, einsum27 496, N_58339 179, einsum11 175, einsum10 173, others < 15 each |
| peak RSS | main 4.10 GiB, largest worker 1.78 GiB |

The chained layouts (2,905) sit between §12.9's bounds (311 ... 23,826); pairs per class, largest: the attention output
62,123 (41 + 810 producer keys x 73 need keys), V 25,920, Q 11,610, the O projection's output 3,479, K 2,240, the
merged-QKV product 2,191; every other class <= 1,515 (per-class table in the log).

**The MILP, built, not solved** (`d2_build.log`, `.json`; FMILP search mode, objective min T, from the pickle):
230,894 variables (63,162 binary: x 62,633, f 27, pipe 482, G' and weight starts the rest), 328,720 rows, 16,609,431
nonzeros, 0 general constraints (no SOS, no quadratic); y 113,099, w 49,931, tg 2,997, no overlap binaries; load 9.5 s,
build 68.6 s.

**MIP starts from the 1/N experts** (`d2_build.json`, key `starts`: per program the option of every op, the weight
starts, residents and the fused edges of its fixed solution).  Every program with a 1/N baseline maps (25; heads_x_agkv
and tp_x_sp do not apply on flat 8, as in CP2).  Where dominance removed an expert's own option (einsum9 / 10 / 11 / 27
in the sequence-parallel programs, attention26 in Mercury, einsum9 in the TP ones), the start uses a kept option that
dominates it in the factored model (the log names it).  With x, G' and the weight starts fixed (fusion, pairs and pipes
free), every fixed model is feasible (status 2, 1.5-2.6 s each); MILP T against S1 of the program at its best 1/N
starts (`b/b_baseline.log`), and against S1 of the program the start stands for (FMILP.program(), lowered and priced):

| program | MILP T ms | S1 1/N ms | MILP / S1 | S1 of the start's program | MILP / that S1 |
|---|---|---|---|---|---|
| ulysses, fsdp+ulysses | 2.115 | 2.161 | 0.979 | 2.100 | **1.007** |
| ring / zigzag (and fsdp+) | 2.948 | 4.028 / 3.316 | 0.732 / 0.889 | 3.030 | 0.973 |
| agkv / zigzag (and fsdp+) | 2.163 | 3.288 / 2.407 | 0.658 / 0.899 | 2.342 | 0.923 |
| passq / zigzag (and fsdp+) | 2.932 | 3.917 / 3.383 | 0.748 / 0.867 | 3.992 | 0.734 |
| tpsp, column_split | 3.362 | 3.422 | 0.982 | 3.278 | **1.025** |
| asynctp chunks 2 / 4 | 3.364 / 3.355 | 3.490 / 3.483 | 0.964 / 0.963 | 3.536 / 3.477 | 0.951 / 0.965 |
| domino chunks 2 / 4 | 7.083 / 5.812 | 9.898 / 7.929 | 0.716 / 0.733 | 8.943 / 7.929 | 0.792 / 0.733 |
| mercury | 2.399 | 2.961 | 0.810 | 2.327 | **1.031** |
| head_chunked_ulysses | 2.034 | 2.065 | 0.985 | 2.081 | 0.977 |
| cm_asynctp | 4.152 | 4.648 | 0.893 | 4.648 | 0.893 |
| ring_merged_qkv | 2.968 | 4.076 | 0.728 | 3.122 | 0.951 |
| split_kv | 14.983 | 16.066 | 0.933 | 15.013 | 0.998 |

Every start is <= 1 against its expert's 1/N S1.  Monitor (> 1, not a stop condition here): against the program the
start stands for, ulysses (1.007), tpsp / column_split (1.025) and Mercury (1.031) -- in each the start's program has a
dominating option in place of the expert's, and S1 prices that program below the expert (ulysses 2.100 vs 2.161, tpsp
3.278 vs 3.422, Mercury 2.327 vs 2.961); not diagnosed further.

Wall time of this part: identity 2.5 min, pricing 4.8 min, build and starts 3.0 min.  Not done: the solve (the user's
decision; planned: MIP starts from the experts, MIPGap 0.02, TimeLimit 3600).

Code changes against fc82c0e: `factored.py` (`procs`, `_W`, `_options_task`, `_pair_task`, `_args`, `phase` timings,
`keep_raw`, the skyline `prune` and `prune_quadratic`, `save` / `load`); new `results/search/step3/d2_identity.py`,
`d2_price.py`, `d2_build.py`.

### 12.11 D, part 3: the full-space solve (`results/search/step3/d3/`)

On c278900, the user's settings: the priced space from the pickle, FMILP search mode (min T) rebuilt (load 9.5 s,
build 69.6 s; the §12.10 sizes), the 25 1/N expert starts of `d2/d2_build.json` as Gurobi multi-starts (NumStart 25;
per start every x, the residents, the weight starts, the fused edges), MIPFocus 1, PoolSearchMode 0, PoolSolutions 200,
TimeLimit 600, MIPGap 0.01, Threads 8 (`d3_solve.py`, `d3_solve.log`, `C2_8_factored_gurobi.log`,
`C2_8_factored.json`).  Wall time 10.3 min (start to end of the post-processing).

**1. Does the S1 rank-1 plan beat the 1/N expert baseline (head-chunked Ulysses + fusion, 2.065 ms)?  No.**  The S1
winner is the head-chunked Ulysses start itself (pool 17, MILP 2.034 ms, S1 2.081 ms, "outside"): 15.95 us (0.77%)
slower than the baseline's 2.0648 ms, because its start replaced the expert's Q / K / V projection options by the kept
options that dominate them in the factored model (§12.10) -- einsum9 sequence/8 x (KV heads/2 in t0, query heads/2 in
t1), einsum10 / 11 sequence/8 x KV heads/2 in t0 -- which S1 prices with 4 more launches (19 vs 15 on the critical
device) and 16 us more communication wait; every other component is equal (compute 1.890, merge 0.059, NCCL 0.014, CE
0.707 ms; weights 0.010 GiB, peak 0.24 GiB).  The plan per op (the log lists it): RMSNorm chain sequence/8 fused into
one kernel; Q projection as above; Q RoPE chain sequence/8 x query heads/2 in t0, fused; K RoPE chain sequence/8, fused;
attention KV heads/8 x query heads/2 in t0; O projection sequence/8 x query heads/2 in t0, merge chain; residual add
sequence/8; weights: RMSNorm e/8, q / k / v KV heads/8, o e/8.  T4 on it: ok (error 2.3e-16).  The plans the search
found below the starts (MILP 1.900-1.975 ms) are all worse in S1 (2.264-2.717 ms, MILP / S1 0.74-0.85): their copy
engines are busy 0.77-1.20 ms and wait 0.35-0.64 ms for communication, which the MILP's busy sums do not see as
queueing.

**2. Root LP and memory.**  Deterministic concurrent LP (primal simplex, dual simplex, barrier), solved by barrier (58
iterations, then crossover 0.67 s): root relaxation 1823.522 us, 33,440 iterations, 30.82 s as Gurobi reports it; the
root finished at 150 s elapsed, after 32.5 s of MIP-start processing and 45.2 s of presolve (presolved: 179,755 rows,
221,685 columns, 11.6 M nonzeros, 54,939 binary).  Gurobi MaxMemUsed 5.58 GB (MemUsed 2.23 GB at the end); process
peak RSS 7.02 GiB (space, model and post-processing).

**3. Trajectory.**  Starts: all 25 processed in 32.5 s; two became incumbents -- start 0 (ulysses, 2.115 ms at 1.3 s)
and start 20 (head-chunked Ulysses, 2.034 ms at 27.3 s); for the other 23 Gurobi printed "did not produce a new
incumbent solution" (all 25 are feasible, §12.10, and none is below 2.034).  Incumbent / bound over time (ms):

| runtime s | event |
|---|---|
| 1.3 / 27.3 | start 0: 2.115; start 20: 2.034 (the expected starting incumbent) |
| 150 | root bound 1.8235 |
| 152.9, 154.9 | 2.0286, 1.9753 (first improvements over the starts, from the root heuristics) |
| 200.7, 236.2 | 1.9645, 1.9601 (bound 1.8586 -> 1.8704) |
| 248.1-248.3 | 1.9482, 1.9365, 1.9253, 1.9201, 1.9191 |
| 263.3-279.7 | 1.9169 ... 1.9048 (bound 1.8740; branching from 280 s) |
| 482.7 | 1.9004 (bound 1.8807) |
| 503.0 | stop: gap 0.996% <= MIPGap 1%, status 2, 9,335 nodes, 2,365,948 simplex iterations |

Pool: 19 solutions -> 18 op-option assignments -> 18 signatures (fewer than 20 to re-rank).

**4. Top 18 after the S1 re-rank** (ms; breakdown on the critical device):

| S1 rank | MILP T | S1 | MILP / S1 | label | compute | merge | NCCL | CE | wait comm | wait devices | launches | weights GiB | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.034 | 2.081 | 0.977 | outside | 1.890 | 0.059 | 0.014 | 0.707 | 0.117 | 0.000 | 19 | 0.010 | 0.24 |
| 2 | 2.115 | 2.100 | **1.007** | outside | 1.872 | 0.000 | 0.014 | 0.603 | 0.209 | 0.005 | 18 | 0.010 | 0.24 |
| 3 | 1.915 | 2.264 | 0.846 | outside | 1.899 | 0.000 | 0.014 | 0.774 | 0.351 | 0.000 | 20 | 0.010 | 0.22 |
| 4 | 1.912 | 2.264 | 0.844 | outside | 1.899 | 0.000 | 0.014 | 0.771 | 0.351 | 0.000 | 26 | 0.010 | 0.20 |
| 5 | 1.917 | 2.355 | 0.814 | outside | 1.903 | 0.000 | 0.014 | 0.893 | 0.438 | 0.000 | 20 | 0.010 | 0.24 |
| 6 | 1.905 | 2.358 | 0.808 | outside | 1.892 | 0.000 | 0.014 | 0.858 | 0.439 | 0.013 | 28 | 0.010 | 0.19 |
| 7 | 1.919 | 2.397 | 0.800 | outside | 1.905 | 0.000 | 0.014 | 0.950 | 0.478 | 0.000 | 20 | 0.010 | 0.25 |
| 8 | 1.920 | 2.405 | 0.799 | outside | 1.907 | 0.000 | 0.195 | 0.647 | 0.259 | 0.043 | 26 | 0.010 | 0.23 |
| 9 | 1.907 | 2.425 | 0.786 | outside | 1.894 | 0.000 | 0.014 | 0.936 | 0.517 | 0.000 | 36 | 0.010 | 0.20 |
| 10 | 1.906 | 2.427 | 0.785 | outside | 1.893 | 0.000 | 0.014 | 0.916 | 0.521 | 0.000 | 35 | 0.010 | 0.20 |
| 11 | 1.960 | 2.458 | 0.797 | outside | 1.888 | 0.200 | 0.014 | 1.044 | 0.357 | 0.000 | 25 | 0.010 | 0.26 |
| 12 | 1.975 | 2.478 | 0.797 | outside | 1.885 | 0.224 | 0.014 | 0.974 | 0.355 | 0.000 | 30 | 0.010 | 0.26 |
| 13 | 1.900 | 2.557 | 0.743 | outside | 1.887 | 0.000 | 0.014 | 0.993 | 0.615 | 0.042 | 26 | 0.010 | 0.21 |
| 14 | 1.925 | 2.559 | 0.752 | outside | 1.912 | 0.000 | 0.014 | 1.111 | 0.611 | 0.021 | 26 | 0.010 | 0.23 |
| 15 | 1.965 | 2.570 | 0.764 | outside | 1.892 | 0.200 | 0.014 | 1.022 | 0.464 | 0.000 | 26 | 0.010 | 0.26 |
| 16 | 1.936 | 2.582 | 0.750 | outside | 1.893 | 0.000 | 0.014 | 0.923 | 0.595 | 0.080 | 22 | 0.010 | 0.23 |
| 17 | 1.948 | 2.619 | 0.744 | outside | 1.885 | 0.000 | 0.014 | 0.916 | 0.640 | 0.079 | 20 | 0.010 | 0.24 |
| 18 | 2.029 | 2.717 | 0.747 | outside | 1.885 | 0.224 | 0.014 | 1.204 | 0.594 | 0.000 | 32 | 0.010 | 0.26 |

Monitor: one plan above 1, rank 2 (the ulysses start with its dominating options, 1.007; within the ~3% the user
accepts).  The MILP's order inside the pool is the reverse of S1's for the new plans: the lowest MILP T (1.900) is
13th in S1 (2.557).

### 12.12 D, part 4: CE interval rows, slots-aware dominance, solves with and without starts (`step3/d4/`)

On db5963b.  Wall time 33 min (T3, c_experts and the re-pricing in parallel, then the build, then the two solves one
after the other).

**CE interval lower bounds (milp.py, shared by the exact and the factored MILP).**  S_b >= S_a for adjacent ops in
stream order (33 rows: the CP3c stream rows did not imply it when a pair interleaves).  Per device d and ops in stream
order: prefix rows F_k >= the CE seconds on d of every transfer ending by F_k; interval rows F_k - S_j >= the CE seconds
on d of every transfer starting no earlier than S_j and ending by F_k (j < k).  A pair's transfer (its ("copy", d) busy,
as S1 attributes it) starts no earlier than its producer's S (a case input or 1/N weight start: prefix rows only) and is
counted as ending by the F of its need class's latest reader in stream order (a need class shared by several readers
ends by the first chosen one's F, which is <= the latest one's; the latest is the valid choice without a variable).
One-sided CE: a relay's forwards end before its op's last task (interval [o, o]); a chain's passing -- the exact
encoding's Space.own and the factored option's one-sided CE of a chained output -- can end after the producer's last
task but before a reader of the values starts, so it is counted from the producer to the latest reader of its class
(the request said [o, o]; that premise fails for a chain's last pass); a chained class no op reads (a case output) is
left out (its passing ends by T).  One continuous variable per (start op, end op, device) with one defining row; the
contract's fetches end by T and are not in these rows.  Added on the full space: 448 variables, 5,161 rows (33
monotone, 448 defining with 1,046,653 nonzeros, 256 prefix and 4,424 interval rows with 78,944 nonzeros).

**Validity.**  T3 32 passed (`d4/t3.log`); 27 lines identical to CP3c, 5 tighter: asynctp chunks 4 0.926 -> 0.969,
cm_asynctp 0.779 -> 0.998, random seeds 0 / 1 / 2 0.716 / 0.755 / 0.866 -> 0.805 / 0.898 / 0.873; no MILP > S1.
c_experts (`d4/c_experts.log`): every program <= 1.00 in both columns (largest 0.997); changes against round 3: domino
chunks 4 5.812 -> 6.502 ms, cm_asynctp 4.154 -> 4.191, split_kv 14.999 -> 14.997 (within MIPGap 1e-4).

**Slots-aware dominance (factored.py).**  The slot count is the first component of the dominance vector, so an option
with more slots never dominates one with fewer.  Re-priced with 16 processes (`d4/price.log`: 284.5 s, the same
skeletons, options before dominance, keys and pairs as §12.10): 64,080 options after dominance (62,633 before the fix).
MIP starts (`d4/build.log`): every expert's own options survive except Mercury's attention (option 19938 dominates it,
with no more slots), so 24 of 25 starts map without substitution; every fixed start is feasible and <= 1 against its
1/N S1 (largest 0.986); against the start's own program only Mercury is above 1 (1.025, the substitution case).  The
head-chunked Ulysses start now stands for the expert program itself (MILP 2.034, S1 2.065).  Model: 232,789 variables,
64,609 binary, 337,566 rows, 17,969,922 nonzeros, 0 general constraints; build 76.6 s.

**The two solves** (`d4/starts/`, `d4/nostart/`; D3's settings, the control without NumStart):

| | D3 (§12.11) | D4 with the 25 starts | D4 control, no starts |
|---|---|---|---|
| S1 rank-1 plan of the re-ranked pool | 2.081 ms (the head-chunked start) | 2.256 ms (searched) | 2.276 ms (searched) |
| beats 2.065? | no | no | no |
| Spearman(MILP T, S1), re-ranked plans | 0.127 (18) | 0.502 (20) | -0.118 (15 priced) |
| MILP / S1 of the searched plans | 0.74-0.85 | 0.658-0.855 | 0.607-0.871 |
| root bound / root LP seconds / root done at | 1823.52 us / 30.8 / 150 s | 1823.66 / 47.0 / 187 s | 1823.56 / 56.4 / 121 s |
| starts processed / became incumbents | 25 / 2 | 25 / 2 (2.115 at 1.5 s, 2.034 at 31.0 s) | - |
| first incumbent / first below 2.034 | 1.3 s / 152.9 s | 1.5 s / 193.5 s | 64.3 s (8.21 ms) / 130.1 s |
| final T / bound / gap / nodes / status | 1.9004 / 1.8815 / 0.996% / 9,335 / optimal | 1.9021 / 1.8832 / 0.995% / 1,333 / optimal | 1.9038 / 1.8772 / 1.40% / 152 / time limit |
| solve seconds | 503 | 429 | 600 |
| MaxMemUsed / peak RSS | 5.58 GB / 7.02 GiB | 5.73 GB / 6.87 GiB | 7.08 GB / 7.01 GiB |
| pool / assignments / signatures | 19 / 18 / 18 | 26 / 25 / 24 | 19 / 16 / 16 |

With the starts, the starts themselves fall out of the re-rank: the 20 lowest MILP T of the 24 signatures are all
searched plans (MILP 1.902-2.000 ms), so the head-chunked start (MILP 2.034, S1 2.065) and the ulysses start (2.115 /
2.161) are not re-priced by the S1 step; the best S1 plan the run holds is still the head-chunked start, i.e. the
baseline.  The CE interval rows did not raise the root bound (+0.1 us) nor the MILP / S1 of the CE-heavy plans: their
S1 time is copy-engine waiting (wait comm 0.22-0.77 ms on the critical device), which busy sums per interval do not
see either.  The control's first heuristic plan (MILP 8.211 ms) fails S1: "kernel k2 on device 0: 4 tasks with a
contraction, a merge or several blocks of one op" (a fused group S1 rejects; reported, not diagnosed).  T4 on both
S1 winners: ok.

S1 winners: with starts (pool 6, MILP 1.917, S1 2.256: compute 1.890, CE 0.743, wait comm 0.306, wait devices 0.045
ms, 28 launches): RMSNorm chain sequence/8 fused; Q projection sequence/8 with the Q weight relayed over KV heads/8 in
t0 (a collective-matmul ring on the weight); K / V projections sequence/4 x KV heads/2; Q RoPE sequence/8 x KV heads/2
in t0, fused; K RoPE sequence/8, fused; attention KV heads/4 x sequence/2 (zigzag) with KV heads/2 in t0, V hoisted; O
projection sequence/8 with e/2 in t0 and e/4 in t1; residual add sequence/8.  Control (pool 0, MILP 1.904, S1 2.276):
the same Q projection relay; K / V projections sequence/8 x KV heads/2 in t0; both RoPE chains sequence/2 x KV
heads/4, fused; attention sequence/2 (zigzag) x KV heads/4; the same O projection.

Top tables: `d4/starts/d4_solve.log`, `d4/nostart/d4_solve.log` (20 and 15 + 1 rows, every column of §12.11; flags:
none above 1 in either).

Code changes against db5963b: `milp.py` (`_ce_intervals`, `_local_ce` hook, `_lin`), `factored.py` (`_local_ce`, the
slot count in `_vector`), `results/search/step3/d2_build.py` (records the CE row counts), new
`results/search/step3/d4_solve.py` (d3_solve.py + the no-start control + Spearman + the CE counts).

### 12.13 D, part 5 (diagnosis only): where the searched plans' communication wait comes from (`step3/d5/`)

On f318bd6, nothing changed in rules, MILP rows or S1.  `d5_diag.py` (`d5/d5_diag.log`): plans A = d4/starts S1
rank 1, B = d4/nostart S1 rank 1, C = D3's MILP-best plan; each lowered and priced by S1, its critical path traced from
the critical device's last launch back along Node.after, a counterfactual S1 with every copy-engine queue in need order
(a subclass of cost._Run in the script), and its x (with its weight starts, residents and fused edges) fixed in the D4
factored MILP.

**1. Critical path per class** (us; they sum to the S1 makespan):

| plan | MILP T | S1 | compute / merge on the critical device | (i) transfer latency on the path | (ii) CE queueing | (iii) other devices |
|---|---|---|---|---|---|---|
| A | 1.917 ms | 2.256 ms | 213.6 | 289.8 | 232.9 | 1,519.4 |
| B | 1.904 | 2.276 | 322.2 | 275.7 | 329.6 | 1,349.0 |
| C | 1.900 (D3; 1.961 in the D4 model) | 2.557 | 213.6 | 324.5 | 544.9 | 1,474.6 |

- (ii) is the transfers a needed transfer waited behind in its receiving device's CE queue.  In all three it is mostly
  the O projection's weight gathers (A: 7 x 15.0 us on device 3, needed by einsum27 at 2,010-2,165 us; C: 8 x 37.1 us),
  then the k / v weight gathers and cos / sin, sitting in front of the Q projection's weight and of E_000010 (the
  normalized input to the K / V projections, needed at 267-310 us in A).  They are first because S1 runs a CE queue in
  the plan's (step, position) order and the lowering puts a move at the first step its source exists (Builder runs
  every task at its earliest dataflow step): a 1/N weight exists at step 0, so its gather is issued at steps 0-7
  whatever its reader's step (einsum27 runs at step 27); E_000010 at step 10, E_000016 (V) at step 12 in front of the Q
  weight at step 13 on device 6 in A.
- (i) on the path against the MILP's pair lag for that class: E_000010 94.5 us in S1, 94.5 in the MILP (equal); Q
  (E_000025) 59.8 / 49.5 in S1, 78.6 / 49.5 blocking lag in the MILP (covered); the attention output to the O
  projection (E_000033) 119.7 / 104.8 / 104.8 us on the path in S1, a blocking lag of 0.0 in the MILP (its tail lag is
  104.8): the pair's blocking lag is the minimum over reader devices and some reader device holds its rows already, so
  the MILP lets the O projection start right after the attention, while S1's critical device waits the full transfer.
- (iii) is mostly the attention on another device (A: 2 x 634.9 us on device 4 from 652.7 us; B: 1,260.6 us on
  device 6; C: 1,261.4 us on device 4) whose start was itself pushed by the CE queueing on that device's path (the Q
  projection's inputs above); the MILP's attention ends at 1,704 / 1,690 / 1,748 us against S1's 1,922 / 1,958 / 2,239.

**2. Counterfactual and the CE rows.**  With every CE queue ordered by its transfers' need (the first launch on the
receiving device that depends on it; weight gathers therefore by their first reader): A 2.256 -> 2.136 ms (wait comm
306.2 -> 192.5 us), B 2.276 -> 2.163 (379.6 -> 262.8), C 2.557 -> 2.317 (615.2 -> 392.9): 113-240 us of the
makespan and 31-37% of the wait go; S1 stays 11-18% above the MILP (2.136 vs 1.917, 2.163 vs 1.904, 2.317 vs 1.961).
The CE rows in the MILP solution (S1's critical device, 585 rows each; `d5_diag.log`): tight are 3 / 3 / 6 -- the
intervals between the unused merged-QKV alternatives (both sides 0) and, in C, the prefix rows of three ops of the
RoPE chains (elementwise14, 21, 24: the cumulative CE of the early gathers binds there); the next smallest slacks,
1.6-4.3 us, are on short intervals of adjacent early ops (not separated here into intervals with and without CE
inside); the intervals that end at the last op are slack
by 1,429 / 1,440 / 1,483 us (`d5_diag_first_run.log`, whose slack column lists the largest slacks, not the smallest as
its label says).  Each device's CE busy (743 / 711 / 993 us) is well below the windows that set the makespan.  So the
late queueing is not a CE capacity limit the MILP lacks: about a third of the wait is the issue order (the lowering
issues a move at the first step its source exists, and S1 serves a CE queue in plan order), and the rest is latency
on the path that the MILP's pair lags under-state (the min-over-readers blocking lag of the attention output, 0 vs
105-120 us) and its knock-on delays on the other devices' attention.

**3. The rejected plan** (d4/nostart, MILP 8.211 ms): S1's kernel k2 on device 0 holds Compute elementwise0 (step 2),
elementwise1 (3), rowwise2 (4) and a Merge of E_000003 (5).  The fused group group:elementwise0 has elementwise0,
elementwise1 and rowwise2 with digits e/4 (mesh) x s/2 (mesh) x e/2 (t0) x e/2 (t1); rowwise2 reduces e, which the
digits split, so its output is partial, merged by chain, and lower.chain emits the chain's folds as Merge tasks in the
family's kernel (`self.kernel(fam, dev, k)`) -- a fused group's kernel.  S1's rule (cost._Run.kernels): a kernel of
several tasks may hold only Computes of contraction-free ops, one block per op; a Merge in it is rejected.  The fusion
candidates (Space.fusable, which FSpace inherits) check that both ends' ops are contraction-free by kind (rowwise is not
in CONTRACTING) and that the producer's output is not partial, not the consumer's: a contraction-free op that reduces
over a split axis (a rowwise with a partial output) can join a group, and its own merge then lands in the group's
kernel.  Not fixed.

## 13. CE-first move realization: S1 and the MILP on one option set (2026-12-09; `step3/realization/`)

User-approved rule (coordinator, 2026-12-09), on e4a478a.  Why: on 8xH100 NVSwitch an NCCL collective runs on the
compute stream and measured slower than the CE moves it replaces (h vs d 3.907 vs 3.599 ms), while S1's per-group
choice `min(options, key=total)` in isolation took NCCL where it looked cheaper alone (h100_anchor NOTES 8.10).

### 13.1 The rule and the code

- **S1** (`common/cost.py`): `_group` builds every group on `"ce"` (cost.py:501; the isolated `total` and the per-move
  fold sums it needed are gone).  `price` (cost.py:834): one all-CE replay, then the reducing classes
  (`reducing_units`, cost.py:856: a group with `nccl:reduce-scatter` or `nccl:all-reduce`; `_group` gives at most one
  of the two) are tried one at a time on their NCCL option, kept when the full replay's makespan decreases, repeated
  until no flip helps.  A non-reducing group (all-gather, all-to-all, rotation, p2p) is never flipped.  Its NCCL
  options stay in `Group.options` (the report, and `realized=`), unused by the search.
- **Flip unit: one tensor class, not one group** (a deviation from the task's wording).  The MILP prices a class's
  moves to one reader as one pair with one realization binary, so a per-group S1 choice that splits a class (some
  chunks NCCL, some CE) is outside the MILP's set and T3's MILP <= S1 at a fixed program would no longer hold by
  construction.  Effect on the 11 plans (`group_flip.py`, `group_flip.log`): only k has a class with more than one
  reducing group (E_000036, 4 chunks); per class S1 = 4.192 ms (all CE, 2 replays), per group 4.155 ms (the chunk at
  step 22 on NCCL, 8 replays).  The others have at most one reducing group per class (same result by construction).
- **`realized=`** now prices the named groups as given and every other on CE, without the search.
- **MILP** (`milp.py`; `factored.py` inherits it): `Pair.nccl` (price.py:82) is the pair re-read with its reducing
  groups on NCCL (`price.realizations`, price.py:266: one more mini-plan replay per pair with a reducing group;
  `factored.need_pair` uses it, factored.py:517).  Per such pair a binary `yr <= y` (milp.py:271); `variants`
  (milp.py:308) gives every pair term as (y - yr) x the CE pair + yr x the NCCL pair, a reader's w split the same way
  (wr = w AND yr, three rows).  Used in the engine sums, the blocking / first / tail lags, the stream inflow and its
  big-M, the case-input and contract rows, the CE interval rows (exact `milp.py`); in `factored.py` the edge rows,
  the slot rows and the contract rows (`lags` / `step` take the realization, factored.py:772, 795).  The CE interval
  rows and the slots-aware dominance of D4 are unchanged.
- **`copy_src` engine** (milp.py:119): the calibration commit e4a478a made every CE node also hold its source's
  ("copy_src", src) queue (cost.py:622), which the pairs' busy then carries, but the MILP's engine dict had only
  compute and copy: every MILP build raised `KeyError: ('copy_src', d)` at e4a478a itself
  (`c_experts_e4a478a_ulysses.log`, run on `git archive e4a478a`; first runs of this task: `t3_first_run.log`,
  `c_experts_first_run.log`, all 32 / all programs).  Fixed by one more engine row per device, T >= the copy-source
  busy sum (S1 serializes that queue, so the row is a valid relaxation; T3 compares it with S1's busy).
- `test_search.py` `milp_terms` reads the pair terms through `variants` (the T3 term comparison follows yr); no other
  test changed.

### 13.2 Validation 1: the anchor's seven and the held-out i, j, k, l re-priced (pro6000, model only)

`summary.py` (`summary.log`, `summary.json`): S1 under the new rule, measured = h100_calib timing_v2 (a-g) and
heldout/timing (i-l), components on the critical device (ms), replays = `_Run`s the flip search built:

| plan | S1 ms | measured ms | compute / merge / NCCL / idle (wait comm, wait dev) / CE busy / launches | replays | reducing classes -> NCCL |
|---|---|---|---|---|---|
| a d3_winner | 3.373 | 3.704 | 2.947 / 0.059 / 0.000 / 0.367 (0.367, 0.000) / 0.919 / 44 | 1 | 0 |
| b cp3c_k_rope_after_a2a | 3.145 | 3.644 | 2.937 / 0.059 / 0.000 / 0.148 (0.148, 0.000) / 1.033 / 40 | 1 | 0 |
| c head_chunked_ulysses | 3.100 | 3.653 | 2.932 / 0.059 / 0.000 / 0.108 (0.108, 0.000) / 0.919 / 40 | 1 | 0 |
| d ulysses | 3.036 | 3.599 | 2.744 / 0.000 / 0.000 / 0.292 (0.292, 0.000) / 0.753 / 29 | 1 | 0 |
| e agkv_zigzag | 3.294 | 3.862 | 2.771 / 0.000 / 0.000 / 0.523 (0.506, 0.016) / 0.999 / 30 | 1 | 0 |
| f ring_zigzag | 4.255 | 4.775 | 3.447 / 0.500 / 0.000 / 0.309 (0.257, 0.051) / 1.105 / 43 | 1 | 0 |
| g mercury | 4.115 | 4.738 | 1.937 / 0.000 / 0.000 / 2.178 (0.458, 1.721) / 0.788 / 29 | 1 | 0 |
| i passq_zigzag | 4.133 | 5.829 | 3.467 / 0.341 / 0.000 / 0.326 (0.326, 0.000) / 2.666 / 38 | 1 | 0 |
| j tpsp | 4.287 | 5.356 | 2.890 / 0.000 / 0.724 / 0.674 (0.674, 0.000) / 0.820 / 31 | 2 | 1 -> E_000036 reduce-scatter |
| k asynctp_chunks4 | 4.192 | 6.228 | 2.917 / 0.466 / 0.000 / 0.809 (0.809, 0.000) / 1.759 / 45 | 2 | 1 -> none (stays CE) |
| l d4_winner | 3.724 | 4.341 | 3.015 / 0.000 / 0.000 / 0.709 (0.674, 0.035) / 0.855 / 51 | 1 | 0 |

- Spearman(measured, S1): seven **0.929** (S1 d < c < b < e < a < g < f; measured d < b < c < a < e < g < f); four
  **0.400** (S1 l < i < k < j; measured l < j < i < k); eleven **0.909**.  d first among the seven: yes; a, b, c
  above d: yes.
- The seven's S1 at the executed realizations (`reprice_anchor.log`, `realized=`) equals R2's
  (`h100_calib/reprice/reprice_anchor.json`) bit for bit on all seven (makespan and breakdown), and the held-out four
  at theirs equal their frozen plan-JSON S1 (`reprice_heldout.log`: 4.133 / 4.396 / 4.553 / 3.693; Spearman 0.800).
  So the rest of S1 is unchanged; the new numbers differ only by realization.
- Under the new rule the seven differ from their executed realization in one group each: the layer-input RMSNorm
  weight gather (executed `nccl:all-to-all`, now CE): a +30.6, b +30.6, c -13.8, d -13.8, e 0, f 0, g -13.8 us (l +30.6).  The held-out
  four differ more and their measurement ran the other realization: i's k / v projection weight gathers and j / k's
  cos / sin gathers ran on NCCL (all-gather, outside the new space, as h's), and k's four reduce-scatter chunks ran on
  NCCL where S1 now keeps CE (4.553 -> 4.192 ms: CE busy 1.759 ms, receiver folds 0.466 ms on device 0; the CE
  realization of k was never measured).  The drop from 0.800 to 0.400 on the four is k moving below j (with k at its
  executed-realization S1, 4.553, the order is l < i < j < k again).
  `spearman.py` (h100_calib/heldout) reads the held-out plans' frozen S1, so it cannot price the new rule; the four
  and the eleven are computed by `summary.py` with the same `summary.spearman`.

### 13.3 `price(realized=)`

S1's own choice does not reproduce the executed realizations (`summary.log`, last block; `reprice_*.log`, "groups it
realizes otherwise"): every plan's `layer_input_layernorm_weight` (all-gather kind, executed `nccl:all-to-all`, S1 CE);
i: `layer_self_attn_k_proj_weight`, `layer_self_attn_v_proj_weight` (executed `nccl:all-gather`); j: `cos`, `sin`
(`nccl:all-gather`); k: `cos`, `sin` and `E_000036_a1684ef83d` (4 chunks, executed `nccl:reduce-scatter`, S1 CE).  The
first three are non-reducing groups the harness ran on NCCL, outside the new space by the rule.  `realized=` and its
use in `h100_anchor/reprice.py` are kept (reprice.py unchanged).

### 13.4 Validation 2: T3 (32 programs) and c_experts

**T3** (`t3.log`, after the copy_src fix): **29 passed, 3 failed** (tpsp, tpsp fused, column_split).  The three fail
T3's transfer-term equality (test_search.py:165), not the bound: at the fixed program the MILP chose E_000036's
reduce-scatter pair on CE (yr = 0) while S1's whole-plan search moved that class to NCCL, so the MILP's copy-engine
term (673.7 us on device 4) meets S1's 0.  `t3_realization.py` (`t3_realization.log`; T3's own solve / s1_terms /
milp_terms / inexact, the checks reported instead of asserted) re-solves each program that has a yr with yr fixed to
S1's realization:

| program | yr free: MILP / S1 ms (ratio), MILP's yr vs S1 | yr = S1's: MILP ms, ratio, compute / savings / transfer / engine diffs, interleave violations |
|---|---|---|
| tpsp {} | 3.686 / 4.287 (0.860), CE vs NCCL | 3.897, 0.909, 0 / 0 / 0 / 0, 0 |
| tpsp {} fused | 3.383 / 4.042 (0.837), CE vs NCCL | 3.594, 0.889, 0 / 0 / 0 / 0, 0 |
| column_split {} | 3.686 / 4.287 (0.860), CE vs NCCL | 3.897, 0.909, 0 / 0 / 0 / 0, 0 |
| asynctp {'chunks': 2} | 3.690 / 4.261 (0.866), CE vs CE | 3.690, 0.866, 0 / 0 / 0 / 0, 0 |
| asynctp {'chunks': 4} | 3.862 / 4.192 (0.921), CE vs CE | 3.862, 0.921, 0 / 0 / 0 / 0, 0 |

Only these five T3 programs have a pair with a reducing group.  So in S1's realization every T3 check holds on all 32,
and MILP <= S1 holds on all 32 with yr free (largest ratio 1.000: ring {}, fsdp+ring {}, ring_merged_qkv {}; then
cm_asynctp 0.987).  The MILP and S1 disagree on the realization of tpsp's reduce-scatter: in the
relaxation the CE moves and receiver folds of E_000036 cost less than NCCL on the compute stream (3.686 vs 3.897 ms),
in S1's replay more (the search moved the class to NCCL because that full replay, 4.287 ms, was shorter than the
all-CE one).  The test was not changed
beyond `milp_terms`; whether T3 should compare terms in S1's realization (as `t3_realization.py` does) is open (13.6).

**c_experts** (`c_experts.log`, `c_experts.json`): 25 of 27 programs build and solve; **no MILP / S1 above 1**, for
the program as written or the resolved one (largest 0.972, head_chunked_ulysses).  heads_x_agkv and tp_x_sp raise
`ValueError: not enough values to unpack`, as in D4 (`d4/c_experts.log`).  The D4 numbers were priced before the H100
calibration, so the two runs differ in more than the realization rule and are not compared here.

First runs (`t3_first_run.log`, `c_experts_first_run.log`): every program raised `KeyError: ('copy_src', d)`
(13.1); `c_experts_e4a478a_ulysses.log` shows the same error on unchanged e4a478a.

### 13.5 Validation 3: `common/test_cost.py` against e4a478a

Same environment, same command (`pytest -q -rA`), the e4a478a tree from `git archive` (`test_cost_e4a478a.log`) and
this change (`test_cost.log`): both 17 passed, 6 failed, the same six (the known T1 failures by design,
h100_anchor NOTES 8.7), with identical failure messages.  The only output that changed is T2's timeline printout
(makespan on the critical device): C2 ulysses 3.032 -> 3.036 ms (nccl 0.107 -> 0.000, CE 0.245 -> 0.359), C2 tpsp
4.383 -> 4.287 (nccl 0.819 -> 0.724), C5 tpsp 11.647 -> 11.527 (nccl 1.364 -> 1.244), C5 agkv[absorb] 42.286 ->
42.246 (nccl 0.040 -> 0.000).

### 13.6 Open points (for review; nothing started)

1. Flip unit (13.1): per class (implemented, MILP-consistent) vs per group (the wording; k 4.155 vs 4.192 ms).
2. T3's transfer-term check when the MILP and S1 choose different realizations: proposal -- keep the bound and
   interleave asserts with yr free, compare the terms with yr fixed to S1's realization (a second solve, as
   `t3_realization.py`); not done (a test change).
3. The MILP prefers CE for tpsp's reduce-scatter where S1's replay prefers NCCL (13.4): the relaxation under-states the
   CE realization's path cost, the same direction as D5's pair-lag finding.
4. The held-out Spearman under the new rule (0.400 on four) compares S1 in a realization the harness did not run for
   i, j and k; the anchor's seven are unaffected (0.929).
5. `common/COST_MODEL.md` section 4.3 still describes the per-group isolated choice (outside the files this task may
   edit).
6. Pair pricing now replays each pair with a reducing group twice; the C2 full-search pricing estimate must be
   re-sampled with this code (the D4 pickles were priced with the old rule).

Code version: HEAD e4a478a plus `realization/code.diff` (`version.txt`: diff stat, sha256 of every file).  Every log
starts with its own header (date, host, python / gurobipy, sha256 of the code and tables it ran, env, command).  The
first chain (`chain_r.sh`: reprice, summary, test_cost, first T3 / c_experts) ran milp.py without the copy_src row
(sha256 d4da3159...; it is not imported by the pricing runs or test_cost); T3, c_experts and t3_realization ran the
final milp.py (7ebac626...); cost.py is the same in every run (05cd4f2c...).  Remote: pro6000
`~/aksolve/ir-c-search/step3/{source,base_e4a478a,final/realization}`.

## 14. D6: the C2 flat 8 full search on the committed code and tables (HEAD 317c844; `step3/d6/`)

The coordinator's task (2026-12-09): the full factored space of C2 flat 8 priced again (the attention table of 317c844
and the CE-first realization of 76397da changed prices; the D4 pickles are not reused), searched with and without the
25 expert MIP starts (MIPFocus 1, PoolSearchMode 0, PoolSolutions 200, TimeLimit 600, MIPGap 0.01, Threads 8; Gurobi
on pro6000; options and pairs priced by 16 processes as in D2-D4; CE interval rows and slots-aware dominance on), the
attention pieces priced by the roofline (Blocks.fallback) asserted 0 over everything priced, and the plans to time
on the H100 box written in the anchor's format.

### 14.1 Code changes (against 317c844; `d6/code.diff`)

- `factored.py`: the pricing workers (`_options_task`, `_pair_task`) return the attention pieces they priced by the
  roofline (their Blocks.fallback delta) and `FSpace` adds them to its own `blocks.fallback`; before, a forked worker's
  count was lost, so the assert could not cover parallel pricing.  Nothing priced changes (`d2_identity.log`: the 2%
  sample with procs = 1 and 16, 5,141 / 1,653 options, 9,016 pairs, 0 differences).
- Reporting only, in the step-3 scripts the run uses: `d2_price.py`, `d2_build.py`, `b_baseline.py` (per task, summed
  over its workers) and `d4_solve.py` print the roofline count of what they priced and exit 1 when it is not 0;
  `d4_solve.py` also gives each re-ranked row its signature's short hash (sha1 of `Signature.key`).
- New `d6_plans.py`: the plans to time (14.5).

### 14.2 The sampled estimate (`d6/estimate/`): 32.7 ... 56.9 min, under 1 h, so run

`d_estimate.py` (2% of every op's skeletons, seed 0, one process; `d_estimate.log`): 624 skeletons, 5,141 options,
1,653 after dominance, 9,016 pairs priced in 56.8 + 73.5 s (8.15 ms per pair; 7.7 in D, the second realization replay
of pairs with a reducing group); full space by count 30,754 skeletons, 257,750 options, pairs 22,350 ... 821,591 (the
chained producer keys between 311 and 23,826); one-process estimate options 2,800 s, pairs 188 ... 8,837 s, build 22
... 190 s; the sample's MILP (16,467 variables, 2,078 binaries) solved to gap 0 in 22.7 s.  `d2_identity.py 16`
(`d2_identity.log`): the same sample with procs = 1 / 16: options 57.1 / 8.6 s (6.63x), pairs 72.3 / 7.9 s (9.13x).
`b_baseline.json`: 388 plans lowered and priced in 15 s on 8 processes (0.32 s per plan in one process).

| part (`estimate/total.py`, `total.log`) | seconds |
|---|---|
| pricing, 16 processes: options 2,800 / 6.63 + pairs (188 ... 8,837) / 9.13 + dominance (sample 0.11 s x 50) | 449 ... 1,396 |
| three loads + builds (d2_build, two solves), each 22 ... 190 | 66 ... 571 |
| 25 fixed start solves at 3 s (an assumption from D2 / D4's 1.5-2.6 s, not sampled) + their S1 | 83 |
| two solves at TimeLimit | 1,200 |
| post per solve: 200 pool plans lowered + 20 S1 prices, 0.32 s each; d6_plans ~70 plans | 139 + 22 |
| **total** | **1,959 ... 3,411 (32.7 ... 56.9 min)** |

### 14.3 The run (`chain_d6.sh`; 02:57-03:15 UTC, 18.4 min; both solves stopped at the 1% gap, not at the limit)

**Pricing** (`price.log`, `price.json`; 16 processes; pickle `~/aksolve/ir-c-search/step3/d6/space_C2_8.pkl`, 187 MB):
30,754 skeletons, 257,750 options, 62,830 after dominance (D4 64,080), 462 producer keys + 2,905 chained layouts,
980 need keys, 113,099 pairs (as D2 / D4); wall: enumerate 0.3, options 191.2, dominance 6.5, pairs 101.2, save 4.2,
total 304.9 s; peak RSS main 4.10 GiB, largest worker 0.82 GiB.  **Roofline attention pieces: 0** (options and pairs,
the workers' counts included).

**The MILP** (`build.log`, `build.json`): 232,040 variables (63,580 binary: x 62,830, f 27, pipe 482, the rest G',
weight starts and the realization binaries yr), 335,141 rows, 18,803,674 nonzeros, 0 general constraints; y 113,099,
w 49,931, tg 2,997; CE interval rows: 33 monotone, 464 CE variables and definitions (1,071,491 nonzeros), 256 prefix
and 4,448 interval rows; load 9.6 s, build 56.2 s.  **The 25 starts** all map (Mercury's attention option was removed
by dominance; its start uses option 19335, which dominates it), every fixed model is feasible (2.0-3.3 s each), every
MILP T <= its expert's 1/N S1 (largest 0.909, head_chunked_ulysses) and <= S1 of the program the start stands for
(largest 0.934, the ring family);
roofline pieces of those S1 prices: 0.

**The two solves** (`starts/`, `nostart/`: `d4_solve.log`, `C2_8_factored_gurobi.log`, `C2_8_factored.json`):

| | with the 25 starts | without |
|---|---|---|
| starts processed / became incumbents | 25 in 40.6 s / 1 (start 0, ulysses, 2.4454 ms) | - |
| presolve | 64.5 s | 64.3 s |
| root LP (concurrent; barrier won) | 2.367677 ms, 33,605 iterations, 58.75 s; barrier finished at 212 s elapsed | 2.367637 ms, 32,279 iterations, 71.3 s; barrier finished at 139 s elapsed |
| incumbents (s, ms) | 1.7 2.4454; 217.0 2.4416; 218.7 2.4348; 242.5 2.4329; 242.6 2.4327; 243.4 2.4269 | 68.4 10.632; 141.5 2.4635; 141.6 2.4416; 165.3 2.4371; 165.4 2.4327; 166.4 2.4269 |
| bound trace (s, ms) | 213 2.3677; 233 2.3900; 247 2.3933 | 140 2.3676; 158 2.3866; 170 2.3914 |
| final T / bound / gap / nodes / status | 2.4269 / 2.4044 / 0.929% / 1 / optimal (gap <= 1%) | 2.4269 / 2.4031 / 0.980% / 1 / optimal (gap <= 1%) |
| solve seconds | 247.3 | 170.2 |
| MaxMemUsed / peak RSS | 5.14 GB / 5.74 GiB | 6.99 GB / 6.55 GiB |
| pool -> assignments -> signatures | 7 -> 7 -> 7 | 6 -> 5 -> 5 (one not priced: S1 rejects the fused group, as §12.13.3) |
| Spearman(MILP T, S1), re-ranked | -0.545 (7) | 0.632 (4) |
| T4 on the S1 winner | ok (error 2.1e-16) | ok |
| roofline pieces of the S1 re-rank | 0 | 0 |

Both reach the same MILP optimum (2.4269 ms, signature f092c56412).

**Top after the S1 re-rank** (both runs; components on the critical device, ms; no MILP / S1 above 1):

| run, S1 rank | signature | label | MILP ms | S1 ms | MILP / S1 | compute / merge / NCCL / CE / wait comm / wait dev | launches |
|---|---|---|---|---|---|---|---|
| starts 1 | cf4257abb0 | fsdp+ulysses (= ulysses, the start) | 2.445 | **2.807** | 0.871 | 2.420 / 0 / 0 / 0.753 / 0.386 / 0 | 9 |
| starts 2 | ab0485dcee | outside | 2.435 | 3.017 | 0.807 | 2.410 / 0 / 0 / 0.753 / 0.607 / 0 | 11 |
| starts 3 | be76f4fbfd | outside | 2.433 | 3.064 | 0.794 | 2.423 / 0 / 0 / 0.927 / 0.642 / 0 | 12 |
| starts 4 | 6afde9bf97 | outside | 2.433 | 3.107 | 0.783 | 2.434 / 0 / 0 / 0.970 / 0.672 / 0 | 13 |
| starts 5 | b6b0add4f7 | outside | 2.433 | 3.107 | 0.783 | 2.419 / 0 / 0 / 0.970 / 0.688 / 0 | 12 |
| starts 6 = nostart 1 | f092c56412 | outside (the MILP optimum) | 2.427 | 3.148 | 0.771 | 2.423 / 0 / 0 / 0.887 / 0.725 / 0 | 12 |
| starts 7 = nostart 2 | 359e8398a9 | outside | 2.442 | 3.148 | 0.776 | 2.407 / 0 / 0 / 0.887 / 0.740 / 0 | 11 |
| nostart 3 | 0b1be1ed15 | outside | 2.433 | 3.190 | 0.763 | 2.434 / 0 / 0 / 0.929 / 0.756 / 0 | 13 |
| nostart 4 | 01087e7ac4 | outside | 2.463 | 3.208 | 0.768 | 2.421 / 0 / 0 / 0.852 / 0.788 / 0 | 9 |

Fewer than 20 rows: the pools hold 7 and 6 solutions (PoolSearchMode 0 keeps what the solve met; it stopped at the gap).

### 14.4 The experts under the same code; does the #1 beat them?  No: the #1 is the best expert

`b_baseline.log` (fused as §10.3, best 1/N placement each, 388 plans, roofline pieces 0), S1 ms: ulysses / fsdp+ulysses
**2.807**, head_chunked_ulysses 2.970, agkv zigzag 3.231, mercury 3.858, passq zigzag 3.900, asynctp chunks 4 3.968,
ring zigzag 4.020, asynctp chunks 2 4.037, tpsp / column_split 4.063, agkv 4.268, passq 4.842, ring 4.865,
ring_merged_qkv 4.914, cm_asynctp 5.376, domino 4 / 2 12.008 / 13.535, split_kv 21.338 (components per expert:
`plans/d6_plans.log`).  heads_x_agkv and tp_x_sp do not apply on flat 8.  Under these tables ulysses is the best
expert (D4, before the H100 calibration: head-chunked Ulysses 2.065 vs ulysses 2.161).

The S1 #1 over both runs is the ulysses start itself (2.807 ms): **it does not beat the best expert, it is it.**  The
searched plans the MILP prefers (2.427-2.442 ms in the MILP, 3-18 us below the start) are 210-400 us slower in S1, all
in communication wait (0.607-0.788 vs 0.386 ms; compute 2.407-2.434 vs 2.420): the relaxation under-states the waits,
as in D5 (§12.13).

The anchor's d (its plan JSON as timed, UNFUSED) priced by the same code: **3.027 ms** (compute 2.735, CE 0.753, wait
comm 0.292, 29 launches; 3.036 on 76397da, §13.2: the 317c844 attention table) -- the 2.807 above is the fused
program; d is not fused, so the two differ by the fusion savings and launches, not by the plan.

### 14.5 The plans to time (`plans/`, `d6_plans.py`)

Written in the h100_anchor format (label, name, program, weights, plan, s1), unfused as `h100_anchor/plans.py` writes
every plan (every "group:" kernel back to "own"):
- `m_d6_winner.json`: the S1 #1 (starts rank 1).  **It is d**: the same program, params and plan, task for task (736
  tasks; inputs, outputs and choice equal); S1 as written 3.027 ms = d's.  Timing it again measures d.
- `n_d6_best_outside.json`: the best re-ranked plan no expert's signature matches and no catalog family labels (starts
  rank 2, ab0485dcee): ulysses with the Q projection (einsum9) over 2 time steps of KV heads (k_proj_weight00/2 in t0)
  and the O projection (einsum27) over 2 time steps of e (e/2 in t0), and the K projection weight starting e/8
  instead of KV heads/8 (corrected in the follow-up below: the first version of this note said "everything else as
  d"); every other op as d.  S1 fused 3.017 ms; **as written (unfused) 3.105 ms** (compute 2.725, CE 0.753, wait comm
  0.381, 31 launches) vs d 3.027: S1 predicts it 78 us slower than d.

Roofline pieces over everything `d6_plans.py` priced (25 experts, 11 re-ranked rows, d, the two written plans): 0.

**Follow-up (coordinator, after a592321): the MILP optimum written as well**, to time d, n and o in one H100 run and
check whether S1 (not the MILP) orders them.  `d6_plans.py` now also writes the lowest-MILP-T row of both runs (ties
by S1) when it is neither m nor n, and prints each written program's differences from d's (per op: digits, merge,
kernel, routes; weight starts) and whether the plan equals d's (tasks, inputs, outputs, choice, mesh).  Rerun on
a592321 + that change (`plans/d6_plans.log`, `plans/version_o.txt`; the first run's log, JSON and m / n kept in
`plans/first_run/`, the rewritten m / n byte-identical to them):
- `o_d6_milp_optimum.json` (signature f092c56412; starts rank 6 = nostart rank 1; MILP 2.427 ms, S1 fused 3.148):
  **as written (unfused) 3.167 ms** (compute 2.744, merge 0, NCCL 0, CE 0.887, wait comm 0.423, wait dev 0, 40
  launches).  Against d: the RMSNorm chain (elementwise0-8 with rowwise2) sequence/8 plus sequence/2 in t0 (two time
  steps); the Q projection (einsum9) plus KV heads/2 in t0; the attention (attention26) on query heads/4 x KV heads/2
  (`q_proj_weight001`/4, `k_proj_weight00`/2) instead of KV heads/8; the O projection (einsum27) plus e/2 in t0; the
  same weight starts as d; every other op as d.
- The three to time, S1 of the written (unfused) plans: **d 3.027 < n 3.105 < o 3.167 ms**; the MILP (fused
  programs) orders them the other way: o 2.427 < n 2.435 < ulysses 2.445 ms.
- Roofline pieces over everything this run priced (the above plus o): 0.

### 14.6 Notes

- The run took 18.4 min against the 32.7-56.9 min estimate: both solves stopped at MIPGap 0.01 (247 s, 170 s) where
  the estimate counted the 600 s limit, and the pairs were at the estimate's lower end (113,099 of 22,350 ... 821,591).
- The search finds no plan S1 prefers to the experts in this space and these tables; the gap between the MILP's
  ranking and S1's is the communication wait (14.4), the open item since D5.
- Code version: HEAD 317c844 plus `d6/code.diff` (`d6/version.txt`: the diff stat and sha256 of every file the runs
  read; each log's header has the sha256 as found on pro6000, equal to the local ones).  Results on pro6000:
  `~/aksolve/ir-c-search/step3/final/d6/` (copied here), the pickle `~/aksolve/ir-c-search/step3/d6/space_C2_8.pkl`.

## 15. D7 (diagnosis only): where the MILP optimum o gains on ulysses (`step3/d7_diag/`)

The question (user, via the coordinator): the D6 MILP orders o (signature f092c56412) below the ulysses start
(cf4257abb0), 2.427 vs 2.445 ms, while S1 (fused: 3.148 vs 2.807 ms) and the H100 (unfused: o 3.975 vs d 3.655 ms,
`h100_calib/realization_retime/summary13.log`) order ulysses first.  Nothing in rules, rows or S1 changed.

Method (`d7_diag.py`, on db5ee35 + that script; `d7_diag.log`, `d7_diag.json`; the first run without the pair
internals in `first_run/`, every S / F and T identical): both programs as the D6 solves wrote them (fused), lowered and
priced by S1; their x fixed in the D6 factored MILP (the d6 pickle) as `d5_diag.py` fixes it (weight starts, residents,
fused edges; MIPGap 0), then every binary fixed at its value, T bounded by its optimum and sum(S + F) minimized (one
canonical earliest schedule, T unchanged).  The MILP's chain is walked back from the op ending at T along tight rows
(slack < 1e-4 us); S1's waits on its critical device d* (device 0 for both) are split exactly as
`cost._Run.report` blames them, each chain node classed as the launch's own transfer, a transfer it queued behind on
a copy-engine queue (the receiver's "copy" or a source's "copy_src"), or another device.  Both T reproduce the D6
search (2445.4 / 2426.9 us) and both S1 the D6 re-rank (2806.9 / 3147.8 us).

### 15.1 Components (us)

| | ulysses | o |
|---|---|---|
| MILP T | 2445.4 | 2426.9 |
| MILP per device (all 8 equal): options busy - fusion savings = compute engine | 2735.1 - 315.5 = 2419.6 (slack to T 25.8) | 2744.0 - 317.1 = 2426.9 (**tight**: T = the compute engine) |
| MILP pair compute-stream terms (folds / NCCL), merge, realization binaries | 0, 0, none selected | 0, 0, none selected |
| MILP copy / copy_src engines per device | 752.7 / 752.7 | 887.0 / 887.0 |
| MILP CE prefix / interval rows tight (of 4,704) | 24 | 32 (incl. `ceprefix[elementwise8,d]` = 30.6 on every d) |
| MILP lags on its chain (block rows) | 8.2 (K into attention) + 17.5 (attention output into O proj) = 25.7 | 17.5 + 17.5 = 35.0 |
| S1 makespan | 2806.9 | 3147.8 |
| S1 on d*: compute / merge / NCCL / CE busy / launches | 2420.5 / 0 / 0 / 752.7 / 9 | 2422.7 / 0 / 0 / 887.0 / 12 |
| S1 idle = wait comm / wait devices | 386.5 = 386.5 / 0 | 725.0 = 725.0 / 0 |

S1's compute on d* and the MILP's compute engine agree within 1-5 us for both; the S1 - MILP gap (ulysses 361.5, o
720.9 us) is S1's waiting (386.5, 725.0) less the lags the MILP's chain charges (25.7, 35.0), plus o's 30.8 us of
pipe-overlapped compute (§15.5).

### 15.2 Structure: o against ulysses

Same weight starts (input RMSNorm e/8, q / k / v KV heads/8, o e/8), same kernels and merges, no reducing pair, no
route.  Different families: the RMSNorm chain (elementwise0-8 with rowwise2, one fused group) sequence/8 plus
sequence/2 in t0 (two time steps); the Q projection (einsum9) plus KV heads/2 in t0; the attention (attention26) query
heads/4 x KV heads/2 on the mesh instead of KV heads/8; the O projection (einsum27) plus e/2 in t0.  Everything else
(K / V projections, both RoPE chains, the residual add) is ulysses's.

### 15.3 The MILP's chain and S1's, op by op (us)

MILP tight chain (both): F[elementwise28] <- dur <- block[E_000036] <- F[einsum27] <- dur <- block[E_000033] (17.5) <-
F[attention26] <- dur <- block[E_000032] (ulysses 8.2, o 17.5) <- F[elementwise25] <- the RoPE groups (block / stream
rows, gap 0) <- F[einsum11] <- einsum10 <- einsum9 (stream rows) <- block[E_000010] <- F[elementwise8].  ulysses:
elementwise0 ... elementwise8 back to back by block rows (F[elementwise8] = 45.3, their spans one after another).  o: the
RMSNorm chain held by pipe rows (`pipe[...]` = 1: S_c >= S_p + task(p, 0) + last / n), all nine ops start at 0-4.4 and
F[elementwise8] = 30.6 is held by `ceprefix[elementwise8, d]`: the input RMSNorm weight's CE into every device.

| op | MILP S / F, ulysses | MILP S / F, o | S1 d* first start / last end, ulysses | o | S1 wait before it (own / queued), ulysses | o |
|---|---|---|---|---|---|---|
| RMSNorm group (elementwise0-8) | 0 / 45.3 | 0 / 30.6 | 30.6 / 76.8 (busy 46.1, 1 launch) | 30.6 / 92.1 (busy 61.4, 2 launches) | 30.6 (4.4 / 26.2) | 30.6 (4.4 / 26.2) |
| einsum9 (Q proj) | 45.3 / 222.2 | 30.6 / 202.2 | 154.3 / 331.1 | 92.1 / 602.9 (2 launches) | 77.5 (17.7 / 59.9) | **202.6** (17.7 / 185.0) |
| einsum10 / einsum11 (K / V proj) | 222.2 / 311.6 | 202.2 / 291.6 | 331.1 / 420.6 | 212.0 / 314.5 | 0 / 0 | **34.2 / 13.0** |
| RoPE groups (elementwise12-25) | 311.6 / 398.4 | 291.6 / 378.4 | busy 62.3 + 24.6 | busy 62.3 + 24.6 | 0 | 0 |
| attention26 | 406.7 / 2214.3 | 395.9 / 2201.1 | 663.1 / 2470.8 | 1011.7 / 2816.9 | 155.8 (8.2 / 147.5) | **322.0** (17.5 / 304.5) |
| einsum27 (O proj) | 2231.8 / 2408.7 | 2218.7 / 2390.2 | 2593.4 / 2770.2 | 2939.5 / 3111.1 | 122.6 (17.5 / 105.1) | 122.6 (17.5 / 105.1) |
| elementwise28 | 2408.7 / 2445.4 | 2390.2 / 2426.9 | 2770.2 / 2806.9 | 3111.1 / 3147.8 | 0 | 0 |

Where o gains in the MILP (-18.5 us): the RMSNorm chain ends 14.7 earlier (pipe overlap, capped by the weight's CE
prefix), the Q and O projections split in two time steps are 5.2 shorter each (S1 has the same -5.2: 171.6 vs 176.8 busy),
the attention 2.5 shorter (S1 the same); against it the K block lag is 9.3 longer (17.5 vs 8.2).

### 15.4 The edges where S1's wait exceeds the MILP's lag (us)

Per edge: S1 wait on d* (own transfer / queued, with the queue), the MILP's idle before the consumer and the lag its
holding row charges, the selected pair's lags (blocking = min over reader devices of max over Pair.latest; the same
at d*; tail), its CE busy into d*.  For every on-path pair the lag is the same at every reader (per-reader min = max =
the blocking lag) and equals ONE piece's copy, while the busy into d* is 7 pieces: `factored._read` (price.py
`_longest`) measures after_last as the longest sum of durations along a dependence path from the producer's last
task, which leaves out the copy-engine queues (the receiver's `copy` and the sources' `copy_src`) that serialize the
7 incoming pieces; the CE interval rows count the busy but let it end by the F of the latest reader (milp.py module
docstring, "CE intervals"), so under the 1.8 ms attention or a GEMM it binds nowhere.

o (top five by S1 wait - MILP lag):

| edge | S1 wait (own / queued: queue) | MILP idle before c / row / lag charged | pair: blocking, at d*, tail, CE busy into d* | class |
|---|---|---|---|---|
| Q E_000025 (elementwise18), K E_000032 (elementwise25), V E_000016 -> attention26 | 322.0 (17.5 / 304.5: E_000025 copy_src 7 105.1; E_000032 copy 7 87.6, copy 6 17.5, copy_src 5 17.5; E_000016 copy 7 76.8) | 17.5 / block[E_000032, attention26] / 17.5 (S_c - F_p of Q 42.1) | 17.5, 17.5, 17.5, 122.6 (Q) | CE FIFO queueing |
| q_proj weight -> einsum9 | 202.6 (17.7 / 185.0: q weight copy_src 7 70.7, copy 4 35.3; o_proj weight in front: copy_src 3 53.0, copy 4 17.7, copy 7 8.3) | 0 / block[E_000010, einsum9] (the weight row, lag 17.7, not tight) | 17.7, 17.7, 17.7, 123.7 | CE FIFO queueing (the O projection's weight gather queued in front of the Q weight's second half) |
| attention output E_000033 -> einsum27 | 122.6 (17.5 / 105.1: copy_src 7) | 17.5 / block[E_000033, einsum27] / 17.5 | 17.5, 17.5, 17.5, 122.6 | CE FIFO queueing (same as ulysses) |
| k_proj weight -> einsum10 | 34.2 (8.2 / 25.9: copy_src 7) | 0 / stream rows | 8.2, 8.2, 8.2, 57.7 | CE FIFO queueing |
| input RMSNorm weight -> the RMSNorm group | 30.6 (4.4 / 26.2: copy_src 7) | chain end held by ceprefix[elementwise8] = 30.6; elementwise8's weight row lag 4.4 | - | other: S1 launches the fused group once its last input (the weight, read by elementwise8) is there; the MILP's op-level rows let elementwise0-7 run before it.  Plus the pipe overlap: the group's 61.4 us of S1 compute (two launches) overlaps the 30.6 us CE in the MILP |

(v_proj weight -> einsum11: 13.0 vs 0, CE FIFO, copy_src 7 4.8.)

ulysses:

| edge | S1 wait (own / queued) | MILP idle / lag | pair: blocking, at d*, tail, CE busy into d* | class |
|---|---|---|---|---|
| K E_000032, Q E_000025 -> attention26 | 155.8 (8.2 / 147.5: E_000025 copy 7 63.0, copy 6 17.5, copy_src 5 17.5; E_000032 copy_src 7 49.5) | 8.2 / block[E_000032, attention26] | 8.2, 8.2, 8.2, 57.7 | CE FIFO queueing |
| E_000033 -> einsum27 | 122.6 (17.5 / 105.1: copy_src 7) | 17.5 | 17.5, 17.5, 17.5, 122.6 | CE FIFO queueing |
| q_proj weight -> einsum9 | 77.5 (17.7 / 59.9: copy_src 7) | 0 (weight row lag 17.7 not tight) | 17.7, 17.7, 17.7, 123.7 | CE FIFO queueing |
| input RMSNorm weight -> the RMSNorm group | 30.6 (4.4 / 26.2: copy_src 7) | 0 (ceprefix 30.6 < F[elementwise8] 45.3, not tight) | - | other (fused-group launch) + CE FIFO |

No min-over-reader-devices case here: every on-path pair has the same lag at every reader (both programs are
balanced and symmetric).  No pipe row is used on an attention or GEMM edge; the pipe rows act only in o's RMSNorm chain.

### 15.5 The asymmetry that flips the order

S1 - MILP: o 720.9, ulysses 361.5 us; difference 359.4 = (S1 wait - MILP lags on the chain) o 725.0 - 35.0 = 690.0
against ulysses 386.5 - 25.7 = 360.8 (+329.2) plus the RMSNorm group's compute the pipe rows overlap, o 61.4 - 30.6 =
30.8 against ulysses 46.1 - 45.3 = 0.8 (+30.0); the rest, 0.2, is rounding.  The +329.2 of CE queueing o has and
ulysses has not: attention inputs +156.9 (o's query heads/4 x KV heads/2 attention moves Q, K and V into every device
after the RoPE chains: 887.0 vs 752.7 us CE busy per device), the Q weight +125.1 (o's Q projection in two time steps
waits a second time, behind the O-projection weight's gather), the K / V weights +34.2 / +13.0; the O projection's
input (105.1) and the RMSNorm weight (26.2 queued) are the same in both.  All of it is CE FIFO queueing that the
pair lags (one piece, dependence path only) do not hold before S_c and the CE interval rows let end by the reader's F.
In the MILP o's changes buy -18.5 us (14.7 of it the pipe overlap of a fused group S1 runs as two serial launches),
which is far below the 330 us of queueing they add in S1.

Unfused (the H100 plans): S1 d 3.027 (compute 2.735, wait comm 0.292, CE 0.753, 29 launches), o 3.167 (2.744, 0.423,
0.887, 40) (`d6/plans/d6_plans.log`); unfusing adds compute (no fusion savings, more launches) that hides part of
o's queueing (wait 0.725 -> 0.423 ms) but not the order; measured 3.655 vs 3.975 ms.  The MILP's numbers are for the
fused programs only (its T for the unfused ones was not computed).

## 16. D8: two MILP fixes from D7, fixed-program checks only (`step3/d8_fix/`)

User-approved (coordinator, 2026-12-09), on 09bfaa3.  No C2 search; no new variables or binaries beyond the CE start
rows' per-(start op, end op) sum variables (continuous, one defining row each, as the D4 CE rows have).

### 16.1 Fix 1: pair lags from the mini plan's schedule (`price.py`, `factored.py`)

`price._longest` (the longest sum of launch durations along a dependence path) became `price._since`: a node's finish
in S1's schedule of the pair's mini plan (the report's nodes, scheduled by cost.schedule with the receivers' copy
engines, the sources' copy_src queues and the compute streams) less the finish of the source node, over the same nodes
(those a dependence path from the source reaches); `price._lag` reads the scheduled start of the reader's task the same
way.  Every lag is read as before (Pair.latest; after_last per (producer device, reader device); the blocking lag = min
over reader devices of max over latest; tail; after_first; a weight or case input from the plan's start; the
contract), only from the schedule; the factored step (a fold and the move it waits on) is the scheduled time from the
start of the fold's latest-starting move to the fold's end.  A scheduled gap is never below the dependence one, so every
lag can only grow.  Why: since e4a478a split CE into one node per move, a receiver's 7 incoming copies are 7 nodes on its
copy engine; the dependence path holds one of them (D7: K 8.2 of 57.7 us, attention output 17.5 of 122.6).

Where this lag can exceed S1 on a full plan (MILP > S1 at a fixed program): the mini plan starts every copy when its
producer ends on a quiet copy engine, and the MILP charges the lag from F_p, the end of the producers that finish
last.  (a) Upstream imbalance: when in the full plan some producer devices finish earlier than others (an upstream
op's skew, a device's longer queue), their copies into d already ran before the last producer ends, so the time from
the last end to the last arrival is shorter than the mini plan's serialized one; the mini plan's producer is the
representative option, balanced or as imbalanced as itself, never as skewed as the full plan can make it.  (b) A later
reader reuses boxes an earlier reader of the same class fetched (Builder.fetch; T3's inexact classes): the full plan
moves fewer copies than the pair's plan.  T3 and c_experts are the check (16.4).

### 16.2 Fix 2: CE rows at the readers' starts (`milp.py` `_ce_start_rows`, `factored.py` `_whole_first`)

The F-side CE rows of D4 stay.  Added: a pair enters when every reader option of its need class needs the whole need
box at its first task (`_whole_first`: in FMILP no time digit on the input's axes, i.e. no loop entry for it -- the
hull need key would otherwise hold later slots' boxes; in the exact MILP one task per device), with coefficient c = the
least over all devices of its CE seconds into a device (its y / realization weights as the D4 rows); per (producer
position a, latest reader position b) one sum variable; prefix rows S_k >= sum of c over pairs with b <= k (weight
starts and the case input included, a = -1), interval rows S_k - S_j >= sum of c over pairs with a >= j and b <= k
(j < k); 33 prefix and 528 interval rows at most on C2.

Pipelining: the pipe credit needs the reader to hold a loop entry for the input (factored.py `_edge_rows`), which is
exactly what `_whole_first` excludes, so a pipe-eligible edge is never in these rows (left out, not its first slot's
part: the pair's busy is not split per slot), and the rows hold for either pipe value.

Validity (S1 read as every MILP row reads it: S_o the earliest start of o over its devices, F_o the latest end): let d0
be the device where op k starts first (S_k = its start there).  A pair in the rows has its readers at stream positions
<= b <= k; a reader that runs on d0 launches there no later than k does (stream order; S monotone), and since it needs
the whole box at its first task, every copy of the pair into d0 has ended before it launches; a pair none of whose
readers runs on d0 has no copy into d0 and c = 0.  d0's copy engine runs one copy at a time from time 0, so the pairs'
copies into d0, each pair's >= c, fit before S_k (prefix); a copy follows its producer's task on its source, which
starts no earlier than S_p >= S_j (interval).  Rows per device with the CE into that device, as the task proposed, would
need S_k >= k's start on every device, which the synchronized S is not (it is the earliest; the min-over-readers
blocking lag reads it the same way): on a plan whose devices start k at different times they can exceed S1.  On a
balanced plan the least over devices is each device's own value, so the two forms coincide (ulysses and o: every pair
lands the same seconds on all 8 devices, D7).

First version of Fix 2 (kept in `d8_fix/fix2_first_version/`): a pair entered only when every reader option of its need
class was whole-first.  It moved nothing (`fixed_fix2.log` there: every T as before, 19 sum variables): a need key is
the hull over the reader's slots, so one need class is shared by looped and unlooped options alike -- for the
ulysses start, E_000016 / E_000032's class has 451 reader options (386 whole-first), Q's 155 (90), the attention
output's 186 (61), the q weight's 172 (9), every selected one whole-first (`whole_check.log`).  Hence the version above,
where the reader's own x selects.

### 16.3 What was re-priced and what it costs

Only the pairs the fixed-program checks can select were re-priced (`d8_reprice.py`): for the 25 expert starts and the
9 D6 pool programs, every pair whose producer class one of the program's choices selects (an option, a fixed weight
start or any start of a weight it leaves free, the case input) and whose need class one of its readers has: 113 pairs
(36-37 per program).  The D6 pickle with those replaced is `~/aksolve/ir-c-search/step3/d8/space_C2_8_reprice.pkl`; the
others cannot be selected under a fixed x.  HEAD's code re-prices the 113 exactly as the D6 pickle holds them
(`reprice_before.log`: 0 differ); the fixed code changes 44 (`reprice_after.log`): blocking lag up on 38, equal on 6,
busy and merge steps unchanged; e.g. K / V 8.2 -> 57.7 us, attention output and Q 17.5 -> 122.6, q / o weight 17.7 ->
123.7, input RMSNorm weight 4.4 -> 30.6.

Pricing time per pair (the D 2% sample, 9,016 pairs, `d2_identity.py 16`, both trees on pro6000, one after the other):
one process 72.39 s -> 71.92 s (8.03 -> 7.98 ms per pair), 16 processes 7.88 -> 8.08 s; the 113 pairs above 2.58 ->
2.56 ms each (`reprice_before.log`, `reprice_after.log`).  Reading the schedule costs nothing measurable: the pair's S1
report is computed either way and `_since` is one pass over its nodes, as `_longest` was.  Both trees give the same
space with 1 and 16 processes (0 differences).  Sampled estimate for the full C2 pricing: options unchanged (Fix 1
touches only the pairs' reading), pairs x 1.025 (the 16-process sample ratio): D6's 191.2 + 101.2 x 1.025 + 11.0 s
(enumerate, dominance, save) = ~306 s, about D6's measured 304.9 s (`d6/price.log`).

### 16.4 Check 1: ulysses and o fixed in the D6 model, per fix (`fixed_{before,fix1,fix2,both}.log`)

Configurations: before = HEAD code, D6 pickle; fix 1 = HEAD code, re-priced pickle; fix 2 = fixed code, D6 pickle;
both = fixed code, re-priced pickle (the MILP rows come from the code, the lags from the pickle).  MIPGap 0.  S1 is
the same in all four (cost.py unchanged): ulysses 2806.9, o 3147.8 us.

| us | before | fix 1 only | fix 2 only | both |
|---|---|---|---|---|
| ulysses MILP / S1 - MILP / MILP / S1 | 2445.4 / 361.5 / 0.871 | 2718.6 / 88.4 / 0.969 | 2579.7 / 227.2 / 0.919 | 2763.1 / 43.8 / 0.984 |
| o MILP / S1 - MILP / MILP / S1 | 2426.9 / 720.8 / 0.771 | 2730.1 / 417.6 / 0.867 | 2663.8 / 484.0 / 0.846 | 2846.9 / 300.8 / 0.904 |
| MILP(ulysses) < MILP(o)? | no (+18.5) | yes (-11.5) | yes (-84.1) | **yes (-83.8)** |
| Spearman(MILP T, S1): 34 programs / 20 distinct S1 plans | 0.816 / 0.706 | 0.889 / 0.822 | 0.888 / 0.828 | **0.886 / 0.859** |
| largest MILP / S1 over the 34 | 0.934 | 0.9997 (Mercury) | 0.942 | 0.9997 (Mercury: 3014.4 vs 3015.4) |
| model rows / variables | 335,141 / 232,040 | same | 337,180 / 233,179 | same |

Fix 2's rows (both runs): 1,093 u variables with 1,424 defining rows, 46 sum variables, 32 prefix and 537 interval rows.

Tight rows on the canonical chain (from the op ending at T back; `chain` in each JSON):
- before: S[einsum9] = F[elementwise8] (block E_000010); S[attention26] by block[E_000032] (ulysses 8.2, o 17.5); S[einsum27]
  by block[E_000033] (17.5); o's RMSNorm chain end by ceprefix[elementwise8] = 30.6 (D7).
- fix 1: S[einsum9] = 123.7 by the q weight's input row (R326938: the 7 serialized slices); S[attention26] by
  block[E_000025] (ulysses, 122.6 after F[elementwise18]) / block[E_000032] (o, 122.6); S[einsum27] by block[E_000033]
  (122.6).
- fix 2: S[attention26] by ceintervalS[elementwise18, attention26] (ulysses, 180.3 us of CE after S[elementwise18]) /
  ceintervalS[einsum11, attention26] (o, 370.9 after S[einsum11]: V, K and Q into each device); o's S[elementwise8] =
  30.6 by ceprefixS[elementwise8] (the RMSNorm weight before the op that reads it).
- both: S[einsum9] 123.7 (weight row), S[attention26] 619.4 / 710.9 by the same ceintervalS rows, S[einsum27] by
  block[E_000033] 122.6.  For reference S1 starts the attention at 663.1 / 1011.7 (D7).

Each fix alone already orders ulysses before o; Fix 2 by the larger margin (its rows charge o's 370.9 us of copies into
a device before the attention, Fix 1 one edge's 122.6).  The rest of o's gap (300.8 us with both) is the CE queueing
across classes and the queue order S1 serves (D7 15.4: the O weight in front of the Q weight, copy_src queues), which
no row here holds.

### 16.5 Check 2: T3 and c_experts (fixed code; `t3.log`, `t3_realization.log`, `c_experts.log`)

c_experts: 25 programs, **no MILP / S1 above 1** (largest 0.998, Mercury resolved; 0.995 ulysses).

T3: 30 passed, **2 failed on the bound: asynctp chunks 2 (MILP 4343.9 vs S1 4251.3 us, 1.022) and chunks 4 (4325.1 vs
4182.7, 1.034)**.  tpsp, tpsp fused and column_split, which failed T3's term equality in §13 (realization
disagreement), now pass: with the lags in, the MILP chooses the reduce-scatter's NCCL realization as S1 does
(`t3_realization.log`: yr = 1, every check holds; asynctp's yr = 0 = S1's).  Ratios 1.000 (not above): ring, fsdp+ring,
tpsp, column_split, ring_merged_qkv.

The edge responsible (`d8_above.py`, `above.log`: T3's own solve, one canonical schedule against S1's per-op earliest
start / latest end): the MILP's S matches S1's through einsum9 (S 588.0 = S1's first start; F[einsum9] 1037.2 = S1's
last end, chunks 2), and the first op above S1 is einsum10: MILP S 1037.2 vs S1 677.1 (chunks 4: 1079.9 vs 475.1).
F[einsum9] is held by the tail row of edge (E_000010, elementwise8 -> einsum9) (F_c >= F_p + tail + last task: gap
809.4 / 852.0 us -- the pair's scheduled tail, which now holds the waits of einsum9's own chunks on its collective
transfers), and S[einsum10] by `stream[einsum9, einsum10]` (S_b >= F_a, no data edge between them, so no overlap
variable), then einsum11 likewise.  In S1 asynctp's lowering interleaves the chunks of einsum9, 10 and 11 (einsum10
starts at 677.1, inside einsum9's waits); the stream row's serial order does not allow that.  The excess equals einsum10
+ einsum11 stacked after einsum9: 92.6 us (chunks 2), 142.4 (chunks 4).  Fix 1's lag is right here (F[einsum9] equals
S1's), but it removes the slack that hid the stream row's assumption before (the dependence-only tail left
einsum9's waits out, and einsum10 / 11 fitted under them).  Not changed (outside the two approved fixes).

### 16.6 Not done

No C2 search.  The full D6 space was not re-priced (16.3: ~5 min estimated).  The stream-row interleaving issue of
16.5 (asynctp) is open.

## 17. D9, step 1: premise check of the multi-slot stream gate -- the premise does not hold (stopped; `step3/d9/`)

The user's rule for the asynctp T3 failures (§16.5): for adjacent stream ops (a, b) without a data edge, replace the
strict S_b >= F_a + inflow by two rows relaxed by M multi[a] and M multi[b] (multi[o] = sum of x[o, r] over options
with slots > 1), on the premise that the lowering interleaves two independent adjacent ops only if both have several
slots.  Checked before implementing, as asked (on d3e7fdd; nothing changed in the code).

`d9_premise.py` (`premise.log`, `premise.json`): 66 programs -- the 32 of T3 (the four fused ones fused as T3 fuses
them), the 25 expert starts as D6 priced them, the 9 D6 pool programs (o among them) --, lowered and priced by S1.  For
every pair of ops adjacent in case.ops order among the ops a plan computes, with no class a writes among b's inputs, on
every device's S1 compute stream: interleave = a launch of b (holding no task of a) runs before a launch of a (holding
no task of b), reorder = b's first launch runs before a's first; launches holding tasks of both (one fused kernel) are
counted apart.  multi[o]: o has more than one compute task on some device.

| multi[a], multi[b] | pairs | interleave | reorder | one fused launch |
|---|---|---|---|---|
| 0, 0 | 424 | **27** | **27** | 136 |
| 0, 1 | 15 | **6** | **6** | 0 |
| 1, 0 | 28 | **21** | **6** | 0 |
| 1, 1 | 55 | 37 | 2 | 16 |

So interleaving and reordering also happen with a single-slot op, and with two:
- (0, 0): the unfused Q and K RoPE chains (elementwise12-18 and 19-25) interleave step by step: in 21 T3 programs and 4
  pool plans elementwise19 (K chain) starts before elementwise18 (end of the Q chain) on all 8 devices, e.g. T3 ulysses
  558.6 vs 666.3 us; ring_merged_qkv likewise for elementwise18 -> N_f6d55425964ea5b1, elementwise25 ->
  N_9f24386e6a30e8ca.  Under the user's rule both rows stay strict there.
- (1, 0): a single-slot op between the slots of the one before it, the coordinator's example: o's einsum10 (one slot)
  starts at 212.0 us, inside its 2-slot einsum9 (last launch ends at 602.9); also every D6 pool plan with a 2-slot Q
  projection, head_chunked_ulysses (expert and T3), random programs (`premise.log`).
- (0, 1): random programs, e.g. seed 1 einsum9 -> einsum10, 5342.2 vs 5749.2 us.

`d9_premise_dag.py` (`premise_dag.log`): every one of the 522 pairs is independent (b does not depend on a through any
chain of data edges); the 10 such adjacent pairs of C2 are (einsum9, einsum10), (einsum10, einsum11), (einsum11,
elementwise12), (elementwise12, elementwise13), (elementwise13, elementwise14), (elementwise18, elementwise19),
(elementwise19, elementwise20), (elementwise20, elementwise21), (elementwise18, N_f6d55425964ea5b1), (elementwise25,
N_9f24386e6a30e8ca).  Why (lower.py:203-207, Builder.earliest): a task is placed at max(barrier floor, the op's previous
block + 1, the step its inputs are present), and S1 runs each stream in (step, plan position) order; an independent
op's steps come from its own inputs, so its place against its case.ops neighbour depends on depths, slots and moves,
not on case.ops.  For a dependent pair the step rule does order them: b's first task after a's first, and after a's
last when a has one slot (the block rows already say so).

The same reordering also undercuts the other rows that read case.ops as the stream order: `smono` (S_b >= S_a; the 27
+ 6 + 6 + 2 reorders) and the CE prefix / interval rows of D4 and D8 (a reader at an earlier position is assumed to
start before k; S1 runs the K RoPE chain before the Q chain's last ops).

**Proposal (not implemented; for the user's decision), 0 new variables: order rows only along data dependence.**
1. Stream rows (S_b >= F_a + inflow - M overlap, F_b >= S_a + dur_a + dur_b + inflow) and `smono` only for adjacent pairs
   with a data edge; for the independent pairs above, none (their order is the lowering's, option-dependent).
2. Compute capacity without an order: window rows per pair j < k with k a data descendant of j and per device d,
   S_k - F_j >= sum of dur(o, d) over the ops o with j < o < k in the dependence order (all of them run on d after j's
   last task and before k's first), relaxed by M (multi[j] + sum of multi[o] over the window), since a pipelined slot
   can run before F_j or after S_k.  At most 528 rows on C2, terms linear in x.
3. The CE rows of D4 / D8 indexed by the dependence order: "reader position <= k" becomes "the reader is k or an
   ancestor of k", "producer position >= j" becomes "the producer is j or a descendant of j", rows only for j an
   ancestor of k.
Exact alternative (not recommended): an integer step variable per op (first step; last = first + slots - 1, + a step
per move) and one order binary per independent adjacent pair (10 on C2) gating the S / F rows -- exact for the step
rule but adds binaries and needs the moves (y) in the steps.
Before implementing either, I would check it the way this section did, rows against schedules: map each of the 66 S1
schedules to S / F (earliest start, latest end per op) and evaluate every order-related row (stream, smono, CE F / S
rows, the window rows) for violations, old against proposed; then T3, c_experts, ulysses vs o, the sandbox Spearman.

### 17.2 The user's DAG formulation: implemented, checked against S1 schedules -- (1) violated (stopped)

Implemented as specified (`milp.py` `ancestors`, `_dag_rows`, `_whole_first_ce`; `_stream` without the no-edge pairs;
`factored.py` `_one_sided_ce` in place of `_local_ce`; module docstring "stream" and "DAG rows"; uncommitted): deleted
the stream and capacity rows of adjacent pairs with no data edge, `smono`, D4's F-side CE prefix / interval rows and
D8's S-side ones; added per (op, device) D = busy - savings, per (producer op, reader ops, device) one copy and one
compute-stream variable over the pairs (and a chain producer's own passing, an option's one-sided CE keyed by the
readers its chain passing precedes), and for every u < v: (1) `dagc[u, v, d]`, (3) `dagi[u, v, d]` per device, (2)
`dagp[v]` with D8's switched u (least CE over devices); rows of an unused G' end relaxed by 1e5 us + the sum of the
ops' largest durations.

Size on the D8 model (the re-priced D6 pickle, `build/build.log` vs `build/build_d8.log`, same machine and pickle):
233,455 vs 233,179 variables, 338,589 vs 337,180 rows, **19,326,100 vs 19,009,777 nonzeros**, build 59.8 vs 58.9 s (load
9.7 s both); 412 comparable pairs u < v, 272 D variables (503,520 nonzeros), 480 group variables (1,084,999), 1,093 u
(1,424 rows, 197,706), 3,296 capacity rows (37,600), 31 prefix rows (400), 3,256 interval rows (40,856).  The 25 starts
are feasible and below their S1 (`build/build.log`; ulysses 2.650 ms against D8's 2.763).

**Check a** (`d9_rows.py`, `rows/rows_old.log` on aa7ebb4, `rows/rows_new.log` on the DAG code): the 66 programs (T3's
32 in the exact encoding; the 25 expert starts and 9 D6 pool programs in the factored D8 model), x fixed and solved
(T, then the savings), every row of a class evaluated with S / F = S1's earliest launch start / latest launch end per
op (T = S1's makespan; the switch variables cu at their least value), violated when it misses by > 0.01 us; rows
touching an op the plan does not compute skipped.

| row class | old: rows / violated / worst us | new: rows / violated / worst us |
|---|---|---|
| stream, adjacent pair with a data edge (kept) | 10,104 / 6,056 / -3,777.8 | 10,104 / 6,193 / -3,777.8 |
| capacity, pair with a data edge (kept) | 10,104 / 0 | 10,104 / 0 |
| stream, pair without a data edge | 3,168 / 1,984 / -2,598.6 | deleted |
| capacity, pair without a data edge | 3,168 / 96 / -268.4 | deleted |
| smono | 1,659 / 7 / -873.7 | deleted |
| D4 ceprefix / ceinterval | 10,941 / 12 / -127.7; 141,328 / 1,411 / -3,902.0 | deleted |
| D8 ceprefixS / ceintervalS | 1,305 / 0; 15,748 / 451 / -4,093.7 | deleted |
| **(1) dagc** | - | **165,432 / 128 / -107.7** |
| (2) dagp | - | 1,197 / 0 |
| (3) dagi | - | 106,866 / 0 |

The kept data-edge stream rows miss on 60% of evaluations under this reading: one fused kernel holds several ops, and
the launch-level S / F gives every op of the group the launch's start and end (D7: ulysses' RMSNorm group is one launch
30.6-76.8 us holding elementwise0-8), while the MILP lays a group's ops one after another inside it; a fused
consumer's S then sits before its producer's F.  So this reading is strict for fused groups (it would need the ops'
sub-intervals in the launch); it is the same in both columns, and the DAG rows below are not in fused groups.

**The (1) violations** (`rows/rows_new.log`, `rows/dagc_diag.log`): all 128 have v = einsum27 (the O projection): 120 in
the cm_asynctp expert start (u = attention26 and every op of the two RoPE chains, 8 devices each; worst 107.7 us) and 8
in head_chunked_ulysses (u = attention26, 59.5 us).  No op of a window starts before S_u or ends after F_v, so the
coordinator's assumption on B(u, v) holds; the excess is v's own work after F_v: D[einsum27] counts its option's
one-sided compute (FOption.extra: the chain merges of its partial output E_000036), 416.2 us in cm_asynctp (with 253.8
us of compute) and 59.5 us in head_chunked_ulysses, and S1 runs part of it as merge launches after einsum27's last
compute launch (F_v): 4 x 59.5 = 237.8 us in cm_asynctp, 1 x 59.5 in head_chunked_ulysses (exactly its miss for u =
attention26).  The MILP itself charges these merges after F_p on the reader edge (`merge_tail`), consistent with F_v
being the end of v's last compute task.

Proposed amendment (not implemented; for the user): in (1), split D[o, d] into the compute part (the options' task
seconds less the savings) and the one-sided part, the latter keyed like the copy one-sided groups by the readers its
chain passing / merges must precede; count v's compute part always, and an op's one-sided part only when some reader
of its chained class is in the window (it then ends before that reader starts, inside [S_u, F_v]); v's own merges
(readers after v) are then left out.  Re-check with `d9_rows.py` before step b.  Not run: step b (T3, c_experts,
ulysses vs o, Spearman) and step c (the search).

### 17.3 Row (1) revised, the check refined, step b

**(1) revised** (coordinator, 2026-12-09): D[o, d] is now the op's task seconds less the savings (`compute_part`:
FOption.time, the exact encoding's whole busy); an option's one-sided compute (FMILP `_one_sided_compute`: FOption.extra
on the compute stream -- chain passes and merges of its partial outputs, folds) is one group per (op, the readers it
precedes: its chained classes' readers, else all its output classes' readers) and device, counted in dagc[u, v, d] when
the op is in {u, v} U B(u, v) and one of those readers is too.  Why each counted piece lies in [S_u, F_v] on device d:
an op's tasks run after S_u (a task of an op descending from u waits for data u produced, after u's first task started;
u's own tasks after S_u by definition) and end by F_v (v's last task depends on it: the check found no op of a window
ending after F_v); a counted one-sided piece runs after its op's first task (>= S_u) and before a reader inside the set
starts (< F_v); a counted compute group's NCCL / folds lie between its producer's first task and a reader's start, both
inside the set.  v's own merges are read after v, so they are left out (they run after F_v, the end of v's last task,
and the MILP charges them on the reader edge, `merge_tail`).  Caveat: a non-chained option's one-sided compute is keyed
by all its output classes' readers, which is loose for a multi-output op whose one-sided work concerns only an output
read outside the window (none on C2's ops).

Size of the revised model on the D8 model (`rows2/build.log`): 233,511 variables, 338,645 rows, **19,591,586 nonzeros**
(D8 19,009,777), build 62.3 s (D8 58.9 s), load 9.8 s; 536 group variables (1,345,389 nonzeros), capacity rows 42,696
nonzeros.

**Check refined** (`d9_rows.py`): gated rows are read with the program's own gate values (pipe, overlap, yr, use at the
fixed-x solve; the cu switches at their least value under its x); a row touching an op that S1 runs in a fused
multi-op launch is counted apart ([fused]: S1 gives such an op only the launch's start and end).

| row class (new code, `rows2/rows_new.log`) | rows / violated (unfused) | rows / violated ([fused]) |
|---|---|---|
| (1) dagc | 73,736 / **0** | 91,696 / 0 |
| (2) dagp | 479 / **0** | 718 / 0 |
| (3) dagi | 23,458 / **0** | 83,408 / 0 |
| capacity, data edge (kept) | 4,904 / 0 | 5,200 / 0 |
| stream, data edge (kept) | 4,904 / **1,425** (worst -3,777.8 us) | 5,200 / 4,736 |

The old rows on the same refined check (`rows2/rows_old.log`, aa7ebb4), unfused / [fused]: capacity without a data
edge 1,920 / 96 (-268.4 us), 1,248 / 0; smono 853 / 7 (-873.7), 806 / 0; D4 ceprefix 4,973 / 12 (-127.7), ceinterval
32,216 / 1,411 (-3,902.0), 109,112 / 0; D8 ceprefixS 559 / 0, ceintervalS 2,396 / 122 (-4,093.7), 13,352 / 329 (-24.6);
kept data-edge stream rows 4,904 / 1,424.

A finding about rows we kept (not changed): the data-edge stream rows (S_b >= F_a + in - M overlap) miss on unfused
ops in 1,425 evaluations.  Worst cases (`rows2/rows_new.json`, `kept_stream_unfused`): T3 ring, fsdp+ring and
ring_merged_qkv, stream[einsum27, elementwise28, d] on all 8 devices by 3,777.8 us (S1: elementwise28's earliest start
1,257.4 us, einsum27's latest end 5,035.2 us); the same edge in T3 agkv / fsdp+agkv / passq / fsdp+passq, and
attention26 -> einsum27 and einsum27 -> elementwise28 in the passq expert starts (16 evaluations each); domino's
elementwise chains (one edge per adjacent pair, 8 devices each); one in random seed 1.  These are the causal
attention's device skew (without zigzag the heavy device ends ms after the light ones, whose O projection and residual
add start early) and domino's chunk pipelines: the row's overlap is 0 there (the pair is blocking), so the synchronized
S / F of an op cannot satisfy it on a skewed plan.  T3 still holds (the MILP's T stays below S1 on these programs).

**Step b** (DAG code; `b/`):
- T3 **32 / 32 passed** (`b/t3.log`): asynctp chunks 2 / 4 now 0.953 / 0.963 (D8: 1.022 / 1.034); largest ratio 1.000
  (ring, fsdp+ring, ring_merged_qkv).
- c_experts (`b/c_experts.log`): no MILP / S1 above 1 (largest 0.986, split_kv resolved).
- ulysses vs o, fixed in the D8 model (`b/fixed.log`, re-priced D6 pickle): ulysses MILP 2,650.3 us (S1 - MILP 156.6,
  0.944), o 2,653.1 (494.7, 0.843): **ulysses < o by 2.8 us** (D8: 2,763.1 vs 2,846.9, by 83.8).  Below ulysses now:
  pool plan ab0485dcee (n), MILP 2,618.6, S1 3,016.6.
- Sandbox Spearman(MILP T, S1): **0.863 over 34 / 0.818 over 20 distinct** (D8: 0.886 / 0.859); largest MILP / S1
  0.984 (D8 0.9997).
The DAG rows are weaker than D8's case-order rows on these balanced plans (those charged CE from S_j to S_k, e.g. D8's
S[attention26] >= S[elementwise18] + 180.3; the DAG CE rows end at F_v or start at 0), and valid where those were not.

### 17.4 Step c: the C2 flat 8 search on the DAG code -- stopped at the no-start run's post-processing

Sampled estimate (`c/estimate/`, `total.log` by d6's `estimate/total.py`): 2% sample (seed 0) one process options
57.3 s, pairs 72.9 s; 16 processes 9.0 / 8.0 s (6.39x / 9.16x); sample MILP 17,253 variables, solved in 17.1 s; total
**32.7 ... 57.6 min**, under 1 h, so run.  Experts' S1 (`c/b_baseline.log`) as D6 (ulysses / fsdp+ulysses 2.807 ms
best; roofline pieces 0).

Fresh pricing (`c/price.log`, 16 processes): 302.8 s, 62,830 options after dominance, 113,099 pairs, **roofline
pieces 0**; the MILP (`c/build.log`) 233,511 variables, 338,645 rows, 19,591,586 nonzeros, build 61.6 s; the 25 starts
all map and are feasible, none above its S1 (largest MILP / S1: 0.944 against the 1/N S1, ulysses; 0.984 against
the resolved program's, split_kv; `c/build.log`).

**With the 25 starts** (`c/starts/`): 25 starts in, start 0 (ulysses, 2.6503 ms) the first incumbent; presolve 88.6 s,
root LP 2.367706 ms (barrier done at 255 s); incumbents 2.6503 (1.8 s) -> 2.6491 (258.7) -> 2.5359 (268.4) -> 2.4887
(272.1) -> 2.4782 (315.3) -> **2.4742** (356.6); bound 2.4498, gap 0.987%, 27 nodes, 432.8 s, optimal within the gap;
MaxMemUsed 6.44 GB, peak RSS 6.55 GiB; pool 15 -> 15 assignments -> 13 signatures; T4 on the winner ok; roofline
pieces 0; Spearman(MILP T, S1) over the 13 = -0.110.

| S1 rank | signature | label | MILP ms | S1 ms | MILP / S1 | compute / NCCL / CE / wait comm / wait dev (ms) | launches |
|---|---|---|---|---|---|---|---|
| 1 | cf4257abb0 | fsdp+ulysses (the start = d's program) | 2.650 | **2.807** | 0.944 | 2.420 / 0 / 0.753 / 0.386 / 0 | 9 |
| 2 | 1746284167 | outside | 2.536 | 3.319 | 0.764 | 2.435 / 0 / 0.932 / 0.881 / 0.004 | 12 |
| 3 | 137f9fcb0a | outside (the MILP optimum) | 2.474 | 3.389 | 0.730 | 2.463 / 0 / 0.927 / 0.922 / 0.004 | 20 |
| 4 | cdfa34e2a2 | outside | 2.520 | 3.665 | 0.687 | 2.469 / 0.072 / 1.144 / 1.055 / 0.070 | 25 |
| 5-13 | | outside | 2.489-2.649 | 4.034-4.665 | 0.533-0.640 | wait comm 1.46-2.20 | 13-32 |

No MILP / S1 above 1.  The S1 #1 is again the ulysses start (d's program, fused); the searched plans the MILP prefers
(2.474-2.649 ms) are 0.5-1.9 ms slower in S1, all in communication wait: the DAG CE rows (prefix from time 0, intervals
ending at F_v) let their copy-engine waits overlap compute in the MILP that S1 cannot (D8's S-interval rows had charged
them from S_j to S_k).

**Without starts** (`c/nostart/`): the solve finished (presolve 88.5 s, root LP 96.2 s, barrier done at 189 s, T
2.4776 ms, bound 2.4530, gap 0.995%, 41 nodes, 376.0 s), then d4_solve.py's post-processing crashed lowering a pool
solution: `TypeError: '>' not supported between instances of 'NoneType' and 'int'` in lower.py:206 (Builder.earliest:
an input box never present on a device), which d4_solve.py does not catch (it skips Illegal, ValueError, IndexError).
`d9_lower_fail.py` (`c/nostart/lower_fail.log`; the same solve again, same T, deterministic): pool solutions 0-11
(2.4776-2.5556 ms) lower; pool 12, the first heuristic incumbent (MILP 12.908 ms), does not: a mixed G' -- K
(E_000014) taken from the merged-QKV path (N_f6d55425964ea5b1) with einsum10 and N_e37dc4fd2e752ff7 unused, einsum9,
einsum11, N_8c451512c3fac5b1, N_58339041333edf12 used; every computed op's input class is produced (none missing at
class level), so the lowering misses a box at device level for this mix.  The chain stopped there (`c/STOPPED` on the
box): the plan JSONs were not written.  Not changed: d4_solve.py's catch, the lowering.

### 17.5 The no-start crash: root cause, the lowering fix, the no-start run again, the plans

Diagnosis (`c/nostart/diag/`, `step3/d9_lower_diag.py`: the same no-start solve, every pool program saved in
`pool_programs.json`, the failing call's frames read): pool 12 (MILP 12.908 ms) fuses elementwise6, elementwise7 and
elementwise8 into one kernel (`group:elementwise6`) with digits `[('s', 2, 't0')]`, `[('s', 2, 't0')]` and
`[('s', 8, 'u'), ('s', 2, 't0')]`.  On device 4, slot 0, elementwise8 reads E_000008 (elementwise7's output) over
s [16384, 18432) -- the first time half of its s/8 block -- while elementwise7's slot 0 makes s [0, 16384) on every
device (no spatial digit: its time digit halves the whole s).  The member reads in slot 0 what its producer in the
group makes in slot 1, so `Builder.present` is None and `earliest` (lower.py:206) compared None with an int.

Two places let it through:
- the MILP: factored.FMILP fuses an edge when the layout pair is fusable (price.Space.fusable, on the untimed pieces:
  the replicated producer covers the consumer's s/8 block) and both ends share a time class; the time class
  (factored.py:302) is the time digits `(axis, n, role, shifted axes)` alone, which are the same here, but what a slot
  covers also depends on the spatial digits on the same axis before the time digit (s/8 then halves vs halves of the
  whole s).  Space.fusable's contract ("slot for slot and device for device the consumer's block of t lies inside the
  producer's") is therefore not what the factored check enforces;
- the lowering: rule C9 (lower.py:158) checks only that a fused group's members have the same slot count.

Changed (lowering only): `LowerC.earliest` raises `Illegal("C9 fused <op> on <dev>: <class><box> not present when its
slot runs")` when an input of a fused member is not present, instead of the TypeError; d4_solve.py already skips
Illegal pool solutions as not lowered.  `test_ir_c.py` on pro6000: 91 passed (`c/nostart2/test_ir_c.log`).  Not
changed: the MILP's time class.  Proposed fix (not run): key each time digit of `tclass` also by the digits on its axis
that precede it in the digit list (the block it halves), so fusion needs the same slot partition, not only the same time
digits.  In this run only pool 12, a heuristic incumbent, hit the hole.

The no-start run again (`c/nostart2/`, `c/chain_d9g.sh`; code = step c's + the lowering check, `nostart2/version.txt`):
same solve (T 2.4776 ms, bound 2.4530, gap 0.995%, 41 nodes, 365.7 s); pool 13 -> 12 assignments (pool 12: `not
lowered: Illegal: C9 fused elementwise8 on 4: ...`) -> 11 signatures; T4 ok; roofline pieces 0; Spearman(MILP T, S1)
over the 11 = 0.173.

| S1 rank | signature | MILP ms | S1 ms | MILP / S1 | CE / wait comm (ms) | launches |
|---|---|---|---|---|---|---|
| 1 | 322f33a485 (outside) | 2.498 | 3.229 | 0.774 | 0.973 / 0.730 | 19 |
| 2 | 310f4d4af3 | 2.498 | 3.262 | 0.766 | 0.972 / 0.763 | 19 |
| 3 | 6b1ca425e6 | 2.523 | 3.291 | 0.767 | 0.970 / 0.768 | 21 |
| 4-11 | | 2.478-2.556 | 3.321-4.032 | 0.630-0.750 | wait comm 0.82-1.53 | 16-23 |

Without the starts the search never reaches the ulysses program: its best plan in S1 (3.229 ms) is 15% above d's
(2.807 ms fused).  322f33a485 is a 2-D attention split, heads 2 x sequence 4 with zigzag (attention26 `[('k_proj_
weight00', 2, 'u'), ('s', 4, 'u', zigzag)]`); elementwise19-25 split heads 2 x s 4 (elementwise22 heads 8;
elementwise23 / 24 add a shifted s time digit, 24 relays sin); einsum9 adds `('q_proj_weight001', 2, 't0')`;
einsum27 and elementwise28 add `('e', 2, 't0')` (n_d9_best_outside.json lists the diff against d).

Plans (`c/plans/`, d6_plans.py on the starts and nostart2 runs; S1 as written = unfused, as the H100 harness times
them): m_d9_winner = the starts run's S1 #1, the same plan as d (S1 2.807 fused / 3.027 as written); n_d9_best_outside
= nostart2 #1 322f33a485 (3.229 / 3.229); o_d9_milp_optimum = the starts run's MILP optimum 137f9fcb0a (3.389 / 3.409).
No searched plan beats d in S1; the C2 search with the DAG rows returns d (with the expert starts) or a plan S1 puts
15% above it (without).

## 18. D10: row (3'), the finer time class, the C2 confirmation search, C5 flat 8 (2026-12-09; `step3/d10/`)

The coordinator's task: the user's row (3') and a finer fusion time class, checks 1-4 on C2 flat 8 (stop at the first
failure; no C2 tuning after check 4 whatever it gives), then C5 flat 8 (expert baseline, attention coverage, sampled
estimate, search).  Code = HEAD 4c3bb50 + the changes below (uncommitted; each `d10/<step>/version.txt` +
`code.diff`); runs on pro6000 (`~/aksolve/ir-c-search/step3/`, Gurobi 13.0.3, Threads 8), chains in `d10/scripts/`.

### 18.1 Changes

- `milp.py` (Fix A, the user's (3')): `_whole_first_ce` returns, besides the per-W sums of row (2), the same u summed
  per (producer op, whole-first reader set W) (`cs[<op>,k]`; the u of a weight start or case input -- no producer op
  -- in none); `_dag_rows` adds for every u < v (u in Anc(v)) one row
  `dags[u,v]: S_v - S_u >= sum of the (p, W) groups with p == u or u in Anc(p), W <= Anc(v) U {v}` - big * gate(u, v),
  the u being row (2)'s (whole-first, the least over devices, switched by the reader's x; 0 new binaries).  (3) kept.
- `factored.py:304` (Fix B, `tclass`): each time digit keyed also by `(n, role)` of the digits before it on its axis
  in the family's digit list, so `[s 2 t0]` and `[s 8 u, s 2 t0]` are different classes; `prune` / `prune_quadratic`
  group by it as before.
- Run scripts parameterized by case (C2 the default, its behaviour unchanged): `d2_price.py`, `d2_build.py`,
  `d4_solve.py` (output `<CASE>_8_factored.json` / `_gurobi.log`), `d_estimate.py`, `d2_identity.py`,
  `b_baseline.py` (`-` for no section 10.3 column), `d6_plans.py` (the case from the solve JSON; `D_PLAN_JSON` `-`
  skips the anchor comparison).  `d9_rows.py` checks the `dags` class too.
- New: `d10_tclass.py` (time-class regression), `d10_dags.py` (T with and without the `dags` rows at fixed programs),
  `d10_cover.py` (attention coverage of a case's full option space + the exact pair count).
- After the runs, docstring only: the `milp.py` DAG-rows paragraph rewrapped (a line was over 120 columns), the
  `d_estimate.py` / `d10_cover.py` docstrings.

### 18.2 Check 1: (3') against the 66 S1 schedules -- 0 violations

`d9_rows.py` (the `rows2` method of D9: S / F = S1's earliest start / latest end, gates at the programs' values, fused
launches listed apart) on the D8 re-priced pickle with the D6 build / starts / nostart programs (`1_rows/rows.log`):

| row class | rows evaluated | violated (> 0.01 us) | skipped (unused op) |
|---|---|---|---|
| dags | 1851 | 0 | 2733 |
| dags [fused] | 9992 | 0 | 0 |
| dagc / dagc [fused] | 73736 / 91696 | 0 / 0 | 29184 / 0 |
| dagi / dagi [fused] | 23458 / 83408 | 0 / 0 | 25896 / 0 |
| dagp / dagp [fused] | 479 / 718 | 0 / 0 | 144 / 0 |
| stream (data edge) / [fused] | 4904 / 5200 | 1425 / 4576 | 0 |

The kept data-edge stream rows are violated as in D9 (worst -3777.8 us, ring's einsum27 -> elementwise28); unchanged
finding, not part of this task.

### 18.3 Check 2: fresh C2 pricing, build, the 25 starts; Fix B

Pricing (`2_price/price.log`, 16 processes, 301 s): 30,754 skeletons, 257,750 options, 62,830 after dominance, 113,099
pairs, roofline pieces 0.  Option counts before / after Fix B: 257,750 / 62,830 in D9 step c and here, equal for every
op (`price.json` ops compared): the dominance group key (`factored.py:445`) also holds the option's need / producer
keys, which already differ between options whose preceding digits on an axis differ, so the finer class splits no
group.  What it changes is the fusion encoding: tg variables 2,997 -> 5,071.

Build (`2_price/build.log`): 235,619 variables (63,580 binary), 345,282 rows, 19,605,338 nonzeros (D9: 233,511 /
338,645 / 19,591,586); the (3') rows: 381 rows, 3,350 nonzeros; build 62.2 s.  25 starts: all map (mercury's
attention26 starts from the option dominating its own, as before), all status 2; heads_x_agkv / tp_x_sp have no 1/N
baseline on the flat mesh (as before).

Regression (`2_price/tclass.log`, `d10_tclass.py`): D9 no-start pool 12 mapped onto the new pickle --
elementwise7 `[s 2 t0]` -> time class `(('s', 2, 't0', (), ()),)`, elementwise8 `[s 8 u, s 2 t0]` -> `(('s', 2, 't0',
(), ((8, 'u'),)),)`.  With pool 12's x and weight starts fixed and f maximized alone: edge elementwise7 -> elementwise8
largest f = 0.0 (the `tclass[e]` row f <= sum of its 153 tg terms, which is 0 at that x); elementwise6 ->
elementwise7 (same digits, same class) largest f = 1.0.

### 18.4 Check 3: step b

- T3 (`3_b/t3.log`): 32 passed.
- c_experts (sandbox, `3_b/c_experts.log`): no MILP / S1 > 1 (max 0.986 against S1 resolved, 0.973 against the
  program's S1); against D9 only asynctp changes (chunks 2: 3.447 -> 3.484 ms, chunks 4: 3.464 -> 3.488).
- Fixed programs on the new pickle (`3_b/fixed.log`, d8_fixed.py): ulysses 2650.3 us (S1 2806.9), o 2653.1 (S1 3147.8)
  -- both as in D9; Spearman(MILP T, S1) 0.877 over 34 programs, 0.830 over 20 distinct S1 plans (D9 0.863 / 0.818,
  D8 0.886 / 0.859); MILP / S1 > 1: none (max 0.984).  Against D9 only asynctp chunks 2 / 4 change (3446.0 -> 3482.7,
  3462.4 -> 3487.3 us).
- Does (3') bind (`3_b/dags.log`, `d10_dags.py`, each program solved with the rows and with every `dags` row's
  right-hand side at -1e9)?  It raises T on 2 of 34 programs: asynctp chunks 2 +36.7 us, chunks 4 +25.0 us (tight row
  `dags[einsum27,elementwise28]`).  At ulysses, o and the 9 pool programs it raises nothing (0.0 us; pool starts 5 / 6
  have tight `dags` rows that do not change T).

### 18.5 Check 4: the C2 flat 8 search, with and without the 25 starts (`4_search/`)

Same parameters as D9 step c (TimeLimit 600, MIPFocus 1, MIPGap 0.01, Threads 8, PoolSearchMode 0, PoolSolutions 200);
`d4_solve.py` on the D10 pickle (`d10/space_C2_8.pkl` on pro6000) with `2_price/build.json`'s starts / none, then
`d6_plans.py` (D9's `c/b_baseline.json`, anchor d_ulysses.json).  Run alone on the box.

| | D10 starts | D10 no starts | D9 starts | D9 no starts (nostart2) |
|---|---|---|---|---|
| T / bound, gap | 2.4751 / 2.4513, 0.96% | 2.4811 / 2.4563, 1.00% | 2.4742 / 2.4498, 0.99% | 2.4776 / 2.4530, 1.00% |
| nodes, seconds | 99, 585.7 | 563, 462.3 | 27, 432.8 | 41, 365.7 |
| pool -> assignments -> signatures | 16 -> 15 -> 15 | 13 -> 10 -> 9 | 15 -> 15 -> 13 | 13 -> 12 -> 11 |
| S1 #1 | ulysses (cf4257abb0) 2.807 | fd9cfa37a0 (outside) 3.090 | ulysses 2.807 | 322f33a485 (outside) 3.229 |
| best outside, S1 ms | 9ef680e504 3.222 | fd9cfa37a0 3.090 | 3.319 | 3.229 |
| no-start #1 vs d (2.807) | | +10.1% | | +15.0% |
| pool MILP / S1 | 0.638-0.944 (outside 0.638-0.772) | 0.512-0.806 | 0.533-0.944 | 0.630-0.774 |
| Spearman(MILP T, S1) over the pool | -0.071 (15) | 0.867 (9) | -0.110 (13) | 0.173 (11) |

The no-start pool's 0.867 includes a heuristic incumbent at MILP 12.976 / S1 25.320 ms (c832ee80b0, 257 launches);
without it 0.810 over 8 (computed from `nostart/C2_8_factored.json`).  No pool solution failed to lower (D9 nostart2
pool 12 did; the finer time class removes that fusion).  T4 ok in both runs; roofline pieces 0 everywhere.

Plans (`4_search/plans/`; S1 fused / as written = unfused): m_d10_winner = the starts run's #1, the same program as d
(2.807 / 3.027); n_d10_best_outside = the no-start #1 fd9cfa37a0 (3.090 / 3.109; compute 2.780, CE 0.853, wait comm
0.323, 33 launches) -- attention26 heads 2 x s 4 zigzag (`[('k_proj_weight00', 2, 'u'), ('s', 4, 'u', 'zigzag')]`),
einsum9 + `('q_proj_weight001', 2, 't0')`, einsum27 / elementwise28 + `('e', 2, 't0')`, every other op as d (D9's
best outside also split elementwise19-25 heads 2 x s 4); o_d10_milp_optimum = the starts run's MILP optimum 6b5b594306
(MILP 2.475; 3.703 / 3.868).  No searched plan beats d in S1.  Per the task, no further C2 tuning.

### 18.6 C5 flat 8 (`d10/c5/`): case("C5", "full") = deepseek_v3_prefill "above" (the MLA attention block)

**a. Expert baseline** (`c5/b_baseline.log`, `b_baseline.py c5/b_baseline.json - 8 C5`; the calibrated S1 of HEAD,
872 plans lowered + priced in 37 s on 8 processes; roofline pieces 0).  26 catalog entries, 23 applicable (heads_x_agkv
and tp_x_sp are 2-D programs; head_chunked_ulysses needs a second head axis, as in section 10).  Best 1/N placement
each, fused; ms on the critical device:

| expert | S1 ms | compute / merge / NCCL / CE / wait comm / wait devices / launches |
|---|---|---|
| cm_asynctp | 13.805 | 12.329 / 0.715 / 0.000 / 2.124 / 0.761 / 0.000 / 43 |
| tpsp | 14.009 | 12.345 / 0.000 / 1.244 / 0.812 / 0.421 / 0.000 / 17 |
| ulysses | 14.312 | 12.291 / 0.000 / 0.000 / 3.009 / 2.020 / 0.000 / 14 |
| column_split | 15.458 | 12.643 / 0.000 / 1.244 / 1.929 / 1.571 / 0.000 / 17 |
| aglatent zigzag | 16.560 | 15.572 / 0.000 / 0.000 / 1.814 / 0.989 / 0.000 / 16 |
| ring zigzag | 16.884 | 14.173 / 1.941 / 0.000 / 8.030 / 0.770 / 0.000 / 28 |
| agkv zigzag | 19.114 | 12.159 / 0.000 / 0.000 / 7.569 / 6.808 / 0.147 / 15 |
| mercury | 19.651 | 7.865 / 0.000 / 0.000 / 3.575 / 2.399 / 9.388 / 14 |
| ring_merged_qkv | 22.431 | 20.315 / 1.941 / 0.000 / 7.507 / 0.175 / 0.000 / 26 |
| ring | 22.482 | 20.311 / 1.941 / 0.000 / 7.571 / 0.230 / 0.000 / 28 |
| aglatent | 23.515 | 23.055 / 0.000 / 0.000 / 1.386 / 0.460 / 0.000 / 15 |
| agkv | 26.224 | 19.642 / 0.000 / 0.000 / 7.571 / 6.582 / 0.000 / 14 |
| split_kv | 58.906 | 20.698 / 1.311 / 0.000 / 12.779 / 28.783 / 8.114 / 15 |
| tpsp[absorb] (3 variants) | 2016.458-2021.132 | compute 2014.8-2019.5 |
| agkv[absorb] zigzag / ring[absorb] zigzag | 2832.731 / 2846.855 | compute 2831.9 |
| mercury[absorb] | 4295.786 | compute 1431.7, wait devices 2858.3 |
| agkv[absorb] (3 variants) / ring[absorb] | 5307.560-5321.679 | compute 5307.2-5311.6 |

Section 10.3 (before calibration) had cm_asynctp 10.356 / ulysses 10.705 ms (fused) at the top -- the same three lead
now (cm_asynctp, tpsp, ulysses) at 13.8-14.3 ms.  The absorbed forms are 140-380x the naive ones (section 10: 2-4x).
Cause (`c5/diag/absorb_nodes.log`, `c5/diag/c5_absorb_nodes.py`): in tpsp[absorb] one launch of the absorbed
attention `N_9d65473e956e3366` takes 2012.036 ms per device -- the measured row of
`tables/h100/leaf_measured.jsonl` for its piece (`attention||True|32768x16x512:...|form:[[3, 4]]:None:softmax|impl:
sdpa_math_parts`, 2,012,035.6 us; tpsp's naive attention53 9.523 ms).  The table measured the two-part-score
(absorbed MLA) form only through the math path (`impl:sdpa_math_parts`, the 32768 x 32768 scores materialized), so S1
prices every absorbed prefill form at that.  A table question, not changed here: whether a fused kernel for this form
should be measured is the user's call.

**b. Attention coverage (hard constraint)** (`c5/cover.log`, `d10_cover.py c5/cover.json C5 16`): the full C5 option
space priced (FSpace, 16 processes, every op's options; 464 s): 51,899 skeletons, 933,867 options (198,599 after
dominance), attention pieces priced by the roofline 0 (0 unique shapes) -- the full count, not a sample.  The pairs
were not priced there; `d2_price.py` counts their pieces and exits 1 when any is a roofline price.  No H100 time needed.

**c. Sampled cost estimate** (`c5/estimate/`): `d_estimate.py ... 0.02 0 60 C5` (2% of every op's skeletons, seed 0,
one process: 1,046 skeletons, 17,631 options, 4,503 after dominance, 14,460 pairs priced in 120.2 + 167.0 s; sample
MILP 35,815 variables, solved in 32.3 s), `d2_identity.py 16 C5` (the sample with procs 1 / 16: 288.1 / 33.9 s,
speedup options 7.34, pairs 10.62; differences 0), D6's `total.py` on `c5/`: 42.4 ... 121.9 min -- the range is the
pair count's bounds (chained producer keys between 545 and 49,859: pairs 55,317 ... 2,510,363).  Narrowed
(`narrow.py`, `narrow.log`): `d10_cover.py` again with the exact pair count (`cover_pairs.log`: 348,327 pairs, 7,307
producer keys, 2,015 need keys; options priced in 465 s on 16 processes, measured over the full space) -> pricing 857 s
(options 465 measured; pairs 379 = 348,327 x 11.55 ms / 10.62 -- the same rule gave C2's 0.893 ms per pair, measured
0.893 in `2_price`), each load + build 233 s (C5 sample seconds per option + pair x C2's measured / sample ratio 1.68),
23 start solves 237 s (C2's 3.3 s mean x the size ratio 3.1), two 600 s solves, post 150 s, plans 30 s: 52.9 min,
under 1 h, so run.  Not sampled: the start solves' and the builds' scaling (assumed linear in options + pairs).

**d. The search -- stopped at the build** (`d10/scripts/chain_d10g.sh`; started alone on the box).

- Pricing (`c5/price.log`, `d2_price.py ... 16 C5`): 51,899 skeletons, 933,867 options, 198,599 after dominance, 795
  producer keys (6,512 chained), 2,015 need keys, 348,327 pairs; attention pieces priced by the roofline 0 over options
  and pairs; 1,192 s (options 428.9, dominance 35.5, pairs 711.2, save 10.4; peak RSS 7.7 GiB main, pickle 497 MB at
  `~/aksolve/ir-c-search/step3/d10/space_C5_8.pkl` on pro6000).  Against the narrowed estimate: options as measured,
  pairs 711 s vs 379 (2.04 ms per pair vs the sample's 1.07: the 2% sample's pairs are cheaper than the full space's),
  pricing 1,192 vs 857 s.
- Build (`c5/build.log`, `d2_build.py`): fails in `FMILP` -> `milp.MILP._fusion` -> `_forest_sets` (milp.py:694-725):
  `ValueError: forest rows over a 2-core part of 24 ops`.  The launch saving counts a spanning forest of the fused
  edges (l <= f; rows sum of l inside S <= |S| - 1 for every vertex set S of a connected 2-core part of the fusion
  candidate graph), enumerated by subsets and refused above 16 ops.  C5's candidate graph (`c5/diag/core.log`,
  `c5/diag/c5_core.py`: the build stopped at that call): 64 candidate edges over 54 ops, 2-core 45 ops in four parts --
  three of 7 ops / 7 edges (RMSNorm chains: elementwise0-6 + rowwise2 = copy, mul, sum, scale, addc, rsqrt, mul; and
  the two of the same shape) and one of 24 ops / 34 edges: the two RoPE chains (elementwise34-40 on q's rotary part
  E_000028, elementwise41-47 on k's E_000032; each mul cos, two slices, neg, concat, mul sin, add), the ops that
  produce their inputs (elementwise20 / 21 slicing q, N_f3ac7fc419b0bed7 restrict) and that read their results: the
  four attention forms of the G' alternatives (N_1705ab9181c38fe6, N_32bde52c5310b992, N_9d65473e956e3366,
  N_ff0c413e3c8cba84) and elementwise48 / 50 / 52 (concat / restrict / concat).  2^24 subsets; nothing built, solved
  or planned for C5 (`c5/STOPPED`; the ops' kinds: `c5/diag/ops.log`).  Not changed (a change of the MILP's
  fusion encoding; the coordinator / user decide).  Options, none tried:
  1. the forest polytope's extended formulation (Martin 1991): per part, for every root k and every candidate edge two
     oriented continuous z (z_k,ij + z_k,ji = l_e; every vertex but k points to at most one neighbour, k to none) --
     no new binaries, the same LP relaxation as the subset rows, |V| x 2|E| = 1,632 variables for the 24-op part;
     to be checked on C2 (parts <= 16 ops) against the subset rows (same T at the fixed programs, same LP bound);
  2. an orientation with potentials (MTZ): 2|E| arc binaries + |V| continuous, smaller, weaker relaxation;
  3. the subset rows as lazy constraints in a callback (exact, small model; a change to the solve setup and the pool).

### 18.7 Where D10 stands

C2: checks 1-4 passed or ran (3' valid on 66 schedules; Fix B closes the pool-12 hole; step b as D9 except asynctp
+25 / +37 us; the search returns d with the starts and a plan 10.1% above d without -- D9 15.0%).  C5: a and b done
(the experts on the calibrated S1; coverage 0 missing over the full option space; pairs also 0 roofline in d2_price);
c under 1 h after narrowing (52.9 min; pricing then took 1,192 s, not 857); d stopped at the build: the fusion forest
rows cannot be enumerated over C5's 24-op 2-core part.  Open for the coordinator / user: the forest encoding (18.6 d,
three options); the absorbed-MLA leaf rows measured only through the math path (18.6 a).

## 19. D11: the forest rows as an exact flow formulation; C5 flat 8 search (2026-12-09; `step3/d11/`)

The coordinator's task: replace the subset-enumerated forest rows (D10 stopped C5 at a 24-op 2-core part) by an exact
compact extended formulation with continuous variables only, one code path for every part; validate it on the real
candidate graphs and on the C2 MILP; then build C5 from the D10 pickle (no re-pricing) and search.  Code = HEAD
00f7669 + the changes below (uncommitted; `d11/<step>/version.txt` + `code.diff`); pro6000, Gurobi 13.0.3; chains in
`d11/scripts/`.

### 19.1 The encoding

`milp.py`: `_forest_sets` (subset enumeration, refused above 16 ops) removed, with the `itertools` import;
`core_parts(edges)` returns the connected parts (ops, edges) of the 2-core of the candidate graph (degrees counted per
edge, so two edges between one op pair would close a cycle -- none exist: 19.2); `forest_rows(m, ops, edges, ell, tag)`
adds, per part H = (V, E):
- the root r joined to every v in V: the forests of H are the restrictions to E of the spanning trees of H + r, so the
  forest polytope of H is the projection of the spanning-tree polytope of H + r;
- that polytope by the directed multicommodity-flow formulation (Magnanti and Wolsey, "Optimal trees", Handbooks in OR
  & MS vol. 7, 1995, section 4, P_dmcf; its projection onto the edge variables is the spanning-tree polytope): arc
  variables y >= 0 for both directions of every e in E and for r -> v, sum of y into v = 1 for v in V (none into r);
  per k in V a flow g^k >= 0 on the arcs, g^k <= y, balance in - out = [v == k] at every v in V (r's balance
  follows); x_e = y_ij + y_ji;
- l_e <= x_e for e in E; l <= f kept; edges outside the 2-core parts unchanged (l <= f only: every forest row of a
  vertex set S reduces to rows over the 2-core of S's edges, by l <= 1).
Per part: variables (2|E| + |V|)(1 + |V|), rows |V| + |V|(2|E| + |V|) + |V|^2 + |E|, all continuous.  `self.
forest_stats` lists them; `d2_build.py` / `d4_solve.py` print them in the MILP size.  Also `d6_plans.py`: with
`D_PLAN_JSON` `-` the written plans' programs are compared with the best expert's (unfused like them) instead of d.

### 19.2 Validation (`d11/1_valid/`, `d11/scripts/chain_d11a.sh`)

(i) Component level, `d11_forest.py OUT PICKLE CASE 200 0` on the D10 pickles: the candidate graph = `candidates()` of
the priced space, its parts by `core_parts`, per part 200 random instances (an edge fused with a probability drawn per
instance from [0.2, 1], w uniform in [0, 1)); LP max sum w l, l <= f, under `forest_rows` (the MILP's code) vs the
max-weight forest of the fused edges by Kruskal, and on parts of <= 16 ops the same LP under D10's subset rows (copied
from 00f7669); Gurobi LP, tolerances 1e-9.

| part | ops / edges | added vars / rows | D10 rows | fused cycle | max abs(new - Kruskal) | max abs(old - Kruskal) |
|---|---|---|---|---|---|---|
| C2: 0 | 8 / 9 | 234 / 289 | 11 | 56 | 8.9e-16 | 8.9e-16 |
| C2: 1 | 8 / 9 | 234 / 289 | 11 | 73 | 8.9e-16 | 8.9e-16 |
| C2: 2 | 7 / 7 | 168 / 210 | 1 | 40 | 8.9e-16 | 8.9e-16 |
| C5: 0 | 24 / 34 | 2,300 / 2,842 | (2^24 subsets) | 140 | 5.3e-15 | - |
| C5: 1-3 | 7 / 7 each | 168 / 210 each | 1 each | 25 / 32 / 33 | 8.9e-16 | 8.9e-16 |

Candidate graphs: C2 27 edges over 25 ops, C5 64 over 54; no parallel edges in either; `core_parts` gives D10's parts
exactly (`forest_C2.log`, `forest_C5.log`).  All 1,400 instances within 1e-9 (largest 5.3e-15).

(ii) The C2 full MILP (the D10 pickle, search mode as d4_solve builds it):
- LP relaxation (`d11_rootlp.py`, `Model.relax()`, run on the D11 code and on 00f7669 staged at
  `step3/base_00f7669`): T 2367.65980536064 vs 2367.6598053606444 us (difference 4.6e-12 us); size 236,255 vs 235,619
  variables (+636 = 234 + 234 + 168), 346,047 vs 345,282 rows (+765 = 788 flow rows - D10's 23 subset rows),
  19,607,406 vs 19,605,338 nonzeros; LP 92.3 / 82.8 s.
- T3 (`t3.log`): 32 passed; the 32 printed T3 lines identical to D10's, character for character (`compare.log`).
- c_experts: largest MILP T difference to D10 1.0e-4 us (about 3e-8 relative, inside Gurobi's tolerances); d8_fixed's
  34 programs: largest difference 7.1e-9 us.  Its Spearman prints 0.8764 / 0.8269 against D10's 0.8770 / 0.8299: the
  34 values hold near-ties (six programs at 2653.085801 us in five distinct floats, ~1e-10 apart) whose order is
  numerical noise; with T rounded to 1e-6 us both give 0.8764 over the 34 (`compare.py`, `compare.log`).  (ii) passes.

### 19.3 C5 flat 8: the build and the expert starts -- stopped (10 absorbed starts infeasible)

Build (`d11/c5/build.log`, `d2_build.py` on the D10 pickle `d10/space_C5_8.pkl`, no re-pricing): 866,687 variables
(200,137 binary), 1,498,368 rows, 75,339,042 nonzeros; x 198,599, y 348,327, f 64, tg 4,443, w 301,809; forest parts
24 / 34 (2,300 variables, 2,842 rows) and 3 x 7 / 7 (168 / 210 each); DAG rows: 1,540 ancestor pairs, cap 12,320,
interval 12,240, prefix 66, (3') 1,452 rows; load 22.9 s, build 205.5 s.

Starts: 26 catalog entries, 23 map (heads_x_agkv, tp_x_sp, head_chunked_ulysses have no flat-8 baseline).  13 are
feasible, all with MILP <= S1 (largest MILP / S1 0.970 against the 1/N S1, 0.971 against the resolved one): tpsp 13.585
/ 14.009 ms, ulysses 12.795 / 14.312, cm_asynctp 13.039 / 13.805, column_split 14.524 / 15.458, mercury 13.182 /
19.651, agkv, ring, aglatent (both), ring_merged_qkv, split_kv.  The 10 absorbed starts (tpsp[absorb] x 3, agkv[absorb]
x 4, ring[absorb] x 2, mercury[absorb]) are infeasible (status 3), in both builds.

Cause (`c5/diag/infeas.log`, `c5_infeas.py`: tpsp[absorb] alone, IIS in 2 s): the row `cover[elementwise48]` (sum of
x = use = 1) with every x of elementwise48 fixed to 0.  `FSpace.optional` (factored.py:659, price.py:192) marks an op
optional when the default choice does not compute it or one of its output classes has two producers; otherwise the
MILP requires it (use = 1).  `c5/diag/optional.log` (`c5_optional.py`): 49 of C5's 74 ops are required, and every
absorbed expert leaves out five of them -- elementwise48 (concat of q_nope and the rotated q_pe), einsum49,
elementwise50, elementwise51, elementwise52 (the naive form's k / v side).  Each is the only producer of its class but
read only by the naive attention53, which is optional (its class has two producers); the rule does not follow that.
So the MILP cannot express a plan that runs the absorbed attention without also computing those five ops; the
absorbed experts' own programs are outside it.  Not changed (a G' semantics change; the coordinator / user decide).
Proposal, not run: required = the fixpoint from the case outputs over classes with exactly one producer op (no resident,
not a case input or weight), every other op optional.  Marking an op optional only adds its use binary: the existing
rows `use[op] <= avail[c]` already pull a producer whenever a reader is used.  `optional` is not used in pricing, so it
can be recomputed on the saved pickles without re-pricing.  C2 has 8 optional ops and 3 classes with two producers;
whether its set changes would have to be checked.

A script bug found on the way (fixed): the first build (`c5/build_leak/`) also showed cm_asynctp, ring_merged_qkv,
column_split and split_kv infeasible.  d2_build.py restores the fixed bounds after each start but the next start
records the "original" bounds before any update, and gurobipy returns the value as of the last update
(`c5/diag/lazy_update.log`: after `x.LB = 0` without an update, `x.LB` reads 1.0).  So the weight-placement z fixed by
an absorbed start stayed fixed for later starts that do not place that weight.  `d2_build.py` now calls `M.update()`
after restoring; the second build (`c5/build.log`) has those four feasible.  On C2 every start fixes the same variables,
so D6-D11's C2 builds are not affected.  `d8_fixed.py` / `d10_dags.py` have the same restore pattern (C2 only, same
fixed sets); not changed.

Build + solve estimate from this build: per d4_solve 228 s load + build, at most 600 s solve (the MIP-start processing
counts in the TimeLimit: C2 25 starts in 43 s inside 586 s), post <= ~90 s (<= 200 pool plans x 0.34 s + the re-rank);
two runs ~31 min, d6_plans ~2 min: about 33 min, under 1 h.  Not run: the task requires every expert start feasible.

### 19.4 Where D11 stands

The forest rows: exact flow formulation in, one code path, validated ((i) 1,400 instances on C2's and C5's real parts,
all within 5.3e-15 of Kruskal and of D10's rows; (ii) C2's LP relaxation equal to 4.6e-12 us, T3 identical, the fixed
programs identical to 7e-9 us).  C5 builds (867k variables, 75M nonzeros, 228 s) and 13 of 23 expert starts are
feasible with MILP <= S1; the 10 absorbed ones are not, because G' requires five naive-only ops (19.3).  The search
(~33 min estimated) is not run.  Open for the coordinator / user: the optional-op rule (proposal in 19.3), or running
the C5 search with the 13 feasible starts as it stands.

## 20. D12: the optional ops by a fixed point; C5 flat 8 search (2026-12-09; `step3/d12/`)

The coordinator's task: the optional-op rule of 19.3 as a general graph rule in one place, `optional` recomputed on
the existing pickles (no re-pricing), checks 1-3 (stop at the first failure), then the C5 search as D11 specified.
Code = HEAD ddb3da1 + the changes below (uncommitted; `d12/<step>/version.txt` + `code.diff`); pro6000; chains in
`d12/scripts/`.

### 20.1 The rule

`price.optional_ops(case)`: R = the least fixed point that starts from the producer op of every case output class with
exactly one producer op and adds the producer op of every input class of an op in R that has exactly one producer op
and is neither a resident weight (a g.extraction resident whose weight is a case parameter, as `Space.residents`) nor
a case input; every op outside R is optional.  `Space.__init__` (price.py) and `FSpace.__init__` (factored.py) both
call it (the old expression and their `computed` imports removed); `FSpace.load` recomputes it on a loaded pickle
(nothing priced depends on it).  The G' rows (`use[op] <= avail[c]`, `avail[c] <= 1`, `== 1` for an output) are
unchanged and pull a producer in when a used reader needs it.  milp.py's docstring points at the rule.

### 20.2 Check 1: C2 -- the set changes; T3 and c_experts unchanged

`d12_optional.py` (`1_optional/C2.log`; D11's rule copied as `old_optional`): 34 ops, optional 8 -> 17, none newly
required; newly optional: elementwise0-8 (the input RMSNorm: copy, mul, sum, scale, addc, rsqrt, mul, copy, mul by
the weight).  Their output E_000010 is read by einsum9 / 10 / 11, whose classes each have two producer ops (the G'
alternatives), and by N_58339041333edf12, itself optional (`1_optional/C2_norm_readers.log`), so the fixed point never
reaches the norm although every choice computes it.  The C2 model (D10 pickle,
search mode) with the old / new set: 236,255 / 236,264 variables, 63,580 / 63,589 binaries (+9 use), 346,047 / 346,046
rows, 19,607,406 / 19,612,574 nonzeros.
- T3 (`1_c2/t3.log`): 32 passed; the 32 T3 lines identical to D11's.
- c_experts (`1_c2/c_experts.log`): 25 programs, largest MILP T difference to D11 9.1e-12 us; no MILP / S1 > 1 (max
  0.986 against S1 resolved).
- For the record (not asked): the C2 LP relaxation (`1_c2/rootlp.log`, d11_rootlp.py) drops from 2367.660 (D11) to
  2361.931 us: the nine use binaries relax the rows gated by 1 - use.

### 20.3 Check 2: C5 -- the set, the rebuild, the 23 starts

`1_optional/C5.log`: 74 ops, optional 25 -> 73, none newly required.  The 48 newly optional: the three RMSNorm
chains (elementwise0-8, elementwise10-18, elementwise25-33), einsum19 (q_b projection), elementwise21 (q's rotary
slice), both RoPE chains (elementwise34-40, elementwise41-47), elementwise48, einsum49, elementwise50, elementwise51,
elementwise52.  Only elementwise55 (the residual add of the case output) stays required: its input from the o
projection has two producer ops (einsum54, N_547caea6fda51f5b), so the fixed point stops there.

Rebuild (`2_c5/build.log`, d2_build.py on the D10 pickle, `optional` recomputed at load): 866,735 variables (200,185
binary; D11 866,687 / 200,137: +48 use), 1,498,365 rows (-3), 75,375,300 nonzeros (+36,258); load 22.5 s, build
204.4 s.  All 23 starts map and are feasible (status 2):

| expert | MILP ms | S1 1/N ms | MILP / S1 1/N | S1 resolved ms | MILP / S1 resolved |
|---|---|---|---|---|---|
| tpsp | 13.585 | 14.009 | 0.970 | 14.009 | 0.970 |
| ulysses | 12.795 | 14.312 | 0.894 | 14.312 | 0.894 |
| agkv / zigzag | 15.001 | 26.224 / 19.114 | 0.572 / 0.785 | 19.956 | 0.752 |
| ring / zigzag | 16.327 | 22.482 / 16.884 | 0.726 / 0.967 | 18.732 | 0.872 |
| aglatent / zigzag | 15.941 | 23.515 / 16.560 | 0.678 / 0.963 | 16.420 | 0.971 |
| mercury | 13.182 | 19.651 | 0.671 | 14.740 | 0.894 |
| cm_asynctp | 13.039 | 13.805 | 0.945 | 13.805 | 0.945 |
| ring_merged_qkv | 16.432 | 22.431 | 0.733 | 18.140 | 0.906 |
| column_split | 14.524 | 15.458 | 0.940 | 15.458 | 0.940 |
| split_kv | 49.904 | 58.906 | 0.847 | 51.964 | 0.960 |
| tpsp[absorb] | 2016.253 | 2016.458 | 1.000 (0.9999) | 2016.458 | 1.000 |
| tpsp[absorb] precomputed where read / heads-sharded | 2020.707 | 2021.132 | 1.000 | 2021.132 | 1.000 |
| agkv[absorb] / zigzag | 2835.963 | 5307.560 / 2832.731 | 0.534 / **1.001** | 2836.720 | 1.000 |
| agkv[absorb] precomputed where read / heads-sharded | 2840.437 | 5313.142 | 0.535 | 2842.301 | 0.999 |
| ring[absorb] / zigzag | 2848.656 | 5321.679 / 2846.855 | 0.535 / **1.001** | 2849.394 | 1.000 |
| mercury[absorb] | 2865.438 | 4295.786 | 0.667 | 2867.283 | 0.999 |

Two starts exceed their expert's own S1: agkv[absorb] zigzag (MILP 2835.963 vs S1 2832.731, +3.2 ms) and ring[absorb]
zigzag (2848.656 vs 2846.855, +1.8 ms) [corrected in D16: this read "us"; the table is in ms; why: 24.4]. The factored
space prices one variant per skeleton -- local digits and zigzag resolved to the best-compute variant at pricing
(factored.py module docstring; `strip` / `map_family` map an expert's family onto that variant) -- so the zigzag experts
start from the same options as their non-zigzag counterparts (same MILP T, same resolved S1). Against the S1 of the
program the MILP holds (S1 resolved) every start has MILP <= S1 (largest 1.000, 2835.963 / 2836.720). For these two
absorbed experts the space's variant is 0.1% slower in S1 than the expert's zigzag one (for the naive agkv / ring the
zigzag expert is faster still: 19.114 vs 19.956, 16.884 vs 18.732). Read as a space-coverage fact, not a relaxation
violation; the absorbed forms are 2,000+ ms and not in contention (D11: not a blocker), so I went on to checks 3 and 4
and flag it here.

Resident alternatives (the user's add-on; `1_optional/residents.log`, `d12_residents.py C2 C5`): `res` = the classes
of g.extraction.residents whose weight is a case parameter; optional_ops does not propagate through them.
- C2: one class, E_000057_87c2a5294a (resident_E_000057_87c2a5294a), producer N_8c451512c3fac5b1: optional.
- C5: six classes, each with one producer op, all optional: E_000025_13170654c9 (N_3fb1271b204036c5),
  E_000062_a50b63b984 (N_db64eaf7644a665e), E_000064_83b1f3d7ec (N_719acfa2ea0f2906), E_000070_920f301c5f
  (N_9b90b3ac687918d8), E_000074_2b8a81eadb (N_9d3dc6430a82ba86), E_000095_649e329a21 (N_850d20b887b6211a).
No resident's producer is required, so no path to report.  C5 experts that read a resident instead of computing it
(their choice selects the resident weight, its producer outside their computed set), all feasible with x fixed in
`2_c5/build.log`: tpsp[absorb] precomputed where read / heads-sharded and agkv[absorb] precomputed where read /
heads-sharded (E_000070, E_000074; MILP 2020.707 / 2840.437 ms, status 2), and ring_merged_qkv (E_000095; MILP 16.432
ms, status 2).

### 20.4 Check 3: no legal program lost (`3_legal/`)

`d12_legal.py` on the D10 C2 pickle with the new `optional`: D9's 13 no-start pool programs
(`d9/c/nostart/diag/pool_programs.json`), each with its x, weight starts and resident choices fixed, fusion free: all
map, all status 2; MILP T 2.478-2.556 ms, each within 0.001 ms of its D9 pool value except pool 12 (13.008 vs 12.908,
consistent with D10's time class now forcing f = 0 on its elementwise7 -> 8 edge: `d10/2_price/tclass.log`).  The C5
experts are the same check in d2_build (20.3: all 23 feasible with x, z and mat fixed).

### 20.5 Check 4: the C5 flat 8 search -- the 600 s limit ends before the root LP; the no-start run stops at T4

`d12/scripts/chain_d12c.sh`: d4_solve.py on the D10 pickle with `2_c5/build.json`'s 23 starts / none, the D9 / D10
parameters (TimeLimit 600, MIPFocus 1, MIPGap 0.01, Threads 8, PoolSearchMode 0, PoolSolutions 200); run alone.

MILP (both runs): 866,735 variables (200,185 binary), 1,498,365 rows, 75.4 M nonzeros; presolved 716,052 rows,
839,178 columns, 52.8 M nonzeros; load 22.5 s, build 203.4 s (starts run).

| | C5 starts | C5 no starts |
|---|---|---|
| in 600 s | starts 150.5 s, presolve 369.1 s, root LP not started | presolve 366.2 s, root barrier 214.5 s, 0 its |
| incumbents | tpsp 13.585, ulysses 12.795 ms (from the starts) | two heuristic, both 31.958 ms, at 601 s |
| T / bound, status | 12.795 / 0.062 ms (gap 99.5%), 9 | 31.958 / 0.062 ms (gap 99.8%), 9 |
| pool -> assignments -> signatures | 2 -> 2 -> 2 | 2 solutions; not reached |
| S1 #1 | tpsp's program (7a59b3cd31) 14.009 ms | - |
| best outside the experts | none (both pool plans are experts') | not re-ranked |
| pool MILP / S1; Spearman | 0.894-0.970; -1.0 (2 plans) | - |
| T4 | ok (error 3.6e-16) | Illegal on the small instance (below) |
| wall | 20:57:59-21:12:14 (14.3 min) | 21:12:14-about 21:27, exit 1 |

The no-start failure (`nostart/d4_solve.log`): d4_solve.py:144 translates the winner onto case("C5", "small") for T4,
and `check_family` raises `Illegal: C2 elementwise48: q_b_proj_weight00 (32) does not split into [4, 4, 4]`; the run
writes no JSON (the pool rows, T and S1 of the two heuristic plans are only in the log's SOLVER line: MILP 31.958 ms).
The chain stopped there, so d6_plans did not run on both runs; I ran it on the starts run alone
(`plans/d6_plans.log`, same parameters, anchor `-`): best expert in S1 cm_asynctp 13.805 ms; S1 #1 = tpsp's program,
14.009 ms fused (14.799 as written, unfused): it does not beat cm_asynctp.  Its program against cm_asynctp's (both
unfused): einsum19, einsum49 and einsum54 drop cm_asynctp's time digit `('s', 8, 't0', (0,))` (and its relay routes;
einsum54's merge chain -> consumer) -- tpsp is cm_asynctp without the collective-matmul chunking.  o_d12_milp_optimum =
ulysses's program (MILP 12.795, S1 14.312).  d4_solve's catalog label says "outside" for both (its C5 catalog keys do
not match the fused expert plans); d6_plans' signature match names them tpsp and ulysses.

What it means: with TimeLimit 600 the C5 search does no search -- the MIP-start processing and presolve take 520-600
s, and the root LP (barrier on 0.84 M columns, 52.8 M nonzeros) does not finish; the starts run returns the best start
and the no-start run two heuristic incumbents at MILP 31.958 ms.  Not changed: the time limit is the coordinator's
parameter, and T4's translation onto the small instance cannot hold splits larger than its axes (a d4_solve.py
robustness question: report T4 as not applicable instead of failing).

### 20.6 Where D12 stands

Checks 1-3 pass (C2: 9 newly optional ops, T3 and c_experts unchanged; C5: 48 newly optional, all 23 starts feasible,
MILP <= S1 resolved for all, two absorbed zigzag starts 0.1% above their expert's own S1; no legal C2 pool program
lost; every resident producer optional).  Check 4 ran but the 600 s limit ends inside presolve / the root LP: no C5
search result beyond the starts.  Open for the coordinator: the C5 time limit (at least presolve ~370 s + the root LP,
not measured here), T4 on programs the small instance cannot hold, and the weaker relaxation the rule gives (C2 LP
2367.660 -> 2361.931 us; C5 73 of 74 ops optional).

## 21. D13: the exact required-op rule, T4 "not applicable", a 1,800 s C5 measurement run (2026-12-09; `step3/d13/`)

The coordinator's task: replace D12's fixed point by the exact rule (decision item 3 of 20.6), record T4 as not
applicable when the winner does not fit the small instance (item 2), and one C5 run with the 23 starts at TimeLimit
1,800 s to measure the solve (item 1).  Code = HEAD 5cbf47b + the changes below (uncommitted; `d13/<step>/version.txt`
+ `code.diff`); pro6000; chains in `d13/scripts/`.

### 21.1 Changes

- `price.optional_ops(case)`: op p is required iff the case outputs cannot be derived without p under the MILP's G'
  semantics -- available from the start: the case inputs, the weights, the resident-parameter classes (as
  `Space.residents`); a class becomes available when one of its producer ops other than p has all its input classes
  available (repeated to a fixed point); every case output must become available.  One forward pass per op; every
  other op is optional.  It replaces D12's backward fixed point in the same function (Space, FSpace and FSpace.load
  call it as in D12).  Raises when the outputs cannot be derived at all.
- `d4_solve.py`: T4 translates the winner and checks every family with `check_family` on the small instance first;
  `Illegal` there -> `t4 = {applicable: false, reason}`, the run goes on; otherwise `lower` + `check` as before (no
  other exception caught).

### 21.2 The required sets (`1_required/`, `d13_required.py ... 1e4 C2 C5`)

| case | ops | optional | required | G' choice assignments | brute force |
|---|---|---|---|---|---|
| C2 | 34 | 8 | 26 | 16 | run: 16 valid, intersection of lower.computed == required |
| C5 | 74 | 30 | 44 | 163,840 | not run (> 10^4) |

The brute force enumerates, per class with two or more producer ops, one of them and, per resident-parameter class,
its producer or the resident; a choice is valid when every class its computed ops read is available and every case
output is produced.
- C2: optional = einsum9, einsum10, einsum11, N_8c451512c3fac5b1, N_58339041333edf12, N_e37dc4fd2e752ff7,
  N_f6d55425964ea5b1, N_9f24386e6a30e8ca -- exactly D11's 8 (D12's nine RMSNorm ops are required again).
- C5: optional = D11's 25 + elementwise48, einsum49, elementwise50, elementwise51, elementwise52 (30): einsum9,
  einsum23, einsum24, elementwise20, attention53, einsum54, the 6 resident-class producers, the G' alternatives (N_...),
  N_f3ac7fc419b0bed7 and the five naive-only ops.  Required (44): the three RMSNorm chains (elementwise0-8, 10-18,
  25-33), einsum19, elementwise21, both RoPE chains (34-40, 41-47) and elementwise55.  As expected: the norms
  required, elementwise48-52 optional, every resident-class producer optional.
- Residents (`1_required/residents.log`, d12_residents.py again): C2's one class (producer N_8c451512c3fac5b1) and C5's
  six (N_3fb1271b204036c5, N_db64eaf7644a665e, N_719acfa2ea0f2906, N_9b90b3ac687918d8, N_9d3dc6430a82ba86,
  N_850d20b887b6211a): every producer optional, so no required path to report.

### 21.3 C2 and C5 models, the starts, the pool programs

- C2 (`2_c2/rootlp.log`, d11_rootlp.py on the D10 pickle): 236,255 variables, 63,580 binaries, 346,047 rows,
  19,607,406 nonzeros, LP relaxation T 2367.65980536064 us -- the same numbers as D11's (19.2), the LP to the last
  digit.  The optional set being D11's, no T3 / c_experts rerun.
- C5 rebuild (`3_c5/build.log`, D10 pickle, `optional` recomputed at load): 866,692 variables (200,142 binary: D11's
  + the 5 use of elementwise48-52), 1,498,368 rows, 75,342,297 nonzeros; load 22.6 s, build ~204 s.  All 23 starts
  map, status 2, MILP <= S1 resolved (`3_c5/gate.log`, `d13_gate.py`); every MILP value D12's (20.3) to 2e-8 us.
  Above the expert's own 1/N S1 (the factored space's one-variant-per-skeleton pricing, accepted): agkv[absorb]
  zigzag 2835.963 vs 2832.731 ms and ring[absorb] zigzag 2848.656 vs 2846.855 ms.
- D9's 13 pool programs (`4_legal/legal.log`, d12_legal.py, x / weights / residents fixed): all map, all status 2,
  MILP T as in D12 (2.478-2.556 ms; pool 12 13.008).

### 21.4 The C5 measurement run: TimeLimit 1,800 s, the 23 starts (`5_run/`)

d4_solve.py on the D10 pickle with `3_c5/build.json`'s starts, LIMIT 1800, MIPFocus 1, MIPGap 0.01, Threads 8,
PoolSearchMode 0, PoolSolutions 200; alone on the box; 21:48:17-22:05:53 (17.6 min: load 22.5 s, build 205.2 s,
solve 799.7 s, post 8.8 s), then d6_plans (anchor `-`).  It stopped at the 1% gap, not at the limit.

| phase (Gurobi runtime) | what happened |
|---|---|
| 0-151 s | 23 MIP starts processed in 150.7 s; incumbents tpsp 13.585 ms (7.1 s), ulysses 12.795 ms (13.9 s) |
| 151-520 s | presolve 368.8 s: 715,883 rows, 839,089 columns, 52.75 M nonzeros left (175,048 binary) |
| 520-703 s | root LP (concurrent, barrier won: 76 its, 635-702 s; crossover 0.6 s); bound 11.6947 ms |
| 703-782 s | root cuts (Gomory, cover, MIR, flow cover 129, RLT ...): bound 11.6947 -> 11.7035 ms |
| 730-794 s | heuristic incumbents 11.977 (730 s), 11.890 (791 s), 11.791 ms (794 s) |
| 800 s | gap 0.745% < MIPGap 1%: status 2, 1 node, 77,790 simplex its; Gurobi 14.5 GB, RSS 17.5 GiB |

Gurobi's root line: "Root relaxation: objective 1.169472e+04, 39622 iterations, 82.04 seconds".  Trace (runtime s,
incumbent ms, bound ms): (621, 12.795, 0.382), (703, 12.795, 11.695), (736, 11.977, 11.695), (746,
11.977, 11.699), (771, 11.977, 11.700), (782, 11.977, 11.704); end (800, 11.791, 11.704).

Pool: 6 solutions -> 5 assignments -> 5 signatures, re-ranked by S1; T4 on the winner ok (error 3.6e-16):

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | expert's | CE / wait comm (ms) | launches |
|---|---|---|---|---|---|---|---|
| 1 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | tpsp | 0.812 / 0.421 | 17 |
| 2 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | ulysses | 3.009 / 2.020 | 14 |
| 3 | 11.791 | 17.799 | 0.662 | 0f4a85e7cd | - (the MILP optimum) | 5.617 / 6.131 | 35 |
| 4 | 11.977 | 18.419 | 0.650 | 37d9598e40 | - | 6.816 / 6.271 | 34 |
| 5 | 11.890 | 18.865 | 0.630 | 9d44f2018d | - | 5.969 / 6.588 | 33 |

Spearman(MILP T, S1) over the 5 = -0.7.  The S1 #1 is tpsp's program, 14.009 ms: it does not beat cm_asynctp (13.805
ms).  Its program against cm_asynctp's (d6_plans, both unfused): einsum19, einsum49 and einsum54 drop cm_asynctp's
`('s', 8, 't0', (0,))` (and its relay routes; einsum54 merge chain -> consumer), as in D12.  The best plan outside the
experts is the MILP optimum 0f4a85e7cd (n_d13_best_outside.json; S1 17.799 fused / 17.945 written, 29% above
cm_asynctp). Against cm_asynctp: elementwise20-21, the q RoPE chain (elementwise34-40) and elementwise48 go from heads
/8 to s/8; einsum19 and einsum49 to s/8 with a heads time digit of 2 in place of cm_asynctp's s time digit;
elementwise50 and elementwise52 to s/8 with a heads time digit of 2; elementwise51 to s/2 x heads/4 with a heads time
digit of 2; attention53 to heads 2 x s 4 zigzag with a heads time digit of 2; einsum54 to `[s 8 u, e 8 t0 (shifted), e 2
t1]` with the o_proj weight relayed. The MILP prices it 1.0 ms below ulysses; S1 puts it 3.5 ms above, from
communication (CE 5.6 ms, wait comm 6.1 ms against ulysses' 3.0 / 2.0).

### 21.5 What a real C5 search needs, from this run

- Time: load + build 228 s, MIP starts 151 s, presolve 369 s, root LP ~180 s (presolve end to the root bound at 703
  s), root cuts and heuristics to a 0.75% gap by 800 s.  So about 17-18 min wall per run with the starts at MIPGap
  1% (measured once); D12's TimeLimit 600 ended in presolve.  A no-start run was not made (as told); D12's no-start
  presolve took 366 s and found its first incumbent (31.958 ms) only at 601 s, so it needs at least the same 800 s
  plus whatever the heuristics take to come near 11.8 ms -- not measured.  A tighter gap than 1% or a fuller pool
  (PoolSearchMode 0 left 6 solutions) would need more branching time; not measured.
- What limits the result is not the time: at the 1% gap the MILP's best plans are 29-37% above the best expert in
  S1 (MILP / S1 0.63-0.66 for them against 0.89-0.97 for the experts), the ranking is inverted (Spearman -0.7), and
  the S1 #1 is a start.  On C5 the MILP undervalues the communication of the plans it prefers, as on C2 (D9-D12).

### 21.6 Where D13 stands

Exact rule in (C2 = D11's 8 optional, brute-force confirmed; C5 30 optional / 44 required, no brute force at 163,840
choices; residents' producers optional); C2 model and LP identical to D11's; all 23 C5 starts feasible with MILP <=
resolved S1 (the two absorbed zigzag starts above their own S1, accepted); D9's pool programs feasible; T4 records
"not applicable" instead of failing (not exercised in this run: its winner fits the small instance).  The 1,800 s run
closes the 1% gap at 800 s; its best S1 is tpsp's 14.009 ms, not below cm_asynctp's 13.805 ms.

## 22. D14 (diagnosis only): C5's MILP optimum o (0f4a85e7cd) against ulysses (815de7c4b1) (2026-12-09; `step3/d14/`)

The question: the D13 run's MILP optimum o has MILP T 11.791 ms but S1 17.799 ms; ulysses 12.795 / 14.312 ms.  No
rule, row or S1 change; the counterfactuals of 22.6 are scratch rows in a fixed model, removed after.  Code = HEAD
fdb21c4 + this section's changes (`d14/<step>/version.txt`, `code.diff`); pro6000; chains in `d14/scripts/`.  Every
number below is from the file named with it (paths relative to `step3/d14/`).

Files: `1_diag/` (d14_diag.py: `diag.log`, `diag_o.json`, `diag_ulysses.json`, S1 event timelines `timeline_o.csv`,
`timeline_ulysses.csv`; d14_waits.py: `waits.log`, `waits.json`, `waits_o.csv`, `waits_ulysses.csv`), `4_pipe/`
(d14_pipe.py: `pipe.log`, `pipe.json`), `5_cf/` (d14_cf.py: `cf.log`, `cf.json`; `first_run/cf.log` = a first run that
stopped after CF1 on a script error, same CF1 numbers), `2_merge/` (d14_merge.py), `3_t3/` (T3 after the refactor).

### 22.1 Definitions: S1 (common/cost.py)

- Resources: a CE copy is one node on ("copy", receiver) and ("copy_src", sender) (cost.py:622); a launch is on
  ("compute", device).  `schedule` (cost.py:802-823) keeps one in-order queue per resource sorted by `Node.order`
  (cost.py:811); a node starts at the latest finish among its dependences and its queue predecessors, and `Node.after`
  is the one that finished last (cost.py:823).
- `busy[d][engine]` = the sum of `dur` of the nodes on (engine, d) (cost.py:744).  d* = the device whose last node
  finishes last (cost.py:751).
- compute / merge / nccl = the sums of `dur` of d*'s compute-stream nodes by kind (cost.py:752-753): on d* only.
- wait_comm / wait_devices (cost.py:756-768): for each launch on d*, the gap from the previous launch's finish to its
  start is walked back along `Node.after`; the time a CE / NCCL node ran in the gap counts as wait_comm, any other node
  as wait_devices (cost.py:761); after d*'s last launch, the same walk from the makespan (cost.py:768).  On d* only.
- ce = busy[d*]["copy"]: every CE copy into d*, overlapped with compute (cost.py:769).
- The splits of 22.5 classify exactly the walk's links (the same nodes and seconds), so they sum to these numbers.

MILP (for reading 22.4-22.6): dagp / dags count cu, which exist only for readers whose option is "whole-first" (one
task per device: milp.py:293-295, used at :258); a cu is the minimum over devices of the pair's CE busy into the device
(milp.py:266); the DAG rows take only "copy" and "compute" busy (milp.py:182, :190), copy_src appears only in
`engine[copy_src, d]` (T >= the sum, milp.py:148); a pipelined edge's rows are S_c >= S_p + task(p, 0) + last / n and
F_c >= F_p + merge + tail / n + task(c, -1) (factored.py:899-900), the block row being relaxed by the pipe credit
(factored.py:889).

### 22.2 Item 1: the fixed-program solves

d14_diag.py fixes each program (x, residents, weight starts, fused edges: d7_diag.fix_program), minimizes T (MIPGap 0),
then fixes the binaries and minimizes sum(S + F) at that T (one earliest schedule). `diag.log`: ulysses MILP T 12794.6
us, o 11791.4 us -- the D13 run's values; S1 14311.7 / 17799.3 us, d* = 0 for both. Gates at the solution (`diag_*.json`
key `gates`): o -- pipe = 1 on E_000065 (elementwise51 -> attention53), E_000061 (einsum49 -> elementwise51) and
E_000066 (elementwise52 -> attention53), the same three overlap credits, no yr, use 1 on every op the program computes
(55 ops) and 0 on the 19 unused G' alternatives (`derived.log`), nonzero cu only for weights and E_000067 (186.6);
ulysses -- no pipe, overlap or yr, nonzero cu including E_000059 525.7, E_000065 376.9, E_000066 525.7, E_000067 361.7.
The pipe binaries are not unique at o's fixed program: d14_pipe.py's solve of the same program (`pipe.json` T 11791.381)
pipelines five edges (also E_000063 elementwise50 -> 52 and E_000061 einsum49 -> elementwise50) and has S[attention53] =
1214.0 against 1370.7 in `diag_o.json` (key `S`).

### 22.3 Item 2: components and structure

| (us; d* = 0) | ulysses S1 | ulysses MILP | o S1 | o MILP |
|---|---|---|---|---|
| compute (S1) / compute engine at d* (MILP) | 12291.4 | 12287.3 | 11667.9 | 11663.8 |
| MILP options busy - fusion savings at d* | - | 13224.4 - 937.1 | - | 12600.5 - 936.7 |
| merge / NCCL | 0 / 0 | - | 0 / 0 | - |
| CE into d* (S1 ce) / MILP copy engine at d* | 3009.2 | 3009.2 | 5617.4 | 5429.8 |
| MILP copy_src engine at d* | - | 3009.2 | - | 4785.7 |
| wait comm / wait devices (S1) | 2020.2 / 0.0 | - | 6131.4 / 0.0 | - |
| T - compute engine at d* (MILP idle) | - | 507.3 | - | 127.6 |
| launches on d* | 14 | - | 35 | - |

(`diag.log`, lines "S1 on d*" and "MILP at d*"; the MILP has no launch count or wait split.)  Derived numbers of
this section are in `derived.log` (d14_numbers.py, from the saved files): compute S1 - MILP at d* 4.1 us for both; S1
- MILP T 1517.1 (ulysses) and 6007.9 us (o).

Structure (`diag.log`, "## o against ulysses"): o differs from ulysses on attention53 (heads 2 x s 4 zigzag + heads
time digit 2, against heads 8), einsum19 / einsum49 (+ heads time digit 2), elementwise50 / 52 (+ heads time digit;
fused as group:elementwise50), elementwise51 (s 2 x heads 4 + heads time digit), einsum54 (`[s 8, e 8 t0 shifted, e 2
t1]`, o_proj weight relayed) and the o_proj weight start (heads instead of e); every other op and weight as ulysses.

### 22.4 Item 3: S1's waits on d*, from S1's own timeline

`waits_o.csv` / `waits_ulysses.csv` (one row per waiting launch on d*: the transfer it waited for, its issue time =
its data-ready time from the timeline, its start, the queueing start - issue, the transfers it queued behind with
their queue resource and seconds, its duration and finish, the launch's start); the full node timeline in
`timeline_*.csv` (every node: resources, order, dependences, the dependence that made it ready, its queue predecessor
per resource, start, finish, duration).  o's waits (`waits.log`): 8 launches; one dominates:

| launch on d* | gap | waited for | issued | started | queued | dur |
|---|---|---|---|---|---|---|
| attention53 (launch 128) | 5204.4 (1862.8 -> 7067.2) | ce E_000059 (Q) 7->0 | 1526.0 | 6924.4 | 5398.5 | 142.8 |
| einsum54 (launch 164) | 373.5 | ce o_proj weight 7->0 | 0.0 | 16599.7 | 16599.7 | 11.3 |
| einsum19 (launch 48) | 116.1 | ce q_b_proj weight 7->0 | 0.0 | 892.0 | 892.0 | 31.8 |
| elementwise51 (launch 96) | 109.2 | ce E_000061 3->0 | 807.7 | 1693.4 | 885.7 | 98.5 |
| einsum54 (launch 156) | 97.9 | ce E_000067 4->0 | 16064.6 | 16064.6 | 0.0 | 97.9 |
| three weight gathers | 30.6, 27.4, 172.2 | norm, q_a, kv norm weights | 0.0 | | | |

The chains (`waits_o.csv`, column `behind`): attention53's Q copy 7->0 queued on copy_src:7 behind 7->4, which
queued on copy:4 behind E_000065 copies 3->4, and on through E_000065 / E_000066 copies 3->4..7, 2->3..7, 2->0, 2->1,
1->7, 0->7 on copy_src:2, copy_src:3 and copy:4-7; einsum54's o_proj weight copy behind o_proj copies on copy_src:7,
then E_000067 copies; einsum19 behind q_b weight copies on copy_src:7; elementwise51 behind E_000061 3->1 on
copy_src:3; the weight gathers behind their own copies on copy_src:7 (the 172.2 also behind q_b weight copies).

ulysses (`waits.log`): 5 waiting launches; attention53 (launch 88) 1428.2 us waiting for E_000059 7->0, issued
1320.7, started 2991.8 (queued 1671.1) behind Q copies to devices 1-6 on copy_src:7 and E_000065 / E_000066 copies on
copy:6, copy:7, copy_src:5; einsum54 361.7 waiting for E_000067 7->0 (queued 310.1 behind E_000067 copies on
copy_src:7); three weight gathers 30.6 / 27.4 / 172.2.

MILP lags and rows on these edges (`diag.log` edge lines; `pipe.log`; "room" = right-hand side minus left-hand side of
the >= row at the fixed solve, i.e. minus Gurobi's Slack):
- o, Q edge E_000059 elementwise48 -> attention53: pair blocking lag 275.3, per reader 275.3-550.5, tail 550.5, CE
  busy into d* 275.3; MILP S_c - F_p 515.4; block room 240.1; dagp[attention53] room 1094.7, dags[elementwise48,
  attention53] room 659.6 -- neither has a nonzero cu term of E_000059 / E_000065 / E_000066 (`diag_o.json` gates.cu
  holds none of them): attention53's option is not whole-first (`pipe.log`: "whole-first for attention53: False").
  dagi[elementwise48, attention53, 0] room 9541.7, dagc room 748.0, engine[copy, 0] room 6361.6.
- ulysses, the same edge: pair lag 525.7 (= CE busy into d*), S_c - F_p 690.0, block room 164.3, dagp[attention53]
  room 0.0 (tight: S[attention53] 1549.8 held by it, `diag.log` chain), dags[elementwise48, attention53] room 308.5
  with cs[elementwise48,62] = 525.7 (`diag_ulysses.json`).
- o, the K / V edges (`pipe.log`, d14_pipe.py's solve): E_000066 elementwise52 -> attention53, n = 2: last 1926.8,
  tail 1926.8, per-slot lag 963.4; pipe start row tight (S_c 1214.0 = S_p + task(p, 0) + 963.4); finish row room
  4563.5; dagi[elementwise52, attention53, d] room 8362.9-9188.6; E_000065 elementwise51 -> attention53, n = 2: last
  1005.7, tail 1824.0, per-slot lag 502.8; pipe start row room 147.6, finish row room 4467.9.

### 22.5 Item 4: the splits, with closure (`waits.log`, `waits.json`)

Split A = the user's classes, each link of the walk classed by the edge whose transfer the launch waited for: (b) the
waited edge has pipe / overlap 1 (tested first), (a) it is into or out of an attention op, residual otherwise; (c) a
link of another tensor reached through a queue.  Split B = each link classed by the edge of the transfer that ran.

| us | o: split A | o: split B | ulysses: split A | ulysses: split B |
|---|---|---|---|---|
| (a) attention in / out | 383.4 | 631.8 | 887.4 | 1790.0 |
| (b) pipe / overlap edges | 109.2 | 5028.1 | 0.0 | 0 |
| (c) cross-edge queue | 5308.9 | - | 1044.2 | - |
| residual / weights | 329.9 | 471.5 (weights) | 88.6 | 230.3 (weights) |
| sum (Report 6131.4 / 2020.2) | 6131.4 (closure 9.1e-13) | 6131.4 (9.1e-13) | 2020.2 (0.0) | 2020.2 (2.3e-13) |

o's (c), 5308.9 us: by the tensor that ran E_000065 2991.1, E_000066 1927.8, E_000067 248.3, q_b_proj weight 141.6;
by destination into another device 5166.1, into d* 142.8; by queue copy_src:2 1747.1, copy_src:3 1227.2, copy:7 371.9,
copy:4 218.7, the rest on copy:4-7 together with copy_src:2 / 3.  ulysses' (c), 1044.2: E_000066 525.7, E_000065
376.9, q_b_proj weight 141.6, all into other devices (copy:7 830.4, copy:6 106.9, copy_src:5 106.9).

CE busy into d* (cost.py:769), split by the copied tensor's class (`diag.log` "CE split"; per tensor in `waits.log`):
o a 481.3 (E_000059 285.5, E_000067 195.8), b 3711.6 (E_000066 1998.6, E_000065 1121.7, E_000061 591.3), weights
1424.5; sum 5617.4 (closure -1.0e-11).  ulysses a 1790.0 (E_000059 525.7, E_000066 525.7, E_000065 376.9, E_000067
361.7), weights 1219.3; sum 3009.2 (closure 0).  (CE busy has no queueing class; (c) is a waiting class only.)

### 22.6 Item 5: which class dominates, and what the MILP charges

By the user's classes (split A), (c) dominates o's wait comm: 5308.9 of 6131.4 us, 5166.1 of it transfers into other
devices -- the K / V tensors of the two pipelined edges into attention53 (E_000065, E_000066), queued on the copy
sources 2 and 3 and the copy engines of devices 4-7, ahead of the Q copy 7->0 in copy_src:7's queue.  Quantified as
asked (22.5); its cause in the MILP is not demonstrated (22.7).

What the MILP does not charge, demonstrated (rule 5): in o the attention's inputs are not whole-first, so no cu of
Q / K / V enters dagp[attention53] or dags[u, attention53] (22.4).  `cf.log` / `cf.json` (d14_cf.py): only that is
changed in a scratch copy of o's fixed model -- the attention's three input transfers counted in dagp / dags as if
whole-first (rows added, removed after) -- with three choices of seconds; the prediction is computed from the base
solution before re-solving (base T 11791.4, S[attention53] 1214.0, F[attention53] 10528.1, dur 8997.4-9125.0):

| counterfactual (seconds counted) | rows | bound on S[attention53] | predicted T rise | T after | rise |
|---|---|---|---|---|---|
| CF1: min over devices of the pair's CE (the model's cu rule) | 60 | 2480.4 | 1077.4 | 12868.7 | +1077.4 |
| CF2: the pair's CE into each device, one row per device | 480 | 4212.5 | 2809.5 | 14600.8 | +2809.5 |
| CF3: S1's realized CE into each device (timeline_o.csv) | 480 | 4341.2 | 2938.2 | 14729.5 | +2938.2 |

Each rise equals its prediction.  With CF1 alone o's fixed T (12868.7) is 74.2 us above ulysses' (12794.6, whose
attention is whole-first and unaffected), the order S1 gives.  The input seconds (`cf.log` "input" lines): E_000059
275.3 / 550.5 per device (S1 285.5 / 571.0), E_000066 1101.0-1926.8 (S1 1142.1-1998.6), E_000065 828.2-1459.2 (S1
855.5-1495.6); S1's realized seconds are 2.5-3.9% above the pair's (`derived.log`).  Increments (`derived.log`): the
whole-first exclusion 1077.4 us of T (CF1 - base), the minimum over devices 1732.1 more (CF2 - CF1), the pair's
seconds against S1's 128.7 more (CF3 - CF2); after CF3, 3069.7 us of o's S1 - MILP gap remain.

Class (b), per pipelined edge (rule 6; `pipe.log`, `derived.log`), into d*:

| edge | n | MILP last / n, tail / n | S1 per plan step into d* (copies, us, start - ready) |
|---|---|---|---|
| E_000066 elementwise52 -> attention53 | 2 | 963.4, 963.4 | step 24: 7, 999.3, 621.5; step 25: 7, 999.3, 2587.0 |
| E_000065 elementwise51 -> attention53 | 2 | 502.8, 912.0 | step 25: 2, 373.9, 1816.4; step 26: 4, 747.8, 3635.2 |
| E_000061 einsum49 -> elementwise51 | 2 | 281.5, 281.5 | step 22: 3, 295.6, 239.7; step 23: 3, 295.6, 688.6 |
| E_000061 einsum49 -> elementwise50, E_000063 50 -> 52 | 2 | 0, 0 (no transfer in the pair) | as above / none |

In the MILP's solve the pipe start row of E_000066 is tight (S[attention53] 1214.0 = S_p + task(p, 0) + 963.4) and
E_000065's has room 147.6; S1's first attention53 launch on d* starts at 7067.2 (`pipe.log`).

### 22.7 Not verified

- UNVERIFIED: that the remaining 3069.8 us after CF3 is the copy-source / copy-engine FIFO across devices (22.5 (c)).
  No counterfactual was run that charges copy_src or other devices' queues before attention53's start; the
  coordinator scoped (c) as quantify-only.  Code facts only: copy_src enters only the T >= sum rows (milp.py:148), and
  the DAG rows only "copy" / "compute" busy (milp.py:182, :190).
- UNVERIFIED: whether S1's static in-order queues (`Node.order`, cost.py:811) match the H100's issue order for this
  plan; not measured (no H100).

### 22.8 Item 6: re-rank with every mapped start

`milp.py`: `MILP.program` now builds its program with a new module function `assemble(S, x, fused, mat, z)` (the same
code, values passed in).  `d4_solve.py`: after the pool, `merge_starts` adds every mapped start of STARTS_JSON (its
fixed-solve MILP T from d2_build's rows and its x / f / mat / z, through `assemble`), deduped by signature (a pool
signature keeps the lower MILP T and lists the start); the re-rank takes the pool's top 20 plus every start; T4 runs
on the winner's program object.  T3 after the refactor: 32 passed, the 32 T3 lines identical to D11's (`3_t3/t3.log`).

Merged C5 table from the saved D13 files (`2_merge/merge.log`, d14_merge.py: the run's 5 pool signatures + the 23
mapped starts of `d13/3_c5/build.json` -> 19 signatures; nothing solved; each start's S1 here equals d2_build's S1
resolved, largest difference 0.0 us over 20 starts):

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | from |
|---|---|---|---|---|---|
| 1 | 13.039 | 13.805 | 0.945 | 5fc60ae786 | start: cm_asynctp |
| 2 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | pool 5; start: tpsp |
| 3 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | pool 4; start: ulysses |
| 4 | 13.182 | 14.740 | 0.894 | 5db72cd4c0 | start: mercury |
| 5 | 14.524 | 15.458 | 0.940 | e046b9aa8e | start: column_split |
| 6 | 15.941 | 16.420 | 0.971 | 6f47b5d5b0 | start: aglatent, aglatent zigzag |
| 7 | 11.791 | 17.799 | 0.662 | 0f4a85e7cd | pool 0 (o) |
| 8 | 16.432 | 18.140 | 0.906 | a6e9ea3c4c | start: ring_merged_qkv |
| 9 | 11.977 | 18.419 | 0.650 | 37d9598e40 | pool 3 |
| 10 | 16.327 | 18.732 | 0.872 | c98c9b88fd | start: ring, ring zigzag |
| 11 | 11.890 | 18.865 | 0.630 | 9d44f2018d | pool 2 |
| 12 | 15.001 | 19.956 | 0.752 | 5211d0349e | start: agkv, agkv zigzag |
| 13 | 49.904 | 51.964 | 0.960 | 8d85d6779f | start: split_kv |
| 14-19 | 2016.3-2865.4 | 2016.5-2867.3 | 0.999-1.000 | | the absorbed starts |

With the starts merged the S1 #1 is cm_asynctp itself (13.805 ms), ahead of the pool's best (tpsp, 14.009).

## 23. D15: the first-slot share in dagp / dags -- stopped at check 1 (2026-12-09; `step3/d15/`)

The user's fix (via the coordinator): replace milp's all-or-nothing `_whole_first` by the reader option's first-slot
share of each input, zero new binaries; checks 1-5 in order, stop at the first failure.  The user also said: do not
chase the remaining ~3.07 ms of D14 (cross-device copy_src -> copy FIFO chains) and do not change S1.  Code = HEAD
7048280 + the change below (uncommitted; `d15/1_rows/version.txt`, `code.diff`); pro6000; chain `d15/scripts/`.

### 23.1 The change

`milp.py`: `_share(t, c, r)` -- 1 when t's route is hoist or no time digit of option r splits t's axes (`ir.reads`,
the op's names of them); 0 when t is relayed, or a splitting time digit's axis is the op's query or key axis and the
op is causal (`spec["causal"]`, `spec["query_axis"]`, `spec["key_axis"]`); else 1 / n, n the product of the splitting
digits' extents.  `_whole_first_ce` -> `_first_ce`: per (tensor, need class) the reader options are grouped by (reader
op, share) for share > 0, one row per group `u >= share * expr - share * cap * (1 - sum x of the group)` (expr = the
min over devices of the pairs' CE, as before); a transfer's reader set W (for dagp / dags) = the readers with a
positive share.  `_whole_first` (milp.py) and FMILP's override (factored.py, "no loop entry for t") removed: one rule
for the sandbox space and the factored one.  Docstrings updated.  New scripts: `d15_gate.py` (the stop conditions),
`d15_fixed.py` (check 4b, not reached), `d15_viol.py` (the diagnosis below).

### 23.2 Check 1 fails: 8 violated rows, all unfused, all on T3's random programs

`d15/1_rows/rows.log` (d9_rows.py, the rows2 method of D9 / D10 on the same 66 programs: the D8 re-priced pickle with
D6's build / starts / no-start JSONs) and `gate.log`:

| class | rows | violated | worst (us) | D10 (`d10/1_rows/rows.log`) |
|---|---|---|---|---|
| dagp | 490 | 1 | -9.2 | 479, 0 |
| dagp [fused] | 718 | 0 | 0 | 718, 0 |
| dags | 2199 | 7 | -261.6 | 1851, 0 |
| dags [fused] | 9858 | 0 | 0 | 9992, 0 |

Every other class as in D10 (dagc / dagi 0 violated; the kept data-edge stream rows 1424 / 4592 violated, the D9
finding).  The chain stopped here (`d15/STOPPED`); T3, c_experts, the Spearman, C5 and the C5 run were not run.

### 23.3 The violations, from S1's timeline (`d15/1_rows/viol.log`, `viol.json`; d15_viol.py)

Per violated row: its nonzero cs terms at d9_rows' least cu values, each cu's tensor with the readers the fixed
program selects (share, route, time digits), and S1's first task of the row's ops per device against the finish of the
first CE copy of that tensor into the device.

| program | row (by, us) | charged: tensor, u | reader: share, route, time digits |
|---|---|---|---|
| seed=1 | dags[elementwise16, 17] (-261.6) | E_000022, 723.5 | elementwise17: 1, hoist, s 2 t0 + kpw 2 t1 |
| seed=1 | dags[elementwise7, 8] (-89.9) | E_000008, 151.2 | elementwise8: 1, hoist, s 2 t0 |
| seed=0 | dags[elementwise8, einsum11] (-73.6) | E_000010, 98.8 | einsum11: 1, hoist, e 2 t0 shifted + s 4 t1 |
| seed=1 | dags[elementwise6, 8] (-55.3) | E_000008 151.2, E_000007 178.0 | ew8 / ew7: 1, hoist, s 2 t0 / s 4 t0 |
| seed=0 | dags[elementwise18, attention26] (-22.0) | E_000025, 58.7 | attention26: 1, hoist, s_k 4 t0 sh + kpw 2 t1 |
| seed=1 | dags[elementwise7, einsum10] (-15.3) | E_000010 40.0, E_000008 151.2 | einsum10: 1/8, stream; ew8: 1, hoist |
| seed=1 | dags[elementwise24, 25] (-8.7) | E_000031, 17.5 | elementwise25: 1, hoist, kpw 8 t0 shifted + s 2 t1 |
| seed=2 | dagp[elementwise0] (-9.2) | X0, 21.5 | elementwise0: 1/8, stream, s 4 t0 + e 2 t1 |

(seed = T3's "random seed=k" program; kpw = k_proj_weight00; ew = elementwise; sh = shifted.)

Two patterns, both in S1's own numbers (`viol.log`):
1. Hoist with a time digit (7 rows): the rule gives share 1 ("the first task needs the whole box"), but S1 starts the
   reader's first task when the pieces that task reads are present, not the whole hoisted box.  E.g. seed=0: einsum11's
   first task on device 0 starts at 4893.7 us, before the first CE copy of E_000010 into device 0 finishes (4992.5);
   attention26 on device 0 at 9986.8, before E_000025's first copy into it (10116.2) -- those first tasks read only
   local pieces.
2. A stream reader with share 1 / n (1 row): seed=2, X0 into elementwise0 (share 1/8, s 4 x e 2 time digits):
   elementwise0's first task on device 0 starts at 12.3 us, when the first CE copy of X0 into device 0 finishes
   (12.3), while the row charges 21.5 us (1/8 of the least CE over devices).  Why the first slot needs less than 1/8
   of the transferred seconds is UNVERIFIED (the boxes were not inspected); the likely reason is that part of the
   first slot's box is already on the device, the CE counting only the remote part, which the slots do not share
   evenly.
D10's whole-first rule (share 0 for every reader option with more than one task per device; FMILP: no loop entry for
t) charged none of these readers and had 0 violations on the same programs.

UNVERIFIED (not run): whether either variant below would pass check 1.

### 23.4 Options (not implemented; the user / coordinator decide)

- (a) Hoist like stream: share by the splitting time digits, 1 only when no time digit splits t.  Would remove
  pattern 1's "share 1"; pattern 2 (the local overlap) stays, so it alone would not pass check 1.
- (b) The share from the pieces: per device, the CE seconds of the first slot's remote pieces (the need key's
  first-slot boxes minus what the device holds), the minimum over devices as the row's term.  Exact for both
  patterns, but needs per-slot pricing of the pairs (a pricing change and a re-price).
- (c) Keep D10's whole-first rule (0 violations) and leave o's attention inputs uncharged (D14: +1077.4 us at full
  share, which D14's CF1 showed is enough to reorder o behind ulysses).

### 23.5 Decision (user, 2026-12-09): rolled back; no more CE-queue rows in the static MILP

The D15 code (milp.py `_share` / `_first_ce`, factored.py; the full diff is `d15/1_rows/code.diff`) is reverted: the
MILP is D14's (D10 whole-first rule, 0 violations).  The user's reasons: the S1 re-rank over the pool and every mapped
start (D14, `merge_starts`) already keeps the experts' best (C2: d; C5: cm_asynctp 13.805 ms), so the op-level static
MILP need not be forced to see the dynamic copy-engine FIFO; if the search should later find plans beyond the experts,
the direction is a different outer loop (S1-driven local neighbourhood search, or the MILP's skeleton plus no-good cuts
or a heavy-CE penalty heuristic), not tighter strict lower bounds.  The d15 scripts and results stay as the record of
the failed rule; d15_gate.py / d15_viol.py / d15_fixed.py need the reverted code to run.

## 24. D16: the C5 flat 8 search with the fa3_qv leaf (2026-12-10; `step3/d16/`)

The coordinator's task: with the fa3_qv library leaf merged (a4fb016) and its 8 measured rows in the h100 table
(668f792), price C5 again, build, map the 23 starts, one run with the starts (TimeLimit 1800, the D13 parameters,
re-ranked by S1 over pool + every start), the plans.  The MILP is D14's (D15 rolled back in 85bd918: D10's whole-first
rule).  Code = HEAD 668f792 unchanged; new scripts `d16_impls.py`, `d16_summary.py`, `d16_variant.py`
(`d16/<step>/version.txt`, `code.diff`); pro6000; chains `d16/scripts/`.  An API outage cut the session after step 3;
the run was started afterwards from the saved step-2 pickle and build (the coordinator checked: no process running,
step 1-3 outputs complete).

### 24.1 Experts and pricing (`d16/1_price/`)

- Experts on the new tables (`b_baseline.log`, b_baseline.py, 37 s): the plain-form experts as before (cm_asynctp
  13.805, tpsp 14.009, ulysses 14.312 ms ...); the absorbed ones now 32.620 (agkv[absorb] zigzag) to 71.546 ms
  (ring[absorb]), against 2,016-5,322 ms on the math-path rows (`d10/c5/b_baseline.log`) -- the same numbers as the
  other agent's re-price (`h100_calib/mla_leaf/reprice/out/b_baseline_after.log`, `expert_impls.log`).
- Pricing (`price.log`, d2_price.py C5 on 16 processes): 1,188.3 s (options 428.2, dominance 31.2, pairs 714.2, save
  9.7); 51,899 skeletons, 933,867 options, 199,043 after dominance (D10: 198,599; per op, only N_9d65473e956e3366
  changed, 19,538 -> 19,982 kept of 83,321), 348,327 pairs; attention pieces priced by the roofline 0.
- Which implementation priced the attention leaves (`impls.log`, `impls.json`, d16_impls.py: every option's blocks
  re-priced by a fresh Blocks whose leaf_impl is wrapped to record its answer; 362 s):

| attention op (form, `h100_anchor/proposal_mla/forms.log`) | dispatch.fa3_qv_fits | options | leaves |
|---|---|---|---|
| N_9d65473e956e3366 (A) | True | 19,982 | all fa3_qv: 961 distinct leaf calls, head extents 1-128 |
| N_1705ab9181c38fe6 (B) | False | 38,525 | default only (897 distinct) |
| N_32bde52c5310b992 (C) | False | 37,505 | default only (897 distinct) |
| N_ff0c413e3c8cba84 (D, split naive) | False | 36,936 | default only (897 distinct) |
| attention53 (plain) | False | 12,348 | no library leaf through leaf_impl (regional blocks: per-piece rows) |

  Every form-A leaf took fa3_qv over the default (math-path) row.  A form-A block cutting a sequence axis is priced
  at the whole-sequence leaf scaled by its share of the causal pairs (cost.py Blocks._causal, `_leaf(op, ext, (qa,
  ka)) * pairs / whole`), so the 961 distinct calls reduce to the 8 measured head counts (`impls.log`: e.g. 128 heads
  at 231,768.1 us for every sequence extent).

### 24.2 Build and the 23 starts (`d16/2_build/`)

`build.log` (d2_build.py on the step-1 pickle with the new b_baseline): 867,136 variables (200,586 binary), 1,500,144
rows, 75,422,257 nonzeros; load 22.5 s, build 205.6 s.  `gate.log`: all 23 starts map, status 2, MILP <= S1 resolved.
Starts against their own expert's 1/N S1 (ms; `build.log` table):

| expert | MILP | S1 1/N | MILP / S1 | S1 resolved | MILP / S1 resolved |
|---|---|---|---|---|---|
| tpsp[absorb] | 32.434 | 32.639 | 0.994 | 32.639 | 0.994 |
| agkv[absorb] / zigzag | 35.852 | 57.428 / 32.620 | 0.624 / **1.099** | 36.609 | 0.979 |
| ring[absorb] / zigzag | 48.545 | 71.546 / 46.744 | 0.679 / **1.039** | 49.283 | 0.985 |
| mercury[absorb] | 36.075 | 51.785 | 0.697 | 37.921 | 0.951 |
| tpsp[absorb] precomputed (both) | 36.888 | 37.313 | 0.989 | 37.313 | 0.989 |
| agkv[absorb] precomputed (both) | 40.327 | 63.009 | 0.640 | 42.190 | 0.956 |
| the 13 plain-form starts | as D13 | | | | |

The two absorbed zigzag starts exceed their expert's own S1 (`gate.log`: agkv 35,851.839 against 32,619.868 us, ring
48,544.870 against 46,743.773 us) by the same 3.232 / 1.801 ms as before the fa3_qv rows (`d13/3_c5/gate.log` prints
them in ms: 2835.963 against 2832.731, 2848.656 against 2846.855).  NOTES 20.3 and my D12 / D13 reports called them +3.2
/ +1.8 us -- a unit error, corrected in 20.3; 21.3 has ms.  Against the resolved S1 they stay below (0.979, 0.985).
24.4 takes the representative apart.

### 24.3 The run (`d16/3_run/`)

d4_solve.py, 23 starts, TimeLimit 1800, MIPFocus 1, MIPGap 0.01, Threads 8, PoolSearchMode 0, pool 200.

Started 01:41:08, d4_solve done 01:58:20 (`d4_solve.log`, `plans/d6_plans.log` headers): load 22.3 s, build 204.8 s,
solve 774.2 s, post 11.0 s (`derived.log`).  Inside the solve (`C5_8_factored_gurobi.log`): 23 MIP starts in 149.8 s
(incumbents tpsp 13.585 ms at 7.1 s, ulysses 12.795 at 14.1 s), presolve 364.1 s (715,882 rows, 837,659 columns,
52.3 M nonzeros left), root barrier done at 698.4 s ("Root relaxation: objective 1.169472e+04, 29148 iterations,
86.65 seconds"), heuristic incumbents 12.533 (714.2 s), 11.878 (721.1 s), 11.791 ms (767.8 s); status 2 at 774.1 s,
T 11.791381 / bound 11.703555 ms, gap 0.745%, 1 node, 6 solutions.  MILP: 867,136 variables, 1,500,144 rows, 75.4 M
nonzeros (`2_build/build.log`).

Re-rank, pool + every start (`d4_solve.log` table, `summary.log` with the attention form per row): pool 6 -> 5
assignments -> 19 signatures with the starts; T4 on the S1 winner ok (3.98e-16); Spearman(MILP T, S1) 0.872 over the 19.

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | attention (form) | from | CE / wait comm (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.039 | 13.805 | 0.945 | 5fc60ae786 | attention53 (plain) | start: cm_asynctp | 2.124 / 0.761 |
| 2 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | plain | pool; start: tpsp | 0.812 / 0.421 |
| 3 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | plain | pool; start: ulysses | 3.009 / 2.020 |
| 4 | 13.182 | 14.740 | 0.894 | 5db72cd4c0 | plain | start: mercury | 4.071 / 2.203 |
| 5 | 14.524 | 15.458 | 0.940 | e046b9aa8e | plain | start: column_split | 1.929 / 1.571 |
| 6 | 11.791 | 15.934 | 0.740 | e3989221de | plain | pool (the MILP optimum) | 3.678 / 3.996 |
| 7 | 11.878 | 15.950 | 0.745 | 64cae151dd | plain | pool | 3.726 / 3.926 |
| 8 | 12.533 | 16.402 | 0.764 | ea82a83356 | plain | pool | 4.752 / 4.649 |
| 9-12 | 15.001-16.432 | 16.420-19.956 | 0.752-0.971 | | plain | starts: aglatent, ring_merged_qkv, ring, agkv | |
| 13 | 32.434 | 32.639 | 0.994 | 8cf6087386 | N_9d65473e956e3366 (A) | start: tpsp[absorb] | 0.812 / 0.411 |
| 14-18 | 35.852-48.545 | 36.609-49.283 | 0.951-0.989 | | A | the other absorbed starts | |
| 19 | 49.904 | 51.964 | 0.960 | 8d85d6779f | plain | start: split_kv | 12.862 / 28.865 |

- S1 #1: cm_asynctp's own program (13.805 ms), unchanged; d6_plans `m_d16_winner.json`: "no difference from the best
  expert's program".
- Best absorbed plan in pool + starts: the tpsp[absorb] start, S1 32.639 ms (MILP 32.434); every absorbed row is a
  start.  No pool plan uses an absorbed attention (`summary.log`: "pool rows with an absorbed attention: 0").
- The MILP optimum is e3989221de (S1 15.934 ms, +15.4% over cm_asynctp, `derived.log`), at the same MILP T as D13's
  0f4a85e7cd (11.791381 ms; S1 17.799): `4_diag/odiff.log` -- it differs from 0f4a85e7cd in elementwise51 (s 8 + heads
  time 2 instead of s 2 x heads 4 + heads time 2) and the o_proj weight start (e instead of heads).
- d6_plans' "best outside the experts" (`n_d16_best_outside.json`) is 5db72cd4c0, the mercury start's representative
  (its attention53 option was dominated; d2_build started it from the dominating option 8833), S1 14.740 ms -- a start,
  not a searched plan; the best searched plan outside the experts is the MILP optimum e3989221de
  (`o_d16_milp_optimum.json`).

### 24.4 The absorbed zigzag starts: the representative (`d16/4_diag/variant.log`, `variant.json`; d16_variant.py)

`derived.log`: agkv[absorb] zigzag MILP - expert S1 = 3.232 ms, S1 resolved - expert S1 = 3.989 ms; ring[absorb] zigzag
1.801 / 2.539 ms -- the same in D13 and D16.
- The variant the factored rule picks for the absorbed attention (N_9d65473e956e3366, spatial digits s/8): the rule
  scores each (local digit, zigzag) choice by the first slot's attention compute (max over devices, then sum, then
  knobs; factored.variants).  Its pick is {s: no local digit, zigzag} (28,974.3 us max, 231,792.1 us sum) -- the
  expert's own variant, for both experts.  S1's compute on the critical device is the expert's (agkv 31.765 ms both;
  ring 31.768 against 31.775).
- What differs (d6_plans.diff of the start's program against the expert's, both fused; `variant.json` key
  `diff_start_vs_expert`: 51 lines for agkv, 52 for ring): every other op the program computes (the RMSNorm chains,
  the projections, the RoPE chains, einsum54, elementwise55 ...) runs `s 8` in the start and `s 8 zigzag` in the
  expert; for ring also the attention's time digit `s_k 8 t0` loses its zigzag.  The factored space
  resolves zigzag only on causal ops (factored.py module docstring: every other op is "the plain skeleton"), so its
  representative runs the zigzag attention between contiguous-sequence neighbours.
- S1 start - expert (`variant.log`): agkv -- compute +0.000, CE +2.678, wait comm +3.892, wait devices +0.097 ms,
  makespan +3.989; ring -- compute -0.007, merge -6.049, CE +2.656, wait comm +3.336, wait devices +5.260 ms, launches
  -6, makespan +2.539.  So the excess is the CE and waiting the zigzag / contiguous layout change between the attention
  and its neighbours brings, not the attention variant.  UNVERIFIED: which transfers make up the +2.678 ms of CE (the
  two timelines were not walked).  A finding only; nothing changed.

### 24.5 Where D16 stands

With fa3_qv pricing form A, the absorbed experts cost 32.6-71.5 ms (were 2,016-5,322) and form A's 19,982 options
are all priced with fa3_qv leaves; the search still prefers plain-attention plans (no pool plan absorbs), the S1 #1
stays cm_asynctp (13.805 ms) and the best absorbed plan is a start (tpsp[absorb], 32.639 ms).  The MILP optimum moved
to e3989221de (S1 15.934 against D13's 17.799 at the same MILP T).
