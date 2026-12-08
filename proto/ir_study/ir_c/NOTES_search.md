# IR C search: design and report (CP1 = S1 pricer + T1 / T2 with the review fixes; CP2 = S2 expert table; CP2b = the non-causal ablation; CP3 = S3 MILP on C2 flat 8)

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
