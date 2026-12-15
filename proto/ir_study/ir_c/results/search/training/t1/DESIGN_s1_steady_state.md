# DESIGN — S1 steady-state model for full activation checkpointing (T1, option B without clones)

**Status: design only, nothing implemented.** It extends S1 (`proto/ir_study/common/cost.py`), the IR C plan pricer, with a per-layer steady-state cost for an L-layer stack. The model is composed from the S1 replay of one single-layer plan.

The front end traces only the plain one-layer forward + backward (case C8, `PLAN_t1_frontend.md`). There are no clone ops and no `mesh/recompute.expand`.

`file:line` references are to the worktree at c57aba9, with the T1 changes applied (uncommitted).

## 1. The user's semantics, restated as what gets computed

For layer k of a stack of identical layers, in steady state:

| window | runs on the compute stream | overlapped (communication stream) | weights |
|---|---|---|---|
| forward F_k | layer k's forward compute and its exposed in-layer activation communication | AG(W_{k+1}): the next layer's weight gather | W_k gathered in F_{k−1} |
| backward B_k | **recompute** of layer k's forward (the same tasks, same decisions) + layer k's backward compute and activation communication | AG(W_{k−1}) and RS(dW_{k+1}) | W_k gathered in B_{k+1}; recompute and backward share it (no third AG) |

Three rules carry over unchanged:
- Recompute is priced as the forward's compute plus its in-layer activation communication. Its weight AG is never counted again.
- Peak memory counts only X_k as cross-layer activations. The in-layer peak is one layer's recompute + backward. Full (unsharded) weights count two layers.
- Contention between a window's compute and the overlapped collectives enters through α from `training/t0/3_alpha_micro/alpha_table.jsonl`, as a table lookup only.

## 2. Inputs: one single-layer plan and two S1 replays

- **P:** the lowered IR C program of case C8 (`ir_c/lower.lower`). Weights start at the program's 1/N placements; each dW ends at its weight's start (Case.paired). The backward starts after the phase barrier (`lower.py` emit).
- **R = `cost.price(case, P, m, tab)`:** the existing S1 report (`cost.py` Report: nodes, groups, busy, peak_bytes, weight_bytes).
- **P_loc = `local_plan(case, P)`** (new, §6): P with the layer's weight traffic and gradient traffic removed. The layer then runs as it does in steady state, where W_k is already gathered and dW_k leaves after the window:
  - every weight W: `Plan.inputs[W]` is replaced by the boxes its readers fetch per device, `_Lowering.need(W, d)` (what the gathers in P deliver), and every Move of W is dropped;
  - every paired dW: its Moves and Merges are dropped, and its contract is removed from `Plan.outputs`;
  - nothing else changes: activation Moves, Merges, Computes, steps and kernels stay as in P.
- **R_loc = `cost.price(case, P_loc, …)`.**

S1 must not reject P_loc. Every Compute reading W finds values at its region (placed); no output contract is left for dW.

### 2.1 Classification (from the plan, not names)

For every node n of R / R_loc (`cost.py` Node: kind ∈ compute | merge | nccl | ce, res, dur, start, finish, tasks):

- **phase(n):**
  - a compute node: the phase of its tasks' op (`Op.phase`; one phase per kernel, enforced by `lower.py` C10 and the coarsen rule);
  - a merge or move node: `fwd` if its plan step is below the barrier step b*, else `bwd`. b* is the first step of a `bwd` Compute in P, which lower's barrier makes later than every forward task.
- **traffic(n)**, for move groups and merges, from the tensor of its tasks:
  - `W` if the tensor is a case weight (`case.params`, a role-`param` tensor with a start placement);
  - `dW` if the tensor is a paired gradient (`case.paired`);
  - `act` otherwise.
  - Merge nodes of a `dW` tensor are the receiving folds of a CE reduction. They run on the compute stream (`cost.py` `_Run.merge`).

## 3. Equations

All times are per device d, then reduced as stated. S1 seconds come from the replays; α factors from §4.

### 3.1 Windows of the layer itself (R_loc)

- `F_loc(d)` = max finish of the `fwd` nodes on d's compute stream (compute, merge, NCCL). The activation CE copies into d count through their dependences: the forward compute that waits on them starts later.
- `E_F(d)` = `F_loc(d) − Σ dur(fwd compute + merge nodes on d)`: the exposed activation communication and waits of the forward. It is reported, not used separately.
- `B_loc(d)` = max finish of the `bwd` nodes on d − `T0_bwd(d)`, where `T0_bwd(d)` is the start of d's first `bwd` node (after the barrier).
- Window lengths: devices synchronize at the collectives of every window, so
  - `W_F = max_d F_loc(d)`;
  - `W_B = max_d B_loc(d)`;
  - `W_R = W_F`: recompute equals the forward window of P_loc. P_loc has no weight AG, so recompute counts "only that layer's Fwd compute and in-layer activation comm".

### 3.2 Per-layer weight and gradient traffic (R)

From R's groups (`cost.py` Group: tensor, kind, n, chosen, options, move_s, members):

- `A_W(d)` = Σ over the `W` groups of `seconds(grp, d)`, where:
  - `seconds(grp, d) = grp.seconds` when `grp.chosen` is an NCCL collective and d is a member;
  - otherwise `Σ move_s[i]` of the CE moves into d.
- `R_dW(d)` = Σ over the `dW` groups of `seconds(grp, d)`, plus `Fold_dW(d)` = Σ dur of the `dW` merge nodes on d (compute stream).
- Group size `n_grp = grp.n` and bytes per rank (the AG output or RS input on d) are kept per group for the α lookup.
- In a steady state of identical layers, `A_W` and `R_dW` are the same for every layer.

### 3.3 Overlap of one window: two streams with contention

A window is a compute-stream timeline `C = [(t_i, s_i)]`: the solo durations and shapes of the window's compute nodes in S1 order on the critical device. It runs against a communication job `Q = [(a_j, c_j)]`: the solo durations and keys of its collectives, serialized on one communication stream in the order of §1.

While node i and collective j run together:
- node i progresses at rate `1 / α_gemm(c_j, s_i)`;
- collective j progresses at rate `1 / α_comm(c_j, s_i)`;
- alone, each progresses at rate 1.

`OV(C, Q)` is the finish time of the later of the two streams under these piecewise-constant rates. It is computed exactly by an event walk: at each step, advance to the earlier completion of the current node or collective.

Two-job closed form, one node and one collective. If `t·α_g ≤ a·α_c`:
`OV = t·α_g + (a − t·α_g/α_c)`; otherwise `OV = a·α_c + (t − a·α_c/α_g)`.

Properties (exact): `OV(C, ∅) = Σ t_i`; `OV(∅, Q) = Σ a_j`; with α ≡ 1, `OV = max(Σ t_i, Σ a_j)`.

### 3.4 Steady state

- `T_F = OV(C_F, [AG(W_{k+1}) on d: A_W(d)])`, with `C_F` the compute timeline of R_loc's forward window on the critical device.
- `T_B = OV(C_F ⊕ C_B ⊕ Fold_dW, [AG(W_{k−1}): A_W, RS(dW_{k+1}): R_dW])`: recompute (C_F again), then the backward timeline `C_B` of R_loc. The CE reduction folds of dW_{k+1} also sit on the compute stream; NCCL reductions fold inside the collective (`cost.py` REDUCING).
- Per layer: `T_layer = T_F + T_B`, taken on the device that maximizes it. Every window ends at a synchronizing collective, so per-window maxima are added; an add-then-max would under-count.
- Step of L layers: `T_step = A_W^solo + L·T_layer + R_dW^solo`. The first layer's AG is exposed, and so is the last layer's RS. T1 optimizes `T_layer`; `T_step` is reported.

Exposure is reported per window as a breakdown:
- `T_F − W_F`: AG not hidden plus the contention slowdown;
- `T_B − (W_R + W_B + Fold_dW)`: the same for the backward window.

### 3.5 Peak memory (steady state, per device)

`M(d) = L·|X|_d + L·(|W_s|_d + |dW_s|_d + |O|_d) + 2·|W_f|_d + |dW_f|_d + max(peak_F(d), peak_RB(d))`, where:

- `|X|_d`: bytes of the saved layer input on d, P's `Plan.inputs[X0]` boxes. That is the only cross-layer activation.
- `|W_s|_d = R.weight_bytes[d]`: the 1/N start shards of one layer. `|dW_s|_d`: the bytes of the paired dW contract boxes on d. `|O|_d`: optimizer state of the shard, Adam m and v in fp32 plus an fp32 master copy (`autokernel/mesh/ir.py` ParamStorage: `master_dtype "fp32"`, `opt_states ("fp32", "fp32")`), so 12 B per local weight element.
- `2·|W_f|_d`: the gathered weights of two layers (current and prefetched): Σ over W of the bytes of `need(W, d)`.
- `|dW_f|_d`: one layer's unreduced dW pieces on d before its RS completes (the dW pieces P's computes write on d).
- `peak_F(d)`, `peak_RB(d)`: S1's V3 bookkeeping (`cost.py` `report`, `peak`) restricted to the steps below b* and to the steps from b* on in R_loc. The recompute's pieces live from the barrier on, so `peak_RB` is "one layer's recompute + backward".

## 4. α lookup

- **Table:** `training/t0/3_alpha_micro/alpha_table.jsonl`, 420 rows. Per row: `comm_op` ∈ {all_gather, reduce_scatter}, `group_size` ∈ {8, 4, 2}, `comm_MiB` ∈ {64, 256, 512, 856} (group 8) or {64, 256, 428} (groups 4 and 2), `gemm` = (M, N, K) of 21 bf16 shapes, and `alpha_gemm.median` / `alpha_comm.median` with their trials.
- **Key per (collective j, compute node i):**
  - `comm_op`: AG for `W`, RS for `dW`;
  - `group_size`: `grp.n`;
  - bytes: the per-rank bytes of j;
  - `gemm_shape`: node i's (M, N, K) if i is a GEMM einsum, read from its library binding as `price/leaf.op_model` reads it (Mx, Nx, Kx).
- **Lookup:**
  - Exact match on (comm_op, group_size).
  - Over bytes: piecewise-linear in log2(bytes) between the two bracketing measured sizes, clamped to the end points.
  - Over shape: the row of the nearest measured (M, N, K) in log-space, summing |log| over M, N and K. There is no interpolation across shapes and no fitting.
- **Nodes without rows.** The table has no non-GEMM compute (attention, elementwise, norms, folds) and no CE realization. For these:
  - the model reports an interval: lower end α = 1; upper end the largest α of the matching (comm_op, group_size, bytes) rows over all GEMM shapes;
  - closing the interval needs new library microbenchmarks with T0.3's protocol `bench_alpha.py`: attention fwd / bwd and a bandwidth-bound elementwise kernel against the same collectives, plus CE copies against GEMM. That needs approval.
- **α_gemm < 1 rows: 124 of 420**, mostly large GEMMs. These are confounded by power-cap clocks: solo 1380 MHz vs concurrent 1672 MHz (REPORT_t03.md, "Clocks"). Until the user decides on a locked-clock rerun, the model computes both:
  - `raw`: rows as measured;
  - `clamped`: α_gemm ← max(α_gemm, 1).
  - Both are reported, and the rows used are listed.

## 5. Stage 1 and Stage 2

- **Stage 2** (`ir_c/lns.py` S1Pool, which prices whole programs with lower + S1): it ranks by `T_layer` from §3.4 instead of the single-layer makespan. The pool evaluates P and P_loc (two S1 replays) per program, plus the α event walk.
- **Stage 1** (`ir_c/spatial_milp.py`): a linear relaxation that bounds `T_layer` from below:
  - **Window rows:** the layer's own windows with weights present, `W_F^MILP` and `W_B^MILP`. These are the existing S / F / T rows with the weight pairs' lags taken as 0, plus the existing `T_fwd` row (this commit) as the window boundary.
  - **Traffic terms:** `A_W = Σ_w Σ_k z[w, k] · a(w, k)`, where a(w, k) is the largest-device busy of placement k's pairs to the readers chosen (already priced: `SpatialSpace.pairs` from `("place", w, k)`; linear in the existing y / w variables). Likewise `R_dW = Σ y · busy` of the paired contract pairs (this commit's need keys `(CONTRACT, t, k)`).
  - **Bounds:** `T_F ≥ W_F^MILP`; `T_F ≥ ᾱ_c · A_W`; `T_B ≥ 2 W_F^MILP + W_B^MILP` (recompute + backward); `T_B ≥ ᾱ_c · (A_W + R_dW)`.
  - **Objective:** `T_F + T_B` (+ λ CE + ε Comm, as now).
  - **ᾱ_c:** the smallest α_comm of the rows matching the window's (comm_op, group_size, bytes class). The rows stay lower bounds of the event-walk value. Stage 2 re-ranks exactly.

## 6. Files and functions

| file | change | ~LOC |
|---|---|---|
| new `proto/ir_study/common/steady.py` | `local_plan(case, plan)`; `classify(case, plan, report)`; `windows(report_loc, b_star)`; `AlphaTable(path)`, `lookup(...)` and the raw / clamped variants; `overlap(C, Q, alpha)` (event walk); `steady_state(case, plan, m, tab, blocks, alpha) → SSReport(T_F, T_B, T_layer, T_step(L), A_W, R_dW, W_F, W_B, memory, exposure, alpha_rows_used, alpha_interval)` | 180 |
| `proto/ir_study/common/cost.py` | `Report` gains `phase_peak` (the V3 peaks of the steps below / from a given step), computed in `_Run.report` from the same pieces | 10 |
| `proto/ir_study/ir_c/spatial_milp.py` | the §5 rows and objective (a `steady=` switch; off keeps today's single-layer objective) | 40 |
| `proto/ir_study/ir_c/lns.py` | S1Pool scores by `steady_state(...).T_layer` when the case is a training case (Case.paired) | 15 |
| tests (new, after approval) | §7 (a) and (b) | 60 |

Total ≈ 245 LOC + 60 LOC of tests. No new plan primitive, no new op and no new IR field. The existing interfaces read are `Report.nodes`, `Report.groups`, the plan's steps, `Case.paired` and `case.params`.

## 7. Validation (nothing fitted to end-to-end timing)

- **(a) Identities**, a unit test on C8 small: with α ≡ 1 and no weight or gradient traffic, `T_layer = 2 W_F + W_B` exactly. `OV(C, ∅) = ΣC`; `OV(∅, Q) = ΣQ`; OV is monotone in every t, a and α; the closed form equals the event walk on one pair.
- **(b) α lookup:**
  - at every table key it returns the row's medians exactly;
  - between keys it stays within the bracketing rows;
  - the clamped variant never lowers α_gemm.
- **(c) Components, from the existing library tables only:**
  - every compute solo time is S1's (measured rows / model);
  - every collective solo time is `transfer.mover_time` / the peer_ce tables;
  - α is the T0.3 microbenchmark rows.
  - No parameter of the model is set from a plan's timing.
- **(d) A comparison, not a fit, on H100 later:** one forward window and one backward window of a chosen C8 plan, executed by the existing harness (`h100_anchor/execute.py`) with the next layer's AG (and the previous layer's RS) issued on a second stream, timed end to end and compared with §3.4's T_F and T_B. Report the error and the ranking agreement across a handful of plans. No model value is adjusted from it. (Running our plan is validation only, which hard constraint 4 allows; nothing is fitted.)
- **(e) Memory:** §3.5 compared with `torch.cuda.max_memory_allocated` of a two-layer execution in (d). Again a comparison, not a fit.

## 8. Open decisions (the user's)

1. A locked-clock rerun of T0.3, to separate contention from power-cap clocks in the 124 rows with α_gemm < 1 (needs sudo on the shared box).
2. New α microbenchmark rows for non-GEMM compute (attention fwd / bwd, elementwise) and CE copies against collectives (§4). Until then these windows report an α interval.
3. Whether Stage 1 adopts the §5 relaxation, or Stage 2 alone uses the steady-state model at first.
