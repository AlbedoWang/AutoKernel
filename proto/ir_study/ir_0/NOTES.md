# IR-0: the current representation of the AutoKernel search space (reference row)

Written by the IR-0 subagent (2026-12-06); saved verbatim by the main session because the harness refused the
subagent's write of REPORT.md.  Scripts and logs: this directory (space_count.py, summarize.py, catalog_witness.py,
rule_checks.py, families.py, run.sh, results/).  Per-op JSONs: pro6000 ~/aksolve/ir-study-20261206/ir_0/count_*.json.

Caveat added by the main session: the small instance used here had 2 KV heads (< MIN_AXIS 4), which removes IR-0's
head-parallel families on the small instance; the small config was changed afterwards to 32 q / 8 KV heads (README §2).
The catalog definitions in §2.1 are this agent's own (common/catalog.py did not exist yet).

Scope (user, 2026-12-06): no full problem build, no full search.  Everything is read from the code or produced by
unit-level calls of the real functions (autokernel/ imported, never modified) that enumerate local choices without
pricing.  The only full-build / solve numbers are the existing 32K anchor
(ak/results/local_review/layer-headroom-20261206/pro/free/llama_prefill_32768.log, flat 8, one layer).
Code: worktree AutoKernel/ir-study, branch prototype/ir-study, HEAD fb4e4aa (a4518ba + one layer traced alone);
git diff of autokernel/ empty.  The anchor ran a4518ba + the same three workload files: the same search code.
Runs: pro6000 CPU, one process per run, README §5 env (run.sh), remote ~/aksolve/ir-study-20261206/ir_0/source.

## 1. The representation as it is

1.1 Program and bounds.  Input = the traced layer after e-graph extraction (search/problem.py:76-78; 32K: 44 traced ->
64 extracted ops, 65 classes / 64 nodes); every extracted op an optional use[op], every class an availability row
(search/milp.py:367-423): G' chosen jointly; R6 relaxed at op level only (mesh/saturate.py:1-28).  Mesh <= 2 dims
(mesh/ir.py:215-223), rank mixed radix, dims[0] most significant (mesh/ir.py:98-143).  Bounds (search/space.py:9-18):
MAX_WINDOW_OPS 8, MAX_WINDOW_DOTS 0, D_MAX 3, STEP_MOVERS (ce, nccl), SERIAL_ROUTES (owner, neighbor), MERGE_SITES
(collective, owner_acc, carry), REALIZATIONS (lib, async, stream_lib, push_lib); MIN_AXIS 4 (mesh/candidates.py:13),
SERIAL_CHUNKS (1, 2, 4) (:58), STREAM_CHUNKS (1, 2, 4) (search/caps.py:22).

1.2 The decision: Tiling(level="mesh", op, map, serial, accept_partial) (mesh/ir.py:280-317).
- map: per mesh dim one (axis, Dist) or none; an axis may span several dims; product over dims
  (mesh/candidates.py:84-118, :16-43); an axis is a candidate on u iff not INNER, size >= 4, divisible; Dist block,
  plus zigzag for a CAUSAL axis.  check_tiling (mesh/ir.py:710-805) rejects a dim mapped twice (:716-717), one axis
  with two Dists (:754-756), an indivisible product (:757-760), a non-leading composite part (:592-593 via :787-790),
  an output retaining a mapped contraction axis (:589-591).
- serial: at most one loop (x, c, D, Dist) (mesh/ir.py:761-762) in gsize(D)*c steps (mesh/steps.py:1-15), enumerated
  over free axes x non-empty D x Dist x c (mesh/candidates.py:66-81); divisible, not mapped (ir.py:771-772), not
  composite (ir.py:767-768, steps.py:74-77), not a no-op loop (ir.py:782-783).  Step rules (mesh/steps.py:70-116):
  1 visiting inputs rotate, 2 accumulate (ring attention's m, l, acc), 3 partial outputs merged at a site, 4 per-chunk
  store.
- accept_partial: deferred merges (mesh/candidates.py:46-55, ir.py:791-805); inert here under numerics v1.

1.3 Derived layouts and transfers.  Per-dim state R | S(leaf, Dist[, rot]) | P(merge, over) (mesh/ir.py:320-372),
projected from the tiling (:568-624); serial views: a visiting input at step k is S rotated by k // c; a partial output
ends as P (collective), S rot 0 (owner_acc) or S rot f-1 (carry) (:682-707).  Parameters resident R or S(leaf) per
dim (mesh/candidates.py:121-142); derived e-graph residents optional (mat[w], search/milp.py:380-382).  Transfer =
per-rank block moves + a pattern label: identity / slice / embed / all_gather / all_reduce / reduce_scatter /
all_to_all / shift / permute / dispatch-combine / general (mesh/transfer.py:90-151, :189-211).  Realizations: the
product space of search/real.py:1-16, 70-101; the build offers lib, async depth 1..D_MAX, Lamport one-shots
(search/mesh_problem.py:1138-1191, search/problem.py:341-364); identities are views (mesh_problem.py:552-566); fused
realizations are capability rows (search/caps.py:54-79).

1.4 Candidates (Cand, search/mesh_problem.py:48-71) and kappas.  Library: one per capable implementation + the causal
flash variant (mesh_problem.py:187-235).  Library edge rows: slib (chunked row gather), plib (pushed reduce-scatter),
chunks 1/2/4 (:1087-1134).  Serial: (merge site, route, mover) x body {library, flash, carried}
(search/serial_cands.py:26-94), then prune_lib (:37-43, sound only without a memory cap) and Pareto
(mesh_problem.py:1193-1258).  Kappas: (window, joint tiling, boundary spec) (search/boundary.py:3-14, 51-65); windows
one per contraction-free op (search/windows.py:242-258) + those of proposal rounds (search/problem.py:85-88); joint
tilings make internal edges identities, capped at 256 (boundary.py:133-187); a spec has at most one input hook and one
output push (boundary.py:338-344).  Xfer (mesh_problem.py:74-124): one per need x origin (layout, segment) x landing
segment x realization, plus second-hop views (:335-549).

1.5 The MILP (search/milp.py).  Variables: x (:269), z (:270), need (:271), y (:272), keep (:295-304), t_s (:305), use
(:367-370), mat (:380-382), reuse (:387-389), auxiliaries (:474-547, :629-640, :906-921), fusion variables in proposal
rounds (search/fusion.py:162-219).  Rows: cover sum x = use (:371-377), class availability (:413-445), resident
(:549-566), reader <= need, need <= sum readers (:567-577), stream chunk count (:578-585), satisfy sum y = need
(:586-596), landing (:597-611), keep (:612-624), view_late (:691-698), source availability (:737-760), comp
(:892-895), comm over intervals of <= D_MAX + 1 segments (:896-902), lazy memory (:203-204, :903-905), slot
(:906-921), serial-input / input-storage conflicts (:469-516).  Objective: min sum t_s (:924-925).

1.6 Against R1-R6.  R1 kept for maps (one axis per dim; zigzag = 2 blocks per device).  R2 relaxed: one serial loop
per op, async transfers spanning <= 3 segments.  R3 relaxed inside serial ops and on absorbed edges; between ops every
need is a whole tensor in one layout.  R4 relaxed: owner_acc / carry merge sites, consumer-side merges (rread / mc /
rfold).  R5 relaxed for contraction-free windows only.  R6 relaxed at op level.

## 2. Expressiveness vs the catalog and Mercury

2.1 Method: catalog_witness.py writes each family as an IR-0 plan (one Tiling per declared op, G' = G, one resident
per weight), checks every tiling is in mesh/candidates.tilings(g, op, serial=True) and every edge (I/O contract
included) a legal derive_transfer.  Family definitions (own; mapping by structure): SP: every op on s.  CP families:
every op on s; attention Ulysses h; ring s + ser s_k (block / zigzag); AG-KV s with K, V replicated; pass-Q s_k +
ser s owner_acc; USP {dim0 s, dim1 h} + ser s_k along dim0 (and swapped).  TP+SP: ops iterating h -> h, ops iterating
f -> f, the rest on s.  async TP: TP+SP + ser s along every dim on every GEMM.  FSDP: every op on s, weights sharded
on every dim.  C4 = attention family + MLP under SP.  h = k_proj_weight00 (8 KV heads), f = gate_proj_weight0 (14336).

2.2 Full size (results/logs/witness_full_*.log):

| family | C2 flat8 | C2 2x4 | C2 4x2 | C3 | C4 flat8 | C4 2-D | key tiling (2x4) / transfers |
|---|---|---|---|---|---|---|---|
| SP | - | - | - | OK | (MLP) | (MLP) | a->s,b->s, identities |
| Ulysses | OK | OK | OK | - | OK | OK | a->h,b->h, 4 all_to_all |
| ring b/z | OK | OK | OK | - | OK | OK | a->s,b->s ser s_k/abx1 (zigzag: +4 permute) |
| AG-KV | OK | OK | OK | - | OK | OK | a->s,b->s, 2 all_gather |
| pass-Q | OK | OK | OK | - | OK | OK | a->s_k,b->s_k ser s/abx1 [owner_acc] |
| USP | N/A | OK | OK | - | N/A | OK | a->s,b->h ser s_k/ax1 |
| TP+SP | OK | OK | OK | OK | OK | OK | all_gather + reduce_scatter |
| async TP | OK | OK | OK | OK | OK | OK | GEMMs h ser s/abx1, O / down owner_acc |
| FSDP | OK | OK | OK | OK | OK | OK | 7 / 11 weight all_gather |
| Domino | no | no | no | no | no | no | see below |
| coverage | 7/8 | 8/9 | 8/9 | 4/5 | 7/8 | 8/9 | |

Reachability on flat8: the anchor's first-round problem built every catalog attention form (attn_cands_prefill_32k.log:
Ulysses line 2, AG-KV 12, ring zigzag 15, ring block 30, pass-Q 28, split-KV 17); the plan chose Ulysses (attention26
lib u->k_proj_weight00 + 4 lamport_a2a).  Price prunes, sound under the model without a cap: serial prune_lib
(serial_cands.py:40-43), Pareto (mesh_problem.py:1242-1258), lower-bound prune of multi-op windows (problem.py:159-161).
2x4 / 4x2: nothing reachable (search/problem.py:105-107; tools/solve.py:21; workloads/registry.py:56-58).
Domino not representable: time attached to one op (mesh/ir.py:284-290; mesh_problem.py:1193-1239); needs between ops
are whole tensors landing by a consumer segment (milp.py:597-611), one segment per op (mesh_problem.py:14-18); an
async transfer starts only after its producer finishes (mesh_problem.py:1177-1188).

2.3 Small instance (2 KV heads; results/logs/witness_small_*.log): representable ring, AG-KV, pass-Q, FSDP (C2/C4);
SP, TP+SP, async TP, FSDP (C3).  Not: Ulysses, the attention part of TP+SP / async TP, USP, the Mercury reading -- the
KV-head axis has 2 < MIN_AXIS 4 (mesh/candidates.py:13,28); the q-head axis (4) is a non-leading part of the composite
Q / O head axis (mesh/ir.py:592-593).  C2/C4 flat8 4/8, 2-D 4/9; C3 4/5.

2.4 Mercury hybrid (SOSP'25 fig. 13, 2x4, AE copy p. 12): "Tile H,4 / Join H01,KV1 / Tile H0,2 / Parallel H00,0 /
Tile Q,4 / Parallel H01KV0,1 / Tile Q0,2 / Shift Q00,H01 / Tile KV,2 / Shift Q01,KV0"; text "HP with a degree of 4
across both intra-node and inter-node levels, combined with a shifted CP-2 on the intra-node level ... each local
operator is shifted along the reduction dimension".  IR-0 (results/logs/rule_checks.log): H01 x KV0 on dim b: Illegal
"unit dim b mapped twice" (mesh/ir.py:716-717; candidates.py:90-93; a 2x2 view of b would be a 3-D mesh,
ir.py:215-223).  Two shifts on one op: Unsupported "more than one mesh-level serial loop per op" (ir.py:761-762).
O-proj reduction shift: over the mapped heads Unsupported (ir.py:771-772); over q heads per KV head Unsupported,
composite weight axis (steps.py:74-77); over head dim Illegal, INNER (ir.py:767-768).  README reading (HP on one dim x
shifted ring on the other + per-op reduction shift): representable on 2x4 / 4x2 -- attention a->s,b->h ser s_k/ax1 =
USP; QKV GEMMs ser e/ax1 weight rings; O-proj no shift (witness MERCURY); not reachable (2-D gate).  Flat 8:
u->h ser s_k/ux1 is a no-op loop (ir.py:782-783): not representable.

## 3. Space size

3.0 Cases (space_count.cases): the output op adds H (the residual sum after attention); C2 = H's ancestors (43
extracted ops), C3 = the rest (21), C4 = all (64).

3.1 Per-op candidates.  E_o(u) = {a in iter_axes(o): not INNER, |a| >= 4, f_u divides |a|}; z_a = [a CAUSAL].
Maps: |M_o| = #{m in prod_u({none} u {(a, d)}): check_tiling} <= prod_u (1 + sum_{a in E_o(u)} (1 + z_a))
(attention flat8: 1+2+2+1 = 6 = enumerated; 2x4: 7*7 - 5 = 44 = enumerated).  Serial tilings per base map <=
n_free * (2^|U| - 1) * (1 + z_x) * 3, then legality.  Library L_o = sum_m (|capable_impls| + [causal cuDNN flash fits]).
Edge rows E_o = sum_m 3 * ([GEMM-natural, output partial on every dim] + [GEMM-natural, row operand replicated, not a
weight]).  Serial Ser_o = sum_{m,s} sum_site sum_route sum_mover [frag constructs] * ([lib] + [lib and flash] +
[carried]): 3 sites if a rule-3 partial exists, 2 routes, 2 movers if anything visits -> <= 36 per serial tiling
before prune / Pareto.  Window K_w = sum_tau (1 + h_in + h_out (1 + h_in)).  K_o = L_o + E_o + Ser_o + K_{w_o}
(+ windows containing o).

C4, round-1 windows, before pricing (results/summary_ops.txt):

| mesh / size | maps | serial tilings | lib | edge | serial | kappas | cands | attention | einsum9 | einsum42 |
|---|---|---|---|---|---|---|---|---|---|---|
| flat8 32K | 261 | 904 | 229 | 72 | 3,476 | 610 | 4,387 | 390 | 146 | 200 |
| 2x4 = 4x2 32K | 1,073 | 7,605 | 953 | 120 | 28,684 | 1,290 | 31,047 | 5,410 | 1,130 | 1,616 |
| flat8 small (2 KV) | 230 | 786 | 202 | 60 | 3,064 | 496 | 3,822 | 360 | 106 | 200 |
| 2x4 = 4x2 small (2 KV) | 814 | 5,247 | 724 | 84 | 20,616 | 940 | 22,364 | 3,704 | 572 | 1,616 |

Per case, full size (candidates / needs / transfers): C2 flat8 2,784 / 275 / 3,865, 2-D 21,020 / 711 / 69,527;
C3 flat8 1,603 / 157 / 1,251, 2-D 10,027 / 319 / 16,321; C4 flat8 4,387 / 431 / 5,182, 2-D 31,047 / 1,029 / 86,723.

3.2 Per edge: X_n = sum_{(lambda_s, p) in origins} sum_{l in lands, l >= p} R + sum_views |lands| * V; R = V for
identities (1, or 2 for slice / embed); R = 1 + A(p, l) + Lam for a plain transfer (A = #{d in 1..3: l - d >= 0,
l - d > p}; Lam <= 3 on a 1-D bf16 mesh of 2/4/8 ranks, 0 on 2-D, mesh/frag.py:422-473); R = 1 for a matching fused
mode.  R <= 7 on flat8, <= 4 on 2-D.  Legal (src, dst) pairs per edge (C4): flat8 2,255 / 3,987 (57%), 2-D 32,649 /
42,093 (78%).

3.3 Validation against the anchor (count_flat8_32k_anchorwin: flat8 32K + the anchor's 71 windows, before pricing):
candidates 5,455 vs 3,676 built; kappas 1,678 vs 1,609 + 64 no-plan classes and occurrences; transfers 12,501 vs
12,014 (+4.1%).  Built serial = 3,676 - 229 - 72 - 1,609 = 1,766 of 3,476 enumerated (51%); attention alone 134 of 390
built (attn_cands_prefill_32k.log lines 2-135).

3.4 log10 #plans <= sum_o log10(K_o + W_o + [o optional]) + sum_w log10(|rho_w| + [w optional]) +
sum_(t,o) log10 Rmax; the product ignores: one producer per required class (milp.py:413-423), source = the chosen
producer's layout (:737-760), window-internal identities (boundary.py:133-187), landing by the earliest chosen consumer
(milp.py:597-611).  Signature bound: sum_o log10(sig_o + [o optional]).

| size / mesh | C2 / C3 / C4: sum log K | sum log rho | sum log Rmax | plans <= | signatures <= |
|---|---|---|---|---|---|
| 32K flat8 | 71.6 / 35.7 / 107.3 | 3.3 / 2.6 / 5.9 | 37.3 / 12.7 / 51.1 | 112.2 / 51.1 / 164.3 | 38.3 / 18.6 / 57.0 |
| 32K flat8 + anchor windows | 80.7 / 41.9 / 122.7 | same | same | 121.3 / 57.3 / 179.6 | same |
| 32K 2x4 = 4x2 | 101.7 / 48.4 / 150.2 | 5.9 / 4.6 / 10.4 | 32.2 / 11.8 / 44.9 | 139.8 / 64.8 / 205.5 | 61.4 / 28.4 / 89.8 |
| small (2 KV) flat8 | 67.6 / 35.7 / 103.3 | 2.6 / 2.6 / 5.2 | 37.5 / 13.2 / 51.8 | 107.7 / 51.6 / 160.3 | 32.7 / 18.6 / 51.4 |
| small (2 KV) 2-D | 91.8 / 48.4 / 140.3 | 4.4 / 4.6 / 9.0 | 32.2 / 11.8 / 44.9 | 128.4 / 64.8 / 194.1 | 51.1 / 28.4 / 79.4 |

## 4. New-pattern potential

4.1 Representable outside the catalog (results/families_32k.txt): attention signatures flat8 11 (4 catalog + 7
outside, 3 with every dim bound), 2-D 127 (6 catalog + 121 outside, 55 with every dim bound).  Examples: head-streamed
AG-KV u->s[zigzag] ser k_proj_weight00/ux1 (built in the anchor's first round at 1526.0 us, line 7), pass-Q over heads
(line 8), device-level split-KV with an lse partial u->s_k (line 17), 2-D AG-KV x ring a->s,b->s ser s_k/ax1, 2-D
q-group bindings; GEMMs ser e weight rings; per-op mixtures (Ulysses attention + TP MLP).  Signature upper bounds
10^57.0 (flat8 C4), 10^89.8 (2-D C4) vs ~9 catalog families; all reachable on flat8 only.

4.2 Structurally excluded: time shared across ops (ir.py:284-290, mesh_problem.py:1193-1239); > 1 time loop per op
(ir.py:761-762); a loop over a mapped axis (ir.py:771-772, candidates.py:72-76) or a composite / INNER axis
(ir.py:767-768, steps.py:74-77); > 1 axis per dim, splitting a mesh dim, 3+ dims (ir.py:716-717, candidates.py:90-93,
ir.py:215-223); splits other than mesh-dim products (ir.py:757-760); axes < 4 (candidates.py:13,28); a contraction in
a generated kernel (space.py:10, windows.py:242-258, serial_cands.py:70-72); communication inside a window
(boundary.py:133-187, 338-344); weight streaming (caps.py:196-197, boundary.py:289-290); fused realizations over a
sub-group (caps.py:127-156, runtime/lower.py:172-173); 2-D Lamport kernels (frag.py:430, 470-473); 2-D routed
transfers (transfer.py:122-125).

## 5. Build and solver complexity

5.1 Objects to price per round (flat8 C4 round 1 | 2-D | price per object): library leaves 229 | 953 | table lookup;
edge rows 72 | 120 | edge_time; serial programs 3,476 | 28,684 | serial_time (T <= 32 steps x 8 ranks); kappas 610
(1,678 with anchor windows) | 1,290 | 0.314 CPU s mean / 0.259 median / 1.486 max (probe/sample_prefill_32768.log);
transfers 5,182 (12,501) with 2,406 pairs | 86,723 with 25,332 pairs | transfer_time + fragment; fusion edges 80 edges,
303 options (anchor) | - | roofline.  Anchor timing (48 workers, 32 Gurobi threads): round 1 build 42.3 s (pricing
4.5 s), MILP 1.5 s; round 2 build 49.0 s (pricing 8.4 s), MILP 5.9 s; final MILP 4.7 s; total 117.2 s.  The build is
dominated by non-generated objects, which grow 7.1x (candidates) and 16.7x (transfers) on 2-D: theoretical ~8-10 min
per 2-D round if linear.

5.2 MILP size.  Variables = |x| + |y| + |need| + sum |rho_w| + S + |use| + |mat| + |reuse| + |keep| + aux (+ fusion
variables in proposal rounds; 529 at the anchor); anchor: 3,676 + 12,014 + <= 431 + 32 + 64 + 64 + 2 ~ 16,283, so
~1,300 of the 17,588 are auxiliaries.  Rows = |ops| + |W| + sum |consumers| + 2 |need| + landing + sum |sources| + S
+ (4S - 6) + e-graph + slot + serial-input + input-storage + view_late.  Enumerated upper bounds (anchor config):
reader 10,248, landing 5,535, need + satisfy 862, source availability ~12,501, segment 314, cover 64: ~29.5k of the
reported 84,370; the other ~55k (65%) are conflict families sized by constructed fragments (not countable without a
build).  2-D round-1 estimate: x ~ 17k, y ~ 87k, reader <= 60,857, landing <= 26,060: > 10^5 variables, > 1.8 * 10^5
rows before conflicts.

5.3 Structure: linear, no big-M in the core rows; fixed segment timeline with t_s >= comp_s plus interval comm rows
(mesh_problem.py:14-18): overlap is a relaxation, not a schedule; Gurobi And/Or (milp.py:629-640), Max only in the
capped re-solve (:456-468); coupling banded over <= 4 segments; clustering ties repeated blocks (milp.py:242-257), on
one layer "run of 2 blocks ... no generic block": nothing saved; fusion = column generation, R proposal rounds at gap
1e-2 + one final solve (fusion.py:315-350), R = 2 at the anchor.

## 6. Executability

Runtime (runtime/lower.py:1-16): library leaves, NCCL collectives, 1-D / 2-D block transfers (runtime/xfer.py:1-8),
serial step programs (runtime/serial_exec.py, runtime/step_exec.py), generated kernels, fused realizations, CUDA-graph
capture (runtime/interp.py:1-11).  Limits: fused realizations over the whole mesh only (lower.py:172-173); Lamport 1-D
bf16 only (frag.py:430, 470-473); routed transfers 1-D only (transfer.py:122-125); serial ops one at a time, fenced at
both ends (serial_exec.py:22-24); issue order by segment (interp.py:10); no cross-op time loop; 2-D paths exist
(interp.py:249, xfer.py:3) but no search plan or test exercises them (tests/gpu holds only test_small_e2e.py).

## 7. Notes for the IR agents

Compare on the same instance; use signatures for structure (IR-0's plan count is dominated by knob choices); about
two-thirds of the anchor's MILP rows are conflict families.

## 8. Reproduction (pro6000, from ~/aksolve/ir-study-20261206/ir_0, R=source/proto/ir_study/ir_0)

    bash $R/run.sh count_${M}_32k   $R/space_count.py 32768 $M $PWD/count_${M}_32k.json      # M in flat8 2x4 4x2
    bash $R/run.sh count_${M}_small $R/space_count.py small $M $PWD/count_${M}_small.json
    bash $R/run.sh count_flat8_32k_anchorwin $R/space_count.py 32768 flat8 $PWD/count_flat8_32k_anchorwin.json \
        ~/aksolve/layer-headroom-20261206/free/llama_prefill_32768.json
    bash $R/run.sh witness_{full,small}_$M $R/catalog_witness.py {full,small} $M
    bash $R/run.sh rule_checks $R/rule_checks.py
    summarize.py count_*.json [--totals] > summary_counts.txt / summary_ops.txt; families.py count_*_32k.json > families_32k.txt

Wall times (one thread): counts 0:26-0:35 flat8, 1:33-2:36 2-D; witnesses 0:04-0:20.
