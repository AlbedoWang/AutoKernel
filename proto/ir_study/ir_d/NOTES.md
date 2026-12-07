# IR D: time-indexed placement types (design + report)

Scope (user, 2026-12-06): no full problem build, no full search; unit tests on the small instance, formulas,
complexity analysis, one toy Gurobi solve to validate an encoding.  Code: worktree `AutoKernel/ir-study`, branch
`prototype/ir-study`, HEAD fef7871 (common/ frozen); this work adds only `proto/ir_study/ir_d/` (untracked; `git diff
HEAD -- autokernel proto/ir_study/common` is empty).  Runs: pro6000 CPU, README §5 environment, source rsynced to
`~/aksolve/ir-study-20261206/ir_d/source`; logs under `/home/kaijian/aksolve/ir-study-20261206/ir_d/{logs,results}`
(abbreviated `$D/` below).

Files: `ir.py` (representation, regions, typing rules), `lower.py` (lowering to common.plan.Plan), `space.py`
(generator of the bounded space, counting formula, signature projection, price objects, MILP sizes),
`catalog_programs.py` (the catalog, Mercury and three compositions written as programs; evaluation only),
`milp_toy.py` (toy encoding check), `test_programs.py`, `test_space.py`.

## 1. The representation

### 1.1 Syntax

A program is `(mesh view, types, loops, residents, realizations, kernels, fences, G')`:

```
Factor  := (size, on, skew)      on = a binary mesh factor | a phase | * (free: every value)
Split   := ([Factor ...] major->minor, zigzag?, prefix?)
type(o) := { axis of o -> Split }          (an absent axis is whole)
Loop    := (phases ((name, size), <= 2 levels, outer first), members: ops)
via     := (class, op) -> hoist | stream | rotate        a phase-dependent input produced outside the loop
           class       -> after | drain | chain           a partial over mesh factors produced inside a loop
kernels := op -> label;  carried: labels whose launch spans all phases;  fences: ops;  choice: class -> op
```

Mesh view.  Every mesh dim of size 2^k is k binary factors `<dim>.<k-1>` .. `<dim>.0` (a dim of size 2 keeps its
name; `ir.py:mesh_factors`), so `((a,2),(b,4))` is `a, b.1, b.0`, the flat mesh `u.2, u.1, u.0`.  A type may bind parts
of one mesh dim to different axes (Mercury's `b.1` to heads and `b.0` to keys).  All three meshes of the study are
three binary factors; they differ only in which factors form a dim (rank order is the same mixed radix).

Notation (`ir.py:describe`; `$D/results/programs.txt`):

```
ring (zigzag), flat:  attention26: s=[u.2 u.1 u.0]z  s_k=[t0~u.2.u.1.u.0:8]z        loop (t0,8): attention26
usp, 2x4, heads on a: attention26: k_proj_weight00=[a] s=[*:2 b.1 b.0] s_k=[*:2 t0~b.1.b.0:4]   loop (t0,4)
passq, flat:          attention26: s=[t0~u.2.u.1.u.0:8] s_k=[u.2 u.1 u.0]   via attention outputs: drain
Mercury, 2x4:         attention26: k_proj_weight00=[a b.1] s=[t0~b.1:2 t1~b.0:2] s_k=[b.0]
                      loop ((t0,2),(t1,2)): attention26;  via Q -> attention26: hoist;  attention outputs: chain
async TP (C3), 2x4:   einsum38, einsum40: gate_proj_weight0=[a b.1 b.0] s=[*:8 t0:2]   loop (t0,2): einsum38 einsum40
                      einsum42: gate_proj_weight0=[a b.1 b.0] s=[*:8 t1:2]  loop (t1,2);  via down output: drain
domino (C3):          every op s=[t0:2] (+ model axis on all factors); one loop over all 15 ops
```

### 1.2 Semantics

Region (`ir.py:region`, `intervals`).  For device d at phase point p, the block of axis x under `Split(f_1..f_n)` is
the mixed-radix index over the factors' digits: a mesh factor gives d's coordinate, a phase gives p, a skewed phase
gives `(r - p) mod size` with r the composite coordinate of its skew factors, a free factor gives every value (the
region is the union).  Block i of B is `[i N/B, (i+1) N/B)`, or with zigzag pieces i and 2B-1-i of 2B.  `prefix` (only
the unsplit key axis of a causal op) reads the keys the mask keeps up to the region's last query.

Placements are derived (typing rule, `ir.py:tensor_type`).  The type of tensor t read or written by o is the
projection of o's type onto t's axes (renames applied).  Per mesh factor: an axis of t bound to it = Shard, none =
Replicate, a contract axis of an output bound to it = Partial (coverage = the device's block of that axis).  A
phase-bound axis makes the block a function of the phase: a time-indexed Shard (`Shard(x, block = f(device, phase))`)
or, for a contract axis, a time-indexed Partial accumulated over the loop (`Partial(coverage = f(device, phase))`).
Factors on axes outside t leave t replicated along them; phases on axes outside t leave t stationary in them.  A
reduction's state output (online-softmax lse) is typed the same way: its partial part is the contract axes' splits.

### 1.3 Typing and loop rules (`ir.py:type_errors`, `loop_errors`)

| rule | content |
|---|---|
| T1 | a split axis is an iteration axis of the op, not inner (inner axes are addressed by offset: RoPE halves, fused-weight concat axes) |
| T2 | a mesh factor binds at most one axis of an op; it has size 2 |
| T3 | the factor sizes (x2 with zigzag) multiply to a divisor of the axis; zigzag on causal axes; prefix only on the unsplit key axis of a causal op |
| T4 | an op in a loop binds each of the loop's phases exactly once; no other phase |
| T5 | a skew is on a phase factor; its factors are mesh factors bound to other axes of the op; the phase size equals their number of coordinates (2^k) |
| T6 | a phase factor's size is its loop's size |
| L1 | a loop's members are convex (no op outside leaves and re-enters it) |
| L2 | one or two phase levels |
| L3 | an op is in at most one loop |

### 1.4 Primitives

split (an axis into blocks by an ordered factor list), bind (a factor to a mesh factor, a phase, or free), skew (a
phase by mesh factors: rotation), loop (a phase shared by a convex set of ops, <= 2 levels), realize (hoist / stream /
rotate a phase-dependent input; after / drain / chain a partial of a looped op), kernel label (launch grouping,
carried), fence, G' choice.  Nothing is keyed on an op, axis name or shape (hard constraint 3).

### 1.5 Bounds (`space.py` docstring) and where they differ from the shared ones

Per op: every binary mesh factor -> a splittable axis or replicate; per axis a layout: compact (an order of its
factors) or rank-aligned (the rank order with the digits of other factors free, offered when that leaves a free digit
before a bound one: USP's `s=[*:2 b.1 b.0]`); zigzag on a causal axis carrying a factor; 0-2 phase levels, each (axis,
chunk 2 | 4 or rotation 2^|S| skewed by a non-empty set S of factors bound to other axes, position major | minor |
rank); prefix.  Differences from the shared bounds: split factors are products of binary mesh factors ({2, 4, 8}, a
mesh dim may be split), free factors complete the rank order (sizes up to 8); a rotation loop has 2^|S| in {2, 4, 8}
steps (as IR-0's ring loops, gsize(D) x c); chunk counts {2, 4} (1 = no loop); two levels; G' = one choice per class (no
distribution rewrites of my own).

## 2. Lowering to common.plan.Plan (`lower.py`)

Through `common/builders.Builder` (place / fetch / gather / reduce / compute / move / merge / barrier):

- Order: the computed ops of G' in case order; a loop runs where its first member stands; a fence calls
  `Builder.barrier()` before its op.
- Op outside a loop: every input fetched for all devices in one collective step, then one block per device (the
  catalog's `spmd`).
- Loop: phase-independent inputs fetched before it; a phase-dependent input is hoisted (the union over phases fetched
  before), streamed (fetched at each phase, at most one phase ahead: the Builder floor is the previous phase's step,
  `lower.py:run_loop`) or rotated (phase 0 fetched, then each phase forwarded from the nearest device that held the
  block at the phase before; default when that holds for every device and phase, `forwardable`).  Phases run in
  lockstep: a device that skips a fully masked phase does not run ahead (`clock`; without it the 2x4 Mercury chain lost
  a partial).  Partials over a phase-bound contract axis are folded on the device every phase; partials over mesh
  factors are `after` (the consumer reduces after the loop), `drain` (each phase's pieces moved to the devices the
  consumer's type needs them on and folded there: pass-Q, async TP's chunked reduce-scatter) or `chain` (passed to the
  device that computes the same output block next, folded there: Mercury).
- `settle`: an output whose contract axes no factor splits but whose region the mask's prefix cut is a mask-complete
  partial; it is folded into values in its compute's step (what `Builder.reduce` does when the catalog's domino reads it).
- `fetch` = `Builder.fetch` when values cover the needs or the partial pieces are aligned and unreplicated (so every
  catalog plan lowers through the same Builder calls); otherwise `reduce_atoms`: each need cut into atoms that every
  partial piece holds whole or misses, one replica per coverage (a replicated producer holds identical partials),
  moved in one step and folded; atoms values cover are gathered.  Needed by programs drawn from the space (all 40
  random C3 programs failed with `Builder.reduce` alone: pieces misaligned with the need, then replicas folded twice).
- Kernel labels map to launch ids per (label, device, phase), per (label, device) when carried.

## 3. Expressiveness: the catalog, Mercury, compositions (`catalog_programs.py`, tests)

Every catalog family is written as types + loops + residents + realizations (roles from `common.catalog.roles`, as the
catalog's generators use them; the space generator never reads this module).  Sequence parallel = `s` on all factors;
FSDP = residents `e` on all factors; Ulysses = heads on all factors; ring / USP / pass-Q / Mercury as in 1.1; AG-KV =
attention `s` on all factors, keys whole; TP+SP = model axes on all factors; async TP = column / row projection loops
`s=[*:8 t:c]`, row output drained; Domino = one loop `s=[t:c]` over the block (causal keys `prefix`); products = the
two blocks with a fence before the MLP block (the catalog's barrier); domino-layer = one loop over the layer.

Results (pytest, `$D/logs/pytest_all.log`):

| case | flat 8 | 2x4 | 4x2 |
|---|---|---|---|
| C2 | 11/11 families (11 plans) | 13/13 (15 plans: USP both head dims) | 13/13 (15) |
| C3 | 5/5 | 5/5 | 5/5 |
| C4 | 56/56 (56) | 66/66 (76) | 66/66 (76) |

each plan: `check` ok (no violation, fp64 error <= 3.6e-16 in the probes `$D/logs/probe_C*_*.log`, `probe2_*.log`), `family` = its
name (`test_catalog_families`); knobs zigzag / carried / chunks 4 keep the family on all meshes (`test_knobs`, 36).

Mercury hybrid (positive control): written on all three meshes (2x4 with two phase levels and `b` split into `b.1`
heads / `b.0` keys), `check` ok, family None on C2 and C4, and on C2 its signature equals the signature of the
catalog's own Mercury plan on every mesh (`test_mercury_hybrid`).  Its attention type is inside the generated space
(`test_catalog_programs_inside_the_generated_space`).

Compositions outside the catalog (`test_compositions_outside_the_catalog`, all `check` ok, family None, none differs
from a family by G' only -- all use `case.choice`):

| name | program | where | signature feature |
|---|---|---|---|
| flat-usp | heads on `u.2 u.1`, a key ring over `u.0` (USP on the flat mesh, impossible for IR-0: two axes on one dim) | C2, C4 flat | `u: heads, s`, loop `s_k` shift `u` |
| tp-mlp-loop | one chunk loop over gate / up / SiLU / mul / down under TP+SP: the input all-gather streamed, the down partial drained | C3, C4 x 3 meshes | one shared loop {all-gather, 5 ops, reduce-scatter} |
| fsdp-stream-mlp | SP + FSDP, one loop over the MLP inner axis: each weight chunk all-gathered per phase, the down projection accumulated over phases | C3, C4 x 3 meshes | shared {3 weight all-gathers, 5 ops} |
| unfenced ring\|domino | the catalog product without its fence: the MLP loop overlaps the ring | C4 x 3 meshes (`test_fence`) | family None; unfenced domino\|domino = `domino-layer` |

Programs drawn at random from the generated space (every computed op a random type, looped ops in their own loops):
C2 / C4 one level, C3 two levels, 4 seeds x 3 meshes each, all `check` ok (`test_random_programs_of_the_space_lower_and_check`).

What D cannot write (tests `test_forbidden_*`): one mesh factor binding two axes (a device-diagonal assignment; T2) --
D writes such dependence only as a phase skew; a skew that is a sum of coordinates (Cannon's (i + j + t) mod n; T5:
a skew is the composite coordinate of a factor set); a loop member that does not iterate the phase (T4); a non-convex
loop (L1).  Against B (space-time maps): D's maps are separable per axis (a mixed radix of factor digits) with one
skew form `(r - p) mod 2^k`; B's quasi-affine maps also give device = f(several axes) with other coefficients,
time maps with per-op offsets inside a shared loop (a pipeline lag D gets only from data readiness, never states),
piecewise maps beyond the zigzag pair (e.g. a causal schedule that compacts the masked steps away: time = rank among
unmasked blocks), uneven blocks, per-device step counts, more than two time levels.  D's realizations are a fixed
menu (hoist / stream / rotate, after / drain / chain); B derives moves from dependences.  In exchange D needs no mod
linearization: its skews are inside a finite, enumerated type set (B needs `t = j - i + P k` rows per mod).

## 4. Space size

4.1 Per-op types.  Notation: A_o splittable axes of o, F = 3 binary factors, W = 2^F, chunk sizes C = {2, 4},
j = (j_x) factors per axis, b = sum j, r = F - b.  Compact layouts (closed form, `space.py:count_types`):

    |T_o^c| = sum_{j, b <= F} F!/r! * sum_{l=0..2} sum_{c in L_o(j)^l} mu(c) * Z_o(j, c) * Pi_o(j, c)

- F!/r!: assignments of the factors to axes with an order per axis (arrange the F factors in a row; the first j_x1
  go to x1 in order, ...; the last r, replicated, are unordered).
- L_o(j): one level = (axis x, size, position): chunk c in C (mu = 1) or a rotation of 2^k, k = 1..b - j_x
  (mu = C(b - j_x, k) skew sets), position major | minor.
- Z_o: zigzag subsets of the causal axes carrying a factor, each term under the indicator
  `|x| mod (2^j_x * kappa_x * prod(sizes on x) * 2^[zigzag x]) = 0` for every x (kappa_x = W / 2^j_x when x's first
  phase is minor and j_x < F); Pi_o = 2 for a causal op with its key axis unsplit (prefix or not).
- Without divisibility or causal axes it is `sum_j F!/r! (1 + L(j) + L(j)^2)`, `L(j) = 2 sum_x (|C| + 2^(b - j_x) - 1)`:
  13,573 for an op with axes (14336, 4096), equal to the enumerated count at full size where nothing binds (13,561
  small) (`$D/results/space_report.json`, `N_93292fa66e728843`).
- Rank-aligned layouts and rank-placed rotations (no closed form: normalized free runs coincide) are counted by the
  generator, deduplicated per factor assignment (`space.py:enum_count`): 1.25-2.45x the compact count per op, 2.2x in
  total for C4.
- Check: formula = generator on every op of C4 with 1-2 axes (levels 0-2) and 3 axes (levels 0-1), all types distinct
  (`$D/logs/sp2.log`, `test_formula_counts_the_compact_generator`); counts equal on the three meshes
  (`test_type_counts_do_not_depend_on_the_mesh`).

Per-op counts (full size, all levels and layouts): (s, e) ops 45,246; s-only 839; K-path RoPE (s, kv heads) 23,391;
einsum9 / O projection (s, e, kv heads, q heads) 896,494; attention 1,792,988; MLP GEMMs 424,667.  Distinct
compute-price objects (per-axis block size, number of phases): 92 / 561 / 561 for (s, e) / einsum9 / attention
(`space.py:block_shapes`).

4.2 Whole space (`space.py:report`).  log10 #plans <= sum_o log10(|T_o| + [o optional]) + log10 #loop structures
+ (n - 1) log10 2 (fences) + sum_w log10 |rho_w| (residents: spatial types of the weight) + log10 #kernel groupings
(windows <= 8 ops, carried or not) + |E| log10 3 (realizations).  Loop structures: level-1 loops are disjoint intervals
of the canonical order, each holding level-2 intervals: `T(i) = T(i-1) + sum_k T(k-1) I(i-k+1)`, `I(i) = I(i-1) +
sum_k I(k-1)` (`loop_structures`).  The product ignores the coupling (equal phase sizes in a loop, one producer per
class), so it is an upper bound, as IR-0's.  Signatures: log10 <= sum_o log10(sig_o + [optional]) + log10 #loop
structures, sig_o = the distinct (per mesh dim: axes its factors bind; loops: axis -> mesh dims of its skews) over the
types of o (`op_signatures`; it holds every per-op entry of the real signatures of all catalog, Mercury and
composition plans: 3,122 / 4,045 / 4,045 entries on flat / 2x4 / 4x2, none outside, `$D/logs/sigcheck.log`).

| full size (small in parentheses) | C2 | C3 | C4 |
|---|---|---|---|
| ops n (optional) / edges | 43 (16) / 84 | 21 (8) / 34 | 64 (24) / 118 |
| sum_o \|T_o\| | 8,356,152 (8,325,152) | 2,312,216 (2,306,828) | 10,668,368 (10,631,980) |
| log10 plans, every mesh | 311.5 (311.5) | 146.9 (146.9) | 459.3 (459.2) |
| of which types / loops / fences / residents / kernels / realizations | 204.1 / 30.0 / 12.6 / 8.6 / 16.1 / 40.1 | 96.2 / 14.5 / 6.0 / 6.3 / 7.7 / 16.2 | 300.3 / 44.7 / 19.0 / 14.9 / 24.2 / 56.3 |
| log10 signatures flat / 2x4 / 4x2 | 102.7 / 131.9 / 131.9 | 44.5 / 57.2 / 57.2 | 147.4 / 189.3 / 189.3 |
| IR-0 (32K): log10 plans flat / 2-D; signatures | 112.2 / 139.8; 38.3 / 61.4 | 51.1 / 64.8; 18.6 / 28.4 | 164.3 / 205.5; 57.0 / 89.8 |

Small and full differ only where divisibility binds (head_dim, s = 256).  The type counts do not depend on the mesh
shape (three binary factors each); only the signatures do (a flat dim merges three factors' bindings).

## 5. New-pattern potential

- Attention op-signatures (bindings x loops): D 445 flat, 3,490 on 2x4 and 4x2; catalog plans use 5 / 7
  (`$D/logs/sigcheck.log`); IR-0: 11 / 127.  So 440 / 3,483 attention signatures outside the catalog; whole-plan
  signature bound 10^147.4 (flat C4), 10^189.3 (2-D C4) against 56 / 66 catalog families.
- What D adds over IR-0 (each exercised by a passing test): several axes per mesh dim and parts of a dim (Mercury,
  flat-usp); loops shared across ops with transfers inside (tp-mlp-loop, fsdp-stream-mlp, domino-layer, Domino, which
  IR-0 cannot represent); two loop levels in one op (Mercury 2x4); a loop over a contraction axis with streamed weights
  (fsdp-stream-mlp: IR-0 excludes weight streaming); partial passing along a skew (chain).
- Mercury: representable on every mesh and inside the generated space; reachable by the typed MILP only if that MILP
  could be built (section 7: it cannot, in full).
- G'-only variants: none of the uncatalogued plans above.

## 6. Build complexity: objects to price

| object | count C2 / C3 / C4 (full; mesh-independent) | price per object | IR-0 anchor (flat C4 32K, round 1) |
|---|---|---|---|
| op types x[o, tau] | 8.36e6 / 2.31e6 / 1.07e7 | lookup by (op, block shape, phases): 6,735 / 2,552 / 9,287 distinct shapes | 229 library leaves (953 on 2-D) |
| transfer pairs (source type, need type) per edge | 3.80e11 / 3.80e10 / 4.20e11 | transfer_time of the per-(device, phase) region moves: O(W x phases x pieces) | 5,182 transfers (86,723 on 2-D) |
| need types | 2.25e6 / 7.34e5 / 2.99e6 | none (rows) | 431 needs |
| loop candidates (interval, size {2,4,8}, level) / in-loop edge assignments | 5,676 / 1,386 / 12,480; 1.72e4 / 1.68e3 / 5.97e4 | sums of the above | serial programs 3,476 |
| kernel groupings (windows <= 8, carried) | 10^16.1 / 10^7.7 / 10^24.2 groupings | generated-kernel model per window (IR-0 kappa: 0.314 s mean) | 610 kappas |

Transfer pairs use the compact layouts only (`tensor_count`), so they are a lower bound for the full space.  The
dominant object is the typed-edge transfer table: quadratic in the per-tensor type count, which grows as
(|A|+1)^F x orders x (phase choices)^2; 4.2e11 pairs against IR-0's 5,182 transfers.  At IR-0's measured pricing
rates this is unbuildable.

## 7. Solver complexity

7.1 Typed-edge MILP (the structure of autokernel/search: `mesh_problem.py` x / need / y, `milp.py` rows), plus loops:

| variables | count (C4 full) | rows | count (C4 full) |
|---|---|---|---|
| x[o, tau] (sum = use) | 1.07e7 | cover | 64 |
| need[t, lambda] | 2.99e6 | reader need >= sum of x projecting to lambda | 2.99e6 |
| y[e, ls, ld] | 4.20e11 | satisfy sum_ls y = need | 2.99e6 |
| v[I, size, level] (I an interval of the canonical order) | 12,480 | source y <= sum of producer x projecting to ls | 4.20e11 |
| w[e, I] (an edge's transfer volume overlapped in loop I) | 5.97e4 | level cover sum_{I ∋ s} v <= 1 (2 levels) | 128 |
| t_s | 64 | phase consistency sum_{tau binds level l, size c} x = sum_{I ∋ s} v[I, c, l] | 384 |
| use (G') | 24 | nesting v2[I] <= sum_{J ⊇ I} v1[J] | 6,240 |
| | | volume w <= M_e v[I]; beta_e + sum_I w = sum D y | 5.97e4 + 118 |
| | | comp t_s >= compute + blocking; comm sum_{s in I} t_s >= sum w[., I] | 64 + 2,080 |

Total ~4.2e11 variables and rows for C4 (3.8e11 C2, 3.8e10 C3), against IR-0's anchor 17,588 / 84,370
(`$D/results/space_report.json`: `vars`, `rows`).  Structure: linear; no mod to linearize (skews are inside the
enumerated types); one big-M family (w <= M_e v, M_e the edge's largest transfer price); loop time is the relaxation
`max(A, (A + D_in)/2)` (A: members' compute plus transfers entering the loop, D_in: transfers between members, split
between blocking and overlapped), not a schedule; a loop's rows couple only the ops of its interval; clustering of
repeated layers applies unchanged (types are per op, identical across layers).

7.2 Decomposition (not built).  (a) Factored: one placement variable per (op, mesh factor, axis | R) and per
(op, level choice), transfers per (edge, factor, source placement, destination placement): C4 z = sum_o F (|A_o| + 1)
= 636, y = sum_e F (|A_t| + 2)^2 = 5,892 (`factored`), with McCormick rows linking them; it needs transfer prices
additive over factors (DTensor's per-dim redistribution) and compute prices per (op, block shape) through <= 9,287
indicator binaries -- an approximation of multi-factor collectives.  (b) Column generation over types: start from
IR-0's / SPMD types, price the generated types of one op at a time against the duals of reader / satisfy rows (the
subproblem enumerates <= 1.8e6 types per op).

7.3 Encoding check (Gurobi 13.0.3, 1 thread, pro6000; validation only, prices seeded random, `milp_toy.py`): the first
four computed ops of C3 (elementwise29 -> elementwise30 -> rowwise31 -> elementwise32), 9 / 9 / 9 / 4 generated types
(one axis on all factors or none, <= one major chunk-2 phase), 3 edges, 278 variables / 277 rows.  The MILP optimum
equals brute force over every type choice and loop cover on 5 seeds x 2 meshes (`$D/logs/toy.log`), and for 120 fixed
type choices with two or more phased ops (3 seeds on 2x4, `$D/logs/toy2.log`): 0 mismatches.  The unit test
(`test_toy_milp_matches_brute_force`) repeats the 10 optima and 8 fixed choices per seed and mesh (80).

## 8. Executability

The plans need: (1) a loop executor running several ops per phase with transfers inside (stream / drain / rotate /
chain) -- async TP, Domino, domino-layer, tp-mlp-loop, fsdp-stream-mlp, Mercury; the runtime runs serial ops one at a
time, fenced at both ends (`autokernel/runtime/serial_exec.py:22-23`) and issues by segment
(`runtime/interp.py:10`): missing for loops over several ops.  (2) process groups over binary parts of a mesh dim
(Mercury's `b.0` pairs, flat-usp's `u.0` pairs): `runtime/xfer.py:3,43-57` creates one group per subset of mesh dims
only; fused realizations over a sub-group are unimplemented (`runtime/lower.py:173`).  (3) two loop levels in one op
(Mercury 2x4): IR-0's step programs carry one loop per op (IR-0 NOTES 1.2).  (4) partial passing along a skew over
two levels (chain) and per-phase drains: step programs have fold edges for one serial op (`runtime/step_exec.py:283`,
`_bind_fold`), not across levels.  (5) a generated kernel with a contraction and carried state (the carried ring):
IR-0's carried serial body covers one op.  (6) region transfers between D's layouts (several axes per dim,
rank-aligned free digits, zigzag rotated axes, atom reductions): `runtime/xfer.py:3-7` moves regions with take / put
and merges partial sources at the receiver over 1-D / 2-D meshes; not verified for these layouts.

## 9. Report

- Prototype LOC (non-blank, non-comment): ir.py 219, lower.py 336, space.py 354, catalog_programs.py 217,
  milp_toy.py 151 (1,277); tests 211 (`grep -cvE '^\s*$|^\s*#'`).
- Unit tests: 89 / 89 passed, 138.5 s on 8 workers:

      cd ~/aksolve/ir-study-20261206/ir_d && SRC=$PWD/source && PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
      PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
      ~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider -n 8 source/proto/ir_study/ir_d/

  log `$D/logs/pytest_all.log` (Python 3.11.14, numpy 2.4.6, torch 2.15.0+cpu, transformers 5.22.2, pytest-xdist 3.8.0).
- Space numbers: `python -P source/proto/ir_study/ir_d/space.py $D/results/space_report.json` (same environment;
  3:10 wall, 4.3 GB) -> `$D/results/space_report.json`, `$D/logs/space_report.log`.
- Probes (scratch scripts in `~/aksolve/ir-study-20261206/ir_d/*.py`, superseded by the tests): catalog per case x
  mesh `$D/logs/probe_C*_*.log`, knobs / Mercury / compositions `$D/logs/probe2_*.log`, membership and formula
  `$D/logs/sp2.log`, signature projection `$D/logs/sigcheck.log`, random programs `$D/logs/rnd_*.log`, programs
  `$D/results/programs.txt`.
- Not verified: the full-size instance is only counted, never lowered; no price, no schedule, no makespan; the
  factored formulation and column generation are not built; region transfers of D's layouts on the runtime.

## 10. Row of the big table

| column | IR D |
|---|---|
| core form | per op a type: per axis a mixed radix of factor digits (binary mesh factor / phase / free), phases skewable by mesh factors (`(r - p) mod 2^k`); placements (Shard / Replicate / Partial, time-indexed) derived by projection; loops = a phase shared by a convex op set (<= 2 levels); realizations hoist / stream / rotate, after / drain / chain; kernel labels, fences, G' |
| catalog coverage (families) | C2 11/11, 13/13, 13/13; C3 5/5 x 3; C4 56/56, 66/66, 66/66 (flat, 2x4, 4x2); all plans check ok and classify as their family (`test_catalog_families`) |
| Mercury control | representable on all 3 meshes (C2 signature = the catalog's Mercury plan), inside the generated space; not reachable by a buildable search (the typed MILP has 4.2e11 transfer variables) |
| uncatalogued families reachable | signature bound 10^147.4 flat / 10^189.3 2-D (C4); attention op-signatures 445 / 3,490 vs catalog 5 / 7 (IR-0 11 / 127); tested: flat-usp, tp-mlp-loop, fsdp-stream-mlp, unfenced ring\|domino (none G'-only) |
| log10 space size (plans; signatures flat / 2x4 / 4x2), full | C2 311.5; 102.7 / 131.9 / 131.9.  C3 146.9; 44.5 / 57.2 / 57.2.  C4 459.3; 147.4 / 189.3 / 189.3 |
| objects to price (C4) | 1.07e7 op types -> 9,287 compute shapes (lookups); 4.20e11 transfer pairs (dominant); 12,480 loop candidates; kernel windows as IR-0 |
| solver variables / constraints | ~sum_o \|T_o\| + sum_t \|need\| + sum_e \|src\| x \|need\| + 6 n(n+1)/2 + sum_e #intervals ⊇ e; C4 ~4.2e11 / ~4.2e11 (C3 3.8e10); factored variant z 636 + y 5,892 (approximate pricing) |
| nonlinearity / decomposability / clustering | linear; no mod linearization; one big-M family (w <= M v, 5.97e4 rows C4); loop time a relaxation; decomposes per factor only with additive pricing; per-layer clustering applies; encoding validated at toy size (0 / 130 mismatches) |
| plans needing generated kernels with a contraction / carried state | carried ring (C2, C4 x 3 meshes); any kernel label over a contraction or carried over a loop; loops themselves run library ops per phase |
| runtime gaps | multi-op loop executor with in-loop transfers; process groups over parts of a mesh dim; two loop levels per op; chain / drain across levels; D layouts in region transfers (unverified) |
| prototype LOC | 1,277 (+ 211 tests) |
| unit tests | 89 / 89 (`$D/logs/pytest_all.log`) |
| main risks | the type set explodes (1.8e6 types for the attention, 4.2e11 transfer pairs for C4): the typed MILP cannot be built without factored pricing or column generation; loop overlap priced by a relaxation; plan counts dominated by knobs with one signature (orders, positions, rank layouts); the lowering's schedule (fences, lockstep, one-ahead streaming) is part of the semantics and changes signatures; runtime lacks multi-op loops and sub-dim groups |

## 11. egraph-v2 co-work (phase 3, 2026-12-07)

Sections 1-10 are phase 1 (old e-graph, tree `prototype/ir-study`).  This section: worktree `AutoKernel/egraph-v2`,
branch `prototype/egraph-v2`, HEAD 3db47ae, new e-graph (`autokernel/mesh/{saturate,network,trees,pack}.py`) and the
P3 common layer (C5-C7, MLA families, `catalog.through`, resident choices).  `common/` and `autokernel/` untouched; my
changes are in `proto/ir_study/ir_d/` only: `lower.py`, `catalog_programs.py`, `space.py`, `test_space.py`, new
`test_egraph_v2.py` (`ir.py`, `milp_toy.py`, `test_programs.py` unchanged).  Diff against the phase-1 source:
`$P/results/ir_d_phase3_vs_phase1.diff`.  Runs: pro6000 CPU, README §5 environment with `$SRC` =
`~/aksolve/egraph-v2/ir_d/source` (rsync of the worktree without .git); `$P` = `/home/kaijian/aksolve/egraph-v2/ir_d`
(logs, results; scratch probes `$P/*.py`).

### 11.1 Existing tests on the new tree; resident-choice lowering

- Rerun first, unchanged code: **89 / 89 passed** in 141.9 s on 8 workers (`$P/logs/t0_pytest.log`).  No program
  needed adapting: every phase-1 program runs under `case.choice` (the specification's ops), so none used the removed
  split-score / RoPE-hoist alternatives.
- Resident G' (known gap, NOTES_catalog.md 8.4): `computed()` called `op_by_name` on a resident.  Fix
  (`lower.py:31-42`): a class whose choice is not an op of the case (its resident parameter) stops the walk.
  `place_params` now maps a class G' takes as resident to its parameter (`lower.py` `self.resident`, from the
  Builder's resident map) and places it under the parameter's name, in its `Program.resident` type if given, else
  where its first reader needs it (the Builder holds it as the class).
- `catalog_programs.program(case, mesh, name, choice=None)`: roles under G' (`catalog.roles(case, choice)`),
  `Program.choice` = the roles' G'; `<family>[absorb]` = G' through `catalog.through(case, catalog.absorbed(case))`;
  K / V inputs found by view (`catalog._view`: the decode cache holds the key axis natively); new parts `aglatent`
  (agkv with the per-head K / V ops typed replicated), decode `tp` (model axes, rest replicated), `dpattn` (token axis,
  the ops writing a case output replicated), `dp` (= sp); compositions `splitkv|tp`, `hybrid-splitkv|tp` (11.2 d).
  Roles still come from the catalog and only this evaluation module reads it; the space generator does not.

### 11.2 The four execution forms

| form | D as is? | how (types / placements / realizations) | evidence |
|---|---|---|---|
| (a) absorbed MLA attention | **yes** | G' through the absorbed attention; its type binds heads (tpsp / tp) or tokens (agkv, dpattn) or a rotating key phase (ring).  K / V (the latent and k_pe) carry no head axis, so the typing rule (`ir.py:161` `tensor_type`: factors on axes outside t leave t replicated) makes them Replicate along the head factors -- the latent all-gathered, never per head.  k = v: one tensor read at two slots under one view, one projected type.  The latent inside the attention is `_att_kv_a_layernorm_weight0`, flag inner (`$P/logs/dump_C5_C7.log`: line `axis _att_kv_a_layernorm_weight0 size=64 flags=['inner']`): T1 (`ir.py:182`) never splits it | `test_form_a_absorbed_families` 9 / 9 (C5 3, C6 15, C7 4 families per mesh), each its own family |
| (b) packed projections | **partly** | As is: G' through the packed product with its packed weight taken as resident -- MLA's q_a (+) kv_a sequence-sharded (C5 agkv), Llama's gate (+) up tensor-parallel over the axis shared outside the sum (C3 tpsp), each the catalog generator's plan under that G'.  Not as is: a split of the direct-sum output axis component by component (column-parallel q_a (+) kv_a): **T1** -- the packed axis is inner (`pack.py:67-68` creates the components and the sum with flag INNER); lowering raises `T1 _pkc9d50ee2c5 is inner (addressed by offset): not splittable` (`$P/logs/probe_forms.log`).  Extension and cost: 11.3 | `test_form_b_packed_projection` 3 / 3, `test_form_b_column_split_is_forbidden` 1 / 1 |
| (c) derived residents | **yes** | G' takes W_UQ W_UK and W_UV W_O (resident classes all of whose producers contract) as residents, read by the alternatives that consume them; `Program.resident` places each (parameter -> type over the class's leaf axes, mesh factors only); default: where the first reader needs it | `test_form_c_derived_residents` 3 / 3: C5 tpsp and C7 tp\|tp (products split over heads) equal the catalog generator's plans under that G'; C5 agkv with both products typed `{heads: all factors}` -> all-gathered (moves of both classes), check ok |
| (d) key-axis partials of a multi-part score | **yes** | The key axis bound to (i) a phase skewed by the ring factors (ring[absorb]: partials folded on the device every phase), (ii) mesh factors (split-KV: Partial over the factors, realization `after`: the readers reduce), (iii) a mesh factor with a shifted query phase and `chain` (Mercury analogue), (iv) with queries on a skewed phase and `drain` (pass-Q).  The two score parts' contract axes (`cat21`, `_att_*`) are inner, never split; the key-axis partial of the output is one online-softmax state (check's `partial_contract`), so D needs nothing per score part | `test_form_d_key_partials` 3 / 3: C5 passq[absorb] = catalog pass-Q plan under that G' (partials moved and merged); C7 `splitkv[absorb]\|tp` (key over all factors: all-reduce of the partial) and `hybrid-splitkv[absorb]\|tp` (heads on a, b.1; keys on b.0: reduce-scatter of the partial over b on 2x4), no family; ring[absorb] in (a) |

Programs and signatures of (b)-(d) and the Mercury analogue on 2x4: `$P/logs/probe_forms.log` (e.g. Mercury analogue:
`N_4bf326a8df601140: q_b_proj_weight00=[a:2 b.1:2] s=[t0~b.1:2 t1~b.0:2] s_k=[b.0:2]`, loop `((t0,2),(t1,2))`, Q hoisted,
outputs chained; signature: the latent and k_pe all-gathered, q~ / q_pe all-to-all, the output's partial-rotation
over b shared with the attention loop).

Note on (b)'s sizes: the trace splits kv_a_proj's weight into the latent part and the rope part, so the packed axis is
the direct sum of three components, 1536 (+) 512 (+) 64 at full size (128 (+) 64 (+) 8 small), not two.

### 11.3 (b): the primitive D would need, and its growth

Primitive: **componentwise split of a direct sum**.  A Split on an axis X = c_1 (+) ... (+) c_m (an inner axis with
`sum_of`) cuts every component in the same proportion: block i of B = U_j (o_j + block(i, B, |c_j|)), o_j =
|c_1| + ... + |c_{j-1}|.  Rules: T1' -- an inner axis may be split iff it is a direct sum the op does not contract
(a contracted sum, e.g. the naive attention's score axis cat2, has no merge: the score is complete before the
softmax); T3' -- B divides every |c_j| (i.e. gcd_j |c_j|); a component axis c_j the op also iterates (the members'
`Restrict`, the packed weight's `Concat`) takes block i of c_j.  Typing unchanged otherwise (a tensor carrying X gets the
componentwise Shard).  Not implemented: the approved plan asks for the rule, the primitive and the growth for a form D
cannot write; it would touch `ir.intervals` / `region` (component offsets) and `type_errors` (T1', T3').

Growth (formula).  For op o let S_o = the direct sums o iterates and does not contract whose components' gcd g_X is
even.  The per-op count is the formula of 4.1 over A_o U S_o with the divisibility indicator of X in S_o taken on
g_X; tensor types and resident placements likewise (a packed weight's sum becomes a placement axis).  Implemented as
`space.py` `splittable(..., sums=True)`, `size()` (the gcd), `sum_split_growth()`; compact layouts on both sides
(rank layouts are not generated for the extension).  Substitution, full size (`$P/logs/space_summary.log`):

| case | sum of compact \|T_o\| (as is -> with) | transfer pairs | log10 (type + resident terms of the plan count) | ops changed, by direct sum |
|---|---|---|---|---|
| C2 | 2,659,943 -> 7,187,646 | 2.24e11 -> 2.54e12 | 161.4 -> 177.9 (+16.6) | head_dim `q_proj_weight01` = 64 (+) 64: 14 ops, 978,527 -> 4,687,100; 5 more ops carry it and the QKV pack 4 (+) 1 (+) 1 (gcd 1: the pack itself not split), 182,722 -> 1,001,852 |
| C3 | 1,060,668 -> 1,060,668 | 3.66e10 -> 3.66e10 | 90.4 -> 90.4 | none (gate (+) up are point components, gcd 1) |
| C4 | 3,720,611 -> 8,248,314 | 2.62e11 -> 2.57e12 | 251.7 -> 268.3 (+16.6) | as C2 |
| C5 | 5,962,054 -> 8,883,666 | 6.79e11 -> 1.22e12 | 334.5 -> 364.6 (+30.0) | q_a (+) kv_a pack 1536 (+) 512 (+) 64: 5 ops, 29,159 -> 274,330; RoPE dim 32 (+) 32: 14 ops, 216,994 -> 1,559,048; kv_b output K (+) V 128 (+) 128: 5 ops, 266,905 -> 1,287,678; Q / K concat nope (+) rope 128 (+) 64: 2 ops, 53,188 -> 366,802 |
| C6 | 7,022,722 -> 9,944,334 | 7.17e11 -> 1.26e12 | 424.9 -> 455.0 (+30.0) | as C5 |
| C7 | 4,637,042 -> 6,897,431 | 5.12e11 -> 1.18e12 | 402.5 -> 439.5 (+36.9) | pack: 5 ops, 7,812 -> 100,757; RoPE dim: 15 ops, 65,646 -> 607,374; kv_b: 5 ops, 477,312 -> 1,804,418; concat: 2 ops, 76,184 -> 374,794 |

The rule is general (any direct sum, hard constraint 3), so most of the growth is not the packing: on C5 the pack's
five ops account for 245,171 of the 2,921,612 added types (8.4 %); the RoPE halves, kv_b's K (+) V and the Q / K
concat for the rest.

What still blocks a column-parallel packed projection after the extension, outside D: `common/check.py:434-443`
(`_unevaluable`) reports "unsupported" for any region cutting an axis a Concat / Restrict addresses by offset, so the
members (`Restrict` over `_pk_j`) cannot run on their column block, and a checkable plan would have to redistribute the
packed product to sequence blocks before the members.  Proposed fix (common owner): evaluate a Restrict / Concat over
a region whose cut of the sum axis is the offset image of its cut of the component axis.

### 11.4 MLA catalog coverage (task 2)

Every family of `catalog.families(case, mesh)`, naive and absorbed, written as an IR-D program, lowered, `check` ok
and `family` = its name:

| case | flat 8 | 2x4 | 4x2 | of which absorbed |
|---|---|---|---|---|
| C5 | 8 / 8 | 8 / 8 | 8 / 8 | tpsp, agkv, ring[absorb] |
| C6 | 40 / 40 | 40 / 40 | 40 / 40 | 15 (3 x 5 MLP families) |
| C7 | 8 / 8 | 8 / 8 | 8 / 8 | tp, dpattn[absorb] x tp, dp |

168 / 168 plans; failures: none.  Max output error (fp64, v2 tolerance 1e-9): C5 1.4e-14, C6 1.7e-14, C7 5.2e-15
(`$P/logs/coverage_C5_C7.log`, `$P/logs/coverage_C6.log`, probe `$P/probe_mla.py`).  Tests:
`test_mla_naive_families` 9 / 9 (34 families per mesh), `test_form_a_absorbed_families` 9 / 9 (22 per mesh).

Mercury analogue on the absorbed form (`program(case, mesh, MERCURY_HYBRID, choice=through(case, absorbed(case)))`: the
phase-1 Mercury program unchanged, under the absorbed G'): C5 and C6 x three meshes, `check` ok, family None, and
its signature equals the catalog generator's Mercury plan under the same G' (`test_mercury_analogue_on_the_absorbed_form`
6 / 6).  The head factors replicate the latent within a head group (K / V have no head axis); the key halves sit on
the pair factor (b.0 on 2x4, two phase levels; b on 4x2; u.0 on flat).  The decode analogue (no query loop to shift):
`hybrid-splitkv` above, heads x a key split with the partial reduce-scattered in pairs.

Random programs of the generated space under the absorbed G' (every op G' computes a random type, one level, its own
loop): C5 and C7 x three meshes x 3 seeds, all `check` ok (`test_random_programs_under_the_absorbed_choice` 6 / 6).

### 11.5 Space and complexity (task 3)

Formula changes against sections 4-7 (`space.py:report`): G' ranges over the case's alternatives **and** over the
resident of a class that has one (the resident placed in one of its ρ_c types instead of the class's producer):
residents term += Σ_c log10(ρ_c + 1); a resident is one more source of every read of its class (transfer pairs
+= Σ_{reads of c} ρ_c λ_in); producers of a resident class count as optional; "use" binaries per optional op and per
resident class.  `report(..., spec=True)`: G' fixed to the specification's ops (the space without the e-graph's
rewrites).  Command (one process per case, full size):

    cd $P && python -P source/proto/ir_study/ir_d/space.py results/space_<case>.json <case>    # README §5 env

(`main` now takes case names and reports full size only; section 9's command produced the phase-1 JSON with
the earlier `main`); wall 0:19-4:06, max RSS 8.1 GB per case (`$P/logs/space_C{2..7}.log`); JSON `$P/results/space_C{2..7}.json`; summary
`$P/logs/space_summary.log` (`$P/summarize.py`).  Mesh-independent except signatures.  Full size; the specification's
G' alone in parentheses:

| | C2 | C3 | C4 | C5 | C6 | C7 |
|---|---|---|---|---|---|---|
| ops n / edges \|E\| | 34 (29) / 62 (46) | 19 (15) / 31 (22) | 53 (44) / 93 (68) | 74 (55) / 150 (80) | 93 (70) / 181 (102) | 100 (72) / 215 (108) |
| e-graph alternatives (ops) / resident classes | 5 / 1 | 4 / 1 | 9 / 2 | 19 / 6 | 23 / 7 | 28 / 7 |
| Σ_o \|T_o\| (op types = x variables) | 5.92e6 (5.54e6) | 2.22e6 (1.68e6) | 8.14e6 (7.23e6) | 1.36e7 (4.47e6) | 1.58e7 (6.15e6) | 1.16e7 (3.13e6) |
| log10 plans | 245.6 (206.6) | 135.1 (104.3) | 381.5 (311.8) | 524.4 (361.3) | 660.4 (466.4) | 664.6 (432.7) |
| of which types / loops / fences / residents / kernels / realizations | 159.4 / 23.6 / 9.9 / 10.3 / 12.7 / 29.6 | 86.9 / 13.1 / 5.4 / 8.0 / 7.0 / 14.8 | 246.3 / 37.0 / 15.7 / 18.3 / 20.0 / 44.4 | 327.4 / 51.8 / 22.0 / 23.7 / 28.0 / 71.6 | 414.3 / 65.1 / 27.7 / 31.6 / 35.3 / 86.4 | 392.6 / 70.1 / 29.8 / 31.6 / 38.0 / 102.6 |
| log10 signatures flat / 2-D | 79.6 / 102.3 | 40.1 / 51.7 | 120.0 / 154.3 | 152.8 / 195.6 | 193.2 / 247.6 | 216.9 / 277.7 |
| attention op-signatures flat / 2-D (per attention op) | 445 / 3,490 | - | 445 / 3,490 | 125 / 811 (5 attention ops) | 125 / 811 (5) | 125 / 811 (7) |
| compute price shapes | 5,150 | 2,368 | 7,518 | 9,949 (5,162) | 12,317 (6,953) | 15,318 (6,795) |
| need types | 1.64e6 | 6.80e5 | 2.32e6 | 3.34e6 (1.54e6) | 4.02e6 (2.07e6) | 3.35e6 (1.21e6) |
| transfer pairs (= y variables = source rows) | 2.24e11 (2.13e11) | 3.66e10 (2.34e10) | 2.62e11 (2.38e11) | 6.79e11 (8.26e10) | 7.17e11 (1.07e11) | 5.12e11 (7.28e10) |
| loop candidates v / in-loop edge terms w | 3,570 / 8,008 | 1,140 / 1,239 | 8,586 / 30,488 | 16,650 (9,240) / 83,004 (29,815) | 26,226 (14,910) / 184,610 (63,013) | 30,300 (15,768) / 247,590 (68,256) |
| log10 kernel groupings | 12.7 | 7.0 | 20.0 | 28.0 (20.7) | 35.3 (26.5) | 38.0 (27.2) |
| MILP variables ≈ rows | 2.24e11 | 3.66e10 | 2.62e11 | 6.79e11 (8.26e10) | 7.17e11 (1.07e11) | 5.12e11 (7.28e10) |
| factored z / y (7.2 a) | 345 / 3,219 | 174 / 1,383 | 519 / 4,602 | 663 / 6,408 | 837 / 7,791 | 942 / 10,125 |

Phase 1 (old e-graph, old formula: no resident sources): C2 43 ops, log10 plans 311.5, signatures 102.7 / 131.9,
pairs 3.80e11; C3 21, 146.9, 44.5 / 57.2, 3.80e10; C4 64, 459.3, 147.4 / 189.3, 4.20e11 (section 4.2, 6).  The new
e-graph shrinks Llama: 9 fewer alternatives on C4 (no split score, no RoPE hoist), log10 plans 459.3 -> 381.5.

Formulas (unchanged from 7.1, n = ops, E = edges): variables = Σ_o |T_o| + Σ_{(o,t)} λ_in + Σ_{e} λ_src λ_in
+ 6 n(n+1)/2 + Σ_e #intervals ⊇ e + n + (#optional + #residents); rows = n + 2 Σ λ_in + Σ_e λ_src λ_in + 8n
+ 3 n(n+1)/2 + (Σ_e #intervals ⊇ e + |E|) + n + n(n+1)/2.  The transfer pairs dominate both.

Effect of the larger G' (whole space minus the specification's G'):

| | C4 (Llama) | C5 | C6 | C7 |
|---|---|---|---|---|
| ops / edges | +9 / +25 | +19 / +70 | +23 / +79 | +28 / +107 |
| Σ_o \|T_o\| | x1.13 | x3.04 | x2.57 | x3.69 |
| log10 plans | +69.7 | +163.1 (types 92.9, loops 13.4, fences 5.7, residents 10.4, kernels 7.3, realizations 33.4) | +194.0 | +231.9 |
| transfer pairs, variables, rows | x1.10 | x8.2 | x6.7 | x7.0 |

Where the added pairs come from (`$P/logs/pairs_breakdown.log`, `$P/pairs_breakdown.py`): edges read by an
alternative op (the alternative attentions with five inputs each, the 4-axis absorbed / precomputed einsums) carry
77.5 % of C5's pairs (51 edges), 75.0 % of C6's, 80.2 % of C7's; edges from an alternative producer to a
specification reader 10.3 / 10.0 / 5.5 %; resident sources < 0.01 % (a resident's placements are mesh-only, no phase);
the specification's own edges 12.2 / 15.0 / 14.2 % (C4: 90.7 %).  So the larger G' costs D mostly through the
quadratic transfer table of the alternatives' reads, not through the residents.

### 11.6 Test commands and counts

    cd ~/aksolve/egraph-v2/ir_d && SRC=$PWD/source && PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
    ~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider -n 8 source/proto/ir_study/ir_d/

Final code (sha256 of `cat ir_d/*.py` = `e3b82f8ec5d04b91` on the Mac and in `$SRC`, `$P/logs/final_source_sha.txt`):
**129 / 129 passed** in 164.5 s, 8 workers, max RSS 3.3 GB (`$P/logs/pytest_final.log`): test_programs.py 71,
test_space.py 18 (the 89 of phase 1), test_egraph_v2.py 40 (MLA naive families 9, form (a) 9, form (b) 3 + 1, form
(c) 3, form (d) 3, Mercury analogue 6, random programs 6; alone: 40 passed in 72.1 s, `$P/logs/t1_egraph_v2.log`).

LOC (non-blank, non-comment): lower.py 336 -> 340, catalog_programs.py 217 -> 257, space.py 354 -> 401, test_space.py
unchanged count 108 (signature of `_random_program`), new test_egraph_v2.py 157; ir.py 219 and milp_toy.py 151
unchanged.

Not verified: the extension of 11.3 (not implemented; its count is the 4.1 formula with the added axes, not checked
against a generator); full-size instances only counted; no price, no solve; the members' column split (blocked in
check); runtime support for the new forms (as section 8: split-KV and Mercury need partial reduction / chaining over
sub-dim groups, unverified).
