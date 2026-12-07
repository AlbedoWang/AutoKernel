# IR E: an e-graph over tile programs (design + report)

Written by the IR-E subagent, 2026-12-06.  Worktree AutoKernel/ir-study, branch prototype/ir-study, common/ frozen at
fef7871; nothing outside `proto/ir_study/ir_e/` was written, `autokernel/` and `common/` were imported only.  Python ran
on pro6000 only (remote copy `~/aksolve/ir-study-20261206/ir_e/source`, README section 5 env line, <= 8 threads).
Raw logs and JSON: `results/` in this directory (copied back from pro6000 `~/aksolve/ir-study-20261206/ir_e/results/`).
Scope: no full problem build and no full search (user, 2026-12-06).  The e-graph is built only at toy bounds (C3,
section 7.3); every full-bound number is a count of local choices or a formula.

## 1. Representation

### 1.1 Block placement (tile.py:39-142)

Mesh atoms.  Every mesh here has 8 = 2^3 devices; an atom is one binary digit of the rank, most significant first; a
dim of size 2^k owns k consecutive atoms (flat 8: u u u; 2x4: a b b; 4x2: a a b).  A device's coordinate on an atom
set is the mixed-radix number of its bits (`coord`, tile.py:50).  A part bound to a sub-run of a dim's atoms splits that
dim (Mercury's H01 x KV0 on b): within the shared split factors {mesh dim sizes, 2, 4}.

Tiling of an op: per iteration axis a chain of parts, major first (`Part`, tile.py:69; `Tiling.ranges`, tile.py:105):
- `m(atoms)`: block digit = the device's coordinate on the atoms;
- `t(size, level, shift)`: a time level; digit = the step tau_level, or (coord(shift) - tau_level) mod size: a
  rotation (devices along `shift` visit the same blocks in shifted order);
- `l(size)`: local, every digit (strided block structure; e.g. asynctp's "chunk k of every sequence block").
Block index = mixed radix of the digits; the axis is cut in that many equal blocks (zigzag order on a causal axis
when flagged).  An axis without a chain is whole.  A causal op whose key axis is whole computes only the keys its
queries keep (`region`, tile.py:132, the same rule as builders.needed); a step whose block the mask removes entirely
has no Compute.

### 1.2 Terms, classes, nodes (tile.py:144-317)

An e-class is a distributed value: a tensor (a class of `Case.g`, so the algebraic e-graph of
autokernel/mesh/saturate.py is reused as is: `Case.alternatives` are the producers of one tensor class) together with
what every device holds of it, per step of its time levels.  Node kinds (`Node`, tile.py:153):

| node | class it belongs to | children | meaning |
|---|---|---|---|
| leaf | an input at its I/O contract, or a parameter at a chosen placement | - | initial residency |
| op (o, Tiling) | (writes) the `out` stream of each output | one need class per input | one Compute per device and step |
| out | the stream of one output | the op node | values, or partials (a contract axis split or clipped) |
| collect (local / reduce(P) / chain(level, F)) | a value class | out | local fold; per-step move of partial sub-boxes to the holders of placement P and fold there; pass the partial along the shift atoms F to the next visitor of the block, who folds it |
| fetch | a need class (per step) | a value or a stream | every device gets what it needs; Builder.fetch derives direct moves of values, or moves of partials + a fold |
| hold | a need class | a value | nothing moves (the value covers the need) |
| rotate (level, F) | a need class (stream) | a value holding the first step's blocks | the block needed at tau comes from the predecessor along F, who used it at tau - 1 |

Reading a value (collect, leaf, fetch to a value) waits until it is complete on the device (materialized); reading the
producer's `out` stream directly is a **shared time loop** (the reader runs step k as soon as the producer's step k
exists).  A term = one root per case output (a need class at the output contract) and, below it, one chosen node per
needed class.  `program()` (tile.py:207) builds the term of a program given one op node + collect mode per computed op,
weight placements and supply overrides; G' is the producer choice per class with alternatives.

### 1.3 Lowering to common.plan.Plan (tile.py:320-500)

Children first; every task through common/builders.Builder.  Op node: per step, rotations of that step (moves from
the predecessor at the loop's step tau - 1), then one Compute per device at the earliest step its inputs and the op's
previous block allow, then the step's collect actions (folds, partial moves) -- interleaved, because check folds every
partial piece of the box present at a step (emitting all folds after all computes double-folded the ring, an early
bug).  Fetch node (`_fetch`): without a time level, one collective for all devices (Builder.fetch, as the catalog's
`spmd`: a fetch of partials to replicated needs is an all-reduce); inside a time loop, per step, devices served in
rank order: a later device copies values an earlier one already folded, so a fetch of partials to replicated needs is
a reduce to the first device plus a broadcast; this is what the catalog's Domino does (its `compute` fetches per
device; found while matching Domino).  (Phase 1 served every fetch in rank order; the untimed case changed in phase 3
to match the catalog's decode TP, section 11.1.)
Hold: nothing.  Reading a value: the consumer's step is floored at the value's completion step.

### 1.4 The distribution rewrites (rules.py)

The op nodes of an op are the closure of the unsplit op under four rewrites (`rewrites`, rules.py:215):
**split**(axis, atom, position) binds a free atom; **loop**(axis, kind, position) adds a time level: a chunk loop
(2 or 4) or a rotation over atoms bound to other axes of the op (2^|F| steps); **local**(axis, size, position) adds a
strided part (2, 4, 8) before a bound or timed part; **zigzag**(axis) for a causal axis.  Class-level rewrites:
**share a loop** (a reader takes the producer's stream when its per-step need equals it), **reassociate merges** (the
collect modes: fold locally, reduce per step to a placement, chain along a rotation), **rotate** (a rotation level
makes the input a rotating stream instead of a gathered value).  The algebraic rewrites are those of saturate.py,
through `Case.alternatives` (not re-run).  Nothing names an op, axis or pattern: candidate axes are an op's non-inner
iteration axes of size >= 4 (IR-0's rule, mesh/candidates.py:13), causal flags and contract axes come from the graph.

### 1.5 Bounds (rules.py:25-28)

3 atoms (all three meshes); per op at most 2 time levels; chunk counts {2, 4} (1 = no loop); rotation steps 2^|F|
(the ring over 8 devices has 8 steps: a rotation's step count is its group size, as IR-0's gsize(D) * c); <= 1 local
part per axis, sizes {2, 4, 8}; atoms of one axis in rank order; zigzag only on causal axes; every chain within the
axis's power-of-two divisibility.  Not counted in the op nodes: the per-op `kernel` flag (one launch per device
carrying the state across its steps; x2 for every timed op node; the signature ignores kernels).  Differences from the
shared bounds: none in the split factors / chunk counts / levels; IR E adds its own distribution rewrites (above) and
lets a part bind a sub-run of a dim's atoms (needed by Mercury).

## 2. Prototype

| file | role | lines (total / code without docstrings, comments, blanks) |
|---|---|---|
| tile.py | term language, program builder, lowering | 500 / 377 |
| rules.py | rewrites, explicit enumerator, semi-closed count, grammar check, collect modes, signature parts | 323 / 223 |
| egraph.py | toy e-graph (denotation hash-consing) + Gurobi extraction ILP (`python egraph.py C3 0`) | 171 / 137 |
| count.py | e-graph / ILP / space sizes per case x mesh | 130 / 101 |
| programs.py | evaluation only: catalog families, Mercury, new compositions as programs (roles from catalog.roles) | 263 / 208 |
| test_programs.py, test_rules.py, test_egraph.py | pytest | 87 + 123 + 28 |

Prototype (without programs.py and tests): 1,124 lines, 838 code lines.

## 3. Unit tests (pro6000, small instance)

Command (from `~/aksolve/ir-study-20261206/ir_e/source`, README section 5 env):
`~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider proto/ir_study/ir_e/test_{programs,rules,egraph}.py`

**79 / 79 passed**: test_programs 63 / 63 (304 s, results/test_programs.log), test_rules 14 / 14 (25 s,
results/test_rules.log), test_egraph 2 / 2 (55 s, results/test_egraph.log).  After the full run two dead local
variables were removed (programs.py, egraph.py); the affected tests were re-run on the final code: test_rules 14 / 14,
test_egraph 2 / 2, the 31 C2 tests of test_programs (results/test_programs_C2_rerun.log); the C3 / C4 tests of
test_programs ran before that edit.

What they validate:
- test_programs: every catalog family of C2 / C3 / C4 x the three meshes (C2 11 / 13 / 13 with both USP orientations,
  C3 5 / 5 / 5, C4 56 / 66 / 66 incl. both USP orientations x 5 MLP families: 57 / 77 / 77 programs with Mercury)
  written as an IR-E program, lowered, `check` ok (V1-V4, output error <= 1e-6), `family` = the
  family; the catalog's knob variants (zigzag: perms present; carried ring: a multi-step kernel with a contraction;
  chunks 4) keep their family; Mercury on C2 / C4 x 3 meshes: check ok, family None, **signature key identical to the
  catalog's control plan** (`generate(MERCURY_HYBRID)`); collective-matmul (C3 x 3), USP-pass-Q (C2 x 3), USP on the
  flat mesh: check ok, family None; Ulysses over the other members of the algebraic e-graph: check ok, family None,
  same move kinds as Ulysses (family + rewrite); the all-gather x ring hybrid: check ok, family `ring`.
- test_rules: count = explicit enumeration (small instance: a 1-axis op 6,705 and a 2-axis op 606,812 at full
  bounds; the attention 9,171 at 1 level without locals), all canonical and in the grammar; the closure of the rewrites
  = the enumeration (1-axis op); canonical tilings have distinct denotations (the 1-axis op's 6,705, the attention's
  9,171 at 1 level without locals); every op node, reduce target, chain collect
  and FSDP weight placement used by the programs of C2 / C3 x 3 meshes is in the generated space (C4's programs use
  the same op nodes); C4 full-size flat: the SPMD sub-space = 261 = IR-0's map count; the grammar rejects an atom bound
  twice, a third level, a rotation over a free atom or over the rotated axis's own atom, chunk 8, zigzag on a
  non-causal axis, an indivisible chain.
- test_egraph: the toy e-graph of C3 (flat, 2x4) has exactly the counted op nodes and stays within count.py's class
  and node bounds; the Gurobi extraction returns a term that lowers to a plan passing check.

## 4. Space size

### 4.1 Op nodes per op (exact formula, rules.py:68-104)

B = 3 atoms; X_o = candidate axes; z_a = [a causal]; beta_a = v2(|a|) (binary budget); an atom assignment
sigma: {1..B} -> X_o + {none}, k_a = |sigma^-1(a)|; level kinds K_a(sigma) = {c2, c4} + {rot F : F non-empty subset of
the atoms bound to axes != a} (bits: log2 c, or |F|); time specs Lambda(sigma) = union over L = 0..2 of
(union_a {a} x K_a(sigma))^L (ordered levels).

    n(k, tau, z, beta) = 1                                                          if k + j = 0 (j = |tau|)
                       = sum_{zeta in {0..z}} [k + sum tau + zeta <= beta] * (k+j)!/k!
                         * (1 + (k+j) * #{s in {2,4,8} : log2 s <= beta - zeta - k - sum tau})   otherwise
    |T_o| = sum_sigma sum_{lambda in Lambda(sigma)} prod_{a in X_o} n(k_a(sigma), tau_a(lambda), z_a, beta_a)

Derivation: an op node = an atom assignment, up to two ordered time levels, and per axis an order of its parts: its
atoms keep rank order, its j time parts take any of the (k+j)!/k! position patterns, an optional local part goes before
any of the k+j non-final elements with any size that fits, zigzag doubles a causal axis's chains when it fits.
Canonical forms are unique (tests: count = enumeration; distinct denotations on the 6,705 and 9,171 sets; a further
20,000-tiling sample of a 2-axis op had no duplicate either, a scratch run not kept).

Substitution (full size, results/count_full.json; small-instance values differ by < 1 % where a budget binds):

| op shape (candidate axes) | ops in C4 | full bounds | 1 level | 1 level, no local | no time, no local (L0) |
|---|---|---|---|---|---|
| attention (s, s_k causal; KV heads; q heads) | 2 | 21,595,381 | 346,395 | 9,171 | 270 |
| QKV / O projection (s, e, KV, q) | 2 | 11,263,450 | 189,556 | 5,618 | 185 |
| gate / up / down (s, e, inner MLP) | 4 | 8,203,013 | 136,713 | 2,385 | 101 |
| K / V projection (s, e, KV) | 3 | 4,047,645 | 86,719 | 2,341 | 101 |
| RoPE-Q (s, KV, q) | 11 | 931,519 | 32,717 | 2,065 | 100 |
| (s, e) elementwise / norm | 22 | 618,146 | 19,714 | 670 | 46 |
| (s, KV) | 12 | 176,000 | 9,176 | 635 | 46 |
| (s) | 6 | 8,695 | 839 | 95 | 15 |
| weight merges (KV, e) / (MLP inner, e) | 1 / 1 | 88,043 / 311,247 | 4,617 / 10,067 | 333 / 359 | 27 / 27 |

Per mesh nothing changes (3 atoms each); only the signature (which dim an atom belongs to) does.  SPMD sub-space
(every mesh dim's atoms on one axis, no time): attention 6 (flat) / 44 (2-D) = IR-0's enumerated maps exactly (ir_0
NOTES 3.1: 6, 7*7-5); C4 total 261 (flat) = IR-0's 261 (test), 1,093 (2-D) vs IR-0's 1,073: IR-0's check_tiling
(mesh/ir.py:710-805) rejects 20 more 2-D maps of other ops; I did not attribute them rule by rule.

### 4.2 Plans and signatures

    log10 N_plans <= sum_o log10(K_o + [o optional]) + |E| log10 3 + sum_w log10 |P(w)|
    K_o = sum_y ( |T_o| + [levels>0] (|T_o^split(y)| |P(y)| + |T_o^chain(y)|) )
    log10 N_sig   <= sum_o log10(sig_o + [o optional])          (+ |E| log10 2 for rotation vs gather per edge)

K_o: op node x collect node per output (reduce to any placement P(y) of the output when a contract axis is split over
atoms; chain when a level rotates over exactly those atoms); `optional`: the op's class has another producer (G');
|E| reading edges, each with <= 3 supply nodes once the producer is fixed (hold-or-fetch, rotate, resident; the
shared stream replaces hold / fetch where it applies); |P(w)| initial placements of a weight.  sig_o = distinct
(binding per mesh dim, loops (axis, shift dims)) over sigma x Lambda(sigma) (rules.py:310; symbolic, before the
signature's causal normalization).  Same bound shape as IR-0's section 3.4.

| case | log10 plans <= (all meshes) | log10 signatures <= flat / 2x4 / 4x2 | IR-0 (32K): plans / signatures, flat / 2-D |
|---|---|---|---|
| C2 | 316.0 | 75.2 / 106.8 / 106.8 | 112.2 / 38.3, 139.8 / 61.4 |
| C3 | 160.2 | 31.1 / 44.9 / 44.9 | 51.1 / 18.6, 64.8 / 28.4 |
| C4 | 476.2 | 106.2 / 151.7 / 151.7 | 164.3 / 57.0, 205.5 / 89.8 |

Reduced bounds (C4): 1 level 384, 1 level no local 272, no time no local 172 (log10 plans).  Per-op signature parts:
attention 497 (flat) / 4,325 (2-D); (s, e) ops 29 / 141.

## 5. New-pattern potential

Reachable signatures outside the catalog: <= 10^106 (C4 flat) / 10^152 (2-D) against 56 / 66 catalog families, i.e.
essentially all of them (a bound, not an enumeration).  Written, lowered and checked (family None):
1. **collective-matmul async TP** (C3, all meshes): gate / up projections over a rotation of their input (shifted loop
   over the sequence, values rotating), down projection with a chain collect (partials passed along the ring and
   folded) -- NOTES_catalog section 2 names it as a known pattern the catalog does not generate.
2. **USP with pass-Q** (C2, all meshes): heads over the inner dim (flat: 4-way major atoms), keys split over the rest,
   queries rotating, partial outputs reduced to their owners per step.
3. **USP on the flat mesh** (C2): heads over the 4-way major atoms, ring over the minor atom (the catalog has no USP on
   a 1-D mesh; atoms give the 2-D view).
4. **The toy ILP's choice** (C3 flat, section 7.3): the fused-norm member of the algebraic e-graph (G') with the MLP
   split over the inner axis and the sequence on two sub-groups of the flat mesh (TP x SP in 2-D on a 1-D mesh): a new
   distribution plus a rewrite.
Family + rewrite only (G' differs, distribution identical): **Ulysses over the rotary-split attention and the
contraction form of the sum of squares** (C2, all meshes).  Not new by signature: **all-gather-KV x ring** (keys
gathered over the inner dim, rotated over the outer) has exactly the ring's signature (the inner gather is read as part
of the rotation) -- a granularity limit of the signature.
Mercury: representable (signature identical to the control on C2 / C4 x 3 meshes) and inside the generated space
(test_programs_are_in_the_space); on flat / 4x2 it needs 1 level and no local part (in the "1 level, no local" bounds),
on 2x4 two levels (full bounds only).

## 6. Build complexity (objects to price)

Objects: op nodes (a tile program: price = per device and step a block computation, plus its in-loop rotations and
folds; O(W x steps) blocks, <= 8 x 64), collect nodes (per step W^2 partial sub-box intersections), supply nodes (a
redistribution between a value placement and a per-step need: O(W^2 x steps) box intersections, priced like IR-0's
transfers), weight leaves.  Counts per case (all meshes; results/count_full.log; "<=" = upper bound):

| case / bounds | op nodes | collect nodes | supply nodes <= | classes <= | nodes = ILP vars <= | ILP rows <= |
|---|---|---|---|---|---|---|
| C2 full | 9.59e7 | 7.89e10 | 1.88e14 | 1.11e8 | 1.88e14 | 1.88e14 |
| C3 full | 4.12e7 | 1.58e10 | 5.14e13 | 3.70e7 | 5.14e13 | 5.14e13 |
| C4 full | 1.37e8 | 9.47e10 | 2.40e14 | 1.48e8 | 2.40e14 | 2.40e14 |
| C4 1 level | 2.80e6 | 1.61e9 | 1.21e11 | 3.09e6 | 1.22e11 | 1.22e11 |
| C4 1 level, no local | 92,480 | 3.44e6 | 1.69e8 | 1.06e5 | 1.73e8 | 1.73e8 |
| C4 no time, no local | 4,425 | 4,965 | 7.81e5 | 7,635 | 7.95e5 | 7.99e5 |
| C2 / C3 no time, no local | 3,351 / 1,074 | 3,891 / 1,074 | 6.59e5 / 1.22e5 | 5,866 / 1,815 | 6.70e5 / 1.26e5 | 6.73e5 / 1.26e5 |

Formulas (count.py:68-110): classes = sum_t (|V(t)| + |S(t)|), |V(t)| <= |P(t)| + sum_{o in prod(t)} |T_o^split(t)|,
|S(t)| <= min(stream tilings of t's own axes with relaxed rotation atoms, sum_{o reads t} |T_o|); supply nodes <=
3 sum_t |S(t)| |V(t)|; shared <= sum_t sum_{prod} |T_o|; leaves = sum_w |P(w)| + |inputs|.  The supply term dominates:
it is quadratic per tensor (need classes x value classes).  Examples: X0 has |P| = 658 placements and |S| <=
1,033,624 stream classes; the gate weight 351 / 522,707.  IR-0 anchor (C4 flat 32K): 558 kappas per round, 4,387
candidates, 5,182 transfers, 17,588 variables, 84,370 constraints, build + solve 117.2 s.  E's no-time bound allows
up to 7.81e5 supply objects (151x IR-0's flat transfers; the toy of section 7.3 realizes about 30 % of its bound); at the
full bounds op nodes are 10^4.5 x IR-0's candidates and supply nodes up to 10^10.7 x its transfers.  No pricing was
run (no timing claims).

## 7. Solver complexity

### 7.1 Extraction ILP (egraph.py:113-153)

Binary x_n per node.  Rows: every root class has exactly one chosen node; x_n <= sum_{m in c} x_m for every child class
c of n; one op node per op (sum_T x <= 1); one producer per class with alternatives (G').  Objective sum_n c_n x_n.
Linear, no big-M, no mod: rotations and shifts are inside op nodes (their visit order is a property of the node, not a
constraint).  Acyclic by construction (supply nodes read only value classes, op nodes read only need classes), so no
ordering variables (Tensat's cycle constraints are not needed).  Sizes: vars = nodes, rows = sum_n |children(n)| +
|ops| + |classes with alternatives| + |roots| (table in section 6).

### 7.2 Timeline: the cost is not additive over nodes

sum_n c_n x_n adds work and traffic over devices and time: it cannot see overlap (a rotation hidden under the loop's
compute, a fetch issued during the previous op's loop, a shared loop's pipelining) nor which device is critical.
- Per-device load z >= sum_n c_{n,d} x_n (W rows, linear) bounds the makespan from below only.
- A critical path needs start times: s_n >= s_m + c_m - M (2 - x_n - x_m) for every node n and every node m of each
  child class (rows = sum_n sum_c |c|, i.e. supply-class sizes times more rows, each with a big-M), plus disjunctive
  pairs for nodes sharing a device or a link (O(N_d^2) binaries).
- IR-0's alternative, a fixed segment timeline (t_s >= comp, comm rows over intervals of <= 4 segments), needs an
  assignment y_{n,s} of every chosen node to segments: N x S variables (C4 no-time bound: 7.95e5 x S).
- What stays local: a loop node's internal overlap (its own rotation under its compute) is priced with the node.
Consequence: the e-graph's advantages (sharing, a pure set-cover extraction) do not survive a makespan objective; the
extraction becomes a scheduling MILP over the e-graph, and the shared-loop decision (stream classes) is exactly the
kind of cross-node overlap an additive cost misprices (Domino and async TP win only through overlap).

Decomposability: with an additive cost the extraction decomposes over the tensor DAG (each supply node couples one
producer and one reader class); the layer's fan-out (residual stream, norm input read twice, Q / K / V from one
normalized input) keeps the coupling local.  With a timeline it does not decompose.  Clustering: identical layers would
share class keys up to renaming; one layer has nothing to cluster (as IR-0).

### 7.3 Toy-size Gurobi solve (encoding validation only)

C3 small, toy bounds (no time, no local), flat: 1,651 classes (922 value, 729 need), 37,211 nodes (1,074 op, 33,829
fetch, 2,218 hold, 90 leaf), ILP 37,211 binaries / 37,762 rows; Gurobi 13.0.3 returned an optimal solution (status 2;
not timed as a result); the extracted term lowered to a plan with check ok (error 2.4e-16), family None (section 5,
item 4).  The e-graph is the same on 2x4 and 4x2 (3 atoms each) and so is the extracted atom assignment (the proxy
cost has no link topology): on 2x4 it reads as the sequence over a x the MLP inner axis over b, all-gather and
reduce-scatter over b; check ok on every mesh.  Count bounds for this toy: op nodes 1,074 (exact match), classes <=
1,815, nodes <= 125,600 (results/toy_C3_mesh{0,1,2}.log: `python -P proto/ir_study/ir_e/egraph.py C3 <mesh index>`;
results/count_small.log).

## 8. Executability

Needed by the plans of this IR, against the current runtime (autokernel/runtime):
- Shared time loops across ops (stream classes: Domino, domino-layer, async TP's column group, any reader of a
  producer's stream): missing.  Serial ops "run one at a time on the compute stream and every run is fenced at both
  ends" (runtime/serial_exec.py:22-24); issue order is by segment (runtime/interp.py:10-11).
- Two time levels per op (Mercury on 2x4): missing (one mesh-level serial loop per op, mesh/ir.py:762).
- Communicators over atom sub-groups (Mercury's key-half pairs, flat-mesh USP, the toy's 2-D split on the flat mesh):
  NCCL groups over sub-runs of a dim; IR-0 forbids a dim mapped twice (mesh/ir.py:717); 2-D paths exist but are not
  exercised (ir_0 NOTES section 6).
- In-loop partial passing: chain collect (Mercury, collective matmul) and per-step reduce to owners (pass-Q, USP-pass-Q,
  async TP's chunked reduce-scatter): partly present as IR-0's merge sites (owner_acc, carry; search/space.py:17) for
  one loop per op; the chain (forward the folded state) is new.
- Strided blocks (local parts) and zigzag blocks: per-step library calls on strided views; zigzag exists in IR-0.
- Carried kernels with a contraction (the ring's `carried` knob: one launch per device holding the online-softmax state
  across steps): generated kernels with a contraction, excluded in IR-0 (search/space.py:10 MAX_WINDOW_DOTS = 0).
  Every other program here uses one library call per block and step plus separate folds.
- Cross-op kernel groups (fusion with a contraction or a move inside) are not prototyped in IR E (the node set has no
  group node; the signature ignores kernels, so catalog coverage does not depend on it).

## 9. What IR E cannot express (and the rule)

- Non-uniform partitions (blocks of different sizes per device, load-balanced causal splits other than zigzag): a
  chain cuts an axis in equal power-of-two blocks (Tiling.ranges).
- Trimming of partially masked blocks when the key axis is split (only fully masked blocks are skipped; the key prefix
  clip applies only to a whole key axis, tile.py:132).
- Visit orders other than (coord - tau) mod n and tau (e.g. +tau for n > 2): bound of the `t` part.
- Shared loops with different chunkings (op A in 2 chunks feeding op B in 4): a shared stream requires equal per-step
  tables (tile.py:246-249).
- Multi-hop redistributions (a fetch reads a produced value only) and recomputing one op in two layouts (one op node per
  op in the ILP): design choices that keep the e-graph acyclic and the term a single program.
- Cross-node overlap and issue order: steps are derived (ASAP) by the lowering, not part of the term (section 7.2).
- The signature cannot tell an all-gather x ring hybrid from a ring, and matching the catalog's signatures required two
  lowering conventions (devices served in rank order; collects interleaved per step): family exactness depends on
  the lowering, not on the IR alone.

## 10. Row of the big table

| column | IR E |
|---|---|
| core form | e-graph: class = distributed value (tensor class x per-device, per-step placement); nodes = op tilings over mesh atoms and <= 2 time levels (split / loop / rotate / local / zigzag), collect (local / reduce / chain), supply (hold / fetch / rotate / shared stream), leaves; G' = Case.alternatives; extraction ILP |
| catalog coverage (k/N) | C2 11/11, 13/13, 13/13; C3 5/5 x 3; C4 56/56, 66/66, 66/66 (flat, 2x4, 4x2; both USP orientations; knobs keep the family) -- test_programs |
| Mercury control | representable (signature key = the control's on C2 / C4 x 3 meshes) and in the generated space (test); an extraction would need the 1-level no-local e-graph on flat / 4x2 (C2 <= 1.6e8 nodes, ~10^4 x IR-0's MILP) and the full one on 2x4 (<= 1.9e14): not reachable by a practical search at the shared bounds |
| uncatalogued reachable | <= 10^106 (C4 flat) / 10^152 (2-D) signatures; written + checked: collective-matmul async TP, USP-pass-Q, flat-mesh USP, ILP-found 2-D TP x SP on the flat mesh with a fused-norm G'; family + rewrite: Ulysses on the rotary-split attention |
| log10 space size (plans <=; signatures <= flat / 2x4 / 4x2) | C2 316; 75 / 107 / 107. C3 160; 31 / 45 / 45. C4 476; 106 / 152 / 152 (same plan bound on every mesh: 3 atoms each) |
| objects to price | C4: 1.37e8 op nodes + 9.5e10 collect + <= 2.4e14 supply (full); 4,425 + 4,965 + <= 7.8e5 (no time, no local) vs IR-0 4,387 candidates + 5,182 transfers (flat 32K) |
| solver vars / constraints | vars = nodes, rows = sum children + |ops| + |alt classes| + roots: C4 <= 2.4e14 / 2.4e14 (full), <= 7.95e5 / 7.99e5 (no time, no local); toy C3 37,211 / 37,762 solved (Gurobi, optimal) vs IR-0 17,588 / 84,370 |
| nonlinearity / decomposability / clustering | additive extraction: linear, no big-M, no mod, acyclic; a makespan needs big-M start times or a segment assignment (N x S); decomposes over the tensor DAG only with additive cost; no clustering on one layer |
| plans needing generated kernels with contraction / carried state | carried ring only (knob); all others: one library call per block and step + folds |
| runtime gaps | cross-op time loops, 2 levels per op, atom sub-group communicators, chain collect, strided block calls, contraction kernels with carried state |
| prototype LOC | 1,124 lines (838 code) + programs.py 263 (evaluation) + tests 238 |
| unit tests | 79 / 79 passed (test_programs 63, test_rules 14, test_egraph 2) |
| main risks | the space explodes (op nodes 10^4.5x IR-0's, supply nodes quadratic per tensor: the full-bound e-graph cannot be built or priced); the objective that matters (makespan with overlap) is not additive, so extraction loses its structure; signature-level family matching depends on lowering conventions |

## 11. egraph-v2 co-work (phase 3, 2026-12-07)

Worktree AutoKernel/egraph-v2, branch prototype/egraph-v2 (HEAD 3db47ae), brief `proto/ir_study/BRIEF_phase3.md`.
`common/` and `autokernel/` imported only.  Python on pro6000 only: remote copy `~/aksolve/egraph-v2/ir_e/source`
(rsync of the worktree without .git), README section 5 env line, <= 8 threads.  Raw logs, JSON and the probe outputs:
pro6000 `~/aksolve/egraph-v2/ir_e/results/` (probe scripts in `~/aksolve/egraph-v2/ir_e/probes/`), copied to
`results/v2/` here.  Changes in this directory (diff against HEAD's copies): tile.py +36 / -17, rules.py +47 / -18,
count.py +59 / -29, programs.py +162 / -67, test_rules.py (one test adapted, one helper factored out), test_egraph_v2.py
new (169 lines), this section.

### 11.1 Task 0: the phase-1 tests on the new tree

First rerun, unchanged code (`task0_rerun.log`, 141 s, `-n 8`): **4 failed, 75 passed**.
- `test_rewrite_is_a_family_plus_g_prime` x 3 meshes: the program took "the other einsum / attention producer of a
  class" as G'; the new e-graph keeps no such alternative on C2 (C2's only alternatives are the QKV packing members:
  a restrict and two point reads, `probe_spmd.log`), so G' = G and the plan was `ulysses`.  Adapted: G' through the
  packed QKV einsum (`catalog.through`), the new e-graph's only rewrite of the Llama attention block (programs.py:283).
- `test_spmd_subspace_is_ir0s_map_count`: 215 != 261.  261 was IR-0's map count on the old e-graph's C4 (64 ops); the
  new C4 has 53.  IR-0's own enumerator (`autokernel.mesh.candidates.tilings`, no serial loops) on the same graph gives
  215, equal op by op to IR E's SPMD sub-space (`probe_spmd.log`).  Adapted: the test now compares with IR-0's
  enumerator live, op by op (test_rules.py).
Resident-choice G' (the brief's known A / D failure): IR E's `program` made leaves only for parameters read by name,
so a class G' takes as a resident parameter had no node (KeyError in `provide` before the Builder is reached), and
`Term.choice` dropped a resident choice on a single-producer class.  Fixed: such a class gets a leaf (default
placement: the union of its readers' blocks; `Node.arg` = the parameter, which the lowering places, tile.py:240, :359)
and the choice is kept (tile.py:296).  Tested on common/test_mla.py's resident cases (C3 sp / tpsp, C7 tp|tp /
dpattn|dp x 3 meshes, `test_resident_choice_is_lowered`).
Two further changes the MLA programs needed (C2-C4 plans unchanged: the phase-1 tests pass, below):
- programs.py takes model axes and GEMM kinds from `catalog.roles(case, choice)` (R.model) instead of its own rule
  "every non-inner axis but sequence / key / hidden" (on MLA that rule also took the q-lora and latent ranks, which a
  norm reduces), the K / V inputs by view (the decode cache holds the key axis natively), and runs a family under a G'.
- Lowering of an untimed fetch node: one collective for all devices (Builder.fetch, the catalog's `spmd`) instead of
  devices served one by one in rank order; the rank-order convention stays inside time loops (Domino, section 1.3).
  Without it the decode TP families lowered the o_proj / down_proj partial as a reduce to device 0 plus copies, whose
  signature has an extra all-gather next to the catalog's all-reduce: C7 6 of 8 families per mesh had no family
  (`smoke_families_C7.log`; `probes/sigdiff.py C7 0 tp|tp`, terminal output not kept: `moves only IR E:
  [(E_000075..., all-gather, u), (E_000096..., all-gather, u)]`, ops and shared loops identical).
After the changes the three phase-1 files pass: **79 / 79** (`test_phase1.log`, 147 s, `-n 4`).

### 11.2 Task 1: the four execution forms

| form | IR E | program (programs.py) | evidence (test_egraph_v2.py, small instance, 3 meshes) |
|---|---|---|---|
| (a) absorbed MLA attention: two score parts, k = v = latent, K / V without heads, latent never split inside | **as is** | the absorbed families as family terms under G' = `through(absorbed)`: tpsp / agkv / ring[absorb] (C5, C6), tp / dpattn[absorb] (C7) | `test_mla_families_as_programs` (each its own family, check ok, error <= 1.7e-14); `test_form_a_latent_never_split_inside_the_attention` |
| (b) packed projection, direct-sum output axis split component by component | **with extension S** | `packed_term`: tpsp[absorb] (C5) / tp[absorb]\|tp (C7) with G' through the packed q_a (+) kv_a (+) k_pe einsum, the packed weight resident, the einsum split over `_pk` on all atoms, its members and everything up to the first op with a model axis whole (column-parallel latent projections, members all-gathered) | `test_form_b_packed_projection_split_by_component`: check ok; every device holds 1/8 of each component of the packed weight; the packed op node is outside the generated space and inside it with rule S |
| (c) derived residents (W_UQ W_UK, W_UV W_O) | **as is** (after the task-0 resident fix) | `resident_product_term`: both weight products taken as resident parameters, read by their reader alternatives (q_a' W_UQK, O_lat W_UVO), placed in head blocks under TP | `test_form_c_derived_residents`: check ok, both residents in Plan.inputs, no Compute makes them |
| (d) key-axis partials of a multi-part score attention | **as is** | ring[absorb] (latent and k_pe rotate, partials folded on the device: collect local), pass-Q (collect reduce: moved to the query block's owner), Mercury (collect chain: passed to the partner), C7 `splitkv_term` (the cache split over all atoms, partials reduced into the readers by a fetch), C7 Mercury (batch chunks shifted along the key-half atom, chain) | `test_form_d_key_partials_of_the_multipart_attention`: check ok, partials merged (and moved where the form moves them) |

(a) needs nothing new: an op node is a tiling of the attention's iteration axes, and a K / V input without the head
axis is projected by the region (builders.project), so a head-split attention needs the whole latent on every device
(broadcast over heads) and a key-split one needs a key block of it.  The axes the absorbed attention's K / V carry
besides the key and token axes are the e-graph's INNER copies (`_att_kv_a_layernorm_weight0`, `_att_r`, and the rope
part `cat21`, NOTES_egraph_v2.md 2.6), and `rules.candidates` (rules.py:32-33) never splits an INNER axis: no op node
of the space splits the latent inside the attention.  k = v: the latent class is read at two slots and needs one
supply node (`dict.fromkeys(op.inputs)`), as check reads it once.

(b) is not in the space as is, for two reasons:
- `rules.candidates` (rules.py:32-33) drops INNER axes, and every direct-sum axis is INNER by construction
  (autokernel/mesh/ir.py:405-409: `Graph.axis(..., sum_of=...)` adds INNER);
- a part cuts an axis into equal contiguous blocks (phase-1 `Tiling.ranges`): 200 / 8 = 25 elements per device
  straddle the components 128 | 64 | 8 (full size 2112 / 8 = 264 against 1536 | 512 | 64), so no chain gives every
  device 1/8 of each component.
Extension S (the primitive): a part on a direct-sum axis cuts every component (block i of n of the axis = the union
over components c of offset(c) + block i of n of c: `tile._block`, tile.py:128, 11 lines, inert unless a chain is on
a direct-sum axis), and **rule S** for the generator: a direct-sum axis of an op's output that the op does not
contract and whose components all have >= MIN_AXIS elements is a candidate, with the binary budget of its smallest
component, min_c v2(|c|) (`rules.sum_axes`, rules.py:41-61; tensor placements likewise, `tensor_axes(rule_s=True)`).
Rule S is counted, not generated (`rule_s=True` only in count.py, the grammar check and the enumeration test).  It is
a graph rule, not a packing rule: on the cases it also admits the RoPE halves (Llama's q / k head_dim 64 (+) 64, MLA's
k_pe 32 (+) 32), MLA's nope (+) v of kv_b_proj (128 (+) 128) and nope (+) rope of q (128 (+) 64).  check cannot
evaluate a region that cuts an axis a Concat / Restrict addresses by offset (NOTES_check.md, limitation 3), so of
these only the packed einsum's split (no offset node in its expression) was lowered; the member restrictions are
computed whole.
Growth, by the formula of section 4.1 with X_o^S = X_o + S_o (S_o = rule-S axes of o, budget beta = min_c v2(|c|),
z = 0) and, for tensors, P^S(t) over leaf axes + their rule-S axes (count.py `egraph+S`, full size,
`count_v2_full.json` `ops_S`, `probe_rule_s.log`):

| case | ops with a rule-S axis | their op nodes (full bounds) | e.g. | case op nodes | log10 plans <= | log10 sigs <= flat / 2-D |
|---|---|---|---|---|---|---|
| C2, C4 | 14 of 34 / 14 of 53 (q / k head_dim) | 2.42e7 -> 1.85e8 | q_proj 11,263,450 -> 58,717,161 | C4 1.09e8 -> 2.70e8 | C4 397.4 -> 416.7 | C4 85.9 -> 94.4 / 123.0 -> 133.3 |
| C3 | 0 | - | - | unchanged | unchanged | unchanged |
| C5 (C6 the same ops) | 16 of 74 | 1.37e7 -> 1.17e8 | packed einsum 618,146 -> 7,951,398; packed concat 4,348 -> 279,360; kv_b_proj 8,153,347 -> 47,196,832 | 2.69e8 -> 3.72e8 | 554.6 -> 580.0 | 104.4 -> 116.1 / 150.3 -> 166.1 |
| C7 | 17 of 100 | 1.84e7 -> 9.98e7 | packed einsum 88,043 -> 1,965,486 | 2.05e8 -> 2.86e8 | 668.1 -> 701.7 | 151.5 -> 163.7 / 216.7 -> 232.9 |

Restricting rule S to the packed axes only (components of different weights) would need to recognize which concat a
direct sum came from (sibling packing vs RoPE): pattern matching, so not proposed.

(c) and (d) need nothing new beyond the task-0 fix: a derived resident is a leaf of its class at a placement (the same
node kind as a weight), and key-axis partials are the attention op node's partial outputs, collected locally, reduced
to a placement or chained, and folded by the online-softmax contract check derives for multi-part scores.

### 11.3 Task 2: MLA catalog coverage

Every family of `catalog.families` written as an IR-E program (`family_term`), lowered, passing check (V1-V4, error
<= 1e-9 under numerics v2; observed <= 1.7e-14) and classified as its own family (`test_mla_families_as_programs`):

| case | flat 8 | 2x4 | 4x2 | families |
|---|---|---|---|---|
| C5 | 8 / 8 | 8 / 8 | 8 / 8 | tpsp, ulysses, agkv, ring, aglatent; tpsp / agkv / ring[absorb] |
| C6 | 40 / 40 | 40 / 40 | 40 / 40 | the 8 above x sp, fsdp, tpsp, asynctp, domino |
| C7 | 8 / 8 | 8 / 8 | 8 / 8 | {tp, dpattn} x {tp, dp}, naive and absorbed |

No failure on the final code.  Before the fetch-lowering change (11.1) C7 had 2 / 8 per mesh (only the `dpattn|dp`
pair matched; the other six passed check with family None).  aglatent needed its own reading of the per-head K / V
ops (`_kv_side`, catalog's definition) computed whole; everything else is the Llama programs under the MLA roles.

Mercury analogue (`test_mercury_on_the_absorbed_form`): IR E's Mercury program (4 head blocks x 2 key halves, the
query chunks shifted along the pair atom, partials chained to the partner) under G' = `through(absorbed)` on C5 / C6 x
3 meshes: check ok (error 1.4e-14), family None, and **signature key equal to the catalog's control**
`generate(case, mesh, MERCURY_HYBRID, choice=through(case, absorbed(case)))`; the naive form likewise.  On the
absorbed form the head level no longer splits K / V (no head axis): every head block needs the latent's key half, as
the catalog's reading (NOTES_catalog.md 8.3) says.  On C7 IR E's program (batch chunks shifted, the cache's key halves
over the pair atom, chain collect: flash-decoding with partial passing) passes check on 3 meshes (`test_form_d`); the
catalog's control generator fails there (`smoke_forms.log`: `ValueError: N_3d29... on 0 at 28: Kc_0 Box(b (4, 8), k
(0, 4)) not present`): `_att_mercury` cuts the key axis by `c.S`, the token axis's size (common/catalog.py:375), which
on the decode step is the batch (8), not the cache (64); proposed fix in common: `block(kv0, 2,
g.axes[R.key].size)` there and in its query prefetch (catalog.py:379), and fetch each step's K / V in the loop.

### 11.4 Task 3: space and complexity

Formulas: sections 4.1-4.2 and 6-7 unchanged, plus the new e-graph's G' (count.py):
- resident alternatives: Res = classes made by the case's ops that have a resident parameter (packed weights, the
  restricted W_UQ / W_UK / W_UV, the weight products); each adds |P(c)| leaf nodes and makes its producers optional:
  leaves = sum_w |P(w)| + |inputs| + sum_{c in Res} |P(c)|; log10 N_plans <= ... + sum_{c in Res} log10 |P(c)|;
- G' rows: |Alt| = classes with two or more producers or a resident (one producer row each);
- spec = the case restricted to the ops the specification computes (G' = G), egraph = every alternative.

Substitution, full size (S = 32768 prefill, batch 8 x cache 8192 decode), flat mesh where mesh-independent
(`count_v2_full.md`, `count_v2_full.json`; small instance `count_v2_small.md`):

| case | G' | ops / alt classes / Res | op nodes | collect | supply <= | vars <= | rows <= | log10 plans <= | log10 sigs <= flat / 2-D |
|---|---|---|---|---|---|---|---|---|---|
| C4 phase 1 (old e-graph) | egraph | 64 / 13 / - | 1.37e8 | 9.47e10 | 2.40e14 | 2.40e14 | 2.40e14 | 476.2 | 106.2 / 151.7 |
| C2 | spec / egraph | 29 / 0 / 0 -> 34 / 4 / 1 | 6.43e7 -> 6.90e7 | 4.70e10 -> 4.83e10 | 1.20e14 -> 1.23e14 | same as supply | same | 215.0 -> 251.0 | 49.8 -> 57.8 / 70.8 -> 82.5 |
| C3 | spec / egraph | 15 -> 19 / 3 / 1 | 3.02e7 -> 3.99e7 | 1.18e10 -> 1.57e10 | 3.30e13 -> 5.14e13 | | | 114.4 -> 146.4 | 21.4 -> 28.0 / 31.1 -> 40.6 |
| C4 | spec / egraph | 44 -> 53 / 7 / 2 | 9.45e7 -> 1.09e8 | 5.88e10 -> 6.40e10 | 1.53e14 -> 1.75e14 | | | 329.4 -> 397.4 | 71.2 -> 85.9 / 101.9 -> 123.0 |
| C5 | spec / egraph | 55 -> 74 / 15 / 6 | 7.69e7 -> 2.69e8 | 3.52e10 -> 1.97e11 | 1.05e14 -> 1.29e15 | | | 377.1 -> 554.6 | 70.8 -> 104.4 / 103.5 -> 150.3 |
| C6 | spec / egraph | 70 -> 93 / 18 / 7 | 1.07e8 -> 3.09e8 | 4.70e10 -> 2.13e11 | 1.38e14 -> 1.34e15 | | | 491.5 -> 701.0 | 92.3 -> 132.4 / 134.6 -> 190.9 |
| C7 | spec / egraph | 72 -> 100 / 20 / 7 | 4.38e7 -> 2.05e8 | 1.32e10 -> 1.40e11 | 8.92e13 -> 7.14e14 | | | 424.9 -> 668.1 | 98.5 -> 151.5 / 142.9 -> 216.7 |

(vars = nodes and rows are within 1 % of the supply bound at the full bounds: the quadratic supply term dominates, as
in phase 1.)  The toy bound (no time level, no local part), the one an extraction could be built at:

| case | spec: op nodes / vars <= / rows <= | egraph | egraph + S |
|---|---|---|---|
| C4 | 2,993 / 629,184 / 631,270 | 3,479 / 662,946 / 665,277 | 4,477 / 1.32e6 / 1.32e6 |
| C5 | 2,419 / 314,980 / 316,387 | 4,026 / 511,967 / 516,396 | 4,780 / 793,352 / 798,393 |
| C6 | 3,181 / 420,801 / 422,621 | 5,008 / 634,600 / 639,550 | 5,762 / 915,985 / 921,547 |
| C7 | 2,125 / 237,671 / 238,922 | 3,830 / 433,575 / 437,272 | 4,429 / 616,488 / 620,709 |

IR-0 anchor (Llama C4 flat 32K): 17,588 variables, 84,370 constraints.  The C5-C7 toy bounds are 25-36x its
variables, like C4's (38x).

Effect of the larger G' (egraph against spec).  On Llama it is small (C4: op nodes x1.15, log10 plans +68): the
packings add 9 ops on the existing axes.  On MLA it dominates the case: op nodes x3.5 (C5), x2.9 (C6), x4.7 (C7);
supply x12 / x10 / x8; log10 plans +178 / +210 / +243; log10 signatures +34 / +40 / +53 (flat).  Where it comes
from:
- the new e-graph's alternatives move the latent rank (kv_lora, 512 at full size) out of the attention, where it is an
  INNER copy, into einsums where it is a free, non-inner axis: the readers of the weight products, O_lat W_UVO over
  (heads, s, latent, e) and q_a' W_UQK over (s, q_lora, heads, latent), have 4 candidate axes and 47,324,966 /
  47,324,866 op nodes each, 3x the attention (15,704,098; C5 full); in C7 the whole-key absorption W_UQK Kc over
  (heads, r, q_lora, b, k) has 5 and 68,041,856 (`probe_big.log`) -- the tree NOTES_egraph_v2.md section 8.1 flags as
  kept only by its cut bytes;
- each new intermediate tensor (q~ and O_lat over (s, heads, latent), the packed output, the weight products: 9 new
  tensors in C5) brings its placements and stream classes, and the supply nodes are quadratic per tensor (section 6);
- 6-7 resident classes add leaf alternatives (C5 leaves 1,934 -> 5,643).
IR E prices nothing per G' choice: an alternative is just more op nodes and classes in the same extraction ILP (one G'
row per class with alternatives), so the cost of the larger G' is exactly these counts, linear in the alternatives'
op nodes and quadratic in their new tensors' classes.

### 11.5 How IR E's distribution e-graph composes with the algebraic e-graph: two layers, one ILP

IR E already is the product of two layers: an e-class of IR E is (algebraic class of `Case.g`, per-device and per-step
placement), and its op nodes are (algebraic e-node, tiling).  The new e-graph is layer 1 (saturation, contraction
trees, eps-Pareto pruning, packing, direct-sum split -- all on values, independent of placement); IR E's distribution
e-graph is layer 2, built over layer 1's extracted graph without re-running its rules; one extraction ILP covers both
(the G' row "one producer per algebraic class" plus IR E's rows).  Why not one saturated e-graph:
- the algebraic rewrites commute with distribution: none of them needs a placement to apply, so saturating them
  inside the distributed e-graph would produce the same product, once per placement of every class (each layer-1
  rewrite re-applied up to |V(t)| + |S(t)| times per class: X0 has 658 placements and <= 1,033,624 stream classes at
  full size, section 6);
- sharing survives the product: two producers of one class share all its value / need classes and all supply nodes
  of its readers; only new intermediate tensors add classes (C5: 9 tensors, 11.4);
- the layers touch at three points, each handled by data, not by a cross-layer rewrite: the packed direct sum (layer
  1's `sum_of` read by rule S's tilings), a derived resident (a layer-1 static class whose initial placement is a
  layer-2 leaf), and the absorbed attention's INNER latent copy (layer 1's naming decides what layer 2 may split).
The cost of two layers: layer 1's pruning is placement-blind.  Its features (FLOPs, bytes, launches, cut bytes) stand
in for communication with one scalar, so a tree it prunes can be the best under some placement, and a tree it keeps
for its cut bytes can be useless (the decode's whole-key absorption: the largest op-node count of C7).  Pruning
inside one e-graph would need per-placement features, i.e. layer 2's op nodes priced before pruning (up to
47,324,966 per alternative op in C5, 68,041,856 in C7): more expensive than what it prunes.  So: two layers, layer-1
pruning before layer-2 expansion, and the pruning list (NOTES_egraph_v2.md section 6) is the place to audit what
layer 2 never sees.

### 11.6 Blockers in common/ (not edited; proposed fixes)

- `catalog._att_mercury` on the decode step (11.3): the key axis cut by the token axis's size; fix as stated there.
- check cannot evaluate a region that cuts a Concat / Restrict offset axis (NOTES_check.md limitation 3): rule S's
  splits of the RoPE halves and of the member restrictions are representable in IR E but not checkable; fix: evaluate
  a Restrict / Concat over the intersection of the region with each part (offset arithmetic in `_unevaluable`'s
  callers).  Not needed for the programs above.

### 11.7 Tests, commands, files

```
rsync -a --delete --exclude .git --exclude __pycache__ <worktree>/ "pro6000:aksolve/egraph-v2/ir_e/source/"
# pro6000, in ~/aksolve/egraph-v2/ir_e/source, README section 5 env line:
python -P -m pytest -n 8 -v -p no:cacheprovider -rs proto/ir_study/ir_e/test_programs.py \
  proto/ir_study/ir_e/test_rules.py proto/ir_study/ir_e/test_egraph.py proto/ir_study/ir_e/test_egraph_v2.py
python -P proto/ir_study/ir_e/count.py full results/count_v2_full.json C2 C3 C4 C5 C6 C7     # 75 s; small 52 s
```

Result on the final code (`test_final.log`, `-n 8`, 153 s): **145 passed** -- test_egraph_v2 66 (families 9, Mercury
6, form a 2, form b 6, form c 6, form d 15, in-space 9, rule-S enumeration 1, resident lowering 12), test_programs 63,
test_rules 14, test_egraph 2.  Phase-1 numbers of sections 3-7 are for the old e-graph and are not recomputed except
where 11.4 says so (the C2-C4 rows there are the new e-graph's).

Prototype (tile.py, rules.py, egraph.py, count.py): 1,203 lines, 888 code lines (phase 1: 1,124 / 838); programs.py
358 / 260 (evaluation); tests 415 lines (test_egraph_v2.py 169).

Files in `results/v2/` (from pro6000 `~/aksolve/egraph-v2/ir_e/results/`): `task0_rerun.log` (first rerun),
`test_phase1.log`, `test_final.log`, `smoke_forms.log` and `smoke_families_C{5,6,7}.log` (development runs, before the
fetch-lowering change), `probe_cases.log` (C5 / C7 ops, axes, alternatives), `probe_spmd.log`, `probe_rule_s.log`,
`probe_big.log`, `count_v2_{small,full}.{json,log,md}`.

