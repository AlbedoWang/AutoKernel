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
bug).  Fetch node: per step, devices served in rank order (tile.py:359): a later device copies values an earlier one
already folded, so a fetch of partials to replicated needs is a reduce to the first device plus a broadcast; this is
what the catalog's Domino does (its `compute` fetches per device), and it is what the signature reads as an
all-reduce (an all-devices direct reduction of one chunk is read as `reduce`: found while matching Domino).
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
