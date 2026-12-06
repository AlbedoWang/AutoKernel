# IR A: scheduling language (loop nests + compute_at) -- design and report

Agent IR-A, 2026-12-06.  Worktree AutoKernel/ir-study, branch prototype/ir-study, common layer frozen at fef7871;
this work adds only `proto/ir_study/ir_a/` (git diff of `common/` and `autokernel/` empty).  Runs: pro6000 CPU, README
§5 environment, source rsync at `~/aksolve/ir-study-20261206/ir_a/source`, logs `~/aksolve/ir-study-20261206/ir_a/logs`,
results `~/aksolve/ir-study-20261206/ir_a/results` (all paths below on pro6000 unless they start with
`proto/`).  No full problem build, no search, nothing priced; one toy Gurobi solve validates an encoding (§6.4).

## 1. The representation

### 1.1 Syntax (`ir.py`)

A program is
- per op o that G' computes, a **schedule** `Sched(split, mesh, time, shift)`:
  - `split(axis, f0, f1, ...)`: sub-axes `(axis, 0) .. (axis, k)`, major first, extents f0, f1, ..., and the remainder
    `|axis| / prod f`; the remainder is always a kernel loop;
  - `distribute(sub-axes..., dim)` (`mesh`): the sub-axes joined onto mesh dim u, major first, product of extents = |u|
    (several sub-axes of different axes may share a dim: Mercury's H01 x KV0); a dim with none: replicated along it;
  - `time`: the sub-axes bound to the nest's time levels 1 and 2 (at most 2);
  - `shift(x, y)`: time sub-axis x visits `(t + coordinate of mesh sub-axis y) mod extent(x)` (Mercury's Shift,
    Cannon's skew);
  - every other sub-axis is a kernel loop (inside one Compute);
- `at`: `compute_at(op, anchor)`: op's time loops are its anchor's -- the ops with one anchor form one **nest**
  (fused loops; the op's depth = its number of time levels, its levels must have the nest's trip counts);
- `read[(op, tensor)] = level`: DISTAL's `communicate(tensor, loop)`: the loop level at which an input moves (0 before
  the nest's loops, k inside level k; default: the op's depth, i.e. every iteration);
- `write[(op, tensor)] = (level, "home" | "next")`: when a partial output moves: after each iteration of `level`, to
  its first reader's layout (`home`) or to the device that computes the same output box in the next iteration
  (`next`: partial rotation); default `(0, home)`: left to the reader;
- `weights[w] = None | axis`: resident where its readers use it, or block-sharded over all devices along `axis`;
- `kernel[anchor] = "op" | "iter" | "nest"`: the kernel boundary at each op, around each iteration of a nest (fused
  ops), or around the whole nest (one launch per device carrying its state across steps; in-loop moves become
  `in_kernel`);
- `choice`: G' (one producer per e-graph class with alternatives; default `case.choice`).

### 1.2 Semantics

Index map.  For op o on device d at time iteration (t1, t2): a mesh sub-axis takes its digit of d's coordinate on its
dim (mixed radix over the dim's join), a time sub-axis takes t_l (+ the shift source's digit, mod its extent), a
kernel sub-axis ranges over all its values; the region on an axis is the set of indices whose mixed-radix digits match
(`ir.region`, `ir.intervals`).  A kernel sub-axis major to a bound one gives a cyclic layout (`USP`'s query rows
{b, 4+b}).  A causal op iterates the triangle: a region's keys are cut at its last query (`ir.region`, `clip`), a
region with no key left is skipped.

Program order.  Nests run in a topological order of the nest graph, separated by a barrier (`Builder.barrier`); inside
a nest, for each iteration of level 1, the members run in topological order, a depth-2 member over its level-2 loop.
Each Compute is placed as early as its inputs and the op's previous block allow (`Builder.compute`), so the members of
one nest pipeline at iteration granularity; separate nests never overlap.

Communication is derived, never written (`ir._Lowering`):
- read at level l: for each iteration prefix of length l, every device needs the axis-wise union of its regions'
  projections onto the tensor (`need`); a device lacking it receives it
  - inside a shifted loop: from the device that read it in the previous iteration (nearest first) -- a rotation;
    a shifted loop carries whole tiles (masked or not, `need(whole=True)`), so the ring never breaks;
  - else from the devices that created it (`Builder.gather`: all-gather, all-to-all and permutations are the same
    rule from different layouts), or, when only partials exist, by a reduction: once per distinct needed box, at its
    first needing device that holds no partial of it that it sent away, else at the first device holding a live
    partial; the result copied to the other needing devices (`pull`, `reduce`); each contribution is folded once
    (pieces of equal coverage on several devices are replicas of a replicated op: the local one, else the nearest);
- a reduction loop accumulates: after every Compute, a device folds the partial pieces it holds for that output box
  when two meet or one is complete under the mask (`fold`);
- write `(l, home)`: after each iteration of level l the partials written in it are cut to the first reader's boxes,
  moved there and folded (async-TP chunked reduce-scatter, pass-Q's owner accumulation); `(l, next)`: each partial
  moves to the device computing the same output box in the next iteration of level l (no wrap into the enclosing
  level) and is folded there after its compute (Mercury's partial passing, the collective-matmul reduce-scatter);
- plan.py's Move copies and its Merge folds every partial a device holds that contains the box: a device that sent a
  partial away never folds that box again (`sent_away`; the lowering picks merge sites accordingly and rejects a
  program that would need it).
- the outputs end in the I/O contract (`pull` of each case output).

Lowering = executing the program above with `common.builders.Builder` as the plan writer (Plan.inputs, held pieces,
steps).  A violated dependence (a read of data no iteration produced yet) raises `Illegal("dependence: ...")`.

### 1.3 Primitives and prior art

| primitive | DISTAL (PLDI'22) | Mercury CommIR (SOSP'25) | here |
|---|---|---|---|
| split | divide | Tile X, n | any factor in F, several per axis |
| distribute | distribute(onto machine dim) | Parallelize X, level | several sub-axes joined on one dim (Join) |
| time loop | (sequential loop) | the tiled loop | <= 2 levels per nest |
| shift | rotate | Shift X, Y | (t + coordinate) mod extent |
| communicate | communicate(T, loop) | Shard / Replicate of buffers | read level per (op, input); write level + home/next per partial output |
| compute_at | (no cross-op fusion) | (operator-local) | shared time loops across ops; kernel boundary per nest |

What is new relative to both: `compute_at` across ops at the mesh / time level (time shared by several ops and their
transfers), partial outputs with an explicit write rule (home / next), and the causal triangle as a clip of the
iteration domain.

### 1.4 Rules (`ir.validate`, `ir._Lowering`; each raises `Illegal` with the rule as prefix)

`split`: only iteration axes without the `inner` flag (addressed by offset / kept whole in a kernel: check.py cannot cut
them); factors >= 2 whose product divides the size.  `bind`: a sub-axis bound once; the remainder is never bound.
`distribute`: the joined extents fill the dim.  `time`: at most 2 levels.  `shift`: a time sub-axis by a mesh
sub-axis.  `compute_at`: a member's trip counts are the nest's; the nest graph is acyclic.  `communicate`: read level in
0..depth; a tensor made in the same nest is read at the reader's depth; write level in 0..depth, mode home | next.
`merge`: no device folds a box it sent a partial of away.  `dependence`: every read is produced earlier.  `program`:
every op G' computes has a schedule.  Tested in `test_programs.py::test_rules_reject`, `test_program_needs_every_op`.

### 1.5 Bounds of the generated space (`space.py`) and where they differ from the shared ones

- split factors F = {mesh dim sizes} | {2, 4} (shared bound); time-level trip counts from F (the shared "chunk / step
  counts {1, 2, 4}" plus the mesh sizes, because a ring's step count is its ring size: 8 on the flat mesh); 1 = no
  loop.
- a mesh dim takes a join of at most 2 sub-axes of distinct axes (Mercury needs 2; same-axis joins are a single factor
  or an interleaving the bound excludes); at most 2 time levels per nest (shared bound); at most one kernel gap per
  axis, factor in F; a time sub-axis shifted by at most one mesh sub-axis.
- G' = one producer per class with alternatives (shared); IR A adds no rewrites.
- nests counted as contiguous runs of the topological order (2^(n-1) groupings, runs of up to 8 ops as nest
  candidates, IR-0's window cap).
- the zigzag order is not in the space (no primitive, §2.5); a ring over 8 devices on a 2-D mesh is a 2-level torus
  rotation (split 2 x 4, one shifted level per dim), which the signature classifies as `ring`.

## 2. Expressiveness (unit tests)

### 2.1 Catalog coverage (`test_programs.py::test_catalog_families`)

Every catalog family of `common.catalog.families(case, mesh)` written as an IR-A program (`programs.family_program`),
lowered, `check` ok (V1-V4, error <= 1e-6) and `family` = its name; every op schedule `space.in_space` (reachable by the
generator) and its structural projection `space.op_signature` = the op's entry in the plan's signature.

| case | flat 8 | 2x4 | 4x2 |
|---|---|---|---|
| C2 | 11 / 11 | 13 / 13 (USP and fsdp+USP with either head dim: 15 plans) | 13 / 13 (15 plans) |
| C3 | 5 / 5 | 5 / 5 | 5 / 5 |
| C4 | 56 / 56 | 66 / 66 (76 plans) | 66 / 66 (76 plans) |

Evidence: `test_programs.py::test_catalog_families[C{2,3,4}-mesh{0..8}]` PASSED, pro6000
`~/aksolve/ir-study-20261206/ir_a/logs/test_ir_a.log`.  Development runs printed per-plan errors <= 3.6e-16 and
0.5-1.6 s per plan (C4 Mercury 6.6 s) in `logs/probe1_*.log`, `logs/probe2_*.log` (earlier code versions; the tests
are the evidence for the final code).  Knob: `ring` with `carried` (kernel = nest) keeps the family and reports a
multi-step kernel with a contraction (`test_carried_ring_knob`).

How the families are written (roles from `catalog.roles`, as the catalog's generators take them):
- `sp` / every op sequence-sharded: `split(s, |dims|...)`, sub-axis i on dim i (rank order = the I/O contract);
  `fsdp`: + `weights[w] = hidden`.
- `ulysses`: attention `split(heads, |dims|)` on the dims; `agkv`: attention sequence-sharded (keys clipped).
- `ring`: attention queries sequence-sharded, `split(keys, |dims|)` as time levels, level i shifted by the query
  sub-axis on dim i (flat: one level of 8; 2-D: a 2 x 4 torus); K / V read every iteration -> rotation.
- `passq`: keys distributed, queries as shifted time levels (Q rotates), `write(out) = (depth, home)`.
- `usp(h)`: heads on h, queries `split(s, 2, 4)` with the h-position sub-axis a kernel gap (rows {b, 4+b}), keys the
  same split with the r-position sub-axis a time level shifted by the queries' r sub-axis.
- `tpsp`: model axis (heads / MLP inner) on all dims, other ops sequence-sharded; `asynctp`: + the column projections
  in one nest (`compute_at`) with a 2-chunk sequence loop (their input all-gather per chunk), the row projection a
  2-chunk loop with `write = (1, home)` (chunked reduce-scatter); `domino`: TP without sequence sharding, every op of
  the block in one nest with a 2-chunk loop; `domino-layer`: the same over C4.
- C4 `A|M`: the two blocks' programs side by side (separate nests).

### 2.2 Mercury hybrid (`test_programs.py::test_mercury_hybrid`)

`programs._mercury`: 2x4 `split(heads, 2, 2)`, `split(keys, 2)`, `split(s, 2, 2)`; a: (heads, 0); b: join((heads, 1),
(keys, 0)); time levels (s, 0), (s, 1); shift (s, 0) by (heads, 1), (s, 1) by (keys, 0); Q / K / V read at level 0;
`write(out) = (2, next)`.  4x2: heads 4 on a, keys 2 on b, one shifted query level; flat: u = join((heads, 0),
(keys, 0)).  On C2 and C4 x three meshes: check ok, `family` None, and its signature key equals the signature of
`catalog.generate(case, mesh, MERCURY_HYBRID)` (the catalog's reading) exactly.  Reachable: every schedule is
`in_space` (asserted), the read / write choices are in the graph-level bounds.  IR-0 cannot write the 2x4 and flat
forms (two sub-axes on one dim: `unit dim mapped twice`; 2x4 also two serial loops: ir_0/NOTES.md §2.4).

### 2.3 Compositions outside the catalog

All lowered, `check` ok, `family` None, schedules `in_space` (`test_programs.py`); each test also asserts the
signature feature that makes it new.

| program (`programs.py`) | cases x meshes | what it is | signature feature asserted |
|---|---|---|---|
| `tpcp(h)` | C2, C4 x 2x4, 4x2, h = either dim | Megatron TP x CP: model axes on h, every op's sequence on the other dim r (norms on both: SP inside the TP group), attention a key ring over r | attention binds r: s, h: heads, loop keys shifted along r; moves over r: rotation only; over h: all-gather and reduce-scatter |
| `headpipe` | C2, C4 x 3 meshes | Ulysses whose attention and output projection share one 2-chunk loop over the minor head axis (q heads per KV head): Q's and the output's all-to-all per chunk, the projection accumulating over the loop | a shared loop holding the attention, the projection and an all-to-all |
| `collmm` | C3 x 3 meshes | collective-matmul TP: the column projections loop over sequence blocks shifted by their model-axis coordinate (input rotates), the row projection the same loop with `write = next` (partial sums rotate instead of a reduce-scatter) | rotation and partial-rotation moves |
| `fsdp_stream` | C3 x 3 meshes | FSDP whose five inner-axis ops share one 2-chunk loop over the MLP inner axis: weight chunks all-gathered per iteration, the down projection accumulating | a shared loop holding ops and a weight all-gather |
| `rewritten_sp` | C3 x 3 meshes | `sp` with G' = every class's other producer (merged gate / up GEMM through the concatenated weight, the norm's sum as an einsum) | no move, no loop, every op on s: `sp` plus a rewrite, not a new pattern (`family` None only because op names differ) |

`collmm` is the form NOTES_catalog.md §2 lists as "not generated" by the catalog; `tpcp` is the Megatron-LM TP + CP
layout (the catalog's 2-D hybrid is USP with all-to-alls).

### 2.4 What IR A expresses that IR-0 cannot

Time shared by several ops and their transfers (nests: Domino, the async-TP column group with its chunked all-gather,
headpipe); two time levels per op (Mercury, 2-D torus rings, 2-D pass-Q); several sub-axes joined on one mesh dim; a
time loop over an axis that is also distributed (a chunk of each block, collective matmul); cyclic layouts; partial
rotation as a write rule; contractions inside a multi-op or multi-step kernel (`kernel` iter / nest: representable,
no generator for them exists).  IR-0's references: ir_0/NOTES.md §4.2.

### 2.5 What IR A cannot express (the rule or missing primitive)

1. Zigzag (block i together with block 2n-1-i): split / distribute produce mixed-radix index maps only; a mirrored
   block needs a non-affine map (a `mirror` split mode would add it).  The catalog's zigzag is a knob with the same
   signature as block order, so no family is lost; plans differ (load balance of the causal ring).
2. Sharing loops of different trip counts (`compute_at` rule), or a member with its own private inner loop inside a
   shared loop that differs from the nest's level 2.
3. Overlap across nests: nests are sequential (barrier); an async transfer that starts during the previous op
   (IR-0's async depth 1..3, FSDP prefetch during the previous op) is only expressible by putting both ops into one
   nest (a loop-less nest runs all members' level-0 reads first).
4. Merge sites other than: local accumulation, the first reader (one site per box), the next iteration's device,
   the home layout per iteration.  Tree / hierarchical reductions and the collective implementation (ring vs direct)
   are not in the IR (derived as direct moves; the signature ignores the implementation).
5. Partials meeting in misaligned boxes (a reader box spanning partial pieces cut differently): rejected
   (`merge` / `dependence`), never lowered wrong.
6. Shift is `(t + c) mod n` only: no negative or offset shift; the collective-matmul reduce-scatter chain ends one
   device after the owner (one extra move).
7. Bounds, not rules: joins of 3 sub-axes (2 x 2 x 2 on 8), more than 2 time levels, more than one gap per axis.

## 3. Space size

### 3.1 One op: schedules N_o and signature classes sigma_o

Parameters: A_o = the op's splittable axes (no `inner` flag), sizes |a|; mesh dims u with sizes z_u; F = {z_u} | {2, 4}.
A **structure** fixes the slots and their axes: per dim a join j_u in J(z_u) = {()} | {(z_u)} if z_u in F |
{(f1, f2) in F^2 : f1 f2 = z_u}; a time tuple T in F^0 | F^1 | F^2; an axis per slot, the axes of one join distinct,
P_a = product of the factors on axis a dividing |a|.  Per structure, the orders of an axis's k_a slots (k_a!), its gap
(none, or one of k_a positions x g_a factors, g_a = #{x in F : x P_a divides |a|}) and a shift per time level (none or
one of the m = sum_u |j_u| mesh slots):

    N_o = sum_{j in prod_u J(z_u)} sum_T sum_{axes legal} prod_a k_a! (1 + k_a g_a) * (1 + m)^{|T|}      (space.count)

Worked example (a 1-axis op, |s| = 256, flat 8, F = {2, 4, 8}; the join (2, 4) needs two axes):
- no mesh slot: T = () 1; T = (n): 1!(1 + 3) = 4 each, 12; T = (n1, n2): 2!(1 + 2 g), g = 3 for the 8 pairs with
  n1 n2 <= 32 (14 each) and g = 2 for (8, 8) (10): 122.  Sum 135.
- s.0 = 8 on u (m = 1): T = (): 1(1 + 3) = 4; T = (n): (14 + 14 + 10) x 2 shifts = 76; T = (n1, n2): 3!(1 + 3 g) x 4
  shifts with g = 3, 2, 1, 0 for n1 n2 = 4, 8, 16, 32 (1, 2, 3, 2 pairs): (60 + 2*42 + 3*24 + 2*6) x 4 = 912.  Sum 992.
- N = 1,127 = the enumeration; sigma = 4: bind {} or {s}, each with or without an s loop (a shift of the s loop
  by s's own sub-axis on u is invisible to the signature: neighbours along u visit different sets).

    sigma_o = #{ (per dim the axes of j_u, {(a, dims of the shift sources of a's time levels)}) }   (space.signature_classes)

the per-op entry of signature.Signature (bindings per dim, loops with shift dims), computed from the structures
(orders and gaps do not enter; a shift along a dim the looped axis is itself bound to does not count, as in
signature.py).  `test_programs.py` checks on every catalog / Mercury / composition plan that this
projection equals the op's entry of the plan's real signature.

Checks (`test_space.py`, small instance): N_o (closed form) = the number of schedules `space.schedules` emits, and
sigma_o = the projections of those schedules, for a 1-axis and a 2-axis op of C3 on all three meshes (1,127 / 8,651 /
8,651 and 264,269 / 611,345 / 611,345 schedules); every enumerated schedule is legal (`validate`) and the index maps
(device x iteration -> region) of all schedules of the 1-axis op are pairwise distinct on flat 8 and 4x2 (no double
counting).

Per-op values (`results/count_{small,full}.json`, `per_op`), full size (small in brackets where different):

| op (axes) | flat 8: N / sigma | 2x4 = 4x2: N / sigma |
|---|---|---|
| 1 axis (s): elementwise3 | 2,387 [1,127] / 4 | 9,515 [8,651] / 8 |
| 2 axes (s, e): elementwise0 | 303,973 [264,269] / 20 | 613,073 [611,345] / 80 |
| 3 axes (s, e, f): einsum38, einsum42 | 2,014,063 [1,918,959] / 79 | 4,451,869 [4,450,141] / 517 |
| 4 axes: einsum9 (s, e, KV heads, q heads), attention (s, keys, KV heads, q heads), einsum27 | 1,564,463 [1,478,359] / 202 | 6,222,850 [6,221,122] / 1,975 |

(The attention's 4 axes include the KV-head axis of 8 and the q-head axis of 4, whose small sizes cut many structures:
it has fewer schedules than the 3-axis einsum on flat.)  N_o is dominated by knobs (orders, gaps, shift sources, trip
counts): N_o / sigma_o = 3,000-25,000 for multi-axis ops.

### 3.2 The program space and the signature space

G' = case.choice; n ops, R (op, input) reads, W_p outputs with contract axes (partial writes), weights w:

    log10 #programs   <= sum_o log10 N_o + (n-1) log10 2 + R log10 3 + W_p log10 5 + sum_w log10(1 + #shardable axes of w)
                         + n log10 3
    log10 #signatures <= sum_o log10 sigma_o + (n-1) log10 2 + E log10 2 + |w| log10 2

(nests = contiguous runs of the topological order: 2^(n-1); a read level in {0, 1, 2}; a partial write (0, home) or
(1..2) x {home, next}; a weight resident or sharded along one of its axes; a kernel boundary per nest.  For signatures a nest choice and a per-edge
"inside / outside a loop" bit (E edges) bound the shared sets; moves are derived from the layouts; a weight is
resident or gathered.  The product ignores the trip-count agreement inside nests and illegal combinations, so both are
upper bounds.)  G' multiplies by prod_c |alternatives(c)| = 2^9, 2^4, 2^13 (C2, C3, C4) with other op sets.

`count.py`, results/count_full.json (count_small.json in brackets):

| case | ops / edges | flat 8: log10 programs | 2x4 = 4x2 | flat 8: log10 signatures | 2-D |
|---|---|---|---|---|---|
| C2 | 29 / 35 | 201.2 [198.6] | 215.7 [215.6] | 63.1 | 83.5 |
| C3 | 15 / 16 | 104.8 [103.2] | 110.4 [110.2] | 29.4 | 38.2 |
| C4 | 44 / 53 | 306.3 [302.2] | 326.4 [326.1] | 93.4 | 122.6 |

(Signature bounds are the same at both sizes: sigma_o depends on divisibility only through which structures exist,
and the small instance keeps every structure the classes need.)

IR-0 on the same layer (ir_0/NOTES.md §3.4, 32K): plans <= 10^112.2 / 51.1 / 164.3 (flat) and 10^139.8 / 64.8 / 205.5
(2-D); signatures <= 10^38.3 / 18.6 / 57.0 and 10^61.4 / 28.4 / 89.8.  IR A's bound is 10^36 (flat) and 10^33 (2-D)
larger on C4: per-op classes grow (2-D attention: 1,975 classes against IR-0's 44 maps, each with one optional serial
loop), plus nests and loop membership of transfers.

## 4. New-pattern potential

### 4.1 Bound

Uncatalogued signatures reachable <= the signature bound of §3.2 minus the catalog (<= 66 per case x mesh):
C4 10^93.4 (flat) and 10^122.6 (2-D); C2 10^63.1 / 10^83.5; C3 10^29.4 / 10^38.2.  An upper bound (§3.2).

### 4.2 Small-bound enumeration (`patterns.py`)

C2, the attention op varied over one representative of each of its signature classes (`space.signature_classes`:
natural sub-axis order, no gap, the first mesh sub-axis of the chosen dim as shift source), every other op
sequence-sharded, reads at their default level, partials left to the reader; each program lowered, `check`ed,
classified.  pro6000, 8 worker processes, results `results/patterns_{flat8,2x4,4x2}.json`, logs
`logs/patterns_*.log`:

| mesh | attention classes | lowered, check ok | catalog family | uncatalogued | distinct uncatalogued plan signatures | wall |
|---|---|---|---|---|---|---|
| flat 8 | 202 | 202 | 6 (ulysses 1, agkv 1, passq 2, ring 2) | 196 | 165 | 23.9 s |
| 2x4 | 1,975 | 1,975 | 11 (ulysses 1, agkv 1, passq 4, usp 1, ring 4) | 1,964 | 1,647 | 222.0 s |
| 4x2 | 1,975 | 1,975 | 10 (ulysses 1, agkv 1, passq 4, ring 4) | 1,965 | 1,655 | 222.4 s |

No program was refused and no plan failed `check` (the final run; earlier runs exposed three lowering defects, fixed:
needs covered by values were sent to the reduction, replicated partials were folded twice -- 165 V1 / V2 / V4
failures per 2-D mesh --, and a coverage-overlap test across different output boxes refused 138 legal programs).
4x2 reaches no `usp` here: USP's attention classes are reached, but their representatives differ from USP in a
knob -- the key loop takes the smallest trip count (2) where USP's ring over the 4-way dim has 4, and with the heads on
the 4-way dim USP's query rows need the cyclic layout (a gap); the program of §2.1 is `usp` on 4x2.  The class
enumeration is a lower bound for that reason too.  All have G' = case.choice, so none is "a family plus a
rewrite" (§2.3 `rewritten_sp` is the only such program).

Examples (attention binding / loops; all lowered and checked):
- the Mercury hybrid's attention classes: flat `u: {KV heads, keys}`, loop queries shifted along u; 2x4
  `a: KV heads, b: {KV heads, keys}`, loop queries shifted along b; 4x2 `a: KV heads, b: keys`, queries shifted along b;
- `a: keys, b: KV heads`, a query loop shifted along both dims (a 2-D Mercury: the partial-passing pair on a, heads
  on b), and the same with `b: {KV heads, keys}`;
- `u: keys`, loops over queries and KV heads (pass-Q streaming heads), `u: {KV heads, keys}` with a key loop
  (split-KV inside a head-parallel pair), q-head loops (head-chunked attention);
- `a: keys, b: keys` with a KV-head loop shifted along a (keys split over both dims, heads streamed in rotation).
Mercury is therefore reachable at the class level by the enumeration, and exactly (its signature equals the
catalog's reading) by a program in the space (§2.2).

### 4.3 Beyond one op

The enumeration varies one op.  Nests multiply it: every run of ops with a common trip count can share a loop with
its transfers (§2.3: headpipe, fsdp_stream, async TP's group are three instances); no small-bound enumeration of nests
was run (the class-level nest candidates are 10^15-10^22, §5).

## 5. Build complexity

The search design analysed (brief §A): enumerate per-op schedules, price them, let a graph-level MILP choose one per
op with edge consistency; `compute_at` chains make multi-op candidates.  Objects that would need a price
(`count.py`, results/count_full.json; flat 8 | 2x4 = 4x2):

| object | formula | C2 | C3 | C4 |
|---|---|---|---|---|
| loop nest per op schedule | sum_o N_o | 1.05e7 \| 3.55e7 | 8.78e6 \| 1.89e7 | 1.93e7 \| 5.44e7 |
| ... one per signature class | sum_o sigma_o | 1,445 \| 11,169 | 429 \| 2,295 | 1,874 \| 13,464 |
| edge transfer, schedule pairs | sum_e N_p N_c | 7.6e12 \| 9.5e13 | 4.2e12 \| 1.9e13 | 1.2e13 \| 1.1e14 |
| edge transfer, layout-class pairs x read level | sum_e 3 \|L_p,t\| \|L_c,t\| | 179,556 \| 9,083,475 | 16,416 \| 299,088 | 198,372 \| 9,420,963 |
| nest candidates (compute_at runs of 2-8 ops), schedules | sum_runs sum_n prod_o N_o(n) | 10^42.3 \| 10^47.6 | 10^43.3 \| 10^47.1 | 10^43.3 \| 10^47.8 |
| ... classes | sum_runs sum_n prod_o sigma_o(n) | 1.5e15 \| 1.5e22 | 2.6e12 \| 6.9e17 | 1.5e15 \| 1.5e22 |
| nest members + internal edge pairs (linear encoding, §6) | sum_runs sum_n (2 + sum_o sigma_o(n) + sum_e\|L_p(n)\|\|L_c(n)\|) | 1.96e6 \| 7.39e7 | 2.22e5 \| 2.72e6 | 2.66e6 \| 9.17e7 |

(runs: 175 / 77 / 280 contiguous runs of 2-8 ops for C2 / C3 / C4; L_{o,t} = the projections of o's signature
classes onto t's axes, `count.layout_classes`.)

Pricing per object: a loop nest = per iteration one kernel on one block (a library table lookup by block shape for a
contraction, the existing model otherwise) times the trip counts (<= 64), its index map W x trips <= 512 regions; a
transfer = the moves between two index maps (box intersections over W^2 device pairs per iteration) priced by the
existing transfer model; a nest = the members' per-iteration stage times plus their in-loop transfers (§6.1).

Against IR-0 (32K layer, flat 8, round 1: 229 library + 72 edge + 3,476 serial candidates, 610 kappas, 5,182 transfers;
built 3,676 candidates and 12,014 transfers, build + solve 117.2 s; 2-D 31,047 candidates and 86,723 transfers,
ir_0/NOTES.md §3.1, §5.1): at the class level IR A has fewer loop-nest objects on flat C4 (1,874) but 38x the
transfers (198,372) and, with nests, 2.66e6 member objects (~500x IR-0's transfers); on 2-D 9.4e6 transfers and
9.2e7 nest members (~1,000x).  At the schedule level nothing is enumerable (10^7 loop nests, 10^13 transfer pairs,
10^43 nest candidates).  The dominant cost is the product structure: layout pairs per edge and members x trip counts
per run, multiplied by knobs that the signature does not see (N_o / sigma_o = 3,000-25,000).

## 6. Solver complexity

### 6.1 Formulation (class level; one representative per signature class, knobs refined after)

Variables: x[o, c] (op o, class c, a nest of its own); z[R, n] (run R of 2-8 contiguous ops is one nest of trip
count n); w[R, n, o, c] (member o of (R, n) runs class c of trip count n); M[R, n] (the nest's pipeline bottleneck);
y[e, l, m, r] (edge e crossing a nest boundary moves t from producer layout l to consumer layout m at read level r);
y_in[R, n, e, l, m] (edge e inside the nest); use[o] (G').
Rows:
- cover: sum_c x[o, c] + sum_{R, n, c} w[R, n, o, c] = use[o]; G': one producer per needed class;
- member: sum_c w[R, n, o, c] = z[R, n] for o in R;
- satisfy: sum_l y[e, l, m, r] = (choices of the consumer with layout m and level r, outside nests holding the
  producer); available: y[e, l, m, r] <= (choices of the producer with layout l, outside nests holding the consumer);
  the same two for y_in with w;
- pipeline: M[R, n] >= sum_c tau(o, c, n) w[R, n, o, c] for every member o, M[R, n] >= tau(e) y_in[...] for every
  internal transfer (stage = the slowest member or in-loop transfer);
- objective: sum tau x + sum_{R, n} (sum fill(o, c) w + (n - 1) M[R, n]) + sum tau y.
The objective is additive and exact for IR A's semantics because nests run in sequence (a barrier between them): no
timeline, no ordering variables, no overlap relaxation (IR-0 needs its fixed-segment timeline with interval rows,
ir_0/NOTES.md §5.3).  Overlap exists only inside a nest and is priced there.

Nonlinear terms: products x_p x_c (edge layout pairs) and w_p w_c (internal edges) become the satisfy / available rows
(no big-M: the right-hand sides are zero when the nest or op choice is off); max via the epigraph rows of M (no big-M:
w = 0 when the nest is not chosen); no mod linearization (a shift is a discrete knob inside a class -- the visiting
order (t + c) mod n is resolved when the schedule is priced, not in the MILP); memory (V3) would be one linear row per
nest boundary (not modelled).

Sizes (results/count_full.json `milp_class`, `nest_vars_linear`; flat | 2-D):

| | C2 | C3 | C4 |
|---|---|---|---|
| without nests: vars = sum sigma + y + n | 181,030 \| 9,094,673 | 16,860 \| 301,398 | 200,290 \| 9,434,471 |
| without nests: rows = n + #alt + sum_e 3\|L_c\|(1 + \|L_p\|) | 183,005 \| 9,105,113 | 17,251 \| 302,521 | 202,776 \| 9,446,514 |
| with nests (linear): vars ~ + nest members and pairs | 2.1e6 \| 8.3e7 | 2.4e5 \| 3.0e6 | 2.9e6 \| 1.0e8 |
| with nests: rows <= without + 3 x nest objects (member, pipeline, satisfy, available) | 6.1e6 \| 2.3e8 | 6.8e5 \| 8.5e6 | 8.2e6 \| 2.9e8 |

IR-0's anchor MILP: 17,588 variables, 84,370 rows (flat 32K); its 2-D estimate > 10^5 variables, > 1.8e5 rows.

### 6.2 Decomposability and clustering

Nests are contiguous runs of a topological order and run in sequence, so the problem is a shortest path over cut
positions: the state at a cut = the layout classes of the tensors live across it (on this layer at most three: the
residual stream, the current activation, cos / sin inside the RoPE region); a transition = a run (a nest with its
trip count and member classes, or one op).  Exact for the additive objective, and it needs no y variables; its cost
is sum_cuts states x transitions, i.e. the same member / pair products as the MILP but without the coupling
variables.  Clustering: one layer has no two isomorphic subgraphs (the Q and K RoPE chains differ in the q-head axis),
nothing to tie; across layers identical layers tie as in IR-0 (search/milp.py:242-257).

### 6.3 Knobs

The orders, gaps, shift sources and trip counts inside a class (N_o / sigma_o = 3,000-25,000 schedules) change block
shapes and visiting orders, hence prices, but not the signature.  A two-level search prices the class representatives
in the MILP / DP and then refines the knobs of the chosen classes with the neighbours' layouts fixed (about 10^4
pricings per chosen op); the MILP never sees them.  This is the only way IR A's space fits a graph-level solve.

### 6.4 Toy Gurobi validation (`toy_milp.py`, `test_toy_milp.py`)

Instance: the first three consecutive C3 ops with one splittable axis each reading the previous (elementwise32 ->
33 -> 34), flat 8, their 4 signature classes each; the cover / member / satisfy / available rows of §6.1 (no prices).
95 variables, 64 rows; Gurobi 13.0.3 solution pool (PoolSearchMode 2): 184 solutions = 184 legal class-level programs
by brute force (partitions into contiguous nests x trip counts x member classes; the edge variables are forced).
results/toy_milp.json, logs/toy_milp.log (3.2 s wall).  Validates the feasible set of the encoding, not its prices.

## 7. Executability

What IR-A plans need, against `autokernel/runtime` (read, not run; no GPU work in this study):

| IR-A feature | used by | runtime today | gap |
|---|---|---|---|
| one time loop on one op, per-iteration transfers | ring, pass-Q, USP, async TP | serial StepPrograms, one serial loop per op (mesh/ir.py:761-762), run "one at a time on the compute stream and every run is fenced at both ends" (runtime/serial_exec.py:22-23) | none for the IR-0 subset |
| two time levels on one op | Mercury, 2-D torus ring, 2-D pass-Q, collmm on 2-D | `Unsupported("more than one mesh-level serial loop per op")` (mesh/ir.py:761-762) | a 2-level step program |
| nests (time shared by several ops and their transfers) | Domino, async TP column group, headpipe, fsdp_stream | issue order by segment, no cross-op loop (runtime/interp.py:9-11, :263); serial ops fenced one at a time | a per-device loop executor interleaving the members' kernels and per-iteration collectives (task graph per iteration or a persistent program) |
| several sub-axes joined on one dim | Mercury | layouts map one axis per dim (`unit dim mapped twice`, mesh/ir.py:716-717); meshes capped at 2 dims (mesh/ir.py:215-223) | a logical 3-D view of a 2-D mesh in layouts, shapes and groups |
| cyclic layouts (kernel gap) | USP (h on the 2-way dim), TP x CP | row library work needs one contiguous row interval (runtime/step_exec.py:12-16); IR-0 has only the 2-piece zigzag | strided local storage or gather-on-read |
| partial rotation (`write next`) | Mercury, collmm | the `carry` merge site for one op's loop (search/space.py:17) | across 2 levels and across ops |
| merges at a chosen site per box, then copies | every reduction | block transfers on 1-D / 2-D meshes as collectives or all_to_all_single with receiver-side merge (runtime/xfer.py:1-7) | none for the derived moves themselves; fused realizations over a sub-group are not implemented (runtime/lower.py:173) |
| contraction in a multi-op or multi-step kernel (`kernel` iter / nest) | carried ring (knob) | generated kernels hold no contraction (search/space.py:10, MAX_WINDOW_DOTS = 0) | a code generator for contraction kernels with in-kernel communication |

Executable today after translation into IR-0 terms: the plans with one time loop on one op and one axis per dim -- the
SPMD families, ring / pass-Q (1-D), USP with the heads on the 4-way dim.  Every plan with a nest, two levels or a
joined dim needs one of the gaps above.

## 8. Report: prototype, tests, evidence

### 8.1 Files (`proto/ir_study/ir_a/`)

| file | lines (non-blank, non-comment) | content |
|---|---|---|
| ir.py | 479 (429) | Sched / Program, index maps, rules, lowering to common.plan.Plan |
| space.py | 176 (153) | the bounded space: structures, count formula, enumeration, signature classes, membership |
| programs.py | 258 (219) | catalog families, Mercury, 5 compositions as IR-A programs (evaluation fixtures) |
| count.py | 130 (115) | §3, §5, §6 numbers |
| patterns.py | 66 (57) | §4.2 enumeration |
| toy_milp.py | 119 (104) | §6.4 |
| test_programs.py, test_space.py, test_toy_milp.py | 248 (208) | unit tests |

Prototype 1,228 lines, of which the IR and its generator (ir.py + space.py) 655.

### 8.2 Unit tests

Command (§8.3): `pytest -v -p no:cacheprovider -n 8 proto/ir_study/ir_a/`.  First run: 37 passed, 3 failed in 137.9 s
(logs/test_ir_a.log).  The 3 failures were `test_mlp_compositions[mesh0-2]`: my assertion required every op of
`rewritten_sp` to be sequence-bound, but the rewrite computes the concatenated gate / up weight with an op that has no
sequence axis (replicated, correctly).  Assertion corrected; rerun of those 3: 3 passed (logs/test_ir_a_rerun_mlp.log).
40 / 40 at that point: test_programs.py 31 (catalog 9, Mercury 6, TP x CP 4, headpipe 6, MLP compositions 3, rules /
nests 3), test_space.py 8, test_toy_milp.py 1.  Added afterwards: `test_carried_ring_knob`, 1 passed
(logs/test_ir_a_carried.log).  Final run after the last code change (unused parameters / import removed from ir.py):
**41 passed in 144.0 s** (logs/test_ir_a_final.log).  Small
instance only; nothing at full size is executed.

### 8.3 Reproduction (pro6000)

    rsync -a --delete --exclude .git <worktree>/ "pro6000:aksolve/ir-study-20261206/ir_a/source/"
    cd ~/aksolve/ir-study-20261206/ir_a/source && SRC=$PWD && \
    PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= ~/ak_solve_env/bin/python -P \
      -m pytest -v -p no:cacheprovider -n 8 proto/ir_study/ir_a/          # unit tests
    ... -P proto/ir_study/ir_a/count.py small|full ../results/count_{small,full}.json     # §3, §5, §6 numbers
    ... -P proto/ir_study/ir_a/patterns.py 0|1|2 8 ../results/patterns_{flat8,2x4,4x2}.json  # §4
    ... -P proto/ir_study/ir_a/toy_milp.py ../results/toy_milp.json                          # §6.4

Each run was wrapped in `/usr/bin/time -v timeout 600` (wall time and peak memory at the end of each log).  Code
version: branch prototype/ir-study at fef7871 plus the uncommitted `proto/ir_study/ir_a/` (no other file differs).
Probe scripts used while developing (not deliverables): `~/aksolve/ir-study-20261206/ir_a/probes/`, their logs
`logs/probe*.log`.

## 9. Table row

| column | IR A (scheduling language: loop nests + compute_at) |
|---|---|
| core form | per op a loop nest: split, distribute (joins of sub-axes on one dim), <= 2 time levels, shift, kernel loops; compute_at nests (time shared by ops); communicate levels (read level; partial write level + home / next); kernel boundary per nest; G'.  Every move derived (§1.2) |
| catalog coverage (k/N; flat / 2x4 / 4x2) | C2 11/11, 13/13, 13/13; C3 5/5, 5/5, 5/5; C4 56/56, 66/66, 66/66 (test_programs.py::test_catalog_families, logs/test_ir_a.log) |
| Mercury control | representable on all 3 meshes (C2, C4; signature key = the catalog's reading); reachable: its schedules are in the generated space (in_space asserted) and its attention class is reached by the class enumeration on all 3 meshes (§2.2, §4.2) |
| uncatalogued reachable | attention-only enumeration: 165 / 1,647 / 1,655 distinct plan signatures (flat / 2x4 / 4x2; 196 / 1,964 / 1,965 classes, all checked); 4 written compositions (TP x CP, headpipe, collective matmul, FSDP streaming) + 1 rewrite-only (sp + G'); bound <= 10^93.4 / 10^122.6 (C4) |
| log10 space (full; flat / 2-D) | programs C2 201.2 / 215.7, C3 104.8 / 110.4, C4 306.3 / 326.4; signatures C2 63.1 / 83.5, C3 29.4 / 38.2, C4 93.4 / 122.6 (results/count_full.json) |
| objects to price (C4; flat / 2-D) | loop nests 1.9e7 / 5.4e7 (classes 1,874 / 13,464); edge layout pairs 1.98e5 / 9.42e6; nest candidates 10^43.3 / 10^47.8 (classes 1.5e15 / 1.5e22), linear member encoding 2.7e6 / 9.2e7 (§5) |
| solver vars / rows (C4; flat / 2-D) | class level, linear nests: ~2.9e6 / 1.0e8 vars, <= 8.2e6 / 2.9e8 rows; without nests 2.0e5 / 9.4e6 vars and 2.0e5 / 9.4e6 rows (IR-0: 17,588 / 84,370 flat) (§6.1) |
| nonlinearity / decomposability / clustering | none after linearization (pair rows, member copies, epigraph max); no big-M, no mod; objective additive (nests sequential); exact DP over contiguous runs; no clustering inside a layer (§6.2) |
| plans needing generated kernels with contraction / carried state | none of the catalog / Mercury / composition plans (library kernel per block + merges) except the `carried` ring knob (kernel = nest, tested); in the space: every program with kernel iter / nest on a nest holding a contraction (a factor 3 per nest) |
| runtime gaps | nests (cross-op time loops), 2 time levels per op, joined dims, cyclic layouts, partial rotation across levels / ops, contraction kernels (§7) |
| prototype LOC | 1,228 (ir.py 479 + space.py 176 core; programs 258, count 130, patterns 66, toy_milp 119) + 248 test lines |
| unit tests | 41 / 41 (final run, logs/test_ir_a_final.log; history in §8.2) |
| main risks | (1) size: knobs (N/sigma 3e3-2.5e4) and nest products force a class-level two-stage search, still 10^8 vars on 2-D; (2) sequential nests forbid overlap across nests unless ops are fused into one nest; (3) zigzag inexpressible; (4) sigma is structural, signature-level duplicates remain (165 signatures from 196 classes on flat); (5) the derived-move rules (rotation source, merge site, replica choice) are validated on the small instance only: catalog + 4,152 enumerated attention classes pass check, after three lowering defects found by check were fixed |
