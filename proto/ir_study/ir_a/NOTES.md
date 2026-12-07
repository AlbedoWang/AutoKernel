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

## 10. egraph-v2 co-work (phase 3, 2026-12-07)

### 10.1 Setup

Worktree AutoKernel/egraph-v2, branch prototype/egraph-v2 at 3db47ae plus uncommitted `proto/ir_study/ir_a/` (no file
outside it touched; `common/` and `autokernel/` read only).  Runs: pro6000 CPU, README section 5 environment, source
rsync at `~/aksolve/egraph-v2/ir_a/source`, logs `~/aksolve/egraph-v2/ir_a/logs`, results `.../results`, development
probes `.../probes` (paths below are on pro6000 under `~/aksolve/egraph-v2/ir_a/` unless they start with `proto/`).
At most 8 threads (pytest `-n 8`, counts 6 processes); no run over 2.1 min.  Fingerprints of the tested sources (sha256
of the concatenated files, first 16 hex): IR A's ten .py files `2a59e3372ca54ab9`, `common/*.py` `ba5d71a42bac3dfb`,
equal locally and on pro6000.

    rsync -a --delete --exclude .git --exclude __pycache__ <worktree>/ "pro6000:aksolve/egraph-v2/ir_a/source/"
    cd ~/aksolve/egraph-v2/ir_a/source && SRC=$PWD && PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= ~/ak_solve_env/bin/python -P \
      -m pytest -v -p no:cacheprovider -n 8 proto/ir_study/ir_a/                       # tests (section 10.6)
    ... -P proto/ir_study/ir_a/count.py small|full ../results/count_<size>_<C>.json <C>   # section 10.4, one per case

Code delta (lines, non-blank non-comment in brackets; phase 1 in section 8.1): ir.py 479 -> 514 (458), space.py
176 -> 183 (158), programs.py 258 -> 351 (300), count.py 130 -> 222 (191), new test_egraph_v2.py 181 (161).

### 10.2 The four execution forms

| form | IR A | how |
|---|---|---|
| (a) absorbed MLA attention | as is | the phase-1 schedules under G' = `catalog.through(case, absorbed(case))`; nothing new |
| (b) packed projection split by component | with extension `sumsplit` | a split of a direct-sum output axis cuts every component alike |
| (c) derived residents | as is, after the resident-choice lowering fix (10.3) | `weights` places the resident class G' takes |
| (d) key-axis partials, multi-part score | as is | ring, pass-Q, split-KV, key time loop, Mercury partial passing |

(a) Absorbed attention (C5 / C6 `N_4bf326a8df601140`, C7 `N_3d29baf179db38bd`; full C5 `N_9d65473e956e3366`, C7
`N_aa1e59c49dcc1104`, logs/probe_full_facts.log).  Axes (full C5): s_k 32768 (key), s 32768, heads 128, the latent
`_att_kv_a_layernorm_weight0` 512 INNER, the RoPE part `cat21` 64 INNER; contract (latent, cat21, s_k); score_parts
((3, 4),) (the second score part = q_pe x k_pe).  What IR A needs:
- K / V without the head axis: nothing.  `project` (builders.py) leaves an axis the tensor does not hold out of its
  box, so a head-split attention reads the whole latent of its key block on every head block (broadcast):
  tpsp[absorb] all-gathers the latent whole, tp[absorb] (decode) splits the heads and never moves the cache (the
  catalog's definitions, which test_mla_catalog_families matches).
- k = v: the lowering reads `dict.fromkeys(op.inputs)` (ir.py `_Lowering.run` / `step`): the latent is fetched once.
- the latent never split inside the attention: the e-graph makes it an INNER copy (`_att_*`), IR A's `split` rule
  refuses INNER axes (ir.py:153-154); `test_absorbed_attention_latent_never_split` asserts the premise (two score
  parts, one key = value input, no head axis on K / V, the latent INNER) and the refusal (C5, C7).
- two score parts: invisible to IR A (both parts' contraction axes are INNER contract axes of one op).
Programs: the catalog families `tpsp|agkv|ring[absorb]` (C5, C6 x MLP families) and `tp|dpattn[absorb]` (C7 x MLP
families) are `programs.family_program(case, mesh, name)` with `[absorb]` mapped to `choice = through(case,
absorbed(case))` (programs.py:175-195), exactly as `catalog.generate` does.

(b) Packed projection.  The new e-graph packs q_a_proj (+) kv_a_proj_with_mqa into one einsum over the direct-sum
axis `_pk...` = 1536 (+) 512 (+) 64 at full size (the trace already splits kv_a's 576 into the latent and k_pe;
small 128 (+) 64 (+) 8), no axis shared outside the sum (C5 `N_b7b0b0fe5817b055`, C7 `N_45a5574186f62a60`;
logs/probe_full_facts.log).  Every direct sum is INNER (mesh/ir.py:409).
- As is: not expressible.  Rule `split: ... inner axis` (phase-1 ir.validate; section 1.4).
- Extension `sumsplit` (ir.py:99-117, :153-156): a direct-sum axis may be split where it is an output axis of the op
  (not a contract axis) and the op's expression addresses neither it nor its components by offset (no Concat /
  Restrict over it: `check._offset_axes`, reused).  The factors must divide every component; sub-axis digits index
  every component alike, so device block j is the union over components c of [off_c + j n_c / F, off_c + (j+1) n_c / F)
  (`axis_intervals`): proportional blocks, locally a smaller packed weight (full, 8 ways: 192 (+) 64 (+) 8 columns).
  Everything else (mesh joins, time levels, shifts, derived moves) applies unchanged.
- Program `programs.packed(case, mesh, resident)` (programs.py:280-303): agkv (MLP block sp) under G' through the
  packed einsum; the packed einsum `over(_pk)` on all dims (its input all-gathered); the components restricted out of
  the packed product sequence-sharded (an all-to-all of the packed product: a Restrict addresses the sum by offset, so
  `sumsplit` refuses it there and check.py cannot cut it either, check.py:436-443); the packed weight resident (placed
  where read, i.e. component-proportional blocks) or computed replicated by its concat.
- Growth of the bounded space: per op the splittable axes become A_o' = A_o + Sigma_o (Sigma_o = the op's direct-sum
  axes allowed above) and divisibility uses g_a = gcd of a's components instead of |a|; N_o's closed form (section 3.1)
  is otherwise unchanged (space.py `split_axes(.., sums)`, `divides`).  Ops that gain an axis (full, flat N_o / sigma_o,
  logs/probe_sums_ops.log): C5 packed einsum 302,389 / 20 -> 1,768,639 / 79; k_pe projection einsum24 (RoPE halves
  32 (+) 32) 302,389 / 20 -> 1,562,003 / 79; kv_b einsum49 (nope (+) v 128 (+) 128) 1,889,695 / 79 -> 6,817,785 / 235;
  six RoPE elementwise ops; C7 the same plus the k_pe cache write scatter49; C2 / C4 the Llama projections, RoPE ops and
  QKV-packing ops over head_dim 64 (+) 64; C3 none (gate / up pack 1 (+) 1: no factor).  Totals in 10.4 (rows `sums`).

(c) Derived residents.  The precomputed weight products (resident classes all of whose producers are contractions,
as catalog.through defines them): W_UQ W_UK (C5 full [128, 512, 1536]) and W_UV W_O ([7168, 128, 512]).
`programs.derived(case, mesh, name, shard)` (programs.py:306-332): G' through the absorbed attention, every class an
alternative reading a product writes taken from that alternative (q~ = q_a' W_UQK, the output projection O_lat W_UVO),
every product taken as its resident parameter; family tpsp (C5), tpsp|sp (C6), tp|tp (C7).  IR A places them with its
`weights` primitive: where read (head blocks under TP, no move) or (shard) FSDP-style block-sharded along the first
non-model axis the world divides (W_UQK: the latent rank, W_UVO: hidden) and gathered for the readers.  check ok,
family None (a family plus a rewrite), no Compute writes a product, Plan.inputs names the resident parameters.

(d) Key-axis partials of a multi-part score attention (the absorbed attention: two score parts, online-softmax state):
C5 `ring[absorb]` (latent and k_pe rotate, partials folded every step on the device), `passq[absorb]` (Q rotates,
partials written home with `write = (depth, home)`, moved and folded at the query owner); C7
`programs.splitkv` (programs.py:335-352): the written latent cache's key axis split over all 8 devices (partials
reduced into the replicated readers), keys over one dim x heads over the other on 2-D (flash-decoding x TP), heads
over all devices with the keys a 2-step time loop (partials folded locally, no partial move); and the Mercury analogue
below (partial rotation).  All check ok on the three meshes (`test_key_partials_multipart_score`,
`test_mercury_analogue_absorbed`).

### 10.3 Task 0: the phase-1 tests on the new tree; lowering changes

- Before any change: 41 / 41 passed in 145.09 s (logs/t0_existing.log).  No program needed adapting: the only
  program depending on e-graph alternatives, `rewritten_sp`, derives its G' from `case.alternatives`, so it now takes
  the gate / up packing instead of the removed alternatives; none used the old split-score attention.
- Resident-choice G' (the known defect: `computed()` called `op_by_name` on a resident).  Three fixes in ir.py:
  `computed` skips a class whose choice is not an op of the case (a resident is an input, ir.py:175-185); the Builder
  receives every alternative pick and every resident pick (ir.py:208, as catalog.roles does); `place_weights` places a
  chosen resident class under its parameter's name, where read or along `weights[param]` (ir.py:437-454).  Regression:
  `test_resident_choice_lowering` (C3 sp / tpsp under the packed gate / up projection with its packed weight
  resident, three meshes), and (b) / (c) above.
- Write rule (ir.py:12-19, :482-497): `write[(op, t)] = (0, "home")` is now an explicit choice -- after the op's last
  iteration, the partials folded at every reader box (an all-reduce when the boxes are equal) -- distinct from the
  default (no entry: left to the reader, folded once per distinct box then copied: reduce + broadcast).  Phase 1 named
  the default `(0, home)` (section 1.1); behaviour of every phase-1 program is unchanged.  Needed for the decode TP
  families: without it IR A's `tp|tp` folded at device 0 and broadcast, classified all-reduce + all-gather instead of
  the catalog's all-reduce (logs/probe_sigdiff_C7_tptp.log: 7 partial moves to device 0 + 7 copies vs the catalog's 56
  partial moves and 8 merges), so 6 / 8 C7 families were None (logs/probe_fam_C57_0.log).  The catalog's own `domino`
  is reduce + broadcast (logs/probe_sigdiff_C3_domino.log), which IR A keeps as the default.  `tp` programs now set
  (0, home) on their row projections (programs.py:145-146).  Partial-write options per output: 5 -> 6 (count.py).
- Rule changes: `split` (section 1.4) now admits `sumsplit` axes; `communicate` rejects (0, next).

### 10.4 Space and complexity

Formulas: sections 3.2, 5, 6.1, with three changes (count.py docstring): partial writes log10 6; a G' term; the
`sumsplit` bound.  The G' term: `count.gprimes` enumerates every G' the e-graph admits -- from the outputs, every
needed class takes one of its producers or, for a class with a resident, the resident; an op is chosen for every class
it writes -- as (op set, resident set).  Then:
- #programs(union) = sum over G' of #programs(G') (different op sets: disjoint), same for signatures;
- objects and MILP over U = the ops of any G', E = the (producer, consumer, class) edges inside some G', runs = the
  contiguous 2..8-op runs of some G''s topological order;
- MILP (class level, section 6.1): vars = sum_U sigma_o + sum_E 3 |L_p,t| |L_c,t| + |U| + sum_residents (1 +
  #shardable axes); rows = |U| + #choice classes + #(reader in U, choice class) need rows + #residents +
  sum_(c,t) 3 |L_c,t| + sum_E 3 |L_p,t| |L_c,t|; with the linear nest encoding vars += nest_vars and rows <=
  + 3 nest_vars.
Substitution: results/count_full_C{2..7}.json, logs/count_full_C*.log (wall 13 s - 2.1 min per case, all three
meshes x sums off / on), table form logs/count_full_summary.log; small instance results/count_small_*.json.  2x4 and
4x2 give identical numbers in every field (checked by the summary script).

Full size, flat 8 | 2-D, sums off.  spec = G' = case.choice (the phase-1 quantity), union = every G':

| case | ops spec -> union | G' | log10 programs spec -> union | log10 signatures spec -> union |
|---|---|---|---|---|
| C2 | 29 -> 34 | 15 | 201.8 -> 215.4 \| 216.3 -> 230.8 | 63.1 -> 67.2 \| 83.5 -> 88.9 |
| C3 | 15 -> 19 | 7 | 105.1 -> 119.4 \| 110.7 -> 125.5 | 29.4 -> 33.6 \| 38.2 -> 43.6 |
| C4 | 44 -> 53 | 105 | 307.2 -> 335.0 \| 327.2 -> 356.7 | 93.4 -> 101.7 \| 122.6 -> 133.3 |
| C5 | 55 -> 74 | 1,305 | 364.5 -> 383.5 \| 387.2 -> 407.9 | 102.5 -> 107.9 \| 132.1 -> 138.7 |
| C6 | 70 -> 93 | 9,135 | 469.9 -> 503.2 \| 498.2 -> 533.8 | 132.8 -> 142.4 \| 171.2 -> 183.2 |
| C7 | 72 -> 100 | 20,475 | 417.4 -> 456.9 \| 456.8 -> 498.9 | 134.2 -> 145.8 \| 178.3 -> 193.2 |

Objects to price and MILP size (full, flat 8 | 2-D, sums off; spec -> union):

| case | loop nests per class sum sigma | edge layout pairs x level (y) | nest runs | linear nest objects | MILP vars (no nests) | MILP rows (no nests) | vars with nests |
|---|---|---|---|---|---|---|---|
| C2 | 1,445 -> 1,587 \| 11,169 -> 11,983 | 179,556 -> 199,212 \| 9.08e6 -> 9.61e6 | 175 -> 668 | 1.96e6 -> 7.93e6 \| 7.39e7 -> 2.69e8 | 181,030 -> 200,836 \| 9.09e6 -> 9.63e6 | 182,999 -> 202,973 \| 9.11e6 -> 9.64e6 | 2.14e6 -> 8.13e6 \| 8.30e7 -> 2.79e8 |
| C3 | 429 -> 568 \| 2,295 -> 3,052 | 16,416 -> 24,816 \| 299,088 -> 459,408 | 77 -> 294 | 2.22e5 -> 1.27e6 \| 2.72e6 -> 1.59e7 | 16,860 -> 25,406 \| 301,398 -> 462,482 | 17,249 -> 25,928 \| 302,519 -> 464,090 | 2.39e5 -> 1.29e6 \| 3.02e6 -> 1.64e7 |
| C4 | 1,874 -> 2,155 \| 13,464 -> 15,035 | 198,372 -> 226,428 \| 9.42e6 -> 1.01e7 | 280 -> 1,000 | 2.66e6 -> 9.97e6 \| 9.17e7 -> 3.10e8 | 200,290 -> 228,642 \| 9.43e6 -> 1.01e7 | 202,768 -> 231,421 \| 9.45e6 -> 1.01e7 | 2.86e6 -> 1.02e7 \| 1.01e8 -> 3.20e8 |
| C5 | 1,198 -> 2,475 \| 5,870 -> 15,121 | 57,651 -> 197,739 \| 1.02e6 -> 6.02e6 | 357 -> 8,689 | 8.37e5 -> 2.59e7 \| 1.00e7 -> 3.03e8 | 58,904 -> 200,307 \| 1.02e6 -> 6.04e6 | 60,691 -> 203,681 \| 1.03e6 -> 6.05e6 | 8.96e5 -> 2.61e7 \| 1.10e7 -> 3.09e8 |
| C6 | 1,627 -> 3,043 \| 8,165 -> 18,173 | 76,467 -> 224,955 \| 1.36e6 -> 6.52e6 | 462 -> 9,102 | 1.19e6 -> 2.80e7 \| 1.44e7 -> 3.34e8 | 78,164 -> 228,113 \| 1.36e6 -> 6.54e6 | 80,460 -> 232,129 \| 1.37e6 -> 6.56e6 | 1.27e6 -> 2.83e7 \| 1.58e7 -> 3.40e8 |
| C7 | 1,853 -> 4,364 \| 11,406 -> 33,032 | 164,703 -> 815,382 \| 6.72e6 -> 4.08e7 | 476 -> 9,635 | 2.62e6 -> 4.17e7 \| 7.68e7 -> 9.92e8 | 166,628 -> 819,868 \| 6.73e6 -> 4.08e7 | 169,378 -> 826,522 \| 6.74e6 -> 4.08e7 | 2.79e6 -> 4.25e7 \| 8.35e7 -> 1.03e9 |

Schedule level (full, flat | 2-D, spec -> union): sum_o N_o C5 2.10e7 -> 5.31e7 | 4.68e7 -> 1.25e8, C7 1.68e7 -> 5.84e7
| 5.43e7 -> 1.89e8; nest candidates 10^42.5 -> 10^45.6 | 10^46.3 -> 10^49.5 (C5), 10^39.4 -> 10^43.5 | 10^44.5 ->
10^48.5 (C7); edge schedule pairs 1.34e13 -> 1.44e14 (C5 flat), 1.40e13 -> 1.59e14 (C7 flat).

With `sumsplit` (union, full, flat | 2-D; sums off -> on): MILP vars C2 200,836 -> 916,579 | 9.63e6 -> 6.91e7; C3
unchanged; C4 228,642 -> 944,385 | 1.01e7 -> 6.96e7; C5 200,307 -> 279,460 | 6.04e6 -> 8.99e6; C6 228,113 -> 307,266 |
6.54e6 -> 9.49e6; C7 819,868 -> 996,051 | 4.08e7 -> 5.08e7.  Vars with nests C5 2.61e7 -> 3.53e7 | 3.09e8 -> 5.09e8,
C7 4.25e7 -> 6.36e7 | 1.03e9 -> 1.91e9.  log10 programs +9.5 | +9.4 (C5), +14.8 | +15.8 (C7).  On Llama the
extension costs more than on MLA (x4.6 | x7.2 vars on C2) because head_dim (64 (+) 64) becomes splittable in every
projection, RoPE and packing op of the attention block, with many layout pairs per edge.

Reading:
- Against phase 1 (same formulas on the old e-graph, section 3.2 / 6.1): C2-C4 spec signatures, sum sigma, y, MILP vars
  are identical; log10 programs +0.6 / +0.3 / +0.9 (partial writes 5 -> 6 options); rows -6 / -2 / -8 (classes with
  alternatives 9 / 4 / 13 -> 3 / 2 / 5 on the new e-graph).
- The larger G' on MLA: 1,305 / 9,135 / 20,475 G' (Llama 15 / 7 / 105) from 9 / 11 / 13 classes with alternatives and
  6 / 7 / 7 resident classes.  It multiplies the objects by the alternatives' own ops (19 / 23 / 28 extra ops) and their
  edges: class-level MILP vars x3.4 (C5), x2.9 (C6), x4.9 (C7) flat, x5.9 / x4.8 / x6.1 on 2-D (Llama x1.1-1.5).  The
  nest-run term grows most: runs are contiguous in a G''s topological order, so every G' contributes its own runs:
  357 -> 8,689 (C5), 476 -> 9,635 (C7); linear nest objects x31 (C5), x16 (C7) flat.  The union of runs is the
  formula's consequence; a run defined over class positions instead of op tuples would not multiply this way (not
  evaluated).
- MLA spec spaces are smaller per op than Llama's at the class level (single head axis: the attention has 3 splittable
  axes against Llama's 4), so C5's spec MILP (58,904 vars) is below C2's (181,030) despite 55 vs 29 ops; with the G'
  union C5 reaches C2's size on flat and 0.6x on 2-D, C7 is 3.6x C4 on flat and 4.0x on 2-D.
- Against IR-0's anchor (17,588 vars, 84,370 rows, flat 32K Llama layer): IR A's class-level MILP without nests is
  11x (C5 union) to 47x (C7 union) larger on flat; with nests 1,500x (C5) - 2,400x (C7).  The conclusion of section 6
  stands and is sharper: only a decomposed (DP over cut positions, section 6.2) or two-stage search fits; on MLA the
  G' choice is a second product dimension of that DP (the state at a cut also fixes which alternatives are live).
- Pricing per object is unchanged in kind: a loop nest per class = one library kernel per block (the absorbed
  attention: an MLA attention per block -- the runtime's dispatch recognizes it, NOTES_egraph_v2.md section 0 item 3;
  the packed projection: one GEMM on the local packed block), transfers by the existing transfer model; derived
  residents add no per-step price, only placement moves, and their memory (W_UV W_O ~940 MB per layer at full size,
  NOTES_egraph_v2.md section 3 item 4) is not in the MILP (V3 not modelled, as in phase 1).

### 10.5 MLA catalog coverage and the Mercury analogue

`test_mla_catalog_families` (logs/t1_all.log): every family of `catalog.families` written as an IR-A program, lowered,
check ok (no violation, error <= 1e-9 under numerics v2; observed <= 1.7e-14, development logs probe2_*.log), `family`
= its name, every schedule in the phase-1 space with its op signature equal to the plan's.

| case | flat 8 | 2x4 | 4x2 | of which absorbed |
|---|---|---|---|---|
| C5 | 8 / 8 | 8 / 8 | 8 / 8 | tpsp, agkv, ring [absorb] |
| C6 | 40 / 40 | 40 / 40 | 40 / 40 | 15 (3 x 5 MLP families) |
| C7 | 8 / 8 | 8 / 8 | 8 / 8 | 4 (tp, dpattn x tp, dp) |

No failure on the final code.  The one failure found on the way: C7 tp families classified None (reduce + broadcast,
10.3), fixed by the explicit (0, home) write.  New family programs: `aglatent` = agkv with the per-head K / V ops
(catalog._kv_side) replicated (programs.py:85-89), `tp` (no token sharding, row projections written (0, home)),
`dpattn` (token-parallel but the ops writing a case output replicated), `dp` = `sp` on the batch axis.

Mercury analogue on the absorbed form (`test_mercury_analogue_absorbed`): `family_program(case, mesh, MERCURY_HYBRID,
choice=through(case, absorbed(case)))` -- the phase-1 `_mercury` schedule unchanged: heads over the head level (the
latent K / V carry no head axis, so it does not split them: every head block reads the latent of its key half), key
halves with partial passing (`write = (depth, next)`), a shifted loop over the token axis.  C5 / C6 x three meshes:
check ok, no family, schedules in the space, a partial-rotation move, and the signature key equals that of
`catalog.generate(case, mesh, MERCURY_HYBRID, choice=through(...))` (the catalog's reading, not run in common/).  C7:
the same program with the decode batch (8) as the shifted loop over 2 or 2 x 2 chunks: check ok, partial rotation;
no catalog comparison, because the catalog's reading does not apply to C7 (10.7 item 1).

### 10.6 Tests

`test_egraph_v2.py` (42 tests): catalog families C5-C7 x 3 meshes (9); absorbed attention keeps the latent whole
(C5, C7: 2); packed projection split by component, resident and computed weight, the schedule outside the phase-1 space
and inside the extended one, every device's Compute region = the proportional union, the packed product moved by
all-to-all, the offset-addressing readers refuse the split (C5, C6 x 3 meshes: 6); derived residents placed / sharded
(C5 tpsp, C6 tpsp|sp, C7 tp|tp x 3 meshes: 9); key partials (3 meshes: 3); Mercury analogue (C5-C7 x 3 meshes: 9);
resident-choice lowering (3); `sumsplit` count = enumeration for the C5 op `elementwise41` (small, flat: 27,408
schedules, phase-1 bounds 1,127; signature classes 14 = the projections; every schedule passes `validate`) (1).
Real inputs only: the traced C3 / C5-C7 graphs on the small instance; no mock; fixtures select ops by graph structure
(absorbed / through / roles from common/, the packed projection and the products by their e-graph definition).

Runs (all on the final ir.py and on programs.py except where named):
- logs/t1_all.log: the whole directory, `9 failed, 74 passed in 118.68s`.  The 9 failures were all
  `test_derived_residents`: the first `shard` fixture sharded W_UQK along its head axis, the TP readers' own layout,
  so nothing moved and my assertion `c in moved` failed (the lowering was correct: `probes/probe_derived.py` printed
  W_UQK's Plan.inputs as the 8 head blocks and no move of it; that output was not saved).  Fixed the fixture (shard
  along a non-model axis, programs.py:328-330).
- logs/t1_derived_rerun.log: `9 passed in 11.83s`.
- logs/t3_packed_rerun.log: `6 passed in 7.59s` after the packed-projection selector also required a resident packed
  weight (at full size the k_pe projection's RoPE sum became eligible first; the small instance selects the same op).
- logs/t4_mercury_rerun.log: `9 passed in 10.22s` after the Mercury test also asserted space membership.
- logs/t2_toy_milp.log: `1 passed in 2.99s` (toy_milp imports count.py, rewritten).
Total 83 / 83 (phase-1 41 + 42); the phase-1 tests were not affected by the edits after t1_all (programs.py changes
are in `derived` / `packed_projection`, used only by test_egraph_v2.py) and were not rerun.

### 10.7 What blocks in common/ (proposed fixes; not edited)

1. `catalog._att_mercury` sizes the key halves with the query axis's size: `block(kv0, 2, c.S)` (catalog.py:375, :379).
   On C7 (S = batch 8, keys 64) the key halves are k [0, 4) / [4, 8) and the Builder raises (`... Kc_0 Box(b: (4, 8),
   k: (0, 4)) not present`, all three meshes, naive and absorbed: logs/probe_mercury_c7_catalog.log).  Fix: use the key
   axis's size, `block(kv0, 2, c.g.axes[R.key].size)`, at both places.
2. Signature: a reduction realized as reduce-to-one + broadcast is classified `all-reduce` + `all-gather`, a direct one
   `all-reduce` (signature.py:284-304 merges only reduce-scatter + all-gather).  The catalog produces both shapes
   (domino vs tp, 10.3), so a collective implementation enters the key, against NOTES_catalog.md section 1.  IR A
   expresses both (write rule), so it is not blocked.  Fix: also merge a `reduce` / `all-reduce` with one receiver and
   an `all-gather` of the same tensor over the same dims into `all-reduce`.
3. check.py refuses a region that cuts an axis a Concat / Restrict addresses by offset (check.py:436-443).  So a
   packed product split by component must be regathered before the restricts that take its components out (10.2 (b));
   keeping tensor parallelism through them (component block j of the sum = block j of the component) cannot be
   checked.  Fix: evaluate a Restrict / Concat on a cut by offsetting each component's interval.

### 10.8 Table row (egraph-v2)

| column | IR A |
|---|---|
| (a) absorbed attention | as is (schedules unchanged under G' through the absorbed op; latent INNER, never split) |
| (b) packed projection by component | with extension `sumsplit` (+~30 lines in ir.py / space.py; growth: MILP vars x1.4 C5 / x1.2 C7 union flat, x4.6 on Llama C2) |
| (c) derived residents | as is after the resident-choice lowering fix (`weights` places them; where read or FSDP-sharded) |
| (d) multi-part key partials | as is (ring, pass-Q, split-KV over the latent cache, key time loop, partial rotation) |
| MLA coverage | C5 8/8, C6 40/40, C7 8/8 on each of flat / 2x4 / 4x2 (absorbed included); Mercury analogue on C5-C7 absorbed, = the catalog's reading on C5 / C6 |
| complexity (full, flat \| 2-D) | G' 1,305 / 9,135 / 20,475; class-level MILP vars C5 58,904 -> 200,307 \| 1.02e6 -> 6.04e6, C7 166,628 -> 819,868 \| 6.73e6 -> 4.08e7 (spec -> union); with nests C7 4.25e7 \| 1.03e9 |
| tests | 83 / 83 (41 phase 1 + 42 test_egraph_v2.py), section 10.6 |
