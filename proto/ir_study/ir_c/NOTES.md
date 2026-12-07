# IR C: the tile task graph (design + report)

IR-study agent C, 2026-12-06.  Worktree AutoKernel/ir-study, branch prototype/ir-study, common/ frozen at fef7871 (not
edited; `autokernel/` not edited).  Code: this directory.  Python ran only on pro6000 (README §5 env line, one thread per
process, ≤ 5 processes), from `~/aksolve/ir-study-20261206/ir_c/source` (rsync of the worktree).  No full problem build,
no full search, no Gurobi solve (§6.4 says why).  Every number below names its source (file:line, log, command); logs
copied back to `results/` (§9).

## 1. The representation

### 1.1 Syntax (ir.py)

```
Program  = (families: Family per computed op, params: ((weight, digits), ...), choice: G' over case.choice,
            fences: ops whose family starts after every earlier task)
Family   = (op, digits: (Digit, ...), merge: consumer | chain, kernel: own | carry | group:<name>,
            routes: ((input, stream | hoist | relay), ...))
Digit    = (axis, n, role: <mesh dim> | t0 | t1 | -, shift: (indices of spatial digits), zigzag)
```

A family is the symbolic task family T_o[beta] of op o: its digits cut o's iteration domain into blocks; beta is the
vector of digit values.  Digits of one axis are listed outer to inner; digits of one mesh dim form its coordinate in
mixed radix (listed order).  Nothing is keyed on op or axis names: a digit names an axis of the op, a role names a mesh
dim or a time level.

### 1.2 Semantics

- **Placement (pi).**  Device d runs the block whose spatial digits take d's coordinates (ir.py:127-136
  `spatial_values`); a dim without digits replicates the family along it (redundant compute; the replicas never
  exchange partials, lower.py:103-104).
- **Time (tau) as an order, not a time.**  A family's slots are the product of its time digits (t0 outer).  A device
  runs one block per slot, in slot order.  An unshifted time digit takes value tau; a shifted one (sigma - tau) mod n,
  sigma the mixed-radix value of its shift digits (ir.py:145-150): a rotation (ring / Mercury Shift).  No step is
  written: the lowering runs every task at the earliest step its inputs and the device's previous slot allow
  (Builder.compute, dataflow), so overlap and pipelining across families -- Domino's shared chunk loop, async TP's
  chunked collectives -- follow from the block-level dependences, without a shared time coordinate.
- **Blocks (W).**  Per axis, the leading run of spatial digits is one block index (mixed radix) distributed by block or
  zigzag; each later digit cuts every interval so far into n chunks; a local digit ("-") is covered whole by the task
  (strided chunks, cyclic layouts) (ir.py:153-170).  A causal op's task computes only what its mask keeps: its key
  range clipped to its last query; a task the mask removes entirely does not exist (ir.py:173-180).
- **Edges.**  Block-level dependences are the overlaps of a consumer task's input projection with the producer tasks'
  output projections; they are never written.  The lowering derives one communication task family per (edge, slot) by
  the consumer's route of that input, and merge tasks per partial output by the producer's merge rule (§1.3).
- **Merges.**  A digit on a contract axis of an output leaves it partial (coverage = the block's contract ranges).
  `consumer`: a value block with a single contribution (complete under the mask) is folded where it is computed;
  otherwise, per box some consumer fetches directly, the partial pieces go to the first device needing that box and
  are folded there; `chain`: each device folds its own contributions to a value block and, after its last one, passes
  the folded partial to the next contributing device (order of last contribution); the last one holds the values.
  Ring attention's accumulate is `chain` on one device, Mercury's partial passing and the matmul-reduce-scatter ring are
  `chain` across devices, TP's reduce-scatter / Domino's all-reduce / pass-Q's owner folds are `consumer`.
- **kappa.**  `own`: a launch per task; `carry`: one launch per device over all slots (carried state: the ring kernel);
  `group:<name>`: families of one group share a launch per (device, slot) (lower.py:106-112; not
  enumerated by the space generator, §8.1).
- **mu (routes).**  `stream`: each slot's computed needs fetched in one collective step from the creators; `hoist`: the
  union of the slots' block needs before the first slot; `relay`: fetched when the shifted time digit it follows is at
  step 0, otherwise forwarded by the device that used it one step earlier (ring forwarding).
- **G'** = case.choice overridden by Program.choice (one producer per e-class, or the class's resident weight).
- **Weights** start where Program.params places them (spatial digits on the weight's axes), else where their readers
  fetch them directly (lower.py:149-166).

Local rules (ir.py:88-124, lower.py:68, :179); a program violating one raises `Illegal("<rule> ...")`:

| rule | requires | forbids, e.g. (test_ir_c.py `RULES`) |
|---|---|---|
| C0 | one family per op G' computes | a program for another G' |
| C1 | digits on non-inner iteration axes, n >= 2 | splitting head_dim (inner) |
| C2 | per axis prod(n) (x2 if zigzag) divides the size; zigzag only first digit, causal axis | a KV-head time loop inside an 8-way KV-head split (8 heads); zigzag heads |
| C3 | a dim's digits multiply to its size | a dim cut in 4 on an 8-dim (use a local digit) |
| C4 | time levels t0 then t1, one digit each | an inner loop without an outer one |
| C5 | a shift names spatial digits on other axes, product = the time digit's n | a ring whose step count differs from its ring size; a rotation shifted by its own axis |
| C6 | a local digit is not an axis's last | a local digit inside the task's block |
| C7 | merge / kernel / route values; carry needs time; relay needs exactly one shifted time digit over the input's axes, shifted by digits off them | relaying an input nothing rotates; a carried kernel without a loop |
| C8 | (lowering) a relay's successor needs exactly the forwarded block | (implied by C7; never hit) |

### 1.3 Lowering to common.plan.Plan (lower.py)

1. Instantiate every family: per slot, per device, the nominal block and the clipped region (ir.py:183-193).
2. Place inputs (Builder: the I/O contract) and weights.
3. For each family in topological order (fence: Builder.barrier first): hoisted inputs fetched; per slot: streamed /
   relay-start inputs fetched in one collective step (Builder.fetch: direct moves from the creators); every device's
   task computed at the earliest step (Builder.compute); relays forwarded (lower.py:168-180); partial outputs routed
   (lower.py:189-217: consumer moves, single contributions folded in place; chain folds and passes, lower.py:235-256).
   After the family: consumer folds scheduled by step as check executes them (lower.py:219-233).
4. Every case output fetched to its contract box.

Cost: O(sum_o slots_o x W) tasks plus Builder's box algebra per fetch; small-instance plans lower in 0.5-7 s
(results/logs/smoke_*.log).

Three semantic points the prototype had to get right (each was a failing test first; §8.3 items 3-4): a relayed block is forwarded
when the device's slot that uses it starts (forwarding as early as possible prefetches the whole ring); a Move copies a
partial (plan.py), so a device that passed a partial must never fold that block again -- `chain` passes each device's
folded partial once, after its last contribution; and a Merge at step r folds every piece the device holds then,
including pieces its own earlier tasks of step r wrote, so folds must be scheduled by step, not in emission order.

### 1.4 Primitives and bounds

Primitives: split an axis into a digit; bind a digit to a mesh dim, a time level, or nothing (local); shift a time digit
by spatial digits; zigzag a causal axis; route an input (stream / hoist / relay); merge a partial (consumer / chain);
group tasks into kernels (own / carry / group); place a weight; choose G'; fence.

Bounds of the generated space (space.py:1-13), against the shared ones (BRIEF):

| shared bound | IR C |
|---|---|
| meshes of cases.MESHES | same |
| split factors {mesh dim sizes, 2, 4} | spatial digit = a dim's size, or two joined digits 2x2 / 2x4 / 4x2 on one dim; local digits {2, 4, 8} (8 = the world: strided chunks over the 8 rank blocks, needed by async TP's strided chunks; differs) |
| chunk / step counts {1, 2, 4} per time loop | unshifted time digit {2, 4}; a shifted one takes the product of its shift digits {2, 4, 8} (a ring's step count = its ring size, as IR-0's gsize(D) x c; differs); a chunked ring = shifted t0 + unshifted t1 |
| <= 2 time levels | <= 2 time digits per family (t0, t1) |
| G' one choice per e-class | same (Program.choice); no distribution rewrites |
| (none) | at most one fence |

### 1.5 C versus B (space-time mapping)

Every C family is a B map.  A digit value is floor(i / stride) mod n of the axis index i (the leading spatial run with
zigzag is a 2-piece map); a device coordinate is a mixed-radix sum of digit values (affine in the digits); an unshifted
time digit maps to tau = beta_t (affine); a shifted one to tau = (sigma - beta_t) mod n with unit coefficients (quasi-
affine, one mod); a local digit is a coordinate Theta does not map (the task aggregates over it).  So C's rule grammar
is the subset of B's piecewise quasi-affine maps with unit coefficients, at most one mod per time dimension, at most
two time dimensions, shifts only by spatial block coordinates of equal extent, zigzag as the only piecing.

B expresses what C cannot: skewed / wavefront times (tau = i + j without mod, coefficients other than +-1), more time
dimensions, arbitrary pieces (e.g. load-balanced non-uniform causal partitions), and B can search coefficients
(PLuTo-style MILP) instead of enumerating a grammar.

C expresses what B (as briefed) does not, because C's tasks, edges, merges and kernels are first-class objects:
1. Time is a dataflow order, not a time vector.  Cross-op pipelines need no shared phase: Domino's layer-wide chunk
   loop is every family with a contiguous t0 digit on the sequence; async TP is chunked column / row projections with
   stream routes (both catalog-checked, §4).  B must give every op a time function and align them.
2. Communication routes are choices.  The same producer / consumer maps admit a direct gather, a hoisted
   redistribution or ring forwarding (relay); B derives one transfer per dependence, so forwarding through intermediate
   devices is not expressible as a dependence.
3. Merge order and site are choices (consumer fold vs chain passing; Mercury's partial passing to the partner is
   `chain`); in B the merge follows from mapping the reduction coordinate.
4. Kernels group tasks (carry across slots, group across families) independently of the maps.
5. Masks are per-instance task deletion and clipping; B needs the mask as an affine domain constraint (equivalent
   power, different encoding).

### 1.6 What a task-graph runtime needs

Per device a stream of block tasks (one op on a region) issued in dataflow order, with cross-device dependences (a task
waits for the transfers of its inputs; a relay waits for the slot that uses the block); block-region transfers (p2p or
grouped into collectives); merge tasks folding partial states (sum and online-softmax states) at arbitrary sites and
steps; persistent kernels carrying state across slots; symbolic instantiation (a family is a loop over slots x devices,
PaRSEC-PTG / Legion-index-launch style) rather than a materialized graph at full size.  Current runtime gaps in §7.

## 2. Space size (README §4 item 4)

### 2.1 Per-op formulas

Notation: op o with x = |X_o| splittable (non-inner) iteration axes; mesh dims u of size f_u.

- Spatial digit lists per dim (space.py:41-47): D_u = {none} + x single digits + j_u x(x-1) ordered joined pairs, j_u =
  #ordered factorizations of f_u into two factors from {2, 4}: j(2) = 0, j(4) = 1, j(8) = 2.
- Time digits given the spatial digit list P (space.py:50-57): tau(P) = 2x (unshifted, extents {2, 4}) +
  sum over non-empty Q in P of (x - |axes(Q)|) (shifted by Q, on an axis outside Q).  At most two (t0, t1):
  1 + tau + tau^2.
- **Skeletons** (spatial + time, no divisibility; space.py:179-189):
  N_sk(x, M) = sum over P in prod_u D_u of (1 + tau(P) + tau(P)^2).
  Flat 8 in closed form (space.py:192-196): N_sk = (1 + 2x + 4x^2) + x (1 + t1 + t1^2) + 2x(x-1) (1 + t2 + t2^2),
  t1 = 3x - 1, t2 = 5x - 4.  x = 1, 2, 3, 4: 14, 255, 1858, 7157 (flat 8); 28, 723, 7678, 40213 (2x4 = 4x2).
- **Signature entries** (per op: per-dim bound axes, loops with shift dims; space.py:199-211; non-causal ops):
  sigma(x, M) = sum over per-dim binding sets B (none, one axis, two axes when f_u >= 4) of
  1 + sum_a w_a + sum_{a<b} w_a w_b,  w_a = 2^{#dims binding an axis other than a}.
  x = 1, 2, 3, 4: 4, 25, 106, 313 (flat 8); 8, 105, 811, 3581 (2-D).
- **Families** per skeleton (space.py:101-113): layouts x rules; layouts = prod over axes with digits of
  #{(local extent in {none, 2, 4, 8}, zigzag if causal) dividing the axis}; rules = 2 (merge) if a live output is
  partial x 2 (own / carry) if timed x prod over inputs (1 + [timed] (hoist) + [one shifted time digit over the input,
  shifted off its axes] (relay)).
- Weights (space.py:248-257): 1 (where read) + prod_u (1 + #non-inner axes) placements, divisibility applied; G': per
  op +1 when optional (IR-0's convention); one optional fence: + log10(1 + |O|) (<= 1.8, not in the numbers below).
- Whole space: log10 #families <= sum_o log10(F_o + [o optional]) + sum_w log10 P_w; signatures (IR-0's measure):
  sum_o log10(sigma_o + [o optional]).  For causal ops sigma_o is enumerated with signature.py's own per-op routine on
  the instantiated tasks (space.py:126-137; its causal fill makes the closed rule wrong there, §8.3).

Checks (unit tests, §3): enumerated skeletons and signature entries equal N_sk and sigma for every op whose axes are all
divisible by 2^7 (the largest product one axis can take), on all three meshes (`test_counts_match_closed_forms`; 20+
ops per mesh); the analytic knob count equals the explicit enumeration of Family objects, each checked by
ir.check_family, for elementwise33 (x = 1) and rowwise31 (x = 2, partial output) on flat 8 and 2x4
(`test_multiplicity_matches_explicit_enumeration`).  Divisibility binds only on the 8 KV-head and 4 query-per-KV axes:
einsum9 / attention26 (x = 4) have 5,045 skeletons of 7,157 on flat 8 and 31,746 of 40,213 on 2-D.

Representative ops, full size (results/count_full_{0,1}.json, `ops`):

| op (x) | flat 8: skeletons / sigma / layouts / families | 2x4: skeletons / sigma / layouts / families |
|---|---|---|
| elementwise3 (1) | 14 / 4 / 105 / 393 | 28 / 8 / 217 / 793 |
| elementwise0 (2) | 255 / 25 / 7,453 / 29,389 | 723 / 105 / 21,701 / 85,925 |
| einsum38 (3, gate) | 1,858 / 106 / 163,601 / 2.92e6 | 7,678 / 811 / 769,649 / 1.38e7 |
| einsum9 (4, Q proj) | 5,045 / 242 / 260,145 / 4.63e6 | 31,746 / 3,128 / 2.32e6 / 4.16e7 |
| attention26 (4, causal) | 5,045 / 188 / 501,837 / 2.09e7 | 31,746 / 1,807 / 4.54e6 / 1.89e8 |

### 2.2 Substitution, 3 cases x 3 meshes

Full size (32K; results/count_full_{0,1,2}.json `cases`; 2x4 and 4x2 give identical counts: the per-dim options of a
2-dim and a 4-dim are the same whichever comes first).  Small instance: the same skeleton and signature counts (only the
head axes bind divisibility at both sizes), families within 0.6 in log10 (results/count_small_*.json).

| case | mesh | ops (optional) | log10 #families (plans with knobs) | log10 #signatures | IR-0 plans / signatures |
|---|---|---|---|---|---|
| C2 | flat 8 | 43 (22) | 209.3 | 67.8 | 112.2 / 38.3 |
| C2 | 2x4, 4x2 | 43 (22) | 238.0 | 100.1 | 139.8 / 61.4 |
| C3 | flat 8 | 21 (10) | 101.3 | 29.7 | 51.1 / 18.6 |
| C3 | 2x4, 4x2 | 21 (10) | 113.2 | 42.7 | 64.8 / 28.4 |
| C4 | flat 8 | 64 (32) | 310.5 | 97.5 | 164.3 / 57.0 |
| C4 | 2x4, 4x2 | 64 (32) | 351.3 | 142.8 | 205.5 / 89.8 |

IR-0 column: ir_0/NOTES.md §3.4 (32K).  C's signature measure exceeds IR-0's by 10^11.1 (C3 flat) to 10^53.0 (C4 2-D):
a second time level, time on mapped axes, two axes per dim (joined digits), shifts by sub-dims, axes below IR-0's
MIN_AXIS 4; IR-0 counts 2-D but its search builds 1-D only (search/problem.py:105).

## 3. Unit tests

`proto/ir_study/ir_c/test_ir_c.py`, 91 tests (small instance; README §5 env; 5 pytest processes in parallel, one thread
each, by `-k` group):

```
cd ~/aksolve/ir-study-20261206/ir_c/source && SRC=$PWD && PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider proto/ir_study/ir_c/test_ir_c.py -k "<group>"
```

| test | what | count |
|---|---|---|
| test_catalog_families[case-mesh] | every family x variant of catalog.families written as an IR C program (programs.py), inside the generated space (space.contains), lowered, check OK with error <= 1e-9, catalog.family == the family, every op's signature entry == space.op_entry | 9 (C2 11/15/15, C3 5/5/5, C4 56/76/76 variants) |
| test_knobs | zigzag (ring, pass-Q, AG-KV, fsdp+ring, ring|tpsp), carried ring, chunks 4 (async TP, Domino, C4 products, domino-layer) x 3 meshes | 36 |
| test_mercury_hybrid | C2, C4 x 3 meshes: check OK, family None, signature key == the reference generator's (catalog.generate(MERCURY_HYBRID)), inside the space | 6 |
| test_outside_the_catalog | heads x AG-KV (C2, C4 x 2-D), TP x SP (C3, C4 x 2-D), head-chunked Ulysses (C2 x 3), collective-matmul async TP (C3 x 3): check OK, family None, inside the space | 14 |
| test_rewrite_only_is_the_family_plus_a_rewrite | ring with the merged QKV GEMM (G'): family None, but same moves, shared loops and entries of common ops as the ring | 3 |
| test_rules_forbid / test_route_and_kernel_rules_forbid | C1-C7 raise Illegal naming the rule | 9 |
| test_counts_match_closed_forms | §2.1 | 3 |
| test_multiplicity_matches_explicit_enumeration | §2.1 | 2 |
| test_random_programs_of_the_space | 3 random programs per case x mesh drawn from the generator (random skeleton and knobs per op, space.sample_program): lowered, check OK, entries == op_entry, inside the space | 9 |

Result: 91 passed / 91 on the final code (results/logs/final_test_{c23,c4,knobs,misc,space}.log).  Wall 0:53-3:54 per
group.

## 4. Expressiveness: catalog, Mercury, new patterns (README §4 item 5)

### 4.1 Catalog coverage

Every family of `catalog.families(case, mesh)` (all variants) is an IR C program (programs.py `program`), lies inside
the generated space, lowers to a plan that passes check and is classified as that family (test_catalog_families,
test_knobs):

| case | flat 8 | 2x4 | 4x2 |
|---|---|---|---|
| C2 | 11/11 | 13/13 (15 variants: USP both orientations) | 13/13 (15) |
| C3 | 5/5 | 5/5 | 5/5 |
| C4 | 56/56 | 66/66 (76 variants) | 66/66 (76) |

No catalog pattern needed a rule outside the generator.  How the families read in IR C (programs.py:58-167):
SP / FSDP = one sequence digit per dim (+ weights placed by hidden-axis digits); Ulysses = KV-head digits on the
attention only; ring = sequence digits + a key time digit shifted by them, K / V relayed, `chain` (carried kernel knob:
kernel=carry); AG-KV = sequence digits, keys streamed; pass-Q = key digits + a query time digit shifted by them, Q
relayed, `consumer`; USP = a heads digit on the head dim, the sequence's digit on the head dim local (rank-order blocks
regrouped), a key time digit shifted by the other dim's sequence digit; TP+SP = model-axis digits; async TP = column /
row projections with a local 8 x time 2 strided chunking of the sequence (stream routes, `consumer` merges per chunk);
Domino = TP digits + one contiguous sequence time digit on every op (the pipeline across ops is dataflow); C4 products
= the two blocks' families + one fence at the block cut.

### 4.2 Mercury hybrid (positive control)

Representable on all three meshes, C2 and C4: check OK, family None, and the plan's signature key equals the reference
generator's plan (test_mercury_hybrid).  2x4 program (programs.py:90-105): heads digit 2 on a and 2 on b, a key digit 2
on b after it (b = 2 h01 + kv0, joined digits), queries t0 (2) shifted by the heads' b digit and t1 (2) shifted by the
key digit, `chain` merge (the partial passed to the partner), Q / K / V hoisted.  4x2 / flat: heads 4 on the 4-way part
(flat: joined with the key digit on u), one shifted query digit.  Reachable: every family of these programs is inside
the generated space (space.contains, asserted by the same test), i.e. a search over C's space would see it.  IR-0
cannot represent it on any mesh (ir_0/NOTES.md §2.4: a dim mapped twice, two serial loops).

### 4.3 Outside the catalog

Count: the generated space holds 10^67.8 / 10^100.1 (C2 flat / 2-D), 10^29.7 / 10^42.7 (C3), 10^97.5 / 10^142.8 (C4)
op-entry signature tuples (§2.2) against 11-13 / 5 / 56-66 catalog families: essentially all of it is uncatalogued.
Examples written, lowered and checked (test_outside_the_catalog; signatures in results/logs/smoke_extra.log):

| program | signature (key parts) | kind |
|---|---|---|
| collective-matmul async TP (C3, 3 meshes; programs.py:212-227) | gate / up / down: model axis on all dims, loop s shifted along all dims; input rotation; down-proj output partial-rotation; shared {input rotation, gate, up} and {partial rotation, down} | new (the catalog does not generate this form: NOTES_catalog §2) |
| head-chunked Ulysses (C2, 3 meshes; programs.py:196-209) | Q proj, Q RoPE, attention, O proj loop over the query heads per KV head; all-to-alls of Q and of the output in the same shared loop | new: a cross-op time loop over a non-sequence axis |
| heads x AG-KV (C2, C4, 2-D; programs.py:170-179) | attention a: KV heads, b: queries; all-to-all of Q, K, V and output | new 2-D hybrid (USP's ring replaced by an all-gather of K / V) |
| TP x SP (C3, C4, 2-D; programs.py:182-193) | GEMMs a: model axis, b: sequence; all-gather / reduce-scatter over both dims | new 2-D hybrid |
| ring + merged QKV GEMM (C2, 3 meshes; programs.py:230-247) | same moves, shared loops and entries as ring, different op set | the ring family plus a G' rewrite, not a new pattern |
| 27 random programs (test_random_programs_of_the_space) | random skeletons and knobs per op | arbitrary points of the space; all check OK |

The collective-matmul reduce-scatter ring ends one device past the owner (signature: an extra all-gather of the down
projection's output): a shifted time digit always starts at the device's own block, and C has no start offset (§8.1).

## 5. Build complexity (README §4 item 6)

Objects that need a price (results/count_full_*.json, C4; C2 / C3 in the same files):

| object | count C4 flat 8 / 2-D | price per object |
|---|---|---|
| family skeletons (spatial + time digits) | 51,665 / 256,839 | per slot and device the block shape: a library table lookup for contractions, roofline otherwise; O(slots x W) shapes, few distinct |
| family layouts (+ local digits, zigzag) | 2.82e6 / 1.98e7 | same, per layout |
| families (+ merge, kernel, route knobs) | 1.54e8 / 1.30e9 | not priced per family: routes / merges price on edges, kernels by dominance |
| edge layout pairs (spatial interfaces, time summed out) | 11,281 / 77,290 | bytes per (src, dst) by box intersection: O(W^2 x axes) with even splits in closed form |
| edge pipeline entries (edge x shared loop entry) | 952 / 952 | lag / tail profile from the two families' slot durations |
| aligned time-class pairs (if pipelines are priced per pair) | 2.86e6 / 2.34e7 | per pair, O(slots_p + slots_c) |
| naive interface pairs (full time structure per pair) | 1.29e8 / 3.26e9 | per pair, O(W^2 x slots_p x slots_c) |

Edges: 120 (C4), 85 (C2), 35 (C3) producer-consumer edges counting alternatives and boundary / weight sources.  IR-0
anchor (flat 8, 32K, C4): 4,387 candidates and 5,182 transfers per round, 558 kappas at 0.31 CPU s each, build 42-49 s
per round, total 117.2 s (ir_0/NOTES.md §5.1).  So at skeleton level C prices ~12x IR-0's candidates and ~2.2x its
transfers on flat 8 (2-D: 8.3x / 0.9x of IR-0's 2-D estimate), plus the pipeline entries; with every knob as its own
object it is 10^3-10^5 x more.  Generating the counts took <= 14 s per op on flat 8 and <= 75 s (the attention, exact
causal entries) on 2-D (results/logs/count_full_*.log), 2:53 per 2-D mesh in total, one thread.

## 6. Solver complexity (README §4 item 7)

### 6.1 Formulation (search design for C: one rule choice per family + graph-level constraints)

Variables: x_{o,r} in {0,1} per family option r of op o (sum_r x_{o,r} = use_o, use_o from the G' class-availability
rows as in IR-0); per edge e = (t, p, c) and per pair of interface classes (i of p's output t, j of c's input t)
y_{e,i,j} in {0,1}; continuous S_o, F_o (start, finish), T.
Rows:
- consistency (transportation): sum_j y_{e,i,j} = sum_{r: I_p(r) = i} x_{p,r} and sum_i y_{e,i,j} = sum_{r: I_c(r) = j}
  x_{c,r}, per class -- |I_p(e)| + |I_c(e)| rows per edge;
- duration: F_o >= S_o + sum_r d_{o,r} x_{o,r};
- precedence: S_c >= F_p + sum y_{e,i,j} comm_{e,i,j}  unless pipelined;
- pipelining (C's addition): pipe_{e,l} in {0,1} per edge and shared loop entry l (tensor axis, extent, shifted);
  pipe_{e,l} <= sum of x over p's and over c's options holding l; indicator pipe = 1 -> S_c >= S_p + slot_p + comm
  per slot, F_c >= F_p + slot_c (slot_p = sum_r x_{p,r} d_{p,r} / slots_{p,r}: linear);
- resources: T >= sum_o sum_r busy_{o,r,d,engine} x_{o,r} per device and engine (compute, each link class); T >= F_o.
- objective min T.

Sizes (count.py:89-126; three encodings, C4 full):

| encoding | variables | rows (core, + W x engines resource rows) | C4 flat 8 | C4 2-D |
|---|---|---|---|---|
| naive: x per family with every knob, y per full interface pair | sum F_o + sum_e I_p I_c + 2O + 1 | O + sum_e (I_p + I_c) + 2E + 2O | 2.83e8 vars / 2.05e5 rows | 4.56e9 / 9.21e5 |
| factored: x per layout, y per layout pair + per aligned time-class pair | sum L_o + sum_e L_p L_c + aligned + 2O + 1 | O + sum_e (L_p + L_c + T_p + T_c) + 2E + 2O | 5.70e6 / 7.06e4 | 4.33e7 / 1.81e5 |
| skeleton-level: x per skeleton (local / zigzag / kernel by dominance at pricing), y per layout pair, pipe per (edge, loop entry) | sum S_o + sum_e L_p L_c + P + 2O + 1 | O + sum_e (L_p + L_c) + 2P + 2E + 2O | 64,027 / 4,464 | 335,210 / 7,701 |

(O = ops 64, E = edges 120, P = pipe entries 952.)  IR-0 anchor: 17,588 variables, 84,370 rows (65% conflict families),
build + solve 117.2 s.  C2: 50,970 / 284,654 skeleton-level variables; C3: 12,954 / 50,117 (flat / 2-D).

### 6.2 Nonlinearity, big-M, mod

- mod: none in the MILP.  Every quasi-affine map with mod is a pre-instantiated rule; the solver picks among them.  (B
  would linearize t = j - i + P k, 0 <= t < P per mod; C pays in enumeration instead.)
- Products: none in the core rows; transfer and duration terms are linear in x / y.
- big-M: only the pipeline indicators (2 per pipe entry: 1,904 on C4), via Gurobi indicator constraints.
- The objective is a relaxation.  C's time is a dataflow (list) schedule: makespan = a max-plus function of the
  choices.  Critical path with pipeline lags + per-resource busy sums is a lower bound; the true makespan can exceed it
  by contention between overlapping families -- exactly the overlaps C adds.  An exact model is time-indexed per task
  (W x slots per family x horizon binaries per option): intractable at 32K.

### 6.3 Decomposability and clustering

The edge rows couple only adjacent families; the op graph of the layer is near series-parallel (residual + Q / K / V
branches), so with the resource rows dualized (Lagrangian) the rest is a DP over the DAG.  Clustering (expected, not
measured): identical layers share decisions (as IR-0, milp.py:242-257; nothing saved on one layer); chains of
contraction-free ops with identity edges could share one skeleton choice, which keeps pipelines (same time digits) but
removes per-op layout changes inside a chain.

### 6.4 No Gurobi solve

Not run.  Validating the encoding needs real per-pair transfer prices, and C's per-edge prices are not additive for
multi-consumer tensors (E_000050 read by the gate and up projections: fetched once in the lowered plan, priced twice by
pairwise y), which needs IR-0-style need / landing variables I did not design; a toy MILP over invented prices would
validate nothing about C.  Risk stated in §8.

## 7. Executability (README §4 item 8)

What C's plans need: per-device dataflow issue of block tasks of many ops (not op-at-a-time); region-addressed block
compute (an op on a sub-box, causal-clipped); block transfers between arbitrary devices, issued per slot and gated by
the slot that uses them (relay); partial-state folds at arbitrary sites and steps (consumer / chain); kernels carrying
state across slots for any contraction (carry); symbolic task families (slots x devices loops), not a materialized
graph.

Current runtime (autokernel/runtime) vs these needs:

| need | runtime | gap |
|---|---|---|
| dataflow issue of block tasks of many ops | one `op` task per op on the compute stream (runtime/lower.py:3-6); issue order by segment, one op per segment, topological inside (runtime/interp.py:9-11, :57-90; plan.py:46-50 segments) | no interleaving of different ops' blocks; time loops shared across ops (Domino, async TP's chunked collectives as C writes them, head-chunked Ulysses) impossible |
| region compute + rotation + partial folds | serial step programs for ONE op: rotation, accumulate, owner_acc / carry merges (mesh/steps.py:1-15, runtime/serial_exec.py), run one at a time, fenced at both ends (serial_exec.py:22-24) | covers single-loop families (ring, pass-Q); not two time levels (Mercury 2x4), not chain merges across ops, not relays feeding another op's loop |
| block transfers, merges at the receiver | 1-D / 2-D block transfers with sum / max / lse merges (runtime/xfer.py:1-8), host / fused folds (runtime/merge.py:1-5) | reusable as C's comm and merge task bodies |
| cross-device dependences | flags wait / write (runtime/sync.py, used by step_exec.py:9) | reusable; no generic per-task event graph across ranks |
| fused realizations on mesh sub-groups | NotImplementedError (runtime/lower.py:173) | needed by every 2-D C family |
| generated kernels with a contraction / carried state | carried state only inside serial attention bodies; windows contraction-free (ir_0 NOTES §4.2) | C's `carry` on other contractions (e.g. a chained O / down projection) and `group` kernels with contractions |

Plans needing generated kernels with a contraction or carried state: in C's space, every timed family of a contraction
op has a `carry` variant (13 contraction ops in C4: the einsum and attention ops incl. alternatives); among the checked programs only the carried ring (catalog knob) uses
one; all other evaluation programs use library kernels per task (kernel=own).

## 8. Findings, failures, limits

### 8.1 What C cannot express

1. Skewed / wavefront time (tau = i + j without mod), coefficients other than +-1, more than two time levels (B can).
2. Non-uniform blocks (load-balanced causal partitions with unequal sizes), per-device different decompositions.
3. A shift start offset: a shifted digit always starts at the device's own block, so a matmul-reduce-scatter ring ends
   one hop past the owner (collective-matmul async TP pays an extra move, §4.3).
4. Deferred merges (a consumer reading partials, IR-0 accept_partial): C folds before every read.
5. Recomputation (one op computed twice at different times) and G' per block (a different kernel for causal diagonal
   blocks): one family per op, one G' per class.
6. Communication executors (library collective vs copy engine vs Lamport vs in-kernel) and async depth: not in the
   grammar (`via` descriptive); IR-0 chooses realizations.
7. Kernel groups across families: in the IR (`group:<name>`), not enumerated by the generator (needs IR-0-style window
   proposals); communication issued inside kernels is not modeled.
8. Memory: dataflow issues everything as early as possible; only hoist vs stream / relay steers residency.
9. A shifted loop over a dim on which the op is replicated (IR-0 serial over an unmapped dim): a shift needs spatial
   digits.

### 8.2 Relation to IR-0 and SPMD

SPMD (R1-R6) = one spatial digit per dim, no time digits, `consumer` merges, stream routes, own kernels, G' = G: inside
C.  IR-0's tilings (one axis per dim + one serial loop of gsize(D) x c steps) map to a spatial digit per dim + a time
digit shifted by the digits of D + an unshifted chunk digit; its merge sites collective / owner_acc / carry map to
consumer / consumer / chain.  Not covered: IR-0's realizations (8.1.6), contraction-free fusion windows (8.1.7, not
enumerated), accept_partial (8.1.4).

### 8.3 Issues met in the frozen common layer (not edited; proposed fixes)

1. signature.py:265-275 classifies a chunked direct all-reduce (every receiver folds every chunk) as `reduce`: the
   completed boxes are neither all identical nor pairwise disjoint.  The catalog's Domino reads `all-reduce` only because
   Builder implements it as reduce-to-one + all-gather, which signature.py:280-285 recombines.  Fix: classify per
   distinct completed box (all receivers complete the same boxes -> all-reduce; boxes completed on different receivers
   disjoint -> reduce-scatter).  My `consumer` rule folds once per needed box and lets the other devices gather (also
   less traffic), which matches the catalog.
2. The causal fill (signature.py:89-100) makes a causal op's entry depend on more than its digits: with query and key
   axes both split spatially each binds the other's dims; with both looping the shifts mix; masked-away steps read as
   shifts.  Observed on random programs during development (those failing runs were not kept; the random-program test
   now checks every entry); space.op_entry calls signature.py's own per-op routine for causal ops instead of a closed
   rule.
3. plan.py: a Move copies a partial and nothing frees it, so a protocol in which a device passes its partial and later
   contributes again to the same block cannot be written (the stale copy would be folded twice, V1).  `chain` passes
   each device's folded partial once, after its last contribution.
4. Builder decides folds by what was emitted, check by what is held at the step (same-step earlier tasks included).  A
   lowering that emits in slot order with dataflow steps must schedule folds by step itself (lower.sweep).
5. Signature `shared` is step-interval overlap: matching the catalog's C4 products needs the fence the catalog places
   between the blocks (Builder.barrier); without it the MLP's first ops may overlap the attention block's loops.

### 8.4 Main risks

- Dominant cost: pricing edges with time structure.  Paired naively it is 1.3e8 (flat) / 3.3e9 (2-D) interface pairs
  for C4; factoring time out (layout pairs + per-entry pipeline binaries) brings it to IR-0's scale, but the timing is
  then a relaxation of the dataflow makespan, wrong in exactly the overlaps C adds.
- Knob blow-up: layouts 55-77x skeletons, rules 55-66x layouts (C4 flat / 2-D); dominance pruning of local / zigzag / kernel knobs is sound only
  without a memory cap.
- Per-edge prices are not additive for multi-consumer tensors; the MILP needs need / landing variables (not designed).
- Validation is small-instance only; the full size is counted, never lowered.

## 9. Report: code, evidence, reproduction

Code (this directory; LOC by `wc -l`): ir.py 208 (representation, rules, block math), lower.py 273 (lowering),
space.py 286 (generator, counts, closed forms, membership, sampling), programs.py 247 (evaluation programs), count.py 151
(space / MILP counts), test_ir_c.py 203 (tests); 1,368 total.

Evidence (results/ here; remote originals ~/aksolve/ir-study-20261206/ir_c/{logs,results}):
- tests: results/logs/final_test_{c23,c4,knobs,misc,space}.log (91 / 91);
- counts: results/count_{full,small}_{0,1,2}.json (mesh index into cases.MESHES), logs results/logs/count_*.log;
- development smoke runs (scripts kept remote, not part of the deliverable: ~/aksolve/ir-study-20261206/ir_c/
  smoke_all.py, smoke_extra.py): results/logs/smoke_{C2,C3,C4,extra}.log, with the signature descriptions quoted in
  §4.3; they predate the last lowering change (single contributions folded in place, lower.py:202-206), whose effect
  on heads x AG-KV (output all-to-all instead of a mislabelled reduce-scatter) is in
  results/logs/smoke_extra_heads_x_agkv_final.log; every program is re-checked on the final code by final_test_*.log.

Reproduction (pro6000): rsync the worktree (exclude .git) to ~/aksolve/ir-study-20261206/ir_c/source, then from
~/aksolve/ir-study-20261206/ir_c with the README §5 environment:
```
python -P proto/ir_study/ir_c/count.py {full|small} {0|1|2} OUT.json        # from source/, one thread, <= 3 min
python -P -m pytest -v -p no:cacheprovider proto/ir_study/ir_c/test_ir_c.py  # from source/, ~8 min serial
```
Code version: branch prototype/ir-study at fef7871 (git status: proto/ir_study/ir_{a..e}/ untracked; autokernel/ and
proto/ir_study/common/ unchanged, git diff empty).

## 10. Row of the big table (IR C, tile task graph)

| column | IR C |
|---|---|
| core form | per op a symbolic task family: digits (splits of non-inner axes) bound to mesh dims / time levels (shiftable by spatial digits) / local; dataflow time; derived communication tasks per edge by route (stream / hoist / relay) and merge tasks by rule (consumer / chain); kernels own / carry / group; G'; weight placement; fence (ir.py, lower.py) |
| catalog coverage (k/N) | C2 11/11, 13/13, 13/13; C3 5/5 x3; C4 56/56, 66/66, 66/66 (flat, 2x4, 4x2); all variants incl. knobs; every program inside the generated space (test_catalog_families, test_knobs) |
| Mercury control | representable on flat 8, 2x4, 4x2 (C2, C4; signature == the reference plan's) and reachable (every family inside the generated space) (test_mercury_hybrid) |
| uncatalogued reachable | 10^67.8 / 10^100.1 (C2 flat / 2-D), 10^29.7 / 10^42.7 (C3), 10^97.5 / 10^142.8 (C4) op-entry signatures vs 5-66 catalog families; checked examples: collective-matmul async TP, head-chunked Ulysses (cross-op loop over heads), heads x AG-KV and TP x SP on 2-D; ring + merged QKV = family + rewrite; 27 random programs |
| log10 space size (plans with knobs / signatures), 32K | C2 209.3 / 67.8 (flat), 238.0 / 100.1 (2x4 = 4x2); C3 101.3 / 29.7, 113.2 / 42.7; C4 310.5 / 97.5, 351.3 / 142.8 (IR-0: C4 164.3 / 57.0, 205.5 / 89.8) |
| objects to price (C4 flat / 2-D) | 51,665 / 256,839 skeletons (2.82e6 / 1.98e7 with layout knobs); 11,281 / 77,290 edge layout pairs; 952 pipeline entries; naive full-time-structure pairs 1.29e8 / 3.26e9 (IR-0: 4,387 candidates, 5,182 transfers per round, flat) |
| solver vars / rows | skeleton-level: sum S_o + sum_e L_p L_c + P + 2O + 1 = 64,027 / 335,210 vars; O + sum_e (L_p + L_c) + 2P + 2E + 2O = 4,464 / 7,701 core rows (+ resource rows); factored (layout knobs as vars): 5.70e6 / 4.33e7; naive: 2.83e8 / 4.56e9 (IR-0 anchor 17,588 / 84,370) |
| nonlinearity / decomposability / clustering | linear; no mod (maps pre-instantiated); big-M only in 2 indicator rows per pipeline entry (1,904); makespan model = critical path + resource sums, a relaxation of the dataflow schedule; edge rows local, resource rows global (Lagrangian -> DP over a near series-parallel DAG); clustering of identical layers / contraction-free chains expected, not measured |
| generated kernels with contraction / carried state | any timed contraction family has a carry variant (13 contraction ops in C4: the einsum and attention ops incl. alternatives); checked: carried ring only; other programs use library kernels per task |
| runtime gaps | op-at-a-time, segment-ordered issue (runtime/interp.py:9-11); serial step programs one op at a time, fenced (runtime/serial_exec.py:22-24); no cross-op loops, no 2-level loops, no chain merges across devices outside one serial op, no sub-group fused realizations (runtime/lower.py:173), no carried kernels beyond serial attention bodies |
| prototype LOC | 1,368 (ir 208, lower 273, space 286, programs 247, count 151, tests 203) |
| unit tests | 91 / 91 passed (results/logs/final_test_*.log) |
| main risks | edge pricing with time structure (naive pairing infeasible; factoring makes timing a relaxation exactly where C adds overlap); knob blow-up (55-77x layouts per skeleton, 55-66x rules per layout) needs dominance pruning; per-edge prices not additive for multi-consumer tensors (needs need / landing variables, not designed); signature fragility (causal fill, interval-overlap `shared`, catalog C4 needs a fence); small instance only |

## 11. egraph-v2 co-work (phase 3, BRIEF_phase3.md)

Worktree AutoKernel/egraph-v2, branch prototype/egraph-v2 (HEAD 3db47ae + uncommitted `proto/`), `common/` and
`autokernel/` not edited.  Python on pro6000 only, from `~/aksolve/egraph-v2/ir_c/source` (rsync of the worktree,
.git excluded), README §5 env line, at most 8 processes of one thread.  Results copied to `results/egraph_v2/` (§11.7).
Sections 1-10 describe the phase-1 IR and still hold; this section adds what the new e-graph needs.

### 11.0 Summary

| form | IR C | evidence |
|---|---|---|
| (a) absorbed MLA attention (two score parts, k = v = latent, K / V without heads, latent never split) | expressible as is | test_absorbed_attention 6/6; the absorbed catalog families (C5 3, C6 15, C7 4 per mesh) |
| (b) packed projection, direct-sum axis split per component | as is when the members share an axis outside the sum (Llama QKV, gate/up: split that axis); **no** for MLA's q_a (+) kv_a (no shared axis): C1 forbids a digit on the direct-sum axis (flagged INNER by mesh/pack.py:68) -- with extension X = component digit: log10 signature entries +1.7 (C5, C6 flat) / +2.4-2.5 (2-D), skeletons +16% / +21% (C5) | test_packed_projection_split_on_its_shared_axis 6/6, test_packed_direct_sum_split_is_illegal 3/3; §11.2 |
| (c) derived residents (W_UQ·W_UK, W_UV·W_O chosen through G', placed by the IR) | expressible as is | test_derived_residents 24/24 |
| (d) key-axis partials of a multi-part score attention (ring / split-KV over the latent) | expressible as is | test_key_partials_prefill 3/3, test_key_partials_decode 6/6 |

MLA coverage (k/N per mesh, the same on flat 8, 2x4, 4x2): C5 8/8, C6 40/40, C7 2/8 exact + 6/8 that differ from the
catalog plan only in the all-reduce implementation (§11.3).  Mercury hybrid on MLA: naive and absorbed, C5 / C6 x three
meshes, check OK, no family, signature equal to the reference generator's (12/12).

### 11.1 Task 0: the existing tests on the new tree

`test_ir_c.py` unchanged: 91 passed in 150.7 s (pro6000 `logs/task0_baseline.log`, copied to
`results/egraph_v2/logs/task0_baseline.log`).  No program needed adapting: none of IR C's programs used the removed
alternatives (the split-score attention over the RoPE halves, the RoPE hoist).  `ring_merged_qkv` (programs.py:261)
takes "a class whose alternative slices one tensor an einsum makes"; on the new e-graph those are the packing members
(restricts of the packed QKV product), so the test now exercises the packed QKV with its resident packed weight and
still passes.  Resident-choice lowering needed no fix: `place_params` (lower.py:149) places a class G' takes as its
resident by the parameter's name (where read, or by Program.params digits).

Fixed in my own code: `space.contains` cached the generated skeletons by (op name, mesh) (space.py:177); op names repeat
across the traced models (Llama's and DeepSeek's `elementwise0` differ), so a process that checks C5 then C7 got wrong
membership answers.  Key now (model, size, op, mesh).  Phase-1 numbers are unaffected (one model per process).

### 11.2 Task 1: the four execution forms

Programs (programs.py): `program(case, mesh, name, choice=None)` now takes a G' (`choice`) and the catalog's
`[absorb]` suffix (G' = catalog.through(case, catalog.absorbed(case)), as catalog.generate); `Writer` derives roles
under that G' and splits the key axis of an op that iterates the sequence only as keys (as catalog._Ctx.sp).  New
blocks: `aglatent` (the ops catalog._kv_side names computed replicated: no digit), `tp_block` (decode TP), 
`dp_attention` (decode DP attention, cache writes replicated), `dp` (= sp).  New programs: `precomputed`
(programs.py:282), `column_split` (:298), `split_kv` (:313).

**(a) Absorbed attention: as is.**  The absorbed op (C5 `N_4bf326a8df601140`, C7 `N_3d29baf179db38bd`) reads the
latent at both the key and the value slot (k = v one class, read once: lower.py:122 `dict.fromkeys`), K / V carry no
head axis, and its contract axes other than the key (`_att_<latent>`, the rope part `cat21`) are INNER, so C1 forbids a
digit on them: every task of a head-split family (tpsp[absorb], tp[absorb]) reads the whole latent of its keys, i.e.
K / V are broadcast over the head blocks by the derived gathers.  test_absorbed_attention (C5 tpsp[absorb], C7
tp[absorb]|tp x three meshes) asserts the e-graph form (score_parts, k = v, no head axis on K / V), check OK, no
Compute of the absorbed op restricting a non-key contract axis, and `Illegal C1` for a digit on the latent.

**(b) Packed projections.**
- Members sharing an axis outside the direct sum (the new e-graph keeps shared axes outside: NOTES_egraph_v2 §2.5):
  as is.  Llama's packed QKV (`_pk` = 4 (+) 1 (+) 1 query groups / K / V, KV-head axis shared) and packed gate / up
  (`_pk` = 1 (+) 1, intermediate axis shared) under TP+SP split the shared axis; with G' through the packed product
  and its packed weight as the resident (started where read), C2 / C3 x three meshes pass check and their moves and
  shared loops equal the tpsp plan's (the family plus a rewrite).
- MLA's packed q_a (+) kv_a (`_pk` = 128 (+) 64 (+) 8 small, 1536 (+) 512 (+) 64 full: the e-graph splits kv_a into the
  latent and k_pe weights before packing) has no axis outside the sum other than the tokens: **not expressible**.
  Rule: C1 (ir.py:93) admits digits only on non-inner axes, and mesh/pack.py:67-68 flags the sum and its components
  INNER (although the members' own axes q_lora and the latent are not); and IR C's block math (ir.py:153-170) cuts an
  axis contiguously, not per component.  test_packed_direct_sum_split_is_illegal asserts the shape (only the token
  axis is a non-inner free axis) and `Illegal C1`.  What IR C can do instead: the unpacked G' with each projection
  column-split in its own blocks (`column_split`: q_a over q_lora, kv_a over the latent, the 8-wide rope projection
  replicated: its axis is the INNER sum of the RoPE halves) passes check on three meshes -- per-component blocks exist
  only when the components are separate ops, so packing and the column split exclude each other.
- Extension X (proposed, not implemented): the **component digit** -- a digit on a direct-sum free axis of an einsum
  cuts every component c_j into n blocks, block i = U_j (off_j + [i |c_j| / n, (i + 1) |c_j| / n)); C2 per component
  (every |c_j| divisible by the digit product); C1 admits such axes.  Lowering is unchanged otherwise (boxes may hold
  several intervals); by code reading of check._unevaluable (not run), check would accept a cut of the packed product's
  `_pk` (its expression reads the packed weight by name, no Concat), but not of the member restricts (they address `_pk` by offset: NOTES_check limitation 3), which then
  follow with token digits or replicated.  Alternative on the e-graph side: pack.py inherits INNER from the members'
  axes, so the packed sum is non-inner and C1 stays as is (only the block math changes).
- Growth with X (measured: space.splittable(..., sums=True) and the per-component power-of-two cap `space.cap`
  (space.py:32-46), enumerated by count.py; full size): per op x_o -> x_o + s_o, s_o = its admissible direct-sum free
  axes, skeletons N_sk(x_o + s_o, M) and signature entries sigma(x_o + s_o, M) (§2.1 closed forms; enumeration applies
  the cap).  Ops that gain an axis: MLA the packed q_a / kv_a product (x 2 -> 3: skeletons 255 -> 1,857 flat, 723 ->
  7,677 2-D; entries 25 -> 106, 105 -> 811), the k_pe projection (its RoPE-half sum), kv_b_proj (K-nope (+) V per
  head); Llama the Q / K projections and the packed QKV product (head_dim is the direct sum of the RoPE halves) -- the
  general rule also admits those head_dim columns.  Per case (results/egraph_v2/count_full_<mesh>_<group>.json,
  `log10_signatures_sum`, `skeleton_vars_sum`):

  | case | flat 8: log10 entries / skeletons | 2x4 (= 4x2): log10 entries / skeletons |
  |---|---|---|
  | C2 | 52.4 -> 53.8 / 30,754 -> 51,439 | 77.5 -> 79.3 / 161,953 -> 314,505 |
  | C3 | 26.7 -> 26.7 / 10,534 -> 10,534 (gate / up: point components) | 38.6 / 39,472 unchanged |
  | C4 | 79.2 -> 80.5 / 41,288 -> 61,973 | 116.1 -> 117.9 / 201,425 -> 353,977 |
  | C5 | 99.0 -> 100.7 / 51,899 -> 60,390 | 142.1 -> 144.5 / 222,907 -> 269,333 |
  | C6 | 125.8 -> 127.5 / 62,433 -> 70,924 | 180.7 -> 183.2 / 262,379 -> 308,805 |
  | C7 | 138.6 -> 140.2 / 100,767 -> 115,830 | 205.4 -> 207.7 / 526,759 -> 638,719 |

**(c) Derived residents: as is.**  `precomputed(case, choice)` (programs.py:282): every class with a producer reading a
precomputed weight product (a resident class all of whose producers contract: catalog.through's rule) takes that
producer, the product its resident.  On G' = through(absorbed): q~ = q_a' (W_UQ·W_UK) and the O projection
O_lat (W_UV·W_O), both products residents (C5 `resident_E_000070`, `resident_E_000074`; C7 `..._E_000072`,
`..._E_000077`).  Placement is the program's: where read (the TP head blocks under tpsp / tp, whole under agkv /
dpattn) or by Program.params (block-sharded over heads; the readers that need more gather it).
test_derived_residents: C5 tpsp[absorb], agkv[absorb], C7 tp[absorb]|tp, dpattn[absorb]|tp x {where read, heads-sharded}
x three meshes = 24: check OK, inside the space, Plan.inputs holds both residents as placed, no op computes a product.

**(d) Key-axis partials of multi-part score attentions: as is.**  A digit on the key axis leaves the online-softmax
state partial; the merge rule folds it.  C5: ring[absorb] (key time digit shifted by the token digits, the latent and
k_pe relayed, `chain`: folded on the device) and pass-Q[absorb] (query time digit shifted by key digits, q~ / q_pe
relayed, `consumer`: partials moved to the query block's owner; no MLA pass-Q family in the catalog).  C7: `split_kv`
(the cache's key axis over the last mesh dim, heads over the others; `consumer`: partials moved to the readers' head
blocks and folded) on the absorbed attention and on the naive split-score one (`N_d94b7ad078f6260c` small), and the
Mercury schedule on the absorbed decode attention (heads x key halves, the batch rows as the shifted loop, `chain`
partial passing).  test_key_partials_prefill 3/3, test_key_partials_decode 6/6: check OK, partials merged (and moved
where stated), inside the space.

### 11.3 Task 2: MLA catalog coverage and the Mercury analogue

test_mla_catalog_families (C5 / C6 / C7 x three meshes): every family x variant of `catalog.families`, naive and
absorbed, as an IR C program, inside the generated space, lowered, check OK (tol 1e-9; observed <= 1.7e-14 over
the 222 development lowerings in `logs/smoke_*.log`, `logs/forms_*.log`), op entries == space.op_entry.

| case | families per mesh | `family` == name | differs only in the all-reduce implementation |
|---|---|---|---|
| C5 | 8 (5 naive + 3 absorbed) | 8 | 0 |
| C6 | 40 (25 + 15) | 40 | 0 |
| C7 | 8 (4 + 4) | 2 (dpattn\|dp, dpattn[absorb]\|dp) | 6 (every family with a `tp` part) |

Why C7's six differ (pro6000 `logs/c7_tp_diff.log`, all 18 = 6 x 3 meshes): a decode TP row projection (o_proj,
down_proj) leaves a partial that every device reads whole.  IR C's `consumer` merge folds each needed box once, at its
first reader, and the other readers gather the values (reduce + broadcast: 28 moves for tp|tp on the flat mesh); the
catalog's `_tp` fetches for all devices at once, so Builder.reduce sends every piece to every reader (direct all-reduce:
112 moves).  The signature classifies the single-receiver reduce as `all-reduce` (signature.py:271: one completed box is
"all identical") and the broadcast as an extra `all-gather`; its RS + AG recombination (signature.py:282) does not
cover it.  The test asserts the exact difference: same op entries and shared loops, the catalog's moves a subset, every
extra move an all-gather of a tensor both plans all-reduce over the same dims.  Two remedies: (i) common:
recombine a reduce completed on one receiver + an all-gather from it over the same dims into all-reduce (the
signature's own "implementation does not enter" rule); (ii) IR C: a third merge rule `every` (each reader folds every
piece) -- growth: per op with a partial live output the rule count x 3/2, log10 families +0.8 (C3) to +4.9 (C7)
(count.py `log10_families_every`; signatures unchanged).  Phase-1 Domino matched only because its chunked reduce
completes several boxes on one device (reduce-scatter + all-gather, recombined).

Mercury hybrid (test_mercury_hybrid_mla, 12/12): `program(case, mesh, MERCURY_HYBRID, choice)` on C5 / C6, naive and
under G' = through(absorbed), three meshes: inside the space, check OK, no family, signature key == the reference
generator's (`catalog.generate(..., MERCURY_HYBRID, choice=...)`).  On the absorbed form the head level no longer
splits K / V (no head axis): the hoisted latent key half is replicated in each head group.  Decode (C7): the same
program applies with the batch rows as the shifted loop (the decode attention's row axis is the batch), heads x key
halves with partial passing; it passes check, no family, inside the space (test_key_partials_decode).  The reference
generator has no valid decode plan: `_att_mercury` sizes the key halves by the token axis (catalog.py:375 with
`self.S` from catalog.py:158) -- right for prefill (s_k = s), wrong for decode (token b = 8, keys k = 64 small) (code
reading; not run).

### 11.4 Task 3: space and complexity, C5-C7 next to C2-C4

count.py now takes a group (`llama` C2-C4, `mla_prefill` C5-C6, `mla_decode` C7; per-op rows from the group's whole
case) and reports every total twice: G' over the whole e-graph (alternatives as optional ops, +1 each as IR-0; residents
as weight sources) and G' = the specification alone (`spec`).  The difference is the larger G''s share.  Formulas
(§2.1, §6.1, unchanged): log10 #families = sum_o log10(F_o + [optional]) + sum_w log10 P_w; signatures sum_o
log10(sigma_o + [optional]); skeleton-level MILP variables = sum_o S_o + sum_e L_p L_c + P + 2O + 1, rows = O + sum_e
(L_p + L_c) + 2P + 2E + 2O (+ W x engines resource rows); factored and naive as §6.1.  Full size (DeepSeek-V3 widths,
prefill 32K, decode batch 8 at an 8,192 cache; Llama 32K), new e-graph, run on pro6000 in 2:05 for all nine
(group x mesh) jobs (`logs/count_full_<mesh>_<group>.log`).  2x4 and 4x2 give equal numbers except log10 signatures of
C5 / C6 (+0.1 on 4x2: causal entries).

| case | mesh | G' | O (optional) | E | log10 fam / sig | sum S_o (skeletons) | layouts | sum L_p L_c | P | skeleton-level vars / rows | factored vars / rows | naive vars / rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | flat | e-graph | 34 (8) | 62 | 163.6 / 52.4 | 30,754 | 1.47e6 | 5,956 | 482 | 37,261 / 2,317 | 2.94e6 / 37,092 | 1.04e8 / 110,984 |
| C2 | flat | spec | 29 | 46 | 140.6 / 45.0 | 28,399 | 1.38e6 | 4,858 | 362 | 33,678 / 1,759 | 2.72e6 / 29,272 | 9.87e7 / 90,258 |
| C3 | flat | e-graph | 19 (6) | 31 | 91.7 / 26.7 | 10,534 | 7.40e5 | 1,537 | 188 | 12,298 / 929 | 1.02e6 / 15,007 | 1.91e7 / 35,757 |
| C3 | flat | spec | 15 | 22 | 71.3 / 20.5 | 7,911 | 5.58e5 | 999 | 128 | 9,069 / 637 | 7.30e5 / 9,872 | 1.35e7 / 23,513 |
| C4 | flat | e-graph | 53 (14) | 93 | 255.3 / 79.2 | 41,288 | 2.21e6 | 7,577 | 690 | 49,662 / 3,298 | 3.96e6 / 52,279 | 1.23e8 / 147,249 |
| C4 | flat | spec | 44 | 68 | 211.9 / 65.4 | 36,310 | 1.94e6 | 5,941 | 510 | 42,850 / 2,448 | 3.46e6 / 39,324 | 1.12e8 / 114,279 |
| C5 | flat | e-graph | 74 (25) | 150 | 348.4 / 99.0 | 51,899 | 5.63e6 | 9,365 | 905 | 62,318 / 4,513 | 9.49e6 / 88,194 | 4.35e8 / 236,631 |
| C5 | flat | spec | 55 | 80 | 240.2 / 67.8 | 19,787 | 1.38e6 | 3,168 | 474 | 23,540 / 2,219 | 2.00e6 / 27,436 | 4.31e7 / 65,997 |
| C6 | flat | e-graph | 93 (31) | 181 | 440.2 / 125.8 | 62,433 | 6.37e6 | 10,986 | 1,113 | 74,719 / 5,494 | 1.05e7 / 103,381 | 4.54e8 / 272,896 |
| C6 | flat | spec | 70 | 102 | 311.4 / 88.2 | 27,698 | 1.93e6 | 4,251 | 622 | 32,712 / 2,908 | 2.74e6 / 37,488 | 5.68e7 / 90,018 |
| C7 | flat | e-graph | 100 (37) | 215 | 418.8 / 138.6 | 100,767 | 4.52e6 | 21,131 | 1,535 | 123,634 / 7,606 | 1.23e7 / 151,787 | 6.18e8 / 484,887 |
| C7 | flat | spec | 72 | 108 | 268.3 / 89.3 | 33,613 | 9.03e5 | 5,847 | 672 | 40,277 / 3,195 | 2.18e6 / 39,566 | 8.73e7 / 110,753 |
| C2 | 2-D | e-graph | 34 (8) | 62 | 186.4 / 77.5 | 161,953 | 1.14e7 | 41,274 | 482 | 203,778 / 4,058 | 2.33e7 / 95,868 | 2.04e9 / 510,792 |
| C2 | 2-D | spec | 29 | 46 | 160.3 / 66.5 | 152,712 | 1.09e7 | 35,104 | 362 | 188,237 / 3,114 | 2.21e7 / 76,678 | 1.99e9 / 428,270 |
| C3 | 2-D | e-graph | 19 (6) | 31 | 102.8 / 38.6 | 39,472 | 3.33e6 | 8,398 | 188 | 48,097 / 1,520 | 4.91e6 / 37,322 | 1.35e8 / 131,983 |
| C3 | 2-D | spec | 15 | 22 | 79.8 / 29.6 | 29,625 | 2.50e6 | 5,408 | 128 | 35,192 / 1,030 | 3.48e6 / 24,367 | 9.10e7 / 86,369 |
| C4 | 2-D | e-graph | 53 (14) | 93 | 289.2 / 116.1 | 201,425 | 1.47e7 | 50,092 | 690 | 252,314 / 5,646 | 2.83e7 / 133,534 | 2.18e9 / 644,219 |
| C4 | 2-D | spec | 44 | 68 | 240.1 / 96.2 | 182,337 | 1.34e7 | 40,932 | 510 | 223,868 / 4,212 | 2.56e7 / 101,389 | 2.08e9 / 516,083 |
| C5 | 2-D | e-graph | 74 (25) | 150 | 389.3 / 142.1 | 222,907 | 3.45e7 | 59,069 | 905 | 283,030 / 7,681 | 6.30e7 / 224,938 | 3.96e9 / 974,213 |
| C5 | 2-D | spec | 55 | 80 | 267.5 / 98.3 | 70,375 | 6.07e6 | 16,618 | 474 | 87,578 / 3,437 | 9.91e6 / 64,782 | 3.05e8 / 232,739 |
| C6 | 2-D | e-graph | 93 (31) | 181 | 492.1 / 180.7 | 262,379 | 3.78e7 | 67,887 | 1,113 | 331,566 / 9,269 | 6.80e7 / 262,604 | 4.10e9 / 1.11e6 |
| C6 | 2-D | spec | 70 | 102 | 347.3 / 127.9 | 100,000 | 8.57e6 | 22,446 | 622 | 123,209 / 4,535 | 1.34e7 / 89,493 | 3.98e8 / 320,552 |
| C7 | 2-D | e-graph | 100 (37) | 215 | 478.0 / 205.4 | 526,759 | 4.26e7 | 143,339 | 1,535 | 671,834 / 13,446 | 9.46e7 / 388,445 | 1.15e10 / 2.20e6 |
| C7 | 2-D | spec | 72 | 108 | 307.1 / 134.5 | 145,163 | 5.70e6 | 34,036 | 672 | 180,016 / 5,105 | 1.29e7 / 96,050 | 1.41e9 / 448,135 |

(Substitution check, C6 flat e-graph: 62,433 + 10,986 + 1,113 + 2·93 + 1 = 74,719 variables; 93 + 2,627 (sum_e (L_p +
L_c), `rows_layout`) + 2·1,113 + 2·181 + 2·93 = 5,494 rows.)

Objects to price per case are the columns sum S_o (skeletons: per slot and device a block shape, library table for
contractions), layouts, sum L_p L_c (edge layout pairs: bytes per (src, dst) by box intersection), P (pipeline
entries); the JSONs also hold aligned time-class pairs (`pairs_aligned`: C6 flat 4.14e6, C7 2-D 5.18e7) and naive
full-time pairs (`pairs`: C7 2-D 1.06e10).

The larger G', explicitly (e-graph / spec):
- Llama (new e-graph: QKV and gate / up packings only, 9 alternatives on C4): C4 flat skeletons x1.14, skeleton-level
  variables x1.16 (42,850 -> 49,662), log10 signatures +13.8.  Against phase 1 (old e-graph, 64 ops, 32 optional): C4
  flat 97.5 -> 79.2 log10 signatures, 64,027 -> 49,662 variables, 4,464 -> 3,298 rows (§2.2, §6.1).
- MLA: the alternatives are contractions over four or five non-inner axes (q_lora and the latent are splittable,
  heads, tokens / cache): C5 flat skeletons x2.6 (19,787 -> 51,899), variables x2.6, rows x2.0, log10 signatures +31.2;
  C6 x2.3 variables, +37.6; C7 x3.1 (40,277 -> 123,634), +49.3; on 2-D x3.2 (C5), x2.7 (C6), x3.7 (C7: 180,016 ->
  671,834).  The 23 alternative ops of C6 hold 162,379 of its 262,379 2-D skeletons, led by q_a' (W_UQ·W_UK) and
  O_lat (W_UV·W_O) (40,213 each); C7's 28 hold 381,596 of 526,759, led by the "whole-key absorption" W_UQ·W_UK·Kc
  (x = 5, 137,565 = 26% of C7; the tree NOTES_egraph_v2 §8 item 1 says survives only on cut bytes)
  (`results/egraph_v2/logs/alternatives_full_2x4.log`).
- Against IR-0's anchor (Llama C4 32K flat, old e-graph: 17,588 variables, 84,370 rows): C's skeleton-level encoding is
  2.8x the variables for C4 now (49,662), 4.2x for C6 (74,719), 7.0x for C7 (123,634) on flat; rows stay below
  (3,298 / 5,494 / 7,606 core rows + resource rows).  Nonlinearity, big-M (2 indicator rows per pipeline entry: 2P =
  2,226 on C6, 3,070 on C7), decomposability: as §6.2-6.3.

### 11.5 What blocks / proposed fixes outside ir_c (not edited)

1. common/signature.py:271, :282: a partial reduced into one receiver and then all-gathered from it over the same dims
   reads as {all-reduce, all-gather}, not all-reduce (§11.3).  Fix: recombine it like reduce-scatter + all-gather.
2. common/catalog.py:375: `_att_mercury` sizes key halves with the token axis (catalog.py:158), so it has no valid
   decode plan.  Fix: `g.axes[R.key].size` for the key block.
3. autokernel/mesh/pack.py:67-68: packed sums and components are INNER even when the members' axes are not, which
   hides MLA's column split.  Fix: inherit INNER from the members' axes (then only IR C's block math needs the
   component digit).
4. common/check.py (NOTES_check limitation 3): a region cutting an axis a Restrict addresses by offset is unsupported,
   so with the component digit the packed product's members could not take component blocks themselves.

### 11.6 Tests

`proto/ir_study/ir_c/test_egraph_v2.py`, 69 tests (small instance, README §5 env, `-n 8`):

| test | what | count |
|---|---|---|
| test_mla_catalog_families[case-mesh] | §11.3 table | 9 |
| test_mercury_hybrid_mla | C5 / C6 x naive / absorbed x 3 meshes | 12 |
| test_absorbed_attention | (a) C5 tpsp[absorb], C7 tp[absorb]\|tp x 3 meshes | 6 |
| test_packed_projection_split_on_its_shared_axis | (b) C2 / C3 x 3 meshes | 6 |
| test_packed_direct_sum_split_is_illegal | (b) C5: Illegal C1, column_split passes | 3 |
| test_derived_residents | (c) 4 programs x {where read, heads-sharded} x 3 meshes | 24 |
| test_key_partials_prefill | (d) C5 ring[absorb], pass-Q[absorb] x 3 meshes | 3 |
| test_key_partials_decode | (d) C7 split-KV x {absorbed, naive split-score} x 3 meshes (+ Mercury decode on absorbed) | 6 |

```
cd ~/aksolve/egraph-v2/ir_c/source && SRC=$PWD && PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
~/ak_solve_env/bin/python -P -m pytest -n 8 -v -p no:cacheprovider proto/ir_study/ir_c/test_egraph_v2.py proto/ir_study/ir_c/test_ir_c.py
python -P proto/ir_study/ir_c/count.py full {0|1|2} OUT.json {llama|mla_prefill|mla_decode}   # same env, one thread each
```

Result on the final code (sha256 of `ir_c/*.py` concatenated: a7814d4b1c59bb40, same locally and remote): `160 passed
in 261.37s` (69 new + 91 phase-1; Python 3.11.14, pytest 9.2.0, xdist 3.8.0; `logs/final_tests.log`).

### 11.7 Code and evidence

Code changes (this directory only): programs.py 247 -> 323 lines (MLA blocks, G' / [absorb] in `program`, the e-graph
v2 programs), space.py 286 -> 294 (`splittable(sums)`, `cap`, the cache key), count.py 151 -> 174 (groups, spec-only
totals, extension counts), test_egraph_v2.py 207 (new); ir.py and lower.py unchanged; 1,682 lines in all.

Evidence (`results/egraph_v2/`; remote originals `~/aksolve/egraph-v2/ir_c/{logs,results}`):
- counts: `count_full_<mesh index>_<group>.json` (mesh index into cases.MESHES), logs `logs/count_full_*.log`;
- tests: `logs/task0_baseline.log` (91 / 91 before any change), `logs/final_tests.log`;
- C7 all-reduce difference: `logs/c7_tp_diff.log`; alternative ops by skeletons: `logs/alternatives_full_2x4.log`;
- development runs (every MLA family and form, errors, families): `logs/smoke_*.log`, `logs/forms_*.log`; they predate
  the space.contains cache fix (§11.1), so their `outside=` lists for C7 / C2 are that collision, not results;
- structure dumps of C6 / C7 (ops, axes with flags and direct sums, alternatives, through(absorbed)):
  `logs/explore_C6.log`, `logs/explore_C7.log` (development probes, kept remote: `~/aksolve/egraph-v2/ir_c/*.py`).
