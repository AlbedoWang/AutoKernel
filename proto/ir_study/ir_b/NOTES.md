# IR-B: space-time mapping (piecewise quasi-affine, with mod) -- design and report

IR-B subagent, 2026-12-06.  Scope (user): no full problem build, no full search; unit tests on the small instance,
formulas, a toy Gurobi solve only to validate an encoding.  Code: worktree `ir-study`, branch prototype/ir-study at
fef7871; this work adds only `proto/ir_study/ir_b/` (untracked); `common/` and `autokernel/` unchanged (`git diff --stat
-- proto/ir_study/common autokernel` empty).  Runs: pro6000, CPU, README §5 environment (`run.sh`), source rsynced to
`~/aksolve/ir-study-20261206/ir_b/source`; logs `~/aksolve/ir-study-20261206/ir_b/logs/`, copies in `results/logs/`.

Files: `ir.py` (representation, Theta evaluation, structural rules), `lower.py` (lowering to common.plan.Plan,
derived communication and merges, legality), `space.py` (the bounded space generated from the primitives, its count,
the per-op signature projection), `witness.py` (evaluation side: catalog families, Mercury, uncatalogued compositions
written as IR-B programs), `test_ir_b.py`, `count.py` (space size per case x mesh), `toy_milp.py` (Gurobi encoding
check), `probes.py` (the measurements below that the tests only assert), `run.sh`, `results/`.

## 1. The representation

### 1.1 Syntax

A program (`ir.Program`) = G' (`choice`), one map Theta_o per computed op (`ops`), a statement nest (`nest`: groups
of ops, contiguous in topological order, that share their level-1 time loop), parameter starts (`params`).

Theta_o (`ir.OpMap`) is a set of digits.  Every split axis a of o carries a block index j_a in mixed radix, digits
most significant first (`AxisMap.digits`); a digit is the quasi-affine function floor(j_a / r) mod b.  Each digit has a
target:
- `("mesh", u, k)`: mesh digit k of dim u (each dim factorized into digits, `OpMap.mesh_digits`, e.g. 8 = 2 x 4);
- `("time", l)`: time level l in {1, 2}, optionally skewed by mesh digits (`Digit.skew`);
- `("local",)`: several blocks on one device at one step (block-cyclic orders, intra-device blocking).

and per axis an optional fold (`AxisMap.fold`, zigzag).  Further fields: `merge` ("owner" | "carry"), `comm`
(input -> the time level at which it is fetched; 0 = before the op's loops), `kernel` (launch label), `carry` (time
levels one launch spans).

### 1.2 Semantics: Theta_o(j) = (devices, time, launch)

- device: coordinate along dim u = the mixed-radix number of u's mesh digits; mesh digit (u, k) = the value of the
  axis digit placed on it; a mesh digit nobody takes replicates the block along it (the map is then a relation).
- time: t_l = (j_digit - sum_k r_k dev_digit_k) mod P for a digit of size P on level l skewed by mesh digits
  dev_digit_k (mixed radix r_k); unskewed: t_l = j_digit.  The mod is what makes rotations (rings) quasi-affine.
- statement schedule (2d+1 form): key = (beta_0, t_1 shared, beta_1, t_1, t_2) -- ops of one nest share t_1 and are
  ordered by beta_1 inside it (lower.py:87-94).
- pieces: a fold makes the map piecewise in the data position c of the block: digits (h, r) <-> c = r (h = 0) or
  n - 1 - r (h = 1); two affine pieces (ir.py:166-169).
- launch: id = (label, beta_0, the time coordinates not carried) (lower.py:199-201).
- causal ops: a block's key range is clipped to its last query (masked contributions need no Compute); a fully masked
  block is kept as `masked` and computes nothing (ir.py:188-196).

Example (C2, mesh 2x4, `witness._attention`): ring = `s: [mesh a, mesh b]`, `s_k: [time 1 size 8 skewed by (a, b)]`;
Mercury fig. 13 = mesh digits a = (2), b = (2, 2); `kv heads: [mesh a, mesh b.0]`, `s_k: [mesh b.1]`,
`s: [time 1 skewed by b.0, time 2 skewed by b.1]`, merge carry, every input fetched at level 0.

### 1.3 What is derived (lower.py, using common/builders.Builder for tracking and emission)

- Steps: groups run in key order; per device one group after the other (step > the device's previous group), each
  at the earliest step its inputs allow (ASAP compaction of the Theta order) (lower.py:191-215).
- Data: a group's inputs are fetched during the device's previous group (double buffering): forwarded from the
  device that read the same block in the op's latest earlier group (the image of the reuse direction under Theta: a
  rotation / systolic shift), else moved directly from the devices that created them (`Builder.fetch`: all-gather,
  all-to-all, permutation) (lower.py:217-259).  Rotating inputs of a fully masked block are still fetched
  (pass-through), so the reuse chain survives causal skipping (`ir.rotating`, lower.py:146-149).
- Merges (contract algebra of `mesh.partial`, via Builder.merge): "owner" folds partial pieces at the devices that
  read the values; a part read by k devices is cut into k slices, one per reader, and the others gather it (all-reduce
  as RS + AG) (lower.py:327-344); "carry" passes the accumulator to the next contributor in key order (in place when
  it is the same device) (lower.py:279-294).  Of a replicated block, one replica sends (lower.py:346-355).  Pieces
  that only meet pieces of their own device fold as they appear; pieces from other devices fold when a reader needs
  the values (lower.py:305-318) -- see section 9, finding 4.
- Parameters start where their readers need them, or block-sharded along one axis over all devices (FSDP), then
  gathered (lower.py:174-189).  I/O contract: Builder places the inputs; outputs are fetched to the contract at the end.

### 1.4 Legality (rules that reject programs; `test_rules_reject_programs`)

Structural (`ir.mesh_problems`, ir.py:106-149): a splittable axis (iteration axis, not INNER: ir.py:118), blocks divide
the axis (:120), fold only on a causal axis with a leading local digit of size 2 (:122), each mesh digit taken at most
once with its size (:127), skews are mesh numbers of the digit's size over taken digits (:137, :140), level 2 needs
level 1 (:142), no split contraction on a replicated op (contributions would be computed twice, V1) (:144).
Schedule (`lower.py`): nest groups contiguous with one level-1 trip count (:82, :85); every dependence goes forward
in the key order (`dependences`, :111-128, raised at :155); carry needs one contributor per time (:143).

### 1.5 Bounds (`space.py`) and where they differ from the shared ones

| bound | IR-B | shared bound |
|---|---|---|
| meshes | the three of cases.MESHES, each dim factorized into ordered digits from {2, 4, 8} (`FACTORS`, space.py:17) | same meshes |
| split factors | block count per axis = product of its digits; mesh digits {2, 4, 8}, chunk digits {2, 4}, skewed time digit = its skew's size (2, 4, 8), local digit {2, 4} | {mesh sizes, 2, 4} |
| time | at most 2 levels; chunk count {2, 4} unskewed, a rotation has the size of its skew (up to 8) | chunk counts {1, 2, 4}, <= 2 levels |
| per axis | at most one local digit (either end) or a fold; space-major or time-major order | -- |
| G' | one producer per class of Case.alternatives, consistent per op | same |
| global | params: replicated-where-used or sharded along one non-INNER axis divisible by 8; nests and launch windows: contiguous runs (2^(n-1) each, upper bound) | -- |

A rotation's step count is the size of the mesh digits it rotates over (8 for a ring on 8 devices), outside the
shared {1, 2, 4}: the shared bound counts chunks, a ring's steps are fixed by the mesh.  Not enumerated (the form
expresses them): skew direction (t = (j + dev) mod P; signature-invisible), retiming constants (t_1 + delta), more
than two pieces, digit orders other than the two listed.

### 1.6 Lowering to common.plan.Plan

Every non-masked block instance -> one Compute(dev, op, region, step, launch id) per device; derived moves -> Move
(values, or partials with their coverage); folds -> Merge.  Plan.inputs = the I/O contract + the parameter starts;
Plan.choice = G'.  The checker executes the plan (V1-V4, fp64).

## 2. Expressiveness

### 2.1 Catalog coverage (small instance; `test_catalog_families`, `test_knobs_keep_the_family`)

Every family of common/catalog.families, every variant (USP both head dims), written as an IR-B program
(`witness.program`), every op map a member of the generated space (`space.admissible`), lowered, `check` ok (no
violation, error <= 1e-6), `family` == name.  `probes.py plans` over all 296 plans of this section and the next two
(264 catalog, 6 Mercury, 26 uncatalogued): all ok, max output error 3.6e-16 (`results/logs/probes_plans_*.log`):

| case | flat 8 | 2x4 | 4x2 |
|---|---|---|---|
| C2 | 11/11 | 13/13 (15 plans) | 13/13 (15 plans) |
| C3 | 5/5 | 5/5 | 5/5 |
| C4 | 56/56 | 66/66 (76 plans) | 66/66 (76 plans) |

Knobs (zigzag for ring / passq / agkv / fsdp+ring / ring|tpsp, carried ring state, chunks 4 for asynctp / domino /
domino-layer) x 3 meshes: 36/36 keep the family; the carried ring reports a multi-step launch with a contraction.
Evidence: `results/logs/test_ir_b.log` (67 passed).  How each family is written (witness.py:84-162): sp = s over all
mesh digits; ulysses = head axes over all digits; agkv = s over all digits, keys clipped; ring = s over all digits,
s_k on a time digit skewed by all mesh digits; passq = s_k over all digits, s rotating, merge owner; usp = heads on
the head dim, s / s_k cyclic (local digit of the head dim's size, most significant) with s_k rotating over the ring
dim, merge carry; tpsp = model axes over all digits; asynctp = tpsp + a chunk digit on s for the column projections
(one nest) and the row projections; domino = model axes over all digits, every op a chunk digit on s, one nest of all
ops; fsdp+X = X + weights sharded along the hidden axis.  C4 A|M = the union of the two block programs (no barrier is
needed: the strict per-device order of the statement schedule keeps the two nests apart).

### 2.2 Mercury hybrid (positive control)

Representable on all three meshes and inside the bounded space (every op admissible); on C2 and C4 x 3 meshes the
lowered plan passes check, `family` is None, and its signature key is identical to the signature key of
catalog.generate(MERCURY_HYBRID) (`test_mercury_hybrid`, 6/6).  Fig. 13 on 2x4 needs two features IR-0 lacks (a
mesh dim split into two digits taken by two axes: H01, KV0 on b; two time levels each skewed by a different digit)
plus carry merges (which IR-0 has).  On 2x4 the catalog plan fetches every device's inputs before the loop; the IR-B program states
this with fetch level 0 for Q, K, V (with the per-step default, devices whose first step is fully masked fetched K / V
inside the loop and the signature gained the all-to-alls of K and V as shared members: `results/logs/test_ir_b_try1.log`,
test_mercury_hybrid[mesh1-*], an earlier run of this work).

### 2.3 Uncatalogued compositions (`test_uncatalogued_compositions`, 9/9; `results/logs/probes_plans_*.log`)

| name | cases x meshes | what it is | family | IR-0 |
|---|---|---|---|---|
| collective-matmul | C2, C3, C4 x 3 | TP; every projection loops over sequence blocks in a rotation (column: the input rows rotate, `rotation`; row: each step's partial rows go to their owner, classified `partial-rotation`); on 2-D a two-level torus rotation (level 1 skewed by a, level 2 by b) | None (catalog NOTES §2: the collective-matmul form is not generated) | flat / one-level: a serial loop (ir_0 NOTES §2.1 async TP); two levels: no (mesh/ir.py:761-762) |
| usp-on-flat | C2, C4 flat | the flat dim factorized 2 x 4: heads on the 2-digit, a key ring on the 4-digit, cyclic s | None (USP is N/A on flat) | no: one axis per dim (mesh/ir.py:716-717) |
| passq-carry | C2, C4 x 3 | pass-Q whose partial outputs travel with Q (carry) and are moved to their owner at the end: adds an all-to-all of the attention output | None | merge site carry exists (search/space.py:17) |
| tpsp-merged-qkv | C2, C3, C4 x 3 | tpsp with G' = the merged column projections (QKV, gate/up) | None -- a catalog family + a rewrite (README §4.5) | yes (G' joint) |

### 2.4 Containment

- SPMD (R1-R6): frames with one axis per unfactorized mesh digit, no time digit, no local digit, merge owner, G' = G:
  the sp / tpsp / ulysses / agkv / fsdp witnesses are such programs.
- IR-0 (ir_0 NOTES §1.2) maps into IR-B digit by digit: a mapped axis over dims D = mesh digits of D on that axis;
  Dist zigzag = fold; the serial loop (x, c, D) in gsize(D) * c steps = a time digit on x skewed by D's digits and a
  chunk digit c; merge sites collective / owner_acc = owner, carry = carry; contraction-free windows = launch labels;
  G' = choice.  Not in IR-B: IR-0's transfer realizations (lib / async depth / Lamport / pushes: implementation knobs
  of a move, mesh_problem.py per ir_0 NOTES §1.3) and the `routed` Dist (mesh/ir.py:257, MoE dispatch) -- not used by
  this layer.  This is an argument from the definitions; only the catalog plans were lowered from both sides.

### 2.5 What IR-B cannot express (results, not fixed)

1. Placements that are not quasi-affine in the block coordinates: data-dependent routing (MoE dispatch), runtime
   load balancing, arbitrary device orders beyond mixed radix + fold (e.g. a snake order on a 2-D torus needs more
   pieces).
2. Uneven or data-dependent split points (only even blocks of the radix).
3. The realization of a move: derived (direct, reuse-chain forwarding, RS + AG), not chosen; ring vs direct are the
   same signature but not the same cost.
4. Overlap that needs retiming: the statement schedule is strict per device, so Domino's chunk-k all-reduce is
   followed by its own consumer with no compute in between; the overlap Domino exists for needs t_1 + delta on the ops
   after the row projection (a constant term the quasi-affine form has; not implemented / enumerated).  The Domino
   plans here match the signature (which does not see overlap), not the overlap.
5. A launch fusing ops at one step: Builder makes an output readable at the next step, so a fused launch spans steps
   (kernel ids only; nothing is priced).

## 3. Space size

### 3.1 Formulas (space.py; derivation)

Notation: op o, E_o its splittable axes (non-INNER, size > 1), e = |E_o|; mesh dims u with sizes S_u, Phi(S) the
ordered factorizations of S into {2, 4, 8} (|Phi(2)| = 1, |Phi(4)| = 2, |Phi(8)| = 4); phi a choice per dim with
d(phi) digits.

Frames (what fixes the op's signature entry: mesh digits, their axes, time levels), `space.frames`:

    F_o = sum_phi sum_{alpha in (E_o + {none})^d(phi)} sum_{tau in T(alpha)} [blocks divide] [no split contraction if replicated]
    T(alpha) = {()} + T1 + T1 x T1,  |T1| = 2e (chunks {2,4}) + e (2^p(alpha) - 1) (skews by non-empty sets of the p placed digits)
    F_o <= sum_phi (e + 1)^d(phi) (1 + T1 + T1^2),  T1 <= e (2^d(phi) + 1)

Completions (local digit, its end, space / time order, fold) per frame, `space.completion_count`:

    C(frame) = prod_{a in E_o} o_a (1 + sum_{l in {2,4}, l | f_a} e_a + [a causal, 2 | f_a, k_a > 0])
    o_a = 1 + [k_a^s k_a^t > 0],  e_a = 1 + [k_a > 0],  k_a = k_a^s + k_a^t,  f_a = |a| / prod(digits of a)   (c_a <= 12)

Programs per op and per case:

    K_o = sum_frames C(frame) * (1 + [split contraction and L > 0]) * (L + 1)^{inputs_o} * 2^L        (merge, fetch level, carried launch)
    #programs = sum_{G'} prod_{o in G'} K_o * prod_params (1 + shardable axes) * 2^(n-1) (nests) * 2^(n-1) (launch windows)

Signature entries per op (bindings per dim, loops with shift dims; `space.projection`):

    sig_o = |{projection(frame)}| <= prod_u B_u * Lambda,  B_u = sum_{j <= log2 S_u} C(e, j),  Lambda <= 1 + e 2^|U| + (e 2^|U|)^2
    #signatures >= sum_{G'} prod_{o in G'} sig_o     (ops part only; moves and shared loops can only split it further)

Shift rule of the projection: a loop on axis a is shifted along u iff one of its skew digits lies on u and is not
taken by a (devices differing in that digit visit the same set in another order) (space.py:100-107).

Substitution of the upper bounds for the attention (e = 4): flat F <= 5*157 + 2*25*421 + 125*1333 = 188,460 (exact
73,565); 2-D F <= 25*421 + 125*1333 = 177,150 (exact 68,560).  sig: flat <= 15 * 73 = 1,095 (exact 427); 2-D <= 5 * 11 *
273 = 15,015 (exact 3,044).

### 3.2 Checks of the formulas

- `test_completion_count_is_the_enumeration` (3 meshes): for every frame of three ops of C3 the completion count
  equals the number of OpMaps `space.completions` enumerates (elementwise29, rowwise31, elementwise43).
- `test_frame_projection_is_the_signature_entry` (3 meshes): 12 random frames each of attention26, einsum27,
  elementwise0 on C2 inserted into an otherwise-agkv program: all 108 lowered plans pass check; for the two non-causal
  ops the signature entry equals the projection exactly (72/72); for the causal attention the loop axes are equal
  and the projected bindings are contained, but the entry itself differed in 7 of 36 samples
  (`results/logs/probes_causal.log`; the signature
  normalizes each causal block by the keys / queries the mask removes per step, which binds s_k along a dim that
  only splits queries, and adds or removes shifts when masked steps are skipped) -- `sig_o` of causal ops is an
  approximation of their true signature entries.
- Every witness op map (all families, Mercury, uncatalogued) is admissible.

### 3.3 Substitution (`count.py`; `results/count_{small,full}.json`, `results/logs/count_{small,full}.log`)

Per op (small instance; full size: frames up to +8, sig identical, log10 K within 0.05):

| op | flat: frames / sig / log10 K | 2x4 = 4x2: frames / sig / log10 K | IR-0 attention signatures (ir_0 NOTES 4.1) |
|---|---|---|---|
| attention26 (e = 4) | 73,565 / 427 / 9.82 | 68,560 / 3,044 / 9.79 | flat 11, 2-D 127 |
| einsum9 (e = 4) | 73,565 / 427 / 9.26 | 68,560 / 3,044 / 9.24 | |
| einsum27 (e = 4) | 69,245 / 405 / 9.27 | 64,504 / 2,871 / 9.25 | |
| einsum42 (e = 3) | 27,060 / 122 / 8.67 | 24,408 / 700 / 8.64 | |
| elementwise0 (e = 2) | 5,728 / 25 / 6.65 | 4,988 / 105 / 6.60 | |
| elementwise3 (e = 1) | 374 / 4 / 4.60 | 292 / 8 / 4.51 | |

Per case (log10; G' = all consistent choices: C2 256, C3 16, C4 4,096):

| size / mesh | programs C2 / C3 / C4 | signatures >= C2 / C3 / C4 | at G' = Case.choice | IR-0: plans <= / signatures <= (C2 / C3 / C4, 32K) |
|---|---|---|---|---|
| small flat 8 | 269.2 / 127.1 / 396.8 | 58.5 / 23.8 / 82.3 | 48.0 / 20.6 / 68.7 | |
| full flat 8 | 269.5 / 127.3 / 397.3 | 58.5 / 23.8 / 82.3 | 48.0 / 20.6 / 68.7 | 112.2 / 51.1 / 164.3 ; 38.3 / 18.6 / 57.0 |
| small 2x4 = 4x2 | 267.7 / 126.2 / 394.5 | 81.5 / 33.7 / 115.2 | 67.0 / 29.3 / 96.3 | |
| full 2x4 = 4x2 | 267.9 / 126.4 / 394.9 | 81.5 / 33.7 / 115.2 | 67.0 / 29.3 / 96.3 | 139.8 / 64.8 / 205.5 ; 61.4 / 28.4 / 89.8 |

The program count is dominated by completions and knobs (local digits, orders, fetch levels: ~10^4-10^6 per op on
top of the frames); the signature bound by bindings x loops per op.  2x4 and 4x2 give the same numbers (the digit
factorizations are symmetric).  Flat 8 has more programs than 2-D (four factorizations of 8 against two of 2 x 4) but
fewer signatures (one dim to bind).

## 4. New-pattern potential

- Signatures outside the catalog: >= 10^82.3 (C4 flat) / 10^115.2 (C4 2-D) minus 56 / 66 catalog families; at G' =
  Case.choice alone (excluding "family + rewrite" plans) >= 10^68.7 / 10^96.3.  Caveat: the causal ops' entries are
  approximate (section 3.2), and moves can only split these classes further.
- Mercury: representable and reachable (in the bounded space; a solver selecting over the space can pick it).
- Examples lowered and checked: section 2.3.  Of these, tpsp-merged-qkv is a catalog family + a rewrite; the other
  three are new structures (collective matmul with a torus rotation on 2-D, a two-axis dim on the flat mesh, a
  carry-merged pass-Q).
- Kinds of structure IR-0 excludes and IR-B generates: several axes on one dim (digits), two time loops per op
  (Mercury, torus rotations), loops over a mapped axis (time-major / space-major digits of one axis), loops shared
  across ops (nests: Domino, async TP groups), cyclic orders, contractions inside launches (labels, carried state).

## 5. Build complexity (objects to price)

| object | count formula | C4 flat | C4 2-D | price per object |
|---|---|---|---|---|
| op schedule (one Theta_o) | sum_o K_o (all), sum_o F_o (frames), sum_o sig_o | 10^10.86 / 588,358 / 3,335 | 10^10.84 / 535,454 / 20,018 | roofline per block x blocks per device per step: O(B_o) |
| transfer (tensor, reader, producer layout class, reader need class) | sum_(t, c) L_t N_(t, c) | 218,685 | 8,863,310 | dependence analysis O(B_p B_c) box intersections |
| shared-loop group | contiguous runs <= n(n-1)/2 | 2,016 (n = 64) | 2,016 | pipeline of its members |

L_t / N_(t,c) are frame projections onto the tensor's axes (`count.classes_of`), a lower bound: local digits, orders
and folds change the derived moves too: USP (head dim a, 2x4) in the cyclic order has its all-to-alls over a only and is
`usp`; the same frame in block order has them over a and b and is no family (`probes.py usp`,
`results/logs/probes_usp.log`) -- so a price-faithful build needs layout-level classes, more than these.  Measured
derivation cost: `lower()` of a whole plan on the small instance, median 0.070 s (C4 flat, 61 plans), 0.082 s (C4
2x4, 80), max 0.31 s (`results/logs/probes_plans_C4_*.log`, one process each, pro6000 CPU); a C4 plan of G' =
Case.choice has 53 (tensor, reader) edges, so <= 1.5 ms per edge (the plan time also covers the op schedules).
Expected, not measured: 8.9 x 10^6 transfer objects x 1.5 ms ~ 3.7 CPU-hours per 2-D C4 build at signature-level
classes.  The derivation's cost is independent of the axis sizes (interval arithmetic on blocks), so full size
equals small size per object.  IR-0 anchor (flat8 32K, one layer): 558 kappas per round, 3,676 candidates and 12,014
transfers built, build + solve 117.2 s (ir_0 NOTES §3.3, §5.1).

## 6. Solver complexity

S1 -- enumeration of Theta classes + selection MILP (the only tractable form here).
- Variables: x_(o,theta) one per class kept per op (sig_o .. F_o .. K_o), y_(t,l,nu) one per transfer object,
  z_run per shared-loop run, IR-0-style segment timeline.  Rows: per op cover (sum x = use), per tensor the
  aggregated linking sum_nu y = sum_{theta in l} x_p and sum_l y = sum_{theta in nu} x_c (L_t + N_t rows), run
  membership (member x run), timeline rows.  Substitution (signature-level classes): C4 flat |x| = 3,335, |y| =
  218,685; C4 2-D |x| = 20,018, |y| = 8,863,310 -- 12x and 500x the IR-0 anchor's 17,588 variables (84,370 rows).
  At frame level |x| = 588,358 / 535,454.
- Nonlinearity: the selection is linear; the timeline is not additive (a rotation's makespan is a max over devices
  and steps; a nest's is a pipeline over members) -> Max constraints or IR-0's segment relaxation; no mod in the
  model (mod is inside the enumerated classes, evaluated when pricing).
- Decomposability: by tensor edges as IR-0; nests couple contiguous runs.  Clustering: one layer, nothing repeated
  (as IR-0: "no generic block").

S2 -- PLuTo-style coefficient MILP (Farkas does not apply: the maps contain mod / floor, so the encoding is per block
instance).  Per op with fixed splits (block count B_o = prod n_a) and fixed mesh factorization:
- integer coefficients (d(phi) + L) x e (bounded) + constants;
- mod linearization: per (instance, mod coordinate) one integer quotient m and t = expr - P m, 0 <= t <= P - 1: 1
  integer + 1 equality (bounds on t); a floor digit of a fixed radix is a constant per instance (free);
- pieces: a guard on the data position is fixed per instance -> one coefficient set per piece, no binary; a variable
  piece boundary -> one binary per instance;
- one block per device per step: per pair of instances "same device and same time" forbidden -> per pair and
  coordinate a binary + 2 big-M rows: O(B_o^2 (d + L));
- dependences: per (producer, consumer) instance pair with overlapping data, a move indicator (AND over device
  coordinates: binaries + big-M) and t_c >= t_p + 1 + move: O(sum_edges B_p B_c d);
- forwarding (which earlier use is the source) is an ordering over uses: nonlinear unless the reuse order is fixed.
Substitution: attention with s, s_k and heads split 8: B = 512 -> 130,816 instance pairs, ~5 x 10^5 binaries for one op;
millions for the layer.

Toy Gurobi validation of S2 (`toy_milp.py`, `results/logs/toy_milp.log`; Gurobi 13.0.3, 8 threads, never timed):
P = 8, blocks (q, k) on device q, unknown t = (a q + b k + c) mod P with (1) distinct times per device, (2) t(q, q) =
0, (3) systolic reuse t(q, k) = t(q+1, k) + 1 mod P.  Size 419 variables (224 binary) and 584 constraints = 3 + 2P^2 +
P C(P,2) + P^2 and P^2 + 2P C(P,2) + P + P^2 (formula checked).  The brute-force feasible set over |a|, |b| <= 8, 0 <=
c < 8 is {(-1, 1, 0), (-1, -7, 0), (7, 1, 0), (7, -7, 0)} (the aliases of t = (k - q) mod 8) and Gurobi's complete
pool (PoolSearchMode 2) is the same set: the linearization is exact on this instance.  Each solution read as an IR-B
map (s on the device digit, s_k on a time digit skewed by it), lowered on C2 flat: check ok (error 2.2e-16), family
ring.

## 7. Executability (what the plans need; what autokernel/runtime lacks)

Needed: per-device step programs of block tasks with p2p moves at arbitrary steps (forwarding along rotations over
any set of mesh digits, including part of a dim: usp-on-flat rotates inside groups of 4 consecutive ranks); two-level
loops (Mercury, torus rotations); loops shared across ops (nests); carry merges (partial accumulators passed between
devices mid-loop); masked pass-through steps; chunked RS + AG; block-cyclic layouts; launches carrying a contraction's
state across steps (carried ring).

Gaps in the current runtime / IR-0 path:
- The runtime lowers an Assignment of per-op tilings, not block task lists: "Every op becomes one `op` task"
  (runtime/lower.py:3); an IR-B plan needs a block-task interpreter, or a lowering back to IR-0 tilings where one axis
  per dim and one loop suffice.
- One mesh-level serial loop per op (mesh/ir.py:761-762), a serial axis cannot also be mapped (:771-772), serial Dist
  block / zigzag only (:773-774): no two-level loops, no space-major + time-major digits of one axis, no cyclic loops.
- Serial ops run one at a time, fenced at both ends (runtime/serial_exec.py:21-27): no loop shared across ops.
- One axis per dim (mesh/ir.py:716-717): no factorized dims (Mercury 2x4, usp-on-flat).
- Fused realizations over a mesh sub-group: NotImplementedError (runtime/lower.py:172-173).
- Contractions inside generated kernels excluded from the search (search/space.py:10, MAX_WINDOW_DOTS = 0): the
  carried ring's launch is not available.
- Available: NCCL collectives (RS, AG, all-to-all), serial step programs with rotating inputs and merge sites
  collective / owner_acc / carry for one loop (search/space.py:17; runtime/step_exec.py), issue order by segment
  (runtime/interp.py:10).

## 8. Validation record

Plan (component level, small instance, real inputs): the traced HF Llama-3-8B layer through common/cases.case (the
same builder and trace path as the catalog); every program is lowered by `lower.py` and executed by the frozen
`common.check` (fp64, V1-V4) and classified by the frozen `common.catalog.family`; no mocks, no synthetic graphs.
Not verified: the full-size instance is only counted (cases.case(name, "full") structure), never executed; nothing
is priced or timed; the causal ops' signature entries in the count are approximate (section 3.2).

Commands (pro6000, from `~/aksolve/ir-study-20261206/ir_b`, `R=source/proto/ir_study/ir_b`):

    cd source && SRC=$PWD PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf \
      PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
      ~/ak_solve_env/bin/python -P -m pytest -p no:cacheprovider -n 8 -v proto/ir_study/ir_b/test_ir_b.py
    bash $R/run.sh count_small proto/ir_study/ir_b/count.py small $PWD/results/count_small.json      # and full
    bash $R/run.sh toy_milp proto/ir_study/ir_b/toy_milp.py
    bash $R/run.sh probes_plans_C4_0 proto/ir_study/ir_b/probes.py plans C4 0      # every case x mesh; and: usp, causal

Environment: Python 3.11.14, numpy 2.4.6, pytest 9.2.0 + xdist 3.8.0 (8 workers), gurobipy 13.0.3.  Results: 67
passed in 144.45 s (9 catalog grids, 36 knobs, 6 Mercury, 9 uncatalogued grids, 3 count-vs-enumeration, 3 projection,
1 rules); counts 1-13 s per case; toy pool == brute force; probes: 296 plans ok.

Prototype LOC (`wc -l`): ir.py 204, lower.py 365, space.py 154 (representation + lowering + generator: 723);
witness.py 232; test_ir_b.py 139; count.py 106, toy_milp.py 93, probes.py 85, run.sh 10.  Total 1,388.

## 9. Findings

1. Expressiveness: IR-B contains SPMD, the IR-0 tilings (argued in section 2.4) and every catalog family on every case
   and mesh (240 / 240 families, 264 plans), and expresses the Mercury hybrid with a signature identical to the catalog's plan.  What
   IR-0 cannot write and IR-B can: several axes on one mesh dim (digits), two time loops per op with independent skews,
   a loop over a mapped axis, loops shared across ops, cyclic orders -- each used by a lowered and checked plan
   (Mercury 2x4, usp-on-flat, the 2-D torus collective matmul, Domino, USP; mapped-axis loops in the random frames
   of section 3.2).
2. What it cannot express: non-quasi-affine placements (data-dependent routing, load balancing, orders beyond mixed
   radix + fold), uneven splits, the choice of a move's realization (derived, not searched), and overlap that needs
   retiming constants under its strict per-device time order (Domino's defining overlap is not produced; only its
   signature is).
3. Dominant cost: the space is generated by few primitives but is huge -- K_o ~ 10^10 per contraction op, 10^397
   programs and >= 10^82 (flat) / 10^115 (2-D) signatures for C4, against IR-0's <= 10^57 / 10^90.  The mod makes the
   PLuTo-style coefficient encoding instance-level (O(B^2) binaries per op; validated exact on a toy), so only
   enumeration + selection is tractable, and even at signature-level classes the selection MILP has 2.2 x 10^5 (flat)
   / 8.9 x 10^6 (2-D) transfer variables for C4, 12x / 500x the IR-0 anchor; signature-level classes also do not fix
   the moves (layout orders change them), so the faithful build is larger still.
4. Lowering semantics matter: three derivation rules were needed to make plans valid and match the catalog --
   forwarding must pass through causally masked steps (else USP's chain breaks), an all-reduce over replicated readers
   must be RS + AG (the signature calls a per-chunk direct all-reduce "reduce"), and partials sent between devices must
   fold when read, not as they arrive (devices run ASAP, so a later group can deliver at an earlier step).

## Row of the big table

| field | IR-B |
|---|---|
| core form | per op a piecewise quasi-affine map (mixed-radix digits with floor / mod, skewed time digits, fold pieces) from block coordinates to (device digits, <= 2 time levels, launch), 2d+1 statement nest; moves and merges derived from producer / reader maps |
| catalog coverage (k/N) | C2 11/11, 13/13, 13/13; C3 5/5 x 3; C4 56/56, 66/66, 66/66 (flat, 2x4, 4x2) |
| Mercury | representable: yes (C2, C4 x 3 meshes, signature == catalog Mercury plan); reachable: yes (every op map in the bounded space) |
| uncatalogued reachable | >= 10^82.3 / 10^115.2 signatures (C4 flat / 2-D; >= 10^68.7 / 10^96.3 at G' = Case.choice); lowered and checked: collective-matmul (2-D torus), usp-on-flat, passq-carry, tpsp-merged-qkv (= family + rewrite) |
| log10 space size (programs; signatures >=) | flat: C2 269.5 / 58.5, C3 127.3 / 23.8, C4 397.3 / 82.3; 2x4 = 4x2: C2 267.9 / 81.5, C3 126.4 / 33.7, C4 394.9 / 115.2 (full size) |
| objects to price | op schedules sum_o K_o = 10^10.9 (frames 5.9e5, signature classes 3,335 / 20,018); transfers sum L_t N_t >= 218,685 (flat) / 8,863,310 (2-D) for C4; O(B_p B_c) each, <= 1.5 ms per edge measured (whole-plan lower() / 53 edges) |
| solver variables / constraints | S1 selection: x = sum_o classes (3,335 / 20,018), y = sum L_t N_t (2.2e5 / 8.9e6), rows ~ sum (L_t + N_t) + n + runs; S2 coefficients: O(B_o (d+L)) integers + O(B_o^2 (d+L) + sum B_p B_c d) binaries (toy P=8: 419 vars / 584 rows) |
| nonlinearity / decomposability / clustering | S1 linear selection, non-additive timeline (max / segment relaxation); S2 mod -> 1 integer + 1 row per instance coordinate, pairwise disjunctions with big-M, forwarding order nonlinear; decomposes by tensor edges, nests couple runs; no clustering gain on one layer |
| plans needing generated kernels (contraction / carried state) | carried ring (contraction + state across steps); any launch label over a contraction; Mercury / passq / ring need per-step online-softmax folds (merge kernels) |
| runtime gaps | block-task interpreter (runtime lowers per-op tilings, runtime/lower.py:3); >1 loop per op (mesh/ir.py:761); cross-op loops (serial_exec.py:21-27); factorized dims (mesh/ir.py:716); sub-group realizations (runtime/lower.py:172-173); contraction kernels (search/space.py:10) |
| prototype LOC | 723 (ir + lower + space) + 232 witness + 139 tests + 294 scripts (count, toy_milp, probes, run.sh) = 1,388 |
| unit tests | 67 / 67 (`pytest -n 8 proto/ir_study/ir_b/test_ir_b.py`, results/logs/test_ir_b.log) |
| main risks | space size dominated by layout knobs; signature-level classes do not fix moves (USP order); causal signatures approximate; strict time needs retiming for real overlap; derivation rules are policies (one realization per Theta); S2 instance-level |

## 10. egraph-v2 co-work (phase 3, BRIEF_phase3.md)

IR-B subagent, 2026-12-06.  Tree: worktree `egraph-v2`, branch prototype/egraph-v2 at 3db47ae; this work changes only
`proto/ir_study/ir_b/` (`common/` and `autokernel/` untouched).  Runs: pro6000, CPU, README §5 environment (`run.sh`,
now pointing at `~/aksolve/egraph-v2/ir_b/source`); logs `~/aksolve/egraph-v2/ir_b/logs/`, copies in
`results/egraph_v2/logs/`; counts `results/egraph_v2/count_{small,full}_{0,1,2}.json` (mesh index of cases.MESHES).

Changes: `lower.py` place_params (residents, 10.1); `witness.py` MLA / decode family writers, absorbed G' through
catalog.through, `packed`, `precomputed`, `splitkv` (+50 lines); `space.py` `divisor` / `sum_axes` / `sums` flag, used
only to count the proposed sum-split (+20); `count.py` rewritten (distinct G', selection MILP at the specification's
G' and joint, sum-split growth; +39); `probes.py` MLA plan lists and `sumsplit` (+41); `ir.py` one comment;
`test_egraph_v2.py` new (149).  LOC now 1,692 (`wc -l *.py run.sh`; phase 1: 1,388).

### 10.1 Task 0: the phase-1 tests on the new tree

- `test_ir_b.py`: 67/67 before any change (`t0_test_ir_b.log`, 141.6 s) and after all changes (`test_final.log`).
- No IR-B program named a removed alternative.  `tpsp-merged-qkv` is written over Case.alternatives (each column
  projection's class takes its other producer): on the old e-graph that was the merged QKV / gate-up GEMMs, on the new
  one the packing members (Restricts of the packed product, which reads the packed weight's Concat).  It is still a
  catalog family + a rewrite.  The phase-1 tests that name ops use declared ops, whose names the new e-graph keeps.
- Resident-choice G' (lower.py:175-193): a class G' takes as its resident parameter is now placed by IR-B under the
  parameter's name (the Builder holds it as the class), where its readers need it or block-sharded along
  `Program.params[parameter]`.  Before, such a class was skipped (it is not in Case.params) and the Builder placed it
  where read, so the IR could not choose its placement.  Negative control: with the old rule test_derived_residents
  fails 6/6 on the sharded placement (`negctl_derived_residents.log`).

### 10.2 Task 1: the four execution forms

| form | IR-B program(s) | verdict |
|---|---|---|
| (a) absorbed MLA attention | tpsp / agkv / ring[absorb] (C5, C6), tp / dpattn[absorb] (C7), mercury[absorb], splitkv[absorb] | as is |
| (b) packed projections | Llama QKV: tpsp-merged-qkv; MLA q_a (+) kv_a: packed G' sequence-sharded | Llama as is; MLA column split: with extension sum-split |
| (c) derived residents | tpsp (C5) / tp|tp (C7) under `precomputed(through(absorbed))`, placed where read or sharded | as is (after the 10.1 lowering fix) |
| (d) key-axis partials, multi-part score | ring[absorb] (C5), splitkv[absorb] (C7) | as is |

(a) G' = `catalog.through(case, absorbed(case))`; the op maps are the naive family's.  Two score parts and k = v need
nothing per part: an op's inputs are read once per block (`dict.fromkeys`, lower.py:101, :225).  K / V without a head
axis: the derived fetch projects a head-split block onto the latent, which has no head range, so every head-split
device needs the whole latent block and the gather is derived (tpsp[absorb]'s signature = the catalog's: the latent
and k_pe all-gathered).  The latent is never split inside the attention: the e-graph names an attention's contraction
and value axes INNER (`_att_<axis>`, autokernel/mesh/saturate.py:221-231) and IR-B splits only non-INNER axes
(ir.py:119).  `test_absorbed_attention_keeps_the_latent_whole`: over 7 plans x 3 meshes every Compute of the
absorbed attention cuts only {queries, keys, heads}; a program splitting `_att_kv_a_layernorm_weight0` raises
`Illegal(... not a splittable axis ...)`.  Outside the attention the latent axis stays splittable (kv norm, W_UK).

(b) Llama: the packed QKV weight is [kv, g (+) 1 (+) 1, d], the KV-head axis outside the direct sum (pack.py
`_align`), so TP over kv splits the packed product and every device holds the three components of its heads
(proportional by construction).  `test_packed_projections`: the packed product's signature binds a non-sum axis on
every mesh dim, check ok.  MLA: `_pk` = q_a (+) kv_latent (+) k_pe = 128 (+) 64 (+) 8 (small), 1536 (+) 512 (+) 64
(full; the trace splits kv_a_proj into its latent and RoPE weights, so three components), no shared axis.  The packed
G' lowers with the product sequence-sharded (test).  A column split is rejected by two rules: a direct-sum axis is INNER
in the graph IR (autokernel/mesh/ir.py:404-409, pack.py:68) and IR-B splits only non-INNER axes (ir.py:119); and blocks
are contiguous even intervals (ir.py:173), so 200 / 8 = 25-wide blocks would cross the component boundary at 128.

Proposed primitive (not implemented; user gate): **sum-split**.
- Semantics: an AxisMap on a direct-sum axis A = A_1 (+) ... (+) A_m (sizes n_k, offsets o_k) with block count B (the
  product of its digits, B | n_k for every k) maps data position c to the union over k of
  [o_k + c n_k / B, o_k + (c + 1) n_k / B): one affine piece per component (the fold already has two pieces), digits,
  targets and skews unchanged, so it composes with mesh digits, time loops and local digits.
- Admissible ops: those iterating A without contracting it and whose expression addresses no axis by offset (no Concat
  / Restrict): the packed product einsum, not its Concat weight nor its Restrict members (`space.sum_axes`).
- Lowering: `instances()` emits the multi-interval region; the derivation is unchanged.  The plan it would emit for
  C5's packed q_a (+) kv_a (built with common.builders.Builder, `probes.py sumsplit`): device 3 computes `_pk`
  [48, 64) u [152, 160) u [195, 196) (16 / 128, 8 / 64, 1 / 8), the members sequence-sharded; check ok, error 0, 56
  moves of the product (`probes_sumsplit.log`).  common/check needs no change for it.
- Blocks in common/ (proposed fixes, not edited): a member Restrict split along its component (e.g. q_a's columns into
  a column-split q norm) is "unsupported" (check.py:434-443, an offset-addressed axis cut; fix: evaluate a Restrict
  over a sub-range of its part at positions offset + range); `builders.project` (builders.py:89) does not narrow a
  member's read of A to its component, so a member placed apart from the others fetches all of A.
- Alternative without the primitive: the declared (unpacked) G' column-splits q_a and the kv latent along their own
  non-INNER output axes (one launch each); only k_pe (8 / 64 wide, itself a direct sum of the RoPE halves) cannot be.
- Growth (formula): for every admitted op, E_o -> E_o + sum_axes(o) with divisibility by gcd_k n_k (`space.divisor`):
  F_o(e) -> F_o(e + s_o) in the frame formula of 3.1.  The rule is structural, so besides the packed product it
  admits every free direct-sum axis of a non-offset op: the RoPE-halves sums (Llama's q / k projections, the packed QKV
  product's head_dim, the RoPE mul / add ops; MLA's k_pe projection, RoPE ops and C7's k_pe cache write) and kv_b's
  K (+) V: 9 ops in C2 / C4 / C5 / C6, 10 in C7, none in C3 (gate (+) up are point components).  Numbers (full,
  `sumsplit` in `count_full_*.json`):

| | flat 8: log10 programs | flat 8: log10 signatures | 2-D: log10 programs | 2-D: log10 signatures |
|---|---|---|---|---|
| C2 | 239.0 -> 251.0 | 51.3 -> 56.4 | 237.7 -> 249.7 | 71.5 -> 77.7 |
| C4 | 366.9 -> 378.9 | 75.0 -> 80.1 | 364.6 -> 376.7 | 105.1 -> 111.4 |
| C5 | 412.1 -> 424.8 | 72.6 -> 78.4 | 408.6 -> 421.5 | 103.1 -> 110.9 |
| C6 | 540.0 -> 552.7 | 96.4 -> 102.2 | 535.6 -> 548.5 | 136.7 -> 144.5 |
| C7 | 515.2 -> 533.3 | 103.3 -> 110.1 | 509.8 -> 528.3 | 146.8 -> 155.6 |

  The packed q_a (+) kv_a product alone (full, flat): frames 3,930 -> 26,913, signature entries 23 -> 122, log10 K_o
  7.28 -> 8.67 (small: 3,922 -> 22,281, 23 -> 120, 7.27 -> 8.44).

(c) `witness.precomputed` takes every precomputed weight product a needed class can read (a resident class made by a
contraction: W_UQ W_UK, W_UV W_O) as its resident and switches the reading class to the alternative that reads it
(q~ = q_a' (W_UQ W_UK); o_proj output = O_lat (W_UV W_O)).  Programs: tpsp (C5) and tp|tp (C7) under that G' (family +
rewrite, family None).  `test_derived_residents` (3 meshes each): placed where read (head blocks, no move of the
class) and block-sharded along the last shardable axis (e for W_UV W_O, the latent rank for W_UQ W_UK) then gathered
(moves of the class); check ok, Plan.inputs names the parameters, no op computes the classes.

(d) The absorbed attention's partials over the key axis fold by the online-softmax contract of its two score parts;
no IR change.  ring[absorb] (C5): the latent and k_pe rotate, partials merged on the device every step, family
ring[absorb].  splitkv[absorb] (C7, uncatalogued; witness.py:276): the attention's key axis (the cache) over every mesh
digit, every other op as in tp|tp: the partials are moved to the head-split readers (O_lat W_UV) and merged there
(owner merge; the signature: the attention bound to the key axis on every dim, a reduce-scatter of O_lat over all
dims), family None.  `test_key_partials_of_the_multipart_attention`, 3 meshes.

### 10.3 Task 2: MLA catalog coverage (small instance; `test_mla_catalog_families`, `probes_plans_C{5,6,7}_*.log`)

Every family of catalog.families on C5-C7, naive and absorbed, written as an IR-B program (witness.py:88-170:
tpsp = model axes over all dims else sequence-sharded; ulysses / agkv / ring as for Llama; aglatent = agkv with the
per-head K / V ops of catalog._kv_side replicated; tp = model axes over all dims else replicated; dpattn = the token
axis (batch) over all dims, the cache writes replicated; dp = sp; `[absorb]`: G' = through), every op map admissible,
lowered, check ok, `family` == name:

| case | flat 8 | 2x4 | 4x2 | of which [absorb] | max error |
|---|---|---|---|---|---|
| C5 | 8/8 | 8/8 | 8/8 | 3 per mesh | 1.4e-14 |
| C6 | 40/40 | 40/40 | 40/40 | 15 per mesh | 1.7e-14 |
| C7 | 8/8 | 8/8 | 8/8 | 4 per mesh | 5.3e-15 |

168 / 168, no failure.  Mercury analogue (`test_mercury_on_mla`, 12/12): the IR-B Mercury program (witness.py
`_attention`, unchanged) on C5 / C6 x 3 meshes, on the naive form and with G' through the absorbed attention: check ok,
no family, signature key identical to the catalog generator's Mercury plan under the same G'.  On the absorbed form the
head digits split q~, q_pe and the output only (the latent and k_pe are replicated inside a head group), the key-half
digit splits the latent, the query loop is shifted as for Llama.  The decode step has no query loop; its analogue is
splitkv (10.2 (d)).

### 10.4 Task 3: space and complexity

Formulas (3.1 and 6 unchanged per op); what is new is the G' enumeration and the joint selection:
- G' (`count.gprimes`): every distinct assignment of a producer to each class the outputs need, the producer an op of
  Case.alternatives or the class's resident parameter, an op chosen for every class it writes.  (Phase 1 counted every
  consistent choice over all classes with alternatives, needed or not.)
- programs = sum_G' prod_{o in G'} K_o * prod_{params and residents read} P_t * 4^(n_G' - 1), P_t = 1 + shardable axes;
  signatures >= sum_G' prod_{o in G'} sig_o.
- Selection MILP S1 with G' fixed (spec) or chosen jointly: x = sum_o sig_o (frames_o at frame level);
  u = |ops| + |residents| binaries (joint); y = sum over edges (producer p, reader r, class c) L_(p,c) N_(r,c), a
  resident producer with L = P_c; rows = |ops| covers (sum_theta x_(o,theta) = u_o) + (joint) one need row per (r, c)
  (sum_(p in prod(c)) u_p >= u_r) + sum_edges (L + N) aggregated linking rows; timeline rows as IR-0, not counted.

Space (full size; small within 3.1 in log10 programs, signatures equal; 2x4 = 4x2; `count_full_*.log`):

| case | ops spec / e-graph | G' (without a resident) | flat: log10 programs spec -> all G' | flat: log10 signatures | 2-D: log10 programs | 2-D: log10 signatures |
|---|---|---|---|---|---|---|
| C2 | 29 / 34 | 15 (8) | 224.2 -> 239.0 | 48.0 -> 51.3 | 222.9 -> 237.7 | 67.0 -> 71.5 |
| C3 | 15 / 19 | 7 (4) | 112.1 -> 127.3 | 20.6 -> 23.8 | 111.2 -> 126.4 | 29.3 -> 33.7 |
| C4 | 44 / 53 | 105 (32) | 336.8 -> 366.9 | 68.7 -> 75.0 | 334.8 -> 364.6 | 96.3 -> 105.1 |
| C5 | 55 / 74 | 1,305 (136) | 391.5 -> 412.1 | 68.1 -> 72.6 | 388.2 -> 408.6 | 97.6 -> 103.1 |
| C6 | 70 / 93 | 9,135 (544) | 504.2 -> 540.0 | 88.7 -> 96.4 | 500.1 -> 535.6 | 126.9 -> 136.7 |
| C7 | 72 / 100 | 20,475 (1,088) | 472.3 -> 515.2 | 94.6 -> 103.3 | 467.3 -> 509.8 | 135.0 -> 146.8 |

(Phase 1 on the old e-graph, full flat: C2 / C4 G' 256 / 4,096 consistent choices, programs 269.5 / 397.3, signatures
58.5 / 82.3; at G' = Case.choice the signatures are unchanged: 48.0 / 68.7, 2-D 67.0 / 96.3.)

Selection MILP S1 (full size; x over signature classes; `count_full_*.log`):

| case | flat spec: x / y / rows | flat joint: x / u / y / rows | 2-D spec: x / y / rows | 2-D joint: x / u / y / rows |
|---|---|---|---|---|
| C2 | 2,734 / 208,255 / 4,085 | 2,954 / 35 / 225,013 / 5,135 | 16,980 / 8,639,381 / 24,478 | 18,096 / 35 / 9,044,186 / 29,855 |
| C3 | 601 / 9,180 / 715 | 798 / 20 / 14,138 / 1,122 | 3,038 / 201,879 / 3,274 | 4,053 / 20 / 316,989 / 5,241 |
| C4 | 3,335 / 218,685 / 4,900 | 3,752 / 55 / 240,401 / 6,359 | 20,018 / 8,863,310 / 28,172 | 22,149 / 55 / 9,383,225 / 35,518 |
| C5 | 1,613 / 31,628 / 2,569 | 3,713 / 80 / 139,317 / 7,204 | 7,669 / 669,528 / 11,233 | 21,236 / 80 / 5,467,866 / 40,235 |
| C6 | 2,214 / 42,058 / 3,384 | 4,511 / 100 / 154,705 / 8,428 | 10,707 / 893,457 / 14,927 | 25,289 / 100 / 5,806,905 / 45,898 |
| C7 | 2,955 / 141,108 / 4,714 | 7,593 / 107 / 743,811 / 17,182 | 16,297 / 5,833,555 / 24,783 | 49,869 / 107 / 35,974,945 / 111,348 |

C4's spec column equals phase 1's (3,335 / 218,685 flat; 20,018 / 8,863,310 2-D), which checks the new counter
against the old one.  Frame-level x (full, spec -> joint): flat C4 588,622 -> 670,915, C5 350,041 -> 845,008, C6
482,197 -> 1,021,440, C7 541,039 -> 1,570,933; 2-D C4 535,586 -> 608,912, C5 309,062 -> 760,298, C6 426,476 ->
917,100, C7 487,844 -> 1,439,756.

Effect of the larger G':
1. G' count: Llama C4 105 (old e-graph 4,096); MLA C5 1,305, C6 9,135, C7 20,475, of which 136 / 544 / 1,088 take no
   resident: resident options (the static classes W_UQ, W_UK, W_UV restricted, W_UQ W_UK, W_UV W_O and the packed
   weights, each computed or resident) multiply the G' count by 9.6 / 16.8 / 18.8.
2. Programs: the sum over G' is dominated by the G' with the most ops (every extra op multiplies by 4 K_o, K_o = 10^3.5
   to 10^10.5): all-G' / spec = 10^20.6 (C5), 10^35.8 (C6), 10^42.9 (C7) against 10^30.1 (C4), full flat; signatures
   10^4.5 / 10^7.7 / 10^8.7 against 10^6.3.
3. No new per-op machinery: the absorbed attention has e = 3 like the naive one (its latent is INNER): 26,437 frames /
   122 signature entries (small flat) for both, log10 K_o 9.67 vs 9.19 (four distinct inputs instead of three: the fetch
   level factor (L + 1)^4).  The largest op is C7's whole-key absorbed einsum (W_UQ W_UK Kc, e = 5): 297,250 frames,
   1,239 signature entries, log10 K_o 10.54 (small flat; 2-D 280,112 / 10,753 / 10.53).  sum_o K_o over the e-graph
   (small flat): C4 10^10.13, C5 10^10.80, C6 10^10.82, C7 10^10.92.
4. Selection MILP: the joint G' choice multiplies the transfer variables y by 4.4 / 3.7 / 5.3 (C5 / C6 / C7, flat) and
   8.2 / 6.5 / 6.2 (2-D) against 1.10 / 1.06 for Llama C4: MLA's alternatives are whole contraction trees (score,
   value, static products) with their own layout classes per edge, Llama's only packings.  C7 2-D joint: x + u + y =
   3.60 x 10^7 variables and 111,348 rows, about 2,050x the IR-0 anchor's 17,588 variables (84,370 constraints).
5. Pricing cost: lower() of a whole plan, median 0.048-0.069 s, max 0.394 s on C5-C7 x 3 meshes (`probes_plans_C*`;
   C4 on this tree 0.068 / 0.085 s flat / 2x4); the specification's G' has 65 / 83 / 85 (tensor, reader) edges in
   C5 / C6 / C7, so <= 0.9 ms per edge (C7: 0.6 ms).  Expected, not measured: 3.6 x 10^7 transfer objects x 0.6 ms ~
   6 CPU-hours for one C7 2-D joint build at signature-level classes (phase 1: C4 2-D 3.7 CPU-hours).
6. S2 (instance-level coefficient MILP, section 6): unchanged per op (O(B_o^2 (d + L)) binaries per op); the joint G'
   adds one u_o binary per op, gating that op's instance block, so S2 grows with the e-graph's op count (C7: 100 ops
   against 72 in the specification) and with the dependence pairs of the alternatives' edges.

### 10.5 Validation record

Plan (component level, small instance, real inputs): the traced HF DeepSeek-V3 layer 0 (C5-C7) and Llama-3-8B layer
(C2-C4) through common/cases.case; every program lowered by `lower.py`, executed by the frozen `common.check` (fp64,
V1-V4, tol 1e-9 under numerics v2) and classified by the frozen `common.catalog.family`; the Mercury and absorbed
references are the catalog's own generators; no mocks, no synthetic graphs.  Not verified: the full-size instances
are only counted; nothing is priced or timed except lower(); the sum-split primitive is proposed, its target plan
checked only through the Builder (C5, flat); the causal signature approximation of 3.2 still applies to the counts.

Commands (pro6000; `cd ~/aksolve/egraph-v2/ir_b/source`, environment of README §5 / run.sh):

    ~/ak_solve_env/bin/python -P -m pytest -p no:cacheprovider -n 8 -v proto/ir_study/ir_b/test_ir_b.py \
      proto/ir_study/ir_b/test_egraph_v2.py                                        # logs/test_final.log
    bash proto/ir_study/ir_b/run.sh count_full_1 proto/ir_study/ir_b/count.py full 1 \
      $HOME/aksolve/egraph-v2/ir_b/results/count_full_1.json C2 C3 C4 C5 C6 C7    # sizes small / full x meshes 0-2
    bash proto/ir_study/ir_b/run.sh probes_plans_C6_0 proto/ir_study/ir_b/probes.py plans C6 0   # C5-C7 x 3, C4 0-1
    bash proto/ir_study/ir_b/run.sh probes_sumsplit proto/ir_study/ir_b/probes.py sumsplit

Environment: Python 3.11.14, numpy 2.4.6, pytest 9.2.0 + xdist 3.8.0 (8 workers).  Results: 103 passed in 218.8 s
(67 phase-1 + 36 new: 9 MLA catalog grids, 12 Mercury, 3 absorbed, 3 packed, 6 resident, 3 key-partial); counts 1-34 s
per case (6 processes); probes: C5 10, C6 42, C7 9 plans per mesh, all ok.

### 10.6 Findings

1. Three of the four forms need nothing new in IR-B's maps: (a), (c), (d) are G' choices plus derivation -- the fetch
   derives the latent's broadcast over heads from the projection, the merge algebra folds multi-part partials, the
   e-graph's INNER naming keeps the latent whole inside the attention.  (c) needed a lowering fix (residents placed by
   name, IR-chosen).
2. (b) is the only form that touches the block map: MLA's q_a (+) kv_a has no shared axis, and a direct sum is INNER and
   contiguous blocks cross its components.  The fix is a piecewise quasi-affine map with one piece per component
   (sum-split), the same kind of piece IR-B already has for zigzag; as a structural rule it also admits the RoPE-halves
   and K (+) V sums (+12.0 to +18.5 in log10 programs, +5.1 to +8.8 in log10 signatures, full size).
3. The cost of the new rewrites is in G', not in IR-B: 1,305-20,475 G' for MLA, the joint selection MILP's transfer
   variables x3.7-8.2 (Llama x1.1), 3.6 x 10^7 for C7 on 2-D; per-op space unchanged.
4. common/ blocks for the sum-split follow-ups (not needed for the forms above): check rejects a Restrict cut along its
   component, builders.project does not narrow a Restrict's read; fixes proposed in 10.2 (b).

## Row of the big table (phase 3 additions)

| field | IR-B |
|---|---|
| (a) absorbed attention | as is (G' through; latent INNER, never split; K / V broadcast derived) |
| (b) packed projections | Llama QKV as is (shared kv axis); MLA q_a (+) kv_a: sum-split extension (one piece per component), +12.7 / +5.8 log10 programs / signatures C5 flat |
| (c) derived residents | as is after the lowering fix (residents placed where read or sharded by the IR) |
| (d) multi-part key partials | as is (ring[absorb], splitkv[absorb]) |
| MLA catalog | C5 8/8, C6 40/40, C7 8/8 on each mesh (168/168); Mercury naive + absorbed 12/12 signature-equal |
| G' / joint MILP | G' C5 1,305, C6 9,135, C7 20,475 (C4 105); y joint / spec 4.4-8.2x (C4 1.1x); C7 2-D 3.6e7 transfer variables |
| unit tests | 103 / 103 (test_ir_b 67, test_egraph_v2 36) |
