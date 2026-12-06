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
