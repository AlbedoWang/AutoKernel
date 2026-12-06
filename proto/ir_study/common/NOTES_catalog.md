# signature.py / catalog.py / builders.py: notes (P0, 2026-12-06)

Files: `signature.py` (the structural signature), `catalog.py` (families, generators, `family`), `builders.py` (box
algebra and a task-emitting Builder, generic), `test_catalog.py`.  Plans follow plan.py as executed by check.py
(NOTES_check.md): tensors named by class, Boxes over leaf axes, a Compute writes values only when its region spans
every contract axis, a mask-complete partial becomes values through a Merge, fully masked causal blocks need no Compute.

## 1. The signature

`signature(case, plan) -> Signature(ops, shared, moves, kernels, perms)`, from the plan's tasks and the case graph only
(op iteration / contract axes, renames, the causal flag of an op's spec, `case.class_of`).  `Signature.key = (ops,
shared, moves)` is what a family fixes; `kernels` is reported, not compared; `perms` is not compared.

Notation: for op o and device d, `U_d(a)` = the union of a's ranges over all Computes of o on d; `B_d(a, i)` = the union
over the Computes of o on d at d's i-th distinct step.

- **ops**: per computed op, sorted by name, `(op, bindings, loops)`.
  - binding of mesh dim u: the axes a of o such that `U_d(a) != U_d'(a)` for two devices d, d' computing o that differ
    only in their u coordinate (empty = replicated along u).  A composite split (heads = KV heads x group) binds every
    axis whose block changes with u.
  - loops: `(a, shift)` for every axis a with `B_d(a, i) != B_d(a, j)` for some d, i, j (a changes from step to step on
    a device: a time loop); shift = the dims u such that two devices differing only in u visit the same set
    (`U_d(a) == U_d'(a)`) in different orders.  Shift non-empty = rotation (Mercury's Shift).
  - causal ops (spec causal, query / key axes): a block also covers what the mask removes for it -- per step, the keys
    after its last query and the queries before its first key among those the device touches; per device, all of
    them.  So skipping fully masked blocks (block-order ring), computing them (zigzag ring) and causal key prefixes
    give the same bindings and loops.
- **moves**: `(tensor, kind, dims crossed)` for every live tensor (read by a Compute of the plan or a case output; the
  attention's unread LSE is ignored).  The plan is replayed step by step; every piece records whether its holder
  created it (Compute, Merge, input) and which devices contributed (through moves and merges).
  - values, a move is *forwarded* when its source did not create the moved box.  Per (source, destination) the
    originated boxes are *whole* (they cover everything the source created of t) or *split*.
    - gather class (whole pairs and forwarded moves): `rotation` when an op reading t has a shifted loop over one of
      t's axes, else `all-gather`.  A ring-implemented all-gather is an all-gather.
    - split class: `permutation` when the split axes are axes the sources already differ along (within the groups the
      moves cross) and every destination's sources differ only along split axes (block <-> zigzag); else
      `all-to-all`.
  - partials: `partial-rotation` when the producing op has a shifted loop; else, from the completing Merges at the
    receivers, `all-reduce` (identical boxes), `reduce-scatter` (disjoint boxes), `reduce` (other).
  - a reduce-scatter and an all-gather of one tensor over the same dims are one `all-reduce` (RS + AG implementation).
- **shared**: the connected components with two or more members of the relation "step intervals overlap on a common
  device".  Members: ops with a loop (interval: their Computes and the Merges of their outputs on the device) and
  transfers `(tensor, kind)` that span several steps or overlap a looped op at their end (the reader of values, the
  producer of partials).  Labels `op:<op>`, `mv:<tensor>:<kind>`.
- **kernels**: per (device, kernel id) that groups more than one op, issues a move (`via="in_kernel:<id>"`, attributed
  to the source's kernel of that id, else the destination's) or spans several steps:
  `(ops, contains a contraction (einsum / attention with contract axes), contains a move, spans several steps)`.
- **perms**: `(tensor, dims)` of permutations: re-orderings along an axis already split (a distribution-order knob).

Knobs that do not enter: block counts and chunk counts (only whether a loop exists and its shift), block vs zigzag
(same bindings; the re-ordering moves are perms), collective implementation (classified by creators and final holders),
kernel grouping (not in the key), skipping fully masked causal blocks (normalized as above).

## 2. The families

Roles are derived from the graph (catalog.py docstring): the attention op, its head axes (KV-head axis major), the
sequence axis `s`, the hidden axis, an op's model axes (heads or the MLP inner axis), column projections (an einsum with
a parameter producing its model axes) and row projections (contracting them).  "Over all dims" = split over the 8
devices in rank order.  Weights start where the family computes with them (replicated for sequence-sharded ops, the
column / row block for tensor-parallel ones) unless FSDP.  G' = case.choice.

| family | definition (instance plan on the small instance) |
|---|---|
| `sp` (C3) | every op sequence-sharded over all dims, weights replicated, no move |
| `fsdp` (C3), `fsdp+X` (C2) | as `sp` / `X`, every weight block-sharded over all dims along the hidden axis and all-gathered before its first use |
| `ulysses` | non-attention ops sequence-sharded; the attention split over its head axes over all dims; all-to-all of Q, K, V before and of the attention output after |
| `ring` | every op sequence-sharded (queries included); K and V rotate one ring step per loop step over all devices; the state folded every step (Merge); fully masked blocks skipped.  Knobs: zigzag, `carried` (one kernel per device for all steps) |
| `agkv` | every op sequence-sharded; K and V all-gathered over all dims; one attention Compute per device |
| `passq` | non-attention ops sequence-sharded; the attention split over the keys (K, V stay); Q rotates; each partial output is sent back to its query block's owner and folded there |
| `usp` (2-D) | non-attention ops sequence-sharded; the attention split over heads along one dim (all-to-all inside its groups) and a ring over the other dim; the set holds both orientations |
| `tpsp` | norms / residuals sequence-sharded; column / row projections and the ops between them split over their model axes; all-gather of the column projections' input (and of cos / sin for RoPE); reduce-scatter of the row projections' output |
| `asynctp` | `tpsp` with the column projections sharing one chunk loop over the sequence with the chunked all-gather of their input, and each row projection a chunk loop with its chunked reduce-scatter (chunks 2; knob) |
| `domino` | TP without sequence sharding: every op runs in sequence chunks (the causal attention over the key prefix its mask keeps), the input all-gather and the row projections' all-reduce chunked; one loop shared across all ops (chunks 2; knob) |

Catalog per case and mesh (N/A: attention families on C3; USP on the flat mesh):

| case | flat 8 | 2x4, 4x2 |
|---|---|---|
| C2 | 11: {ulysses, ring, agkv, passq} x {plain, fsdp+} + tpsp, asynctp, domino | 13: + usp, fsdp+usp |
| C3 | 5: sp, fsdp, tpsp, asynctp, domino | 5 |
| C4 | 56: every `A|M` (A a C2 family, M a C3 family; the MLP block after the attention block, a barrier between) + `domino-layer` (one chunk loop across the whole layer) | 66 |

C4's two blocks are split at the first tensor after the attention whose downstream ops read nothing else but parameters
and what they produce (the residual sum).  Products are sequential compositions with derived moves at the boundary:
e.g. `ring|domino` all-gathers the residual sum for the MLP's replicated norm; `domino|domino` does not (the residual is
already replicated).

Not generated: the collective-matmul form of async TP (the projection's chunk loop shifted, values rotating) --
`family` returns None for it; any plan with G' different from case.choice (op names are part of the signature) --
None.  Zigzag rings that skip the masked half of partially masked blocks (queries or keys halved per step) are meant to
normalize to `ring` through the per-step causal fill of section 1, but no such plan was generated or tested.

## 3. MERCURY_HYBRID (positive control, not a family)

Source: Mercury (SOSP'25) fig. 13, best-latency schedule on 2 x 4 H100 (paper AE copy, `pdftotext`), and the text:
"HP with a degree of 4 across both intra-node and inter-node levels, combined with a shifted CP-2 on the intra-node
level. Additionally, each local operator is shifted along the reduction dimension".  CommIR conventions used (fig. 7,
table 2): `Tile X, n` gives an outer loop X0 of length n; `Parallelize X, l` maps a loop to mesh level l (0 inter-node
= our dim a, 1 intra-node = dim b); `Shift X, Y` offsets local loop X by parallel loop Y (Fig. 7 (6): a shifted query
loop over a parallel key loop passes the partial outputs).

Interpretation chosen:
- The figure lists `Join H01, KV1` but parallelizes `H01KV0` on level 1 (size 4); only H01 (2) x KV0 (2) fits, so the
  join is read as H01 with KV0.
- 2x4: device (a, b), b = 2 h01 + kv0.  Heads: 4 blocks, block 2a + h01.  Keys: half kv0 (K, V stay).  Queries: all of
  them, in 4 chunks visited in the order q00 = (t0 + h01) mod 2, q01 = (t1 + kv0) mod 2 (Shift Q00 by H01, Shift Q01
  by KV0).  The two devices of a head block (kv0 = 0, 1) work on the same chunk in consecutive steps: the first passes
  its partial to the partner, who folds it with its own (CP-2 on the intra-node level with partial passing, no
  collective reduction).  Chunks whose second key half is fully masked are completed by the kv0 = 0 device alone.
- 4x2 and flat 8 (the paper shows only 2x4): Parallel H0 (4 head blocks) on the 4-way part (dim a; ranks // 2 on the
  flat mesh), Parallel KV0 on the 2-way part (dim b; ranks mod 2), Tile Q, 2 with Shift Q0 by KV0.  There is no H01 on
  the intra-node level, so the second shift does not exist.
- Only the attention follows the schedule; every other op is sequence-sharded (as in the other attention families);
  Q is redistributed to the head blocks once before the loop (all-to-all), K / V to (head block, key half), the output
  back to sequence blocks (all-to-all).  On C4 the MLP block is `sp`.

Its signature on the small instance (32 query heads = 8 KV heads x 4; a head block = 2 KV heads): the attention binds
2x4 a: KV-head axis, b: KV-head axis and keys; 4x2 a: KV-head axis, b: keys; flat u: KV-head axis and keys; loop over
the queries shifted along b (u); moves: all-to-all of Q, K, V and of the output back to sequence blocks, the output's
partial-rotation over the pair dim (b, u); shared loop {attention, output partial-rotation}.  No family matches
(tested on C2 and C4, all three meshes).

## 4. builders.py

`Builder(case, mesh, name, choice)` places the case's I/O contract, then:
`fetch(t, need)` makes every device hold `t[need[dev]]`, the devices that lack it served in one collective step
(`gather`: direct moves of values from the devices that created them; `reduce`: partial sub-boxes moved to the device
and merged there, in the computing step when all are local); `compute(dev, op, region, at=None, kernel=None,
fetch=True)` fetches what dev lacks and runs at the earliest step its inputs and the op's previous block on dev allow
(chunked ops become time loops); `move`, `merge`, `barrier`, `partials`, `complete`.  A redistribution is one step for
all devices (not per destination as soon as its sources are ready), so devices that finish a causal loop early do not
start the next redistribution inside the loop.  Box helpers: `make_box` (canonical: full-range axes dropped),
`intersect`, `covers`, `project`, `coverage`, `needed` (contract ranges a box needs, causal key prefix), `masked`,
`split` (block i of n of a composite axis, replicated when the composite is smaller), `block` (contiguous or zigzag),
`chunk_of`.  Nothing names an op, axis or pattern.

## 5. Where plan.py's format was insufficient (proposed fixes; plan.py not changed by me)

Resolved by the plan.py update during this work: Boxes over leaf axes; class names; same-step visibility; sub-box
moves / merges; coverage as a tuple of Boxes; masked contributions need no Compute (each was needed by a generator
here: the composite head split, the ring's skipped blocks, Domino's causal key prefix).

Open:
1. Time structure is implicit.  Loops and shared loops have to be inferred from step numbers; "sharing" is interval
   overlap, so it depends on the schedule's lag (a pipeline whose consumer starts after the producer's last chunk is,
   correctly but fragilely, not shared), and two unrelated loops that happen to overlap look shared.  Fix: an optional
   `loop: (id, index)` on tasks (the IR states which loop and iteration a task belongs to); the signature would use it
   when present and fall back to steps.
2. Collective identity.  A move does not say which transfer it belongs to; the signature merges all moves of a tensor
   of one kind into one entry (two separate all-gathers of the same tensor are indistinguishable from one).  Fix: an
   optional transfer id on Move (`via="collective:<kind>:<id>"` made structured).
3. `in_kernel:<id>` does not name the device whose kernel issues the move (src or dst may both have that id).  Fix:
   `in_kernel:<dev>:<id>`, or a kernel field on Move.
4. A Compute's coverage is literal (values only when the region spans the contract axes) while completeness at a Merge
   is mask-aware: a mask-complete block needs an extra single-piece Merge.  Fine, but it is a format rule, not a
   computation; worth one sentence in plan.py ("a mask-complete Compute output is a partial until merged").
5. No free task: rotation vs gather and memory are inferred from consumption, not from deallocation (V3 is liveness
   bookkeeping).  No change proposed for this study.

## 6. Limitations

- Exact matching: a plan of a known family that differs in an incidental structural detail (e.g. all-gathering cos /
  sin at another place, a different G', the collective-matmul async TP) is reported as no family (a candidate new
  pattern that needs a look).
- The catalog sets are the signatures of the generators' plans (one per variant); the word definitions of section 2 are
  checked against them by `test_attention_family_definitions` / `test_tensor_parallel_family_definitions`.
- Rotation needs a reader with a shifted loop; a ring all-gather whose consumer is a shifted loop of another op would be
  called a rotation.
- Small instance only (check executes it); the full instance is not generated.

## 7. Validation (pro6000, CPU, 2026-12-06)

Source: rsync of the worktree (branch prototype/ir-study at fb4e4aa + uncommitted `proto/`) to
`~/aksolve/ir-study-20261206/p0_catalog/source`; check.py / cases.py as of the coordinator's last update (masked
contributions, tuple coverages, small instance 32 / 8 heads, head_dim 8).  Python 3.11.14, numpy 2.4.6,
torch 2.15.0+cpu, transformers 5.22.2.

```
cd ~/aksolve/ir-study-20261206/p0_catalog/source && SRC=$PWD && \
PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 \
PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider proto/ir_study/common/test_catalog.py
```

Result: `69 passed in 283.25s` (9 generator tests, 9 distinctness, 36 knob, 6 Mercury, 9 definition tests).  Log: pro6000 `/home/kaijian/aksolve/ir-study-20261206/p0_catalog/test_catalog.log`.

Tests: (1) every family's plan of C2 / C3 / C4 x the three meshes (C2 11 / 13 / 13, C3 5 x 3, C4 56 / 66 / 66 plans,
USP both orientations) passes check (no violation, output error <= 1e-6; observed ~1e-16 in development runs) and
`family` returns its name; (2) no signature in two families' sets; (3) knobs keep the family and pass check: zigzag
(ring, passq, agkv, fsdp+ring, ring|tpsp: perms non-empty), carried ring state (a multi-step kernel with a
contraction reported), chunks 2 -> 4 (asynctp, domino on C2 / C3, asynctp|asynctp, domino-layer on C4), all meshes;
(4) the Mercury plan on C2 / C4 x three meshes passes check and has no family; (5) the section 2 definitions read off
the signatures of C2 (attention families) and C2 / C3 (tensor-parallel, sp, fsdp).  Not verified: the full-size
instance (no plan generated), any cost.
