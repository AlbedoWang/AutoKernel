# cases.py / check.py: notes (P0, 2026-12-06)

Note (main session, at the freeze): the small instance changed to 32 q / 8 KV heads (head_dim 8) after some numbers
below were taken; with it 18/18 tests pass, every error <= 4.1e-16, the ring reduce-scatter has 56 tuple-coverage
moves (36 not a Box): pro6000 ~/aksolve/ir-study-20261206/p0_check/test_check.log and probes_h32.log.  Class-name
examples and alternatives.log below are from the old head configuration.

Imports: `from proto.ir_study.common.cases import case, MESHES` / `...check import check` (the worktree's pytest.ini
`pythonpath = .` makes `proto/` a namespace package; no other `proto` package exists in `~/ak_solve_env`).

## cases.py

`case(name, size)` -> `Case` with the fields of README section 3; the ones beyond the original list:

| field | meaning |
|---|---|
| `size` | "small" / "full" (check runs small only) |
| `choice` | class -> op: the specification's own cut (the sole producer, else the one in `g.extraction.declared`); Plan.choice overrides it |
| `class_of` | op output tensor -> its class.  In `g` an op writes its own tensor (`<op>_<class>`); consumers read the class |
| `traced_names` | boundary tensor -> traced-graph tensor of the same value (the reference) |

`leaves(g, t)`: the leaf axes of t (composite storage axes split into parts) -- the axes of every Box of t.

Cut rule (graph structure only): the producer of the layer output reads the residual stream R and the branch that
starts from R; R is the operand of that producer from which another of its operands is reachable.  C2 = the ops R
depends on (all alternatives), C4 = the ops the output depends on, C3 = C4 - C2.  Inputs: classes read and not
produced, parameters excepted.

| case | inputs | outputs | traced ops | extracted ops | classes made | with alternatives | ops G'(choice) computes | params (resident) |
|---|---|---|---|---|---|---|---|---|
| C2 | X0, cos, sin | E_000041_263ded343f (traced `add30`) | 29 | 43 | 36 | 9 | 29 | 6 (1) |
| C3 | E_000041_263ded343f | X1 | 15 | 21 | 17 | 4 | 15 | 5 (1) |
| C4 | X0, cos, sin | X1 | 44 | 64 | 53 | 13 | 44 | 11 (2) |

Same numbers at full size.  Names the e-graph generates carry content hashes that depend on the sizes (small
`E_000003_2982dcfc8b` vs full `E_000003_86a80f93b6`); the small-vs-full test compares the cases with those names
replaced by their index of first appearance (op kinds, inputs, outputs, iteration / contract axes, renames, stats,
tensor axes and dtypes, axis parts / flags / direct sums, alternatives, choice, boundary, params).

## check.py: the semantics as executed

plan.py states the plan semantics (names, leaf-axis Boxes, step order, sub-box moves / merges, coverages as unions of
Boxes, masked contributions, G' defaults, V3 liveness).  What the checker adds or decides:

- Boxes: an absent axis is its full range; intervals must be sorted and disjoint (adjacent ones merged); a Compute
  region is over the op's kernel-graph axes (iter_axes and contract axes).
- Coverage: held as the set of contributions it covers -- a bool array over the producing op's contract axes of the
  output (kernel-graph order) -- so disjointness (V1), unions, Move's exact match and completeness are set
  operations; Move.coverage is a Box or a tuple of Boxes, whose Boxes must not overlap.
- Partials: the raw state of the output's contract (`partial_contract`, `OpEnv.raw_state`).  A partial over several
  contract axes is supported only when the output's reduces over its contract axes are nested plain sums (the state
  is the outermost sum over the covered contributions: the O / down projections over heads x head_dim, any union
  folds by addition); otherwise a partial covers part of one contract axis.
- Masked contributions: a mask qualifies when every reduce over its column axis folds a removed position as its
  identity -- a max of the masked score plus terms free of it, or a sum whose operand carries it only through one
  exp / exp2 of the masked score plus terms free of it (structurally equal mask nodes taken as one).  At a Merge the
  kept contributions for the merge box are the columns the qualifying masks' position predicate (row >= col, and
  row - col < window) accepts for at least one row of the box, on the global indices the evaluator masks with; the
  union is complete when it covers them.  For the traced attention this is "keys after every query of the box".
- A Compute writes values only when its region spans every contract axis of the output (plan.py's Compute rule);
  a mask-complete partial (a causal diagonal block alone) becomes values in a Merge, which may fold one piece.
- G': a Compute of an op not chosen for every class it writes is a V1 violation.
- V3: bytes = elements x dtype size per piece (a partial's extra state fields not counted), per step; kernels'
  on-chip intermediates are counted (an upper bound).
- V4: Plan.inputs of a boundary input within the contract on each device; Plan.outputs equal to the contract; every
  device ends holding its contract box of every output.
- Error: `refeval.rel_err` per output box against the reference; `ok` = no violation and error <= TOL = 1e-6.  fp64
  keeps the declared rounding points (numerics v1 casts, e.g. R cast to fp32 before the MLP norm), so a reordered sum
  can cross one: ~1e-7 at fp32, rarer and larger at bf16.  Observed on the test plans: <= 3.7e-16.

Reused: `mesh.sim` OpEnv (eval / raw_state / to_storage), fold, finalize, take / put; `mesh.partial`
op_kernel_graph / partial_contract / root_of; `kernel.refeval` random_env / rel_err / result; `mesh.regions`.

## Limitations

1. `mesh.sim.reference` does not run on the traced layer: `OpEnv.__init__` sizes only its inputs' axes and the
   rotary half `elementwise13` (Restrict onto output axis slice2) raises `ValueError: restriction slice2: evaluate
   needs its size` (pro6000 `/home/kaijian/aksolve/ir-study-20261206/p0_check/sim_reference_failure.log`).  The
   reference is the same loop over the traced graph with every axis sized; the OpEnv is built by `__new__` as
   `mesh.sim._full_x_env` does.
2. The kernel graph's order omits the parts a concatenation names (N_341b..., N_7437..., N_0b13..., N_9329... raise
   `'cat0' is not in list`); the checker appends them to the order.  With that, every alternative agrees with its
   declared twin on whole tensors (max rel diff 9.7e-14, the split-score attention N_ee93...; others <= 1.4e-15:
   pro6000 `/home/kaijian/aksolve/ir-study-20261206/p0_check/alternatives.log`).
3. Unsupported (reported): a region cutting an axis a Concat / Restrict addresses by offset (RoPE halves slice* /
   cat*, fused-weight axes _m*_w); one tensor read in two views by one op; contracts with pulled factors; a partial
   over two contract axes that are not nested sums (attention over head_dim and keys); folding partials held over
   different contract axes.
4. Masks: only masks whose removed positions fold as the identity (above) let contributions be skipped; a mask whose
   row axis is not an axis of the output keeps every column.  The evaluator and the kept set use global indices, not
   the mask's position maps (the traced masks' maps are the identity ("block", 0)).
5. A Merge ignores pieces whose box overlaps the merge box without containing it.
6. Kernel ids and `via` are not validated (no pricing).

## Validation (pro6000, CPU, 2026-12-06)

Base: branch prototype/ir-study at fb4e4aa (+ uncommitted `proto/`); this work changes only `cases.py`, `check.py`,
`test_check.py`, `NOTES_check.md` in `proto/ir_study/common/`.  Source: rsync of the worktree to
`~/aksolve/ir-study-20261206/p0_check/source`.

```
cd ~/aksolve/ir-study-20261206/p0_check/source && SRC=$PWD && \
PYTHONPATH=$SRC:$HOME/aksolve/pylib_dit:$HOME/aksolve/pylib_titan:$HOME/aksolve/pylib_tf PYTHONDONTWRITEBYTECODE=1 \
PYTHONHASHSEED=0 AK_MACHINE=h100x8 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
~/ak_solve_env/bin/python -P -m pytest -v -p no:cacheprovider proto/ir_study/common/test_check.py
```

Python 3.11.14, numpy 2.4.6, torch 2.15.0+cpu, transformers 5.22.2: 18 passed.
Log: pro6000 `/home/kaijian/aksolve/ir-study-20261206/p0_check/test_check.log`.  Probe reports (errors, counts, peak
bytes, violation messages of every test plan and of extra probes: progressive merge, merge by query halves, zigzag
query rows x interleaved keys, same-step move, unchosen alternative, malformed box, offset-axis cut, fused gate/up
through the concat op and through the resident, heads {0, 5} merged first as a non-Box union then completed):
`/home/kaijian/aksolve/ir-study-20261206/p0_check/probes.log`.

Tests (all small instance): small = full structure (C2, C3, C4); one-device plans (C2, C3, C4); sequence-parallel C3
(flat); attention split over keys on one device and across two devices with the partial moved and merged there;
head-parallel C2 with the output projection's partial (heads, two contract axes) reduce-scattered directly and
around the ring (48 moves whose coverage is a union of head Boxes that is not a Box); zigzag causal ring attention on
C2 (16 chunks, key / value chunks forwarded one device per step, 136 of 256 blocks computed: the 120 whose keys all
follow every query skipped, each step's partials merged per query chunk); tensor x sequence parallel C3 on
((a, 2), (b, 4)) (sub-box partial moves, sub-box merges); negatives: missing move -> V2, a partial folded twice ->
V1, wrong output placement -> V4, a partial over two non-sum contract axes -> unsupported, the ring with its partly
masked diagonal blocks also skipped -> never complete (V2).  Not verified: the full-size instance is only traced and
compared structurally, never executed.

## MLA cases C5-C7 and the check additions (P3, 2026-12-06)

Cases (cases.py): `CASES` maps a name to (registry model, part); `_layer(model, size)` traces through
`registry.workload` (batch 1 for the prefills, 8 for the decode step) and also returns the axis the registry's I/O
layouts shard (`Case.sharded`: "s" for the prefills, None for the decode step).  `io()` shards that axis on every
boundary tensor holding it and replicates the rest (unchanged for C2-C4).  The residual cut looks at every layer output
and requires exactly one whose producer reads R and a branch from it (C7: X1; the cache writes read no such pair).
New fields: `Case.model`, `Case.sharded`.  Small configs: README section 2.

| case | inputs | outputs | traced ops | extracted ops | classes made | with alternatives | params (resident) |
|---|---|---|---|---|---|---|---|
| C5 | X0, cos, sin | E_000073_352be78bf5 (traced `add59`) | 55 | 79 | 62 | 19 | 9 (0) |
| C6 | X0, cos, sin | X1 | 70 | 104 | 80 | 26 | 14 (1) |
| C7 | X0, Kcbefore_0, cos, sin, Vcbefore_0 | X1, Kc_0, Vc_0 | 72 | 106 | 81 | 27 | 15 (1) |

(C7's parameters include `const0`, the cache slot, int64, a constant of the trace.)  Small and full instances have the
same structure (test_mla `test_small_stands_for_full`).

check.py:
- Tolerance by numerics version: `TOL = {1: 1e-6, 2: 1e-9}`, `Report.tol` from `case.traced.numerics_version`.  v2
  graphs hold no Cast (the trace drops intermediate storage casts), so the fp64 reference and the plan evaluate the same
  expressions; observed errors on the MLA plans <= 7.7e-16.
- The decode cache write (`scatter`, fn index_copy, in place, point): evaluated over any region of its iteration axes
  as the state with the slot along its `dim` axis that the index names replaced by the source, on the region's global
  positions (`_index_copy`, the semantics of runtime/lib._run_scatter).  The reference evaluates it the same way and
  keeps the trace's constants (`g.meta["torch"]["consts"]`: the slot) instead of drawing them.  Any other op without an
  expression stays "unsupported" (the reference raises for it).
- Attention with two score parts: the e-graph's split-score alternatives (C2 N_b6e0..., C5 N_f57a...) need no change;
  their partials over the key axis are held in the online-softmax contract `partial_contract` derives (max, sum, sum)
  and fold as for the single-score attention (tested: ring and pass-Q on C2 and C5).
- k = v (the absorbed form as classify._attention builds it: the latent at both the key and the value slot, one view):
  `dict.fromkeys(op.inputs)` already reads it once; nothing else needed.  Not exercised (no such op in the current
  e-graph).  One tensor read under two different views by one op stays unsupported (reported), as before.

Validation: see NOTES_catalog.md section 8.
