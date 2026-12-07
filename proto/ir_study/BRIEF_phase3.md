# Phase 3 brief: the new e-graph's rewrites vs each candidate IR (A-E)

Tree: worktree `AutoKernel/egraph-v2`, branch `prototype/egraph-v2` (HEAD 3db47ae).  Approved plan:
`/Users/wangkaijian/.claude/plans/prancy-juggling-bentley.md` (section P3).

## What changed since phase 1

- **New e-graph** (`autokernel/mesh/{saturate,network,trees,pack}.py`; notes
  `ak/results/local_review/ir-study-20261206/rewrite_redesign/NOTES_egraph_v2.md`):
  - regions become contraction networks; the alternatives are contraction trees chosen by eps-Pareto (FLOPs,
    intermediate bytes, launches, cut bytes), static precomputation (derived residents), sibling packing (shared axes
    stay outside the direct sum), and a direct-sum split of attention scores where a component is a network;
  - an elementwise product of two tensors outside a sum is a region boundary (no norm-gain folding);
  - Llama now has only the QKV and gate / up packings; RoPE halves are not split any more.
- **numerics v2** for the DeepSeek workloads: intermediate float casts are storage, precision is bf16-based (no FP8 /
  FP4), fp32 accumulation.
- **MLA cases** in `common/cases.py`: C5 (DeepSeek-V3 prefill attention block), C6 (prefill layer), C7 (decode layer,
  fixed position, caches and hidden state replicated in and out); three meshes.
  - The small DeepSeek config keeps the full size's eps-Pareto outcome: C5 / C6 / C7 have 19 / 23 / 28 alternatives at
    both sizes.
  - The absorbed attention exists in C5 / C6 (key = value = the latent after the norm gain) and C7 (key = value = the
    written latent cache), classified as attention with score_parts and a shared value.
- **`common/` additions** (150 tests pass):
  - MLA families, naive and absorbed: tpsp, ulysses, agkv, ring, aglatent, their [absorb] forms, and the layer
    products; decode tp and dpattn;
  - `catalog.through(...)` gives the G' of the production absorbed form;
  - a resident-choice G' is lowerable through the shared Builder;
  - check covers the decode cache write and multi-part score partials.
  - Read `common/NOTES_check.md` and `common/NOTES_catalog.md` (§8) first.

## Your task (one IR per agent; write only in `ir_<x>/`)

0. **Keep your existing tests passing on this tree.** Rerun your IR's tests first.
   - The new e-graph removed alternatives some programs used (e.g. the old split-score attention over the RoPE halves).
     Adapt such programs, with a one-line justification each.
   - Fix your own lowering where it cannot lower a resident-choice G'. Known for A and D: `computed()` calls
     `op_by_name` on a resident.
1. **The four execution forms the new rewrites need.** For each form, write it as a program of your IR, lower it, and
   pass `common.check`. If your IR cannot express it, name the rule that forbids it, the primitive you would add, and
   the growth of your bounded space with that primitive (formula + numbers).
   - (a) **absorbed MLA attention**: two score parts, k = v = latent (shared value), K / V without the head axis
     (broadcast over heads), the latent axis never split inside the attention;
   - (b) **packed projections**: a direct-sum output axis sharded component by component (proportional blocks per
     component). In particular MLA's packed q_a_proj (+) kv_a_proj (1536 (+) 576 at full size, no shared axis), split
     column-wise;
   - (c) **derived residents**: precomputed weight products (e.g. W_UV·W_O) chosen through G' and placed by your IR;
   - (d) **key-axis partials of a multi-part score attention**: ring / split-KV over the latent.
2. **MLA catalog coverage** on C5 / C6 / C7 x the three meshes, absorbed families included (k/N, with the failures
   and why).
   - Also the MLA analogue of the Mercury hybrid: the head x context hybrid on the absorbed form, via
     `catalog.through`.
3. **Space and complexity**: your space size, objects to price and solver variables / constraints for C5-C7, by
   formula and substitution, next to your C2-C4 numbers, with the effect of the larger G' made explicit.
4. **Report**: a new section "egraph-v2 co-work" in `ir_<x>/NOTES.md`, and tests in `ir_<x>/test_egraph_v2.py`.
   - Final message:
     - one row per form (a)-(d): expressible as is / with extension X (cost) / no;
     - the MLA coverage;
     - the complexity deltas;
     - test commands and counts.

## Rules

- `common/` and `autokernel/` are frozen for you: report what blocks you (with a proposed fix) instead of editing them.
- Python only on pro6000: rsync the worktree (exclude .git) to `~/aksolve/egraph-v2/ir_<x>/source` and use the env
  line of README §5.
- At most 8 CPU threads; report instead of running anything estimated over 10 minutes.
- No git commands.
- Every number with its evidence (file:line, command, log path).
- Project hard constraints: AutoKernel/CLAUDE.md. Global rules: ~/.claude/CLAUDE.md and ~/.claude/code_ethnics.md.
