# T0.1 Front-end audit: full-layer training graphs (read-only)

Worktree `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search`, branch `prototype/ir-c-search`, HEAD
`73be442` (merge-base with `main` 7ed3b935b, 361 commits ahead). No repository file was modified. All
`path:line` references are into that worktree. The checks ran CPU-only (`CUDA_VISIBLE_DEVICES=""`) on the H100 box
copy `~/ak_m5`; the 28 files this audit cites have the same md5 locally and on the box
(`code_identity.txt`). "UNVERIFIED" marks claims from reading code only, without a run.

## 0. Conclusion

1. **A forward + backward + optimizer export already exists, but only for TorchTitan Llama3, only as a whole step,
   and it does not run unmodified on the H100 box.** `workload({"model": "llama_train", "flavor", "L", "seq"})` calls
   `titan_train.build`, which calls `aten.trace(..., joint_loss=0)`. That traces the AOTAutograd joint graph with no
   decomposition table. Every op gets `phase` fwd / bwd / opt, `g.saved` is filled, and each parameter gets one Adam op.
   - The T1 target is exactly `flavor="70B", L=4`. On the box, TorchTitan's 70B config is dim 8192, w13 2×28672, w2
     28672→8192, 64 query heads, 8 KV heads, no bias.
   - Against the TorchTitan checkout on the box (9b8c73318), `titan_train.py` has two API drifts and raises an error
     (§1.3).
   - With a two-line compat change confined to the probe, the 70B step (4 layers, seq 8192) traces on CPU in 36.9 s:
     572 ops (226 fwd / 319 bwd / 27 opt). Every op has a library match and a replicated price. After extraction and
     after `structure()`, `residents == {}`.
2. **Not supported today:**
   - Training a layer on its own: the registry's `llama_train` layer path is forward only.
   - Any DeepSeek-V3 training: the registry raises. The tracer also fails on the backward of HF `expand_kv` at full
     and small width (§1.5).
   - Full activation checkpointing: the front end has no notion of it, and the Graph carries no layer identity.
     `mesh/recompute.expand` exists, but IR C never calls it.
   - An IR C `Case` over a training graph: `cases.case` is hard-wired to forward-only layers. Its "whole" part
     collects only ops upstream of `g.outputs == ["loss"]`, so it would drop the whole backward.
3. **Backward ops in the traced graph.**
   - `attention_bwd` is a single op: Q K V O dO LSE → dQ dK dV.
   - Everything else is ATen primitives:
     - RMSNorm backward: a mul / rowwise-sum / rsqrt-power / scale / add chain, plus the gain gradient as a rowwise sum
       over `s`.
     - SwiGLU backward: sigmoid / sub / mul / addc, plus `local_map stack` for the fused w13.
     - RoPE backward: window / neg / concat / mul / add.
     - Linear dX and dW: einsums. dX contracts the output feature axis; dW contracts `s`.
     - Residual add backward: no op. The gradient passes through unchanged, and an elementwise `add` accumulates it at
       each fan-out.
   - The fused library forms (`rmsnorm_bwd`, `rmsnorm_dgain`, `silu_bwd`, `silu_mul_bwd`, `mul_bwd`) exist in
     `mesh/autodiff.py`, `mesh/classify.py` and `runtime/lib.py`. The tracer path never emits them, and
     `mesh/autodiff.py` has no caller.
4. **Residents are already off in a training graph that keeps its optimizer ops.** `egraph.is_static` excludes every
   parameter an `opt` op updates. Verified: `residents == {}` after `extract.expand` and after `structure()`. The
   single gate to change, if T1 drops the opt ops, is `autokernel/mesh/egraph.py:31-52`.
5. **Multi-output contractions.** The five IR C files key everything by output class (one entry per output), not
   by op. There is no `outputs[0]` and no single-output unpacking in any of them. What blocks `attention_bwd` is
   semantics and pricing:
   - (a) `builders.needed` only knows a causal contraction over the key axis. dK / dV contract the query axis, so
     under a query split they never become complete (UNVERIFIED, code reading).
   - (b) `cost.Blocks.compute` takes the causal piece path only for kind `attention`.
   - (c) There are 0 measured `attention_bwd` rows on the H100 and no `attn_table`.
   - (d) `cost.fold` / `cost.state` price O and LSE together, which double-counts once LSE is live, as it is in
     training (UNVERIFIED, code reading).
   - (e) In the box-TorchTitan trace, the GQA query-group axis is flagged INNER. Verified effect: attention is priced
     as 8 heads instead of 64 (fwd 247.6 µs vs a 1194 µs FLOP bound; bwd 725.7 vs 2985 µs), and the group axis cannot
     be split.
6. **T1 minimal change set: roughly 130–260 LOC across about 6 files, plus decisions** on the TorchTitan version and
   the GQA-INNER fix, the layer-identity rule for full AC, the training I/O / memory contract, and the attention_bwd
   table (§4).

## 1. Tracer and workload entry

### 1.1 Where things live

| Piece | Evidence |
|---|---|
| `workload(d)` | `autokernel/workloads/registry.py:65-95` |
| torch tracer | `autokernel/workloads/aten.py:1982-2041` `trace(module, args, ..., preserve_float_casts, numerics_version, joint_loss)` |
| IR C entry | `proto/ir_study/common/cases.py:143-154` `_layer`: `workload(dict(kind="torch", model=model, L=1, batch=..., mesh=[WORLD], ends={}, config=...))` then `structure(g0, ...).g` (`autokernel/search/problem.py:65-94`) |
| training model | `registry.py:11-12` "torch / llama_train  one training step of TorchTitan's Llama3 (workloads/titan_train.py): forward, backward and Adam" |

### 1.2 How training is selected

- The model name selects training; there is no separate flag. At `registry.py:83-89`,
  `if d["model"] == "llama_train": ... g = titan_train.build(d.get("flavor"), d.get("L"), d.get("seq"), mesh, numerics_version)`.
- `titan_train.py:93-102` `build` calls `trace(_Step(model), (tokens, labels), ..., joint_loss=0)`. `_Step.forward`
  (`titan_train.py:26-30`) returns `F.cross_entropy(self.model(tokens, positions, meta).float(), labels)`.
- `aten.py:2005-2006`: `if joint_loss is not None: ep = _joint(ep, joint_loss)`. At `aten.py:1969-1979`, `_joint` is
  `_decompose_exported_program(ep, cia_to_decomp={}, python_decomp_table={}, joint_loss_index=loss, ...)`, i.e. the
  AOTAutograd joint graph with no decomposition table, "so an attention and its backward stay one op each".
- Phase assignment: `aten.py:346` `self.phase = "fwd" if n in forward else "bwd"`. `forward_nodes` (`aten.py:358-369`)
  is the set of nodes the loss is computed from.
- `aten.py:2348-2358`: `g.saved = {o.name: tuple(t for t in o.inputs if t in forward) for o in g.ops if o.phase == "bwd"}`
  (line 2352). Each parameter gradient ends in `g.op(f"opt_{tn[w]}", "elementwise", ..., spec=dict(fn="adam"), phase="opt")`
  (lines 2355-2356), and the gradients are removed from `g.outputs`.
- IR fields: `Op.phase` (`autokernel/mesh/ir.py:79`) "fwd | bwd | opt". `Graph.saved` (`ir.py:398`) "bwd op -> tensors
  it reads from the forward pass". `Op.out_contract(out)` (`ir.py:83-91`) gives each output its own contraction.
- Constraints:
  - `aten.py:1998-1999`: a joint graph requires `preserve_float_casts`.
  - `registry.py:71-73`: the registry accepts only one-dimensional meshes (IR C re-meshes to 2x4 / 4x2 itself).
  - `registry.py:75-76`: `llama_train` defaults to numerics v1.

### 1.3 Verified run: does the step export? (`check_trace.py`)

**Without compat, it fails.** `box_out/debug_L2_s256_nocompat.log`:
`titan_train.py, line 61 ... cfg.local_compile_regions = [] ... AttributeError: 'Config' object has no attribute 'local_compile_regions'`.

**A second drift appears after the first is patched.** `box_out/debug_L2_s256_compat1.log`, from `titan_train.py:28`
`_get_attention_metadata(positions, max_num_documents=1, max_context_length=...)`:
`TypeError: Decoder._get_attention_metadata() got an unexpected keyword argument 'max_context_length'`.

In TorchTitan 9b8c73318 on the box, `Decoder._get_attention_metadata(positions, *, padding_mask, max_num_documents)`
reads `self.config.max_context_length`. GraphTrainer itself does `graph_model.local_compile = LocalCompileConfig()`
(`torchtitan/experiments/graph_trainer/configs.py:359` on the box).

The probe (`check_trace.py:compat_model_config`) changes exactly these two lines. It is not a repository change.

**With compat, it exports.** `box_out/70B_L4_s8192.json` (flavor 70B, L=4, seq 8192):

| quantity | value |
|---|---|
| trace time (CPU) | 36.9 s |
| ops | 572: fwd 226, bwd 319, opt 27 |
| multi-output ops | 4 × `attention` (2 outputs), 4 × `attention_bwd` (3 outputs); nothing else |
| bwd kinds | attention_bwd 4; einsum 34 + embed_dw 1; elementwise mul 109, copy 44, scale 28, add 25, expr 16, concat 12, neg 8, sub 5, sigmoid 4, addc 4, exp 1, pick_bwd 1; rowwise sum 19; local_map stack 4 |
| `g.saved` (no AC) | 136 bwd ops read forward tensors; 111 distinct tensors (26 parameters); 19,010,037,760 B of non-parameter saved tensors (unsharded) |
| library match / price | `runtime/dispatch.library_op` matched all 572 ops, and `price/leaf.op_time` (replicated, h100x8) priced all of them: `nomatch {}`, `noprice {}` |
| `mesh/extract.expand` | 567 ops (221 / 319 / 27), `residents {}`, 0.20 s |
| `search/problem.structure` (`check_structure.py`) | 566 ops (220 / 319 / 27), `residents {}`, 0.79 s. Clustering found repeated blocks but no fold run: "blocks 0 .. 2 of 4 are placed periodically; the others are outside the run", "run of 3 blocks (reach 1, irregular [0]): no generic block" |

`box_out/debug_L2_s256.json` (debugmodel, 2 layers) gives the same picture: 310 ops (122 / 173 / 15), every op
matched and priced, `residents {}`.

### 1.4 What exists and what is missing (Llama)

Exists:
- A whole-step joint trace: head + L layers + tail + CE loss + backward + Adam.
- Phases and `g.saved`.
- One `attention_bwd` op per layer.
- An optional-recompute graph pass, `autokernel/mesh/recompute.py:9-84` `expand(g, optional)`:
  - It clones eligible forward ops as phase `bwd` ops named `<op>#rc`.
  - Each clone is placed before the earliest backward use of the op (`recompute.py:14-35`).
  - Backward ops are renamed to read the clones (`recompute.py:65-68`), and the extraction maps are kept
    (`recompute.py:70-83`).

Missing:
- **Layer-only training**: `registry.py:41-45` routes `llama_train` with `ends {}` to `titan_train.build_layer`, which is
  "forward only (no loss, so no backward and no optimizer)" (`titan_train.py:81-90`).
- **Full-AC segmentation**: no front-end option. The traced Graph carries no layer identity: `grep nn_module_stack /
  recompute / ac_graph_id` over `autokernel/` finds nothing. IR C does not import `mesh/recompute`; no grep hit under
  `proto/ir_study`.
  - How it could be expressed: `recompute.expand(g, optional=F)` with F = the forward ops of each decoder layer
    except the op that writes that layer's output X_{k+1}. That op stays un-cloned, so X_{k+1} is saved, and every
    clone of layer k recomputes from the saved X_k and the parameters. This is consistent with `recompute.py:30-34`:
    a clone reads another clone only when its producer is eligible.
  - The missing piece is a graph rule that yields F without name or pattern matching (hard constraint 3). Candidates:
    - the residual-stream rule of `cases._residual` (`cases.py:186-195`) generalised to a chain of layers;
    - the repeated-structure period from `RepeatedGraph`, which found clusters but no run on the step (§1.3);
    - TorchTitan's own per-block AC annotation. UNVERIFIED whether export keeps it; the tracer reads no node meta.
- **IR C Case for training**:
  - `cases.py:121`: `whole = set().union(*(_upstream(g, producers, o)[0] for o in g.outputs))`, and `g.outputs == ["loss"]`
    (verified, §1.3), so backward and opt ops fall outside every part.
  - `cases.py:119` calls `_residual` unconditionally, and `cases.py:194` has `r, = found`.
  - `Case.io` (`cases.py:97-107`) has only "sharded on the contract axis, else replicated". The step contract instead
    says "parameters, their gradients and the optimizer state are placed by the search" (`titan_train.py:105-110`).
- **Memory**: the Stage-1 MILP has no memory rows. `grep -i memory|bytes` over `milp.py` / `spatial_milp.py` finds
  only a comment at `spatial_milp.py:221`. S1 reports `peak_bytes` (`cost.py:591`) but does not constrain it.

### 1.5 DeepSeek-V3 layer-0 probe (`check_deepseek_bwd.py`, `ds_copy_node.py`)

- `registry.py:81-82`: `if d["model"] in _LAYER_ONLY: raise Unsupported(... one layer traced alone only (ends {}))`.
  `deepseek_torch.build_layer` traces forward only (`deepseek_torch.py:47-75`).
- The probe uses HF `DeepseekV3ForCausalLM` with `num_hidden_layers=1` (layer 0, dense MLP), `deepseek_torch.CONFIG`
  widths, and the model's own LM loss (`shift_labels` given). Both full width at seq 4096
  (`box_out/ds_full_s4096.log`) and small width at seq 256 (`box_out/ds_small_s256.log`) fail the same way:
  `aten.py, line 468 ... Unsupported: copy: applying aten.copy.default to an uninitialized tensor`.
- The failing node: `copy_2 = aten.copy.default(new_empty_strided, _to_copy_26)` with shape (1, 32, 256, 24) =
  heads × (nope 16 + rope 8). It is followed by `copy(slice[..., 16:], zeros_like)` and `slice_scatter`
  (`box_out/ds_copy_node.out`, phase bwd).
- Source: HF `DeepseekV3Attention.expand_kv` (transformers 5.22.2,
  `modeling_deepseek_v3.py:421-424` on the box): `key_states = kv_nope.new_empty(...)`, then
  `key_states[..., :nope].copy_(k_nope)` and `key_states[..., nope:].copy_(k_rot)`. The tracer lowers that forward
  (`aten.py` docstring: "new_empty / empty_like, then copy_ into slices"). Its AOTAutograd backward uses a functional
  `copy` on a fresh buffer plus `slice_scatter`, which `aten.py:465-468` rejects (`name not in {"slice", "copy_", "fill"}`).
- Further, UNVERIFIED because the trace stops earlier: `mesh/classify.py:243`
  `if v is None or output is None or set(v.axes) != set(k.axes): return None`. MLA's V head dim (128) differs from
  QK's (192), so MLA `attention_bwd` would get no library match, and `runtime/dispatch.py:30-32` raises
  `Unsupported("no library match")`.

## 2. Backward operator set

| Backward | Defined where (how) | In the traced graph (70B L1, `box_out/bwd_ops_70B_L1_s8192.log`) |
|---|---|---|
| attention_bwd | IR kind `ir.py:13,31`. Tracer `aten.py:1534-1561` (`self.rec("attention_bwd", [*ins, o.tensor, dot, lse.tensor], [dq.tensor, dk.tensor, dv.tensor], contract=[kk, s, *extra], ...)`), from `op_varlen_attn_backward` (`aten.py:1500-1517`) / `_scaled_dot_product_flash_attention_for_cpu_backward` (`aten.py:1470-1474`). Expression `mesh/semantics.py:385-410`. Library match `classify.py:200-271`. Runtime `lib.py:1253-1257` `_sdpa_cudnn_bwd`, `:1265-1269` `_sdpa_flash_bwd`, `:1210` `_cp_attention_bwd`, dispatch `:1555-1569`. Price model `price/leaf.py:447-531` (`pair_flops = 6*score + 4*value` at :463, `_attention_bwd_passes` :390-398) | `attention_bwd129 [copy35, copy36, win14, attn37, mm133, lse38] -> [dq134, dk135, dv136]`. Per-output contract: dq `[d, s_k]`, dk / dv `[d, s, group]` (`box_out/70B_L4_s8192.json` `attention_ops`) |
| RMSNorm backward | Primitives in the trace: TorchTitan's eps 1e-5 ≠ `_EPS` 1e-6, so `op_rms_norm` emits primitives (`aten.py:1450-1454`), and AOTAutograd differentiates those. Fused forms exist but are not emitted: `autodiff.py:133-147` (`rowwise fn=rmsnorm_bwd`, `einsum fn=rmsnorm_dgain`), `classify.py:435-497`, `lib.py:418-424` (`aten._fused_rms_norm_backward`), `lib.py:295-300` | ffn_norm: `elementwise110 mul(dY, normed x) -> rowwise112 sum c=['s']` (dgain → `opt_..._ffn_norm_weight`); `elementwise111 mul(dY, gain), 114 mul(·, x), rowwise116 sum, 117-118 rsqrt³, 119-123 scale/mul, 124 add` = dx |
| SiLU / SwiGLU backward | Primitives. Fused forms not emitted: `autodiff.py:175-187` (`silu_bwd`, `silu_mul_bwd`, `mul_bwd`), `classify.py:501-546`, `semantics.py:327-335`, `lib.py:563-588` | `elementwise98 mul(dZ, silu)` = d(up); `99 mul(dZ, up)`; `100 sigmoid(gate)`; `101 sub(1, σ)`; `102 mul(gate, 1-σ)`; `103 addc`; `104 mul(σ, ·)`; `105 mul` = d(gate); `local_map106 stack(dgate, dup) -> [s, 2, ffn]` (fused w13; `aten.py:1692-1709`) |
| Linear dX / dW | einsum from AOTAutograd's mm. IR-level rule `autodiff.py:78-111,125-127` (unused) | w2: `einsum96 [dY(s,e), Z(s,ffn)] -> dW(e,ffn) c=['s']`; `einsum97 [dY(s,e), W2(e,ffn)] -> dX(s,ffn) c=['e']`. Same pattern for wo (127/128), wqkv (149/150), w13 (107/108), lm_head (77/78). 34 bwd einsums in L4 = 8 per layer × 4 + lm_head 2 |
| RoPE backward | Primitives: rotate-half's slices become windows (`aten.py:989-1006`), and the gradient of the halves is concatenated by `padded_sum` / `op_slice_backward` (`aten.py:1161-1182`) | `elementwise132 mul(dK, sin)`, `133/134 windows`, `135 neg`, `136 concat`, `137 mul(dK, cos)`, `138 add`; same for dQ (140-146); `148 concat(dq, dk, dv)` along the fused qkv slot axis |
| Residual add backward | No op: the gradient of `add` is the incoming gradient itself. Fan-out accumulation is an elementwise `add` | `elementwise126 add(copy99 = dX1, copy130 = ffn-branch dh)`; `elementwise168 add(add131, copy174 = attention-branch dX0)` → `embed_dw` |
| (others) | CE: `op_log_softmax_backward_data` `aten.py:1379-1383`, `op_nll_loss_backward` `aten.py:1408-1414` (`pick_bwd`); `op_embedding_dense_backward` `aten.py:1653` (`embed_dw`) | `elementwise70 pick_bwd` … `einsum169 embed_dw` |

`mesh/saturate.py` (e-graph v2) defines no backward rules:
- It keeps opt ops fixed: `saturate.py:108-110`, and `saturate.py:674` `if op.phase != "opt": eg.op(op)`.
- It keys classes by phase: `saturate.py:188` `("net", dtype, "static" if static else self.phase, key)`, and `:427`.
- It never inlines across phases: `saturate.py:366` `if not reads or any(c.phase != op.phase for c, _ in reads): return False`.

`mesh/autodiff.py` has no caller. Its only mentions are docstrings: `ir.py:5`, `schedule.py:5`, `aten.py:2349`. It assumes
one main output per op (`autodiff.py:115` `main_out = op.outputs[0]`).

Missing:
- No backward op is missing from the Llama trace: all 572 ops match and are priced.
- Missing for DeepSeek-V3: the backward of `expand_kv` (§1.5), and an MLA `attention_bwd` library match (UNVERIFIED).
- Missing for pricing: measured rows for `attention_bwd`. `autokernel/data/tables/h100/leaf_measured.jsonl` has 114,850
  `attention|` rows and 0 rows containing `attention_bwd`, and there is no `attn_table.jsonl` for h100 (the
  `tables/h100/` listing: attention_decode, copy, leaf_measured, leaf_tables, peer_ce_2d).

**Turning off `g.extraction.residents`.** Residents are created only for static classes:
`autokernel/mesh/extract.py:289-295` `if cls.static: tensor = "resident_" + name ... residents[name] = tensor`.

Static means proven by `autokernel/mesh/egraph.py:31-52` `is_static`. At line 33,
`updated = {op.inputs[0] for op in g.ops if op.phase == "opt"}`, and line 42 rejects
`name in updated`. That set is seeded at `saturate.py:103-105`.

In a training graph that keeps the opt ops, every trained weight is therefore non-static, and residents are empty.
Verified: `residents {}` from `extract.expand` and from `structure()` (§1.3). This also covers DeepSeek's absorbed
weight products: no static class means no resident. No change is needed as long as T1 keeps the `opt_*` ops (or the
`updated` set).

The minimal change point, only if T1 removes the opt ops: `egraph.is_static` (`egraph.py:31-52`), e.g. treat a
parameter as updated when the step produces its gradient. That is one predicate.

The IR C readers of `g.extraction.residents` on the two-stage path build dicts or sets from it, so `{}` simply means
"no resident option": `cases.py:133`, `coarsen.py:76,114`, `price.py:90,94,217`, `spatial.py:135`, `builders.py:205`,
`cost.py:678,824`. Other readers (grep, not audited): `ir_c/count.py:118`, `experts.py:89`, `factored.py:659`,
`search.py:87,186`, `programs.py:299-310`, `common/check.py:87`, `catalog.py:562`, `signature.py:142`.

## 3. Multi-output contraction compatibility (five files)

The files are keyed per output class (one entry per output), not per op. The forward attention already exercises a
two-output contraction (O, LSE). `signature.py:32` `CONTRACTING = ("einsum", "attention", "grouped_einsum",
"attention_bwd")` makes `attention_bwd` a single-op MacroOp.

Every place that touches op outputs or classes:

| file:line | code | verdict for attention_bwd |
|---|---|---|
| `coarsen.py:111` | `made = {op: [case.class_of[t] for t in g.op_by_name(op).outputs] ...}` | list per op: OK |
| `coarsen.py:117,149,179` | `reducing`, merge edges and `is_contracting` only for non-CONTRACTING | attention_bwd is a MacroOp alone: OK |
| `coarsen.py:170-174` | `ins` / `outs` / `internal` per class | OK |
| `coarsen.py:178` | `axes = ... a in S[rep] and a not in F` (`space.splittable` excludes INNER, `space.py:33-37`) | the GQA group axis is INNER in the box trace → not splittable (§3, issue e) |
| `coarsen.py:280,295,301-310` | `blocks.compute(op, region)` once per op task; `out = next(x for x in po.outputs if class_of[x] == t)`; `for out in o.outputs` | one price for the three outputs (one kernel); multi-op groups only: OK |
| `lower.py:151,171-177` | `made` over all outputs; `for out in o.outputs: self.merge(fam, o, out, k, per, steps[op])` | per output: OK |
| `lower.py:256-284,325-335` | `merge` per output class, `coverage(g, o, out, ...)`, `_contributions` keyed `(fam.op, out)` | OK; completeness relies on `builders.needed` → issue (a) |
| `lower.py:259-260` | `if c not in self.readers and c not in self.contract: return  # a dead output (e.g. the attention's unread LSE)` | in training the forward LSE is live (read by `attention_bwd`): this merge path runs for the first time → issue (d) |
| `lower.py:266` / `ir_c/ir.py:46` | one `Family.merge` ("consumer" / "chain") per family | dQ (partial over `s_k`) and dK/dV (partial over `s`) share one rule: not a one-output assumption; a shared choice |
| `spatial.py:84-91` | per exit class: `p = next(op ... if t in [class_of[x] for x in ...outputs])`, `out = next(x for x in o.outputs if class_of[x] == t)` | OK |
| `spatial.py:155-156` | `assert self.fallback == 0` | does not cover attention_bwd: the counter increments only in `cost.py:255-262` (`_call`, reached from the forward `_causal`) → issue (c) |
| `spatial.py:190-191` | `_ends` producer family by class | OK |
| `spatial_milp.py:76-81` | `made[t]` per exit class, `class_of={t: t for t in made}` | OK |
| `spatial_milp.py:192-197` | one `S` / `F` per MacroOp | dQ / dK / dV all ready at `F_o`: consistent with one kernel |
| `cost.py:130-131` | `live` over all outputs | OK |
| `cost.py:139` | `causal = op.kind == "attention" and op.spec.get("causal")` | **issue (b)**: causal attention_bwd never takes the piece path; priced by `_leaf` on a sliced graph, so a block with clipped keys gets `op_model`'s `causal = 0.5` (`leaf.py:452`) or the `"regions"` geometry with positions restarting at 0 (`dispatch.py:96-104`) (UNVERIFIED numerically) |
| `cost.py:229,236` | `_causal` loops outputs | forward only |
| `cost.py:273-282` | `state()`: a non-sum partial's state includes 2 row statistics per row | **issue (d)**: with LSE live and moved as its own class, the statistics move twice (UNVERIFIED) |
| `cost.py:295-296` | `acc = [(o, ...) for o in op.outputs if set(_axes(cov)) <= set(op.out_contract(o))]` | **issue (d)**: an own fold of one output prices the accumulate of every output sharing the contraction (O and LSE); `lower` emits one Merge per live output, so it is counted twice (UNVERIFIED). attention_bwd's sum partials return earlier (`summed`), so (d) concerns the forward attention in training |
| `cost.py:614-616`, `:718-733` | `producer(t)` by class; compute writes every output | OK |
| `cost.py:747-761` | `merge`: `cov = None if covers(g, covs, needed(g, op, out, box)) else ...` | issue (a) |

Issues with evidence outside the five files but reached from them:
- **(a)** `proto/ir_study/common/builders.py:95-101` `needed`:
  `if sp.get("causal") and sp.get("key_axis") in op.out_contract(out): return make_box(...key_axis up to the last query...); return Box()`.
  For dK / dV, `out_contract` is `[d, s, group]`, so `needed` asks for all of `s`. But `ir_c/ir.py:173-180`
  `clip` removes tasks whose queries all precede the key block. A dK / dV partial under any split of `s` therefore
  never reaches `complete` (`builders.py:361-365`). `Builder.merge` then raises "1 partial piece(s)"
  (`builders.py:369-370`), or the piece stays partial. UNVERIFIED by run (no training Case exists yet).
- **(c)** No measured `attention_bwd` rows and no `attn_table` (§2). Replicated `op_time` falls back to the roofline
  model.
- **(e) Verified**, `check_attn_price.py` → `box_out/attn_price_70B_L1_s8192.json`, and
  `check_inner_group.py` → `box_out/inner_group_70B_L1_s8192.json`:
  - In the box-TorchTitan trace, the query operand's leaves are `s` (causal), `wqkv_weight00` (8, KV heads),
    `wo_weight110` (8, query group, flags `["inner"]`) and `wqkv_weight011` (128, inner).
  - The INNER flag comes from `elementwise11`, the window of the fused per-KV-head qkv projection output
    `mm11 [s, prod19] -> win12`. `aten.py:1002-1005` flags a window's axis and its part INNER.
  - `dispatch.attention_roles` (`dispatch.py:181-193`) returns head `[]`, batch `['wqkv_weight00']` and inner
    `['wo_weight110', 'wqkv_weight011']`, so `op_model` counts 8 heads.
  - Measured with no measured row and no `attn_table`, at `tc = 9.209e14`:
    - fwd `attention35`: 247.6 µs, against 1193.95 µs FLOP time for 64 heads (causal half);
    - bwd `attention_bwd129`: 725.7 µs, against 2984.89 µs.
  - Through `space.splittable` (`space.py:36`), the group axis also cannot carry a digit.
- **Minor.** `local_map stack` now appears in the backward (4 in L4). IR C never reads `spec["shard_axes"]`: there is no
  `local_map` / `shard_axes` hit under `proto/ir_study`. For `stack` (a pure copy), splitting any axis is semantically
  fine, but the runtime contract (`ir.py:15-17`) allows only `shard_axes`.

## 4. T1 minimal change estimate (trace, lower and price the 4-layer full-AC training graph)

| # | change | files | ~LOC | risk / decision |
|---|---|---|---|---|
| a | TorchTitan API drift: `local_compile_regions` → `local_compile = LocalCompileConfig()`; drop `max_context_length=` | `autokernel/workloads/titan_train.py:28-29,43,61` | 3–5 | **Decision:** which TorchTitan to pin for both arms (`titan_train.py:9-11`: the baseline runs the same config). The docstring says 0.4.0; the box has 9b8c73318 (`assets/version.txt` 0.2.2), which fuses wqkv per KV head and w13, so the trace layout differs from older runs |
| b | GQA group axis INNER (issue e) | `aten.py` window rule (`:989-1006`) or the choice of upstream model | unknown | **User Gate:** needs a general rule (no pattern match). Alternatives: a TorchTitan config without fused qkv (UNVERIFIED whether one exists), or a training workload over HF transformers Llama (C4's path; its GQA is an expand, priced from measured rows), which has no registry training entry today |
| c | Full AC: `recompute.expand(g, optional=F)` with F from a graph rule for layer boundaries (keep only X_k) | new small pass, or `cases.py`; reuses `mesh/recompute.py` | 40–80 | **Decision:** the layer-identity rule (§1.4). Head / tail activations stay saved; `g.saved` is renamed by `recompute.py:56` |
| d | IR C training Case: outputs = loss + parameter-gradient classes (the opt inputs) or the opt outputs; skip `_residual` for whole; I/O contract for parameters / gradients / optimizer state | `proto/ir_study/common/cases.py` | 40–80 | **Decision:** the contract (registry says "placed by the search"; the AutoParallel baseline rule says input / output / memory 1/N). Stage 1 has no memory rows (§1.4); a memory constraint would be a new row family (User Gate) |
| e | attention_bwd pricing: H100 measured rows (library kernel, tabulated per hard constraint 4; cf. sibling `t0/2_fa3_bwd/`), a causal piece path for `attention_bwd` in `Blocks.compute` / `_causal` / `piece_key`, and the fallback counter | `proto/ir_study/common/cost.py:139,210-262` (+ table) | 30–60 | Without it, every causal block of attention_bwd is roofline, and the full-size assertion does not see it |
| f | Causal completeness for a contraction over the query axis (dK / dV) | `proto/ir_study/common/builders.py:95-101` | 5–10 | + one unit test on the real trace's op (Test Gate: plan first) |
| g | Live LSE: fold / state of O and LSE once (issue d) | `proto/ir_study/common/cost.py:273-301` | 10–20 | Changes forward-attention pricing under a key split only when LSE is live; inference cases (LSE dead) are unchanged |
| h | Respect `local_map` `shard_axes` in IR C's space (or confirm it is safe for `stack`) | `proto/ir_study/ir_c/space.py:33-37` | 5–10 | minor |
| — | DeepSeek-V3 (not T1): tracer support for a functional `copy` into `new_empty_strided` + `slice_scatter`; MLA `attention_bwd` classify (`classify.py:243`); a registry training entry | `aten.py`, `classify.py`, `registry.py` | 40–80 | `aten.py` and `classify.py` are shared with every model |

**Total for Llama T1:** about 130–260 LOC in about 6 files (a, c, d, e, f, g, h), plus the design items b and d
(memory), which need the user before implementation. No change is needed in `coarsen.py`, `lower.py`, `spatial.py`
or `spatial_milp.py` for multi-output.

Other risks:
- `llama_train` defaults to numerics v1 (`registry.py:75-76`), which makes most e-graph rewrites inert at rounding
  points. Choose v1 or v2 for T1.
- IR C does not use AK's subgraph clustering. On the step, `structure()` finds no fold run (§1.3). Hard constraint 2
  ("开了子图聚类的全图") needs an interpretation for IR C.
- The no-AC saved set is 19.0 GB unsharded at seq 8192 (§1.3). Its full-AC counterpart is not measured here.

## 5. Reproduction

- **Code**: local worktree HEAD `73be442`. The box copy `~/ak_m5` is not a git checkout; the md5 of all 28 cited files
  match (`code_identity.txt`).
- **Box**: `ssh -i ~/.ssh/ak-h100 ubuntu@18.231.99.149`, CPU only (`CUDA_VISIBLE_DEVICES=""`). No `~/.gpu.lock` was
  taken and no GPU was touched.
- **Environments**:
  - `~/ak_env` (torch 2.15.0+cu132, transformers 5.22.2) cannot import TorchTitan: `ModuleNotFoundError: No module named
    'spmd_types'`. So the TorchTitan traces used `~/titan_env/bin/python` (torch 2.15.0+cu132, TorchTitan editable
    `~/torchtitan` @ 9b8c73318).
  - The DeepSeek probe used `~/ak_env/bin/python`.
  - `PYTHONPATH=~/ak_m5` in both cases.
- **Commands**, run in the box scratch dir with the scripts from this directory:
  ```
  titan_env check_trace.py --flavor debugmodel --layers 2 --seq 256 --extract --out debug_L2_s256.json            # fails: drift 1
  titan_env check_trace.py --flavor debugmodel --layers 2 --seq 256 --extract --compat --out debug_L2_s256.json   # (after drift 2 added) ok
  titan_env check_trace.py --flavor 70B --layers 4 --seq 8192 --extract --compat --out 70B_L4_s8192.json
  titan_env check_attn_price.py --flavor 70B --layers 1 --seq 8192 --out attn_price_70B_L1_s8192.json
  titan_env check_inner_group.py --flavor 70B --layers 1 --seq 8192 --out inner_group_70B_L1_s8192.json
  titan_env check_bwd_ops.py --flavor 70B --layers 1 --seq 8192 --out bwd_ops_70B_L1_s8192.json
  titan_env check_structure.py --flavor 70B --layers 4 --seq 8192 --out structure_70B_L4_s8192.json
  ak_env    check_deepseek_bwd.py --seq 256 --small --extract --out ds_small_s256.json
  ak_env    check_deepseek_bwd.py --seq 4096 --extract --out ds_full_s4096.json
  ak_env    ds_copy_node.py > ds_copy_node.out
  ```
- **Scripts**: `check_trace.py`, `check_attn_price.py`, `check_inner_group.py`, `check_bwd_ops.py`,
  `check_structure.py`, `check_deepseek_bwd.py`, `ds_copy_node.py` in
  `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/results/search/training/t0/1_frontend_audit/`.
- **Raw outputs**: `.../1_frontend_audit/box_out/`.
- **Probe-only compat**: `check_trace.py:compat_model_config` replaces `titan_train.model_config` and
  `titan_train._Step.forward` in-process, differing from the repository in the two lines named in §1.3. Every other
  traced line is the repository's.
