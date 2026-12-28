"""Which implementation runs a library leaf: one decision shared by pricing (price/leaf.py, on the CPU solver machine)
and execution (runtime/lib.py, on the GPU machine).  It depends only on the op, its tiling's local shape and the
machine's installed libraries (data/machines/<m>.json "libs"), never on what happens to be importable, so a price is
always the price of what will run.  No torch import (the solver machine has none)."""
from __future__ import annotations

import math
from dataclasses import replace

# implementations whose measured prices carry an "|impl:<name>" suffix in their leaf key (price/leaf.leaf_key); the
# others are the defaults every earlier measurement was taken with, keyed as before
PREFIX_ATTN_IMPLS = ("aten_flash_prefix", "aten_flash_prefix_paged")
# library implementations that can skip writing a statistic output no one reads (capability; priced by
# price/leaf._unread_statistic_saving)
SKIPS_UNREAD_STATISTIC = PREFIX_ATTN_IMPLS
TAGGED = ("flashinfer_mla", "fa3_softcap", "fa3_qv", "fa3", "torch_chunked", *PREFIX_ATTN_IMPLS)

ATTN_BACKEND = "cudnn"


def _libs(machine=None):
    from autokernel.paths import machine_libs
    return machine_libs(machine)


def library_op(g, op):
    """Bind a library call to a structural match; an unmatched expression has no library candidate."""
    from autokernel.mesh.classify import classify
    from autokernel.mesh.ir import Unsupported
    match = classify(g, op)
    if match is None:
        raise Unsupported(f"{op.name}: no library match for the stored expression")
    return replace(op, kind=match.kind, inputs=match.inputs, spec=match.spec)


def library_binding(op):
    """The library call's binding (label, operands, spec) saved in its fragment (I1: the label is read here), in its
    JSON form -- the form a saved plan reads back, so a constructed fragment equals its round trip."""
    import json
    return json.loads(json.dumps(dict(kind=op.kind, inputs=list(op.inputs), spec=op.spec)))


def attention_leaf(op):
    """Whether a library op is an attention leaf (forward or backward)."""
    return op.kind in ("attention", "attention_bwd")


def softmax_attention_leaf(op):
    return op.kind == "attention" and op.spec.get("norm", "softmax") == "softmax"


def _indexed_write_shard(g, op, tiling):
    if op.kind != "scatter" or op.spec.get("fn") != "index_copy" or not op.spec.get("point"):
        return False
    axis = g.tensors[op.inputs[0]].axes[op.spec["dim"]]
    return any(a == axis and g.mesh.size(u) > 1 for u, a, _ in tiling.map)


def calib_key(op, tiling):
    """The measured-price key of a library op (price/leaf: the library leaf table is keyed by the label)."""
    return f"op:{op.kind}:{tiling.describe()}"


def _saved_library_op(g, op, leaf):
    """Read the constructed argument binding, with support for older saved calls."""
    binding = dict(leaf.body.args).get("spec") if leaf is not None else None
    if binding is None:
        return library_op(g, op)
    return replace(op, kind=binding["kind"], inputs=tuple(binding["inputs"]), spec=binding["spec"])


def _regional_output_dtype(op, dtype, rule):
    """Attention library calls may accumulate multiple rectangles in one regional output."""
    return "fp32" if rule != "store" or op.kind in ("attention", "attention_bwd") else dtype


def attention_form(op):
    """the attention variant: (score parts, softcap, norm)"""
    return (tuple(tuple(p) for p in op.spec.get("score_parts", ())), op.spec.get("softcap"), op.spec.get("norm", "softmax"))


def _attention_axes(g, op, t):
    ren = op.spec.get("rename", {}).get(t, {})
    return [ren.get(p, p) for a in g.tensors[t].axes for p in g.leaf_axes(a)]


def _attention_ranges(g, op, t, axis, region):
    """Sequence positions in the same logical operand view used by attention kernels."""
    from autokernel.mesh.semantics import _leaf_axes
    from autokernel.mesh.serial import _logical_region

    if axis is None:  # A query with no position axis occupies one row on every key shard.
        return ((0, 1),)
    storage_axis = _leaf_axes(g, t)[_attention_axes(g, op, t).index(axis)]
    return _logical_region(g, region)[storage_axis]


def _causal_geometry(g, op, tiling):
    """Which position binding a causal library call requires."""
    if not op.spec.get("causal"):
        return None
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    shards = {a for u, a, _ in tiling.map if g.mesh.size(u) > 1}
    if ka in shards or g.axes[qa].size != g.axes[ka].size:
        return "regions"
    return "cp_ranges" if qa in shards else None


def _cp_triplets(ranges):
    """(local start, global start, length) for each owned query interval."""
    out, offset = [], 0
    for lo, hi in ranges:
        out.append((offset, lo, hi - lo))
        offset += hi - lo
    return tuple(out)


def _attention_pieces(g, op, regions, *, prefix=False):
    """Local slices of the visible query/key region."""
    qt, kt = op.inputs[:2]
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    rows = _attention_ranges(g, op, qt, qa, regions[qt])
    cols = _attention_ranges(g, op, kt, ka, regions[kt])
    if op.spec.get("causal") and (start := op.spec.get("key_position_start", 0)):
        cols = tuple((lo + start, hi + start) for lo, hi in cols)
    if "window_size" in op.spec:
        return _window_pieces(rows, cols, op.spec["window_size"])
    return _attention_interval_pieces(rows, cols, op.spec.get("causal"), prefix=prefix)


def _window_pieces(rows, cols, width):
    """Intersect the mask with each rectangle. FA3 aligns the last query with the last key,
    so shift the two window bounds by the difference of their global positions."""
    pieces = []
    for ro, a, nr in _cp_triplets(rows):
        for co, c, nc in _cp_triplets(cols):
            lo, hi = max(a, c), min(a + nr, c + nc + width - 1)
            if lo >= hi:
                continue
            first, end = max(c, lo - width + 1), min(c + nc, hi)
            right = hi - end
            pieces.append((ro + lo - a, hi - lo, co + first - c, end - first, (width - 1 - right, right)))
    return tuple(pieces)


def _attention_interval_pieces(rows, cols, causal, *, prefix=False):
    if not causal:
        return ((0, sum(b - a for a, b in rows), 0, sum(b - a for a, b in cols), False),)
    if prefix:
        pieces = []
        for piece in _attention_prefix_pieces(rows, cols):
            row, nrows, col, nkeys, diagonal = piece
            if pieces:
                start, count, first_col, keys, prev_diagonal = pieces[-1]
                # In packed order, one call can continue a constant or unit-slope visible prefix.
                if (row == start + count and col == first_col and diagonal == prev_diagonal
                        and nkeys == keys + (nrows if diagonal else 0)):
                    pieces[-1] = (start, count + nrows, col, nkeys, diagonal)
                    continue
            pieces.append(piece)
        return tuple(pieces)
    pieces, row_offset = [], 0
    for r0, r1 in rows:
        col_offset = 0
        for c0, c1 in cols:
            lo, hi = max(r0, c0), min(r1, c1)
            if hi > lo:
                if lo > c0:
                    pieces.append((row_offset + lo - r0, hi - lo, col_offset, lo - c0, False))
                pieces.append((row_offset + lo - r0, hi - lo, col_offset + lo - c0, hi - lo, True))
            after = max(r0, c1)
            if r1 > after:
                pieces.append((row_offset + after - r0, r1 - after, col_offset, c1 - c0, False))
            col_offset += c1 - c0
        row_offset += r1 - r0
    return tuple(pieces)


def _attention_prefix_pieces(rows, cols):
    """Disjoint query slices with a dense or lower-right causal mask over the packed key prefix."""
    offset = 0
    for q0, q1 in rows:
        start, keys = q0, 0
        for k0, k1 in cols:
            stop = min(q1, k0)
            if stop > start:
                if keys:
                    yield offset + start - q0, stop - start, 0, keys, False
                start = stop
            stop = min(q1, k1)
            if stop > start:
                yield offset + start - q0, stop - start, 0, keys + stop - k0, True
                start = stop
            if start == q1:
                break
            keys += k1 - k0
        if start < q1 and keys:
            yield offset + start - q0, q1 - start, 0, keys, False
        offset += q1 - q0


def attention_roles(g, op, t):
    """Leaf axes and the (batch..., head, sequence, inner) groups used by the library operand views."""
    axes = _attention_axes(g, op, t)
    seq = [a for a in axes if a in (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))]
    widths = _head_dims(g, op)
    inner = [a for a in axes if a in widths]
    hp = _query_head_group(g, op)
    if op.spec.get("gqa") and len(op.spec.get("score_parts", ())) == 1 and op.inputs[1] == op.inputs[2]:
        # For a shared latent cache, axes in the key select requests; the remaining head parts select queries.
        key_axes = _attention_axes(g, op, op.inputs[1])
        hp = tuple(a for a in hp if a not in key_axes)
    head = [a for a in axes if a in hp]
    batch = [a for a in axes if a not in seq + inner + head]
    return axes, batch, head, seq, inner


def _head_dims(g, op):
    """Inner axes contracted by any score pair or carried by V. Query-only group axes remain heads."""
    dims = set(_attention_axes(g, op, op.inputs[2]))
    for i, j in ((0, 1), *op.spec.get("score_parts", ())):
        q = _attention_axes(g, op, op.inputs[i])
        k = _attention_axes(g, op, op.inputs[j])
        dims.update(set(q).intersection(k))
    return {a for a in dims if g.axes[a].has("inner")}


def _query_head_group(g, op):
    """the query heads of a traced attention (workloads/aten.py): without GQA the shared
    axes after the first (the first is the library call's batch); with GQA the query's own axes (the group: no K / V
    head carries them) and the shared axes stored in the same query dimension as they (the K / V head they repeat)"""
    seq = (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))
    q, k = _attention_axes(g, op, op.inputs[0]), _attention_axes(g, op, op.inputs[1])
    if not op.spec.get("gqa"):
        # the shared axes after the first are the heads: (B, H, S, D) is then a view of the usual [b, s, h, d] / [b, h, s,
        # d] storage -- merging b and h into one batch dimension would copy every operand
        shared = [a for a in q if a in k and a not in seq and not g.axes[a].has("inner")]
        return tuple(shared[1:])
    group = [a for a in q if a not in k and a not in seq]
    ren = op.spec.get("rename", {}).get(op.inputs[0], {})
    heads = set(group)
    for ta in g.tensors[op.inputs[0]].axes:
        leaves = [ren.get(p, p) for p in (g.axes[ta].parts or (ta,))]
        if set(leaves) & set(group):
            heads |= {a for a in leaves if a in k and not g.axes[a].has("inner")}
    return tuple(a for a in q if a in heads)


def library_attention_views(g, op):
    """why the library attention leaves (cuDNN / flash / math, runtime/lib.attention_fwd4) cannot view op's operands
    as (batch, head, sequence, inner) -- None when they can.  Rewritten forms of the same attention (a projection
    absorbed into a query or value operand: the hidden axis as the contracted or the value feature, no head axis)
    are generated-kernel work."""
    if op.kind == "attention_bwd" or op.spec.get("score_parts"):
        return None                       # (score-part forms: their own leaves, runtime/lib._flashinfer_mla / math parts)
    q = attention_roles(g, op, op.inputs[0])
    missing_singleton = op.spec.get("position_mask") and "key_position_start" in op.spec and not q[3]
    if (len(q[3]) != 1 and not missing_singleton) or not q[4]:
        return f"{op.inputs[0]}: sequence {q[3]}, inner {q[4]}"
    for t in op.inputs[1:3]:
        axes, batch, head, seq, inner = attention_roles(g, op, t)
        if len(seq) != 1 or not inner:
            return f"{t}: sequence {seq}, inner {inner}"
        if set(batch) != set(q[1]):
            return f"{t}: batch axes {batch} differ from the query's {q[1]}"
    return None


def _operand_size(shape, g, op, t, a):
    """local size of leaf axis a of operand t (composite axes split by their non-leading parts' global sizes)"""
    ren = op.spec.get("rename", {}).get(t, {})
    for k, ta in enumerate(g.tensors[t].axes):
        parts = g.axes[ta].parts or (ta,)
        names = [ren.get(p, p) for p in parts]
        if a in names:
            if len(parts) == 1:
                return shape[k]
            rest = 1
            for p in parts[1:]:
                rest *= g.axes[p].size
            return shape[k] // rest if names.index(a) == 0 else g.axes[parts[names.index(a)]].size
    raise KeyError(a)


def mla_dims(g, op):
    """(ckv, kpe) head dims of a two-part-score attention whose value is its first key part (MLA's absorbed form), or None"""
    from autokernel.mesh.classify import classify
    match = classify(g, op)
    if match is None or not match.roles.get("shared_value") or len(match.roles.get("scores", ())) != 2:
        return None
    first, second = match.roles["scores"]
    query = attention_roles(g, op, first[0])[1:4]
    key = attention_roles(g, op, first[1])[1:4]
    if (query != attention_roles(g, op, second[0])[1:4] or key != attention_roles(g, op, second[1])[1:4]
            or query[0] != key[0] or query[1][:len(key[1])] != key[1]):
        return None
    ckv, kpe = g.axes[first[2]].size, g.axes[second[2]].size
    return ckv, kpe


def flashinfer_mla_fits(ckv, kpe):
    """FlashInfer's MLA decode kernel (flashinfer/mla/_batch_mla/_backends/_fa_common.py at 0cf9d70): ckv a multiple
    of 128, kpe a multiple of 64 (0 allowed); the fa3 backend ckv in {128, 256, 512}, fa2 any multiple within its
    shared memory (ckv <= 512 kept here)"""
    return ckv % 128 == 0 and kpe % 64 == 0 and ckv <= 512


def fa3_qv_fits(g, op, machine=None):
    """whether FlashAttention-3's qv call (flash_attn_interface.flash_attn_func(q, k, v, qv=...): scores q . k + qv . v,
    the value v) computes `op`: a softmax attention without soft-capping or position operands whose two score parts'
    first key part is its value (mla_dims), with the widths FA3 takes at hopper/flash_api.cpp (c3d14b2) -- the second
    part's width (FA3's head dim) at most 64 and the shared key / value width (its value and qv width) in [256, 512]
    (:782-791, :1028-1031), both multiples of 8 (:854-856) -- all operands bf16 (FA3 takes fp16 too, :715, :788-791;
    scripts/box_setup.sh builds it without: FLASH_ATTENTION_DISABLE_FP16), on a machine with FA3"""
    op = library_op(g, op)
    if op.kind != "attention" or op.spec.get("position_mask"):
        return False
    parts, cap, norm = attention_form(op)
    dtypes = {g.tensors[t].dtype for t in op.inputs}
    if not parts or cap or norm != "softmax" or dtypes != {"bf16"}:
        return False
    dims = mla_dims(g, op)
    if dims is None or "fa3" not in _libs(machine):
        return False
    ckv, kpe = dims
    return kpe <= 64 and 256 <= ckv <= 512 and ckv % 8 == 0 and kpe % 8 == 0


def fa3_head_dims_fit(d, dv):
    """whether the machine's FlashAttention-3 build runs a bf16 forward of query / key head dim d and value head
    dim dv: hopper/ at c3d14b2 built with FLASH_ATTENTION_DISABLE_{BACKWARD, FP16, FP8, SM80, HDIM96, HDIM256, LOCAL,
    PAGEDKV, SPLIT, APPENDKV, CLUSTER} (scripts/box_setup.sh; TorchTitan's binary, h100_anchor/native_baselines/
    install_fa3_titan.sh).  hopper/flash_api.cpp: head dims multiples of 8 (:854-856), d at most 192, the largest
    built (:473-490, :779-780); d == dv rounds up to a built kernel -- 64, 128 (96 is not built: 64 < d <= 96 runs
    the 128 kernel) or 192 (:258-289); d != dv only as the built pairs (:782-787): 128 < d <= 192 with
    96 < dv <= 128 (the 192 / 128 kernel, :279-287), or d <= 64 with dv <= 512 (64 / 256, 64 / 512, :260-270)"""
    if d % 8 or dv % 8 or not 0 < d <= 192 or dv <= 0:
        return False
    return d == dv or (128 < d <= 192 and 96 < dv <= 128) or (d <= 64 and dv <= 512)


def fa3_fits(g, op, tiling, machine=None):
    """whether FlashAttention-3's plain call (runtime/lib._fa3: flash_attn_interface.flash_attn_func(q, k, v,
    softmax_scale, causal, return_attn_probs=True), the log-sum-exp a merge reads always returned) computes `op` under
    `tiling`: a softmax attention without score parts, soft-capping or position operands; q / k / v bf16 (the build
    has no FP16 / FP8); local query heads a multiple of the local K / V heads (FA3 takes grouped heads,
    flash_api.cpp:781); head dims the build runs (fa3_head_dims_fit); causal only where the runtime's calls are
    square -- FA3's causal mask is aligned to the bottom right (flash_attn_interface.py:832), cuDNN's to the top
    left, the same for a square call: a whole-sequence block and the regional diagonal pieces are square
    (_attention_interval_pieces), the context-parallel leaf (sequence-sharded queries, whole keys: cp_ranges) is
    not; on a machine with FA3"""
    from autokernel.mesh.ir import local_size
    op = library_op(g, op)
    if op.kind not in ("attention", "attention_bwd") or op.spec.get("position_mask") or "fa3" not in _libs(machine):
        return False
    bwd = op.kind == "attention_bwd"                    # Q K V O dO (bf16) and the forward's LSE: lib._fa3_bwd
    if attention_form(op) != ((), None, "softmax") or len(op.inputs) != (6 if bwd else 3):
        return False
    if {g.tensors[t].dtype for t in op.inputs[:5 if bwd else 3]} != {"bf16"} or \
            _causal_geometry(g, op, tiling) == "cp_ranges":
        return False
    roles = [attention_roles(g, op, t) for t in op.inputs[:3]]
    width = lambda axes: math.prod(local_size(g, op, tiling, a) for a in axes)          # noqa: E731
    hq, hk, hv = (width(r[2]) for r in roles)
    dq, dk, dv = (width(r[4]) for r in roles)
    return hk == hv and hk > 0 and hq % hk == 0 and dq == dk and fa3_head_dims_fit(dq, dv)


def dispatch(g, op, local_q_rows=None, local_keys=None, causal_cp=False, machine=None):
    """name of the implementation running `op` as a library leaf.
    local_q_rows / local_keys: the op's local query rows and key positions (decode regime detection);
    causal_cp: the op runs as the context-parallel leaf (sequence-sharded causal queries against whole keys)"""
    op = library_op(g, op)
    if op.kind not in ("attention", "attention_bwd"):
        return "lib"
    libs = _libs(machine)
    parts, cap, norm = attention_form(op) if op.kind == "attention" else ((), None, "softmax")
    if "window_size" in op.spec:
        if (op.kind != "attention" or parts or cap or norm != "softmax" or "fa3" not in libs
                or op.spec.get("position_mask") or causal_cp):
            from autokernel.mesh.ir import Unsupported
            raise Unsupported(f"{op.name}: unsupported local attention geometry or backend")
        return "fa3"
    if op.spec.get("position_mask"):
        if "key_position_start" in op.spec and local_q_rows == 1 and "cudnn" in libs:
            roles = [attention_roles(g, op, t) for t in op.inputs[:3]]
            widths = [math.prod(g.axes[a].size for a in role[4]) for role in roles]
            batch = math.prod(g.axes[a].size for a in roles[0][1])
            if (len(set(widths)) == 1 and 8 <= widths[0] <= 256 and widths[0] % 8 == 0
                    and 0 < batch * (local_keys or 0) < 2**31
                    and all(g.tensors[t].dtype == g.tensors[op.inputs[0]].dtype for t in op.inputs[:3])
                    and g.tensors[op.inputs[0]].dtype in ("bf16", "fp16")):
                return "aten_flash_prefix"
        return "torch_chunked"
    if op.kind == "attention" and parts:
        dims = mla_dims(g, op)
        if dims and "flashinfer" in libs and flashinfer_mla_fits(*dims) and not op.spec.get("causal") and not cap \
                and norm == "softmax":
            return "flashinfer_mla"
        if fa3_qv_fits(g, op, machine):
            return "fa3_qv"
        from autokernel.mesh.ir import Unsupported
        raise Unsupported(f"{op.name}: no fused backend for multi-part attention scores")
    if norm == "sigmoid":
        return "torch_chunked"                    # no library has sigmoid attention: key-chunked torch
    if cap:
        return "fa3_softcap" if ("fa3" in libs and op.kind == "attention") else "torch_chunked"
    if causal_cp:
        return "cp_cudnn"
    return ATTN_BACKEND


def leaf_dispatch(g, op, tiling):
    """dispatch() from a mesh tiling (pricing side)"""
    op = library_op(g, op)
    if op.kind not in ("attention", "attention_bwd"):
        return "lib"
    from autokernel.mesh.ir import local_size
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    if op.spec.get("position_mask"):
        from autokernel.mesh.partial import _prefix_statistics

        dists = [d for u, a, d in tiling.map if a == ka and g.mesh.size(u) > 1]
        if dists and (any(d.kind != "block" for d in dists) or not _prefix_statistics(g, op)):
            return "torch_chunked"
    rows = local_size(g, op, tiling, qa) if qa in g.axes else None
    keys = local_size(g, op, tiling, ka) if ka in g.axes else None
    impl = dispatch(g, op, rows, keys, _causal_geometry(g, op, tiling) == "cp_ranges")
    if impl == "aten_flash_prefix" and keys and keys % 256 == 0 and _paged_heads_differ(g, op, tiling):
        # One page per request can read head-major K/V without flattening batch and sequence into a packed copy.
        for t in op.inputs[1:3]:
            axes, batch, heads, seq, inner = attention_roles(g, op, t)
            if (axes != batch + heads + seq + inner
                    or math.prod(local_size(g, op, tiling, a) for a in batch) <= 1
                    or math.prod(local_size(g, op, tiling, a) for a in heads) <= 1):
                break
        else:
            return "aten_flash_prefix_paged"
    return impl


def _paged_heads_differ(g, op, tiling):
    """the paged ATen Flash call is correct only with fewer K / V heads than query heads (with as many, B >= 2, its
    split-KV path returns wrong values: autokernel/probes/attention_tables.py correctness rows, 2026-12-02)"""
    from autokernel.mesh.ir import local_size
    q, k = (math.prod(local_size(g, op, tiling, a) for a in attention_roles(g, op, t)[2]) for t in op.inputs[:2])
    return k < q


def capable_impls(g, op, tiling):
    """every library implementation able to run `op` under `tiling` (the dispatch default first): for a decode
    attention over position-masked keys, the ATen Flash call over packed or paged K / V when the paged call's
    conditions hold; FlashAttention-3's qv call where it computes the op (fa3_qv_fits); FlashAttention-3's plain call
    where it computes the op (fa3_fits)"""
    op = library_op(g, op)
    from autokernel.mesh.ir import Unsupported
    try:
        impl = leaf_dispatch(g, op, tiling)
    except Unsupported:
        return ()
    if impl == "aten_flash_prefix_paged":
        return (impl, "aten_flash_prefix")
    if impl != "fa3_qv" and fa3_qv_fits(g, op):
        return (impl, "fa3_qv")
    if impl != "fa3" and fa3_fits(g, op, tiling):
        return (impl, "fa3")
    return (impl,)


def _cp_flash_fits(g, op, tiling, machine):
    """Whether the bundled ATen Flash leaf can execute these causal query ranges."""
    from autokernel.mesh.ir import local_size

    op = library_op(g, op)
    if (op.kind != "attention" or attention_form(op) != ((), None, "softmax")
            or "cudnn" not in _libs(machine)):
        return False
    dtype = g.tensors[op.inputs[0]].dtype
    if dtype not in ("bf16", "fp16") or any(g.tensors[t].dtype != dtype for t in op.inputs[1:3]):
        return False
    roles = [attention_roles(g, op, t) for t in op.inputs[:3]]
    if any(not inner or axes[-len(inner):] != inner for axes, _, _, _, inner in roles):
        return False
    widths = [math.prod(local_size(g, op, tiling, a) for a in role[4]) for role in roles]
    q, k, v = (math.prod(local_size(g, op, tiling, a) for a in role[2]) for role in roles)
    return (len(set(widths)) == 1 and 8 <= widths[0] <= 256 and widths[0] % 8 == 0
            and k == v and q % k == 0)
