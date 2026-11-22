"""Which implementation runs a library leaf: one decision shared by pricing (price/leaf.py, on the CPU solver machine)
and execution (runtime/lib.py, on the GPU machine).  It depends only on the op, its tiling's local shape and the
machine's installed libraries (data/machines/<m>.json "libs"), never on what happens to be importable, so a price is
always the price of what will run.  No torch import (the solver machine has none)."""
from __future__ import annotations

import os
from dataclasses import replace

# implementations whose measured prices carry an "|impl:<name>" suffix in their leaf key (price/leaf.leaf_key); the
# others are the defaults every earlier measurement was taken with, keyed as before
TAGGED = ("flashinfer_mla", "fa3_softcap", "torch_chunked", "sdpa_math_parts")

ATTN_BACKEND = os.environ.get("AK_ATTN_BACKEND", "cudnn")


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


def _attention_pieces(g, op, regions):
    """Local rectangles of the visible query/key region, with square diagonal pieces."""
    qt, kt = op.inputs[:2]
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    rows = _attention_ranges(g, op, qt, qa, regions[qt])
    cols = _attention_ranges(g, op, kt, ka, regions[kt])
    if not op.spec.get("causal"):
        return ((0, sum(b - a for a, b in rows), 0, sum(b - a for a, b in cols), False),)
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


def attention_roles(g, op, t):
    """Leaf axes and the (batch..., head, sequence, inner) groups used by the library operand views."""
    axes = _attention_axes(g, op, t)
    seq = [a for a in axes if a in (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))]
    inner = [a for a in axes if g.axes[a].has("inner")]
    hp = tuple(g.axes["h"].parts) if op.spec.get("gqa") and "h" in g.axes and g.axes["h"].parts else ("h",)
    if op.spec.get("gqa") and len(op.spec.get("score_parts", ())) == 1 and op.inputs[1] == op.inputs[2]:
        # For a shared latent cache, axes in the key select requests; the remaining head parts select queries.
        key_axes = _attention_axes(g, op, op.inputs[1])
        hp = tuple(a for a in hp if a not in key_axes)
    head = [a for a in axes if a in hp]
    batch = [a for a in axes if a not in seq + inner + head]
    return axes, batch, head, seq, inner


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


def dispatch(g, op, local_q_rows=None, local_keys=None, causal_cp=False, machine=None):
    """name of the implementation running `op` as a library leaf.
    local_q_rows / local_keys: the op's local query rows and key positions (decode regime detection);
    causal_cp: the op runs as the context-parallel leaf (sequence-sharded causal queries against whole keys)"""
    op = library_op(g, op)
    if op.kind not in ("attention", "attention_bwd"):
        return "lib"
    libs = _libs(machine)
    parts, cap, norm = attention_form(op) if op.kind == "attention" else ((), None, "softmax")
    if op.kind == "attention" and parts:
        dims = mla_dims(g, op)
        if dims and "flashinfer" in libs and flashinfer_mla_fits(*dims) and not op.spec.get("causal") and not cap \
                and norm == "softmax":
            return "flashinfer_mla"
        return "sdpa_math_parts"
    if norm == "sigmoid":
        return "torch_chunked"                    # no library has sigmoid attention: key-chunked torch
    if cap:
        return "fa3_softcap" if ("fa3" in libs and op.kind == "attention") else "torch_chunked"
    if causal_cp:
        return "cp_cudnn"
    causal = bool(op.spec.get("causal", False))
    d = g.axes[g.tensors[op.inputs[0]].axes[-1]].size
    if op.kind == "attention" and local_q_rows is not None and local_q_rows <= 16 and (local_keys or 0) >= 2048 and not causal \
            and d in (64, 128) and os.environ.get("AK_LIB_ONLY") != "1" and "triton" in libs \
            and not any(attention_roles(g, op, t)[1] for t in op.inputs):
        return "triton_decode"
    return ATTN_BACKEND


def leaf_dispatch(g, op, tiling):
    """dispatch() from a mesh tiling (pricing side)"""
    op = library_op(g, op)
    if op.kind not in ("attention", "attention_bwd"):
        return "lib"
    from autokernel.mesh.ir import local_size
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    rows = local_size(g, op, tiling, qa) if qa in g.axes else None
    keys = local_size(g, op, tiling, ka) if ka in g.axes else None
    return dispatch(g, op, rows, keys, _causal_geometry(g, op, tiling) == "cp_ranges")
