"""Leaf prices: seconds for one op under one tiling (library leaves: cuBLAS GEMM table, SDPA model,
rowwise / elementwise HBM roofline) and for one reshard primitive under one realization (NCCL tables, CE
curves).

Local shapes: every axis the tiling shards is divided by the unit dim's size (a contracted axis that is
sharded gives a smaller K and a partial output)."""
from __future__ import annotations

import math
import weakref

from autokernel.mesh.ir import Graph, Op, Tiling, alloc_bytes, bytes_local, local_size
from autokernel.mesh.reshard import Prim, Reshard
from autokernel.price.leaf_tables import attention_decode_time, stream_time

ATTN_Q_TILE = 128               # query rows per CTA of the library flash forward (one CTA per tile of rows and head)


def attn_waves(rows, heads, sms):
    """the fraction of the SMs a library flash forward keeps busy: one CTA per ATTN_Q_TILE query rows of one head,
    scheduled in waves of `sms` CTAs (a few heads of a short query shard leave most of the last wave idle)"""
    tiles = -(-rows // ATTN_Q_TILE) * heads
    return tiles / (-(-tiles // sms) * sms)


class AttnTable:
    """measured attention leaf (data/tables/<host>/attn_table.jsonl rows): fwd/bwd seconds by (S, H) at D=128 causal,
    log-log interpolated in S for the nearest H (time per head is ~linear in H)"""

    def __init__(self, path=None, backend="cudnn"):
        import json
        import os
        self.rows = {}
        if path and os.path.exists(path):
            for ln in open(path):
                if not ln.startswith("{"):
                    continue
                r = json.loads(ln)
                if r.get("probe") == "attn" and r.get("backend") == backend and "fwd_us" in r:
                    self.rows.setdefault(r["H"], []).append((r["S"], r["fwd_us"] * 1e-6, r["bwd_us"] * 1e-6))
        for v in self.rows.values():
            v.sort()

    def __bool__(self):
        return bool(self.rows)

    def time(self, S, H, bwd=False):
        if not self.rows:
            return None
        h0 = min(self.rows, key=lambda h: abs(math.log(h) - math.log(max(H, 1))))
        tab = [(s, (b if bwd else f)) for s, f, b in self.rows[h0]]
        if S <= tab[0][0]:
            t = tab[0][1] * (S / tab[0][0]) ** 2 if S < tab[0][0] else tab[0][1]
        elif S >= tab[-1][0]:
            t = tab[-1][1] * (S / tab[-1][0]) ** 2
        else:
            for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
                if S <= x1:
                    a = (math.log(S) - math.log(x0)) / (math.log(x1) - math.log(x0))
                    t = math.exp(math.log(y0) + a * (math.log(y1) - math.log(y0)))
                    break
        return t * H / h0


_ATTN = {}


def attn_table(machine_name="h100"):
    if machine_name not in _ATTN:
        from autokernel import paths
        path = paths.table(machine_name, "attn_table")
        _ATTN[machine_name] = AttnTable(path)
    return _ATTN[machine_name]


def op_bytes(g: Graph, op: Op, tiling: Tiling) -> int:
    """bytes a unit reads + writes for the op under the tiling (inputs in required layouts, outputs produced); an
    input listed twice (the absorbed MLA attention's latent cache is both key and value) is read once"""
    from autokernel.mesh.ir import layout_of
    fn = op.spec.get("fn")
    # an id-matching op's id list (embed / pick / embed_dw: its last input) that the graph declares an arange is never
    # read: the runtime locates the ids by arithmetic from the shard's region (runtime/lib._id_pieces)
    ids = op.inputs[-1] if fn in ("embed", "pick", "embed_dw") and \
        ((getattr(g, "meta", None) or {}).get("int_init") or {}).get(op.inputs[-1]) == "arange" else None
    tot = 0
    for i, t in enumerate(op.inputs):
        if t in op.inputs[:i] or t == ids:
            continue
        if i == 0 and fn == "embed":
            continue                       # an embedding lookup reads the rows it gathers (counted as the output), not the table
        tot += alloc_bytes(g, layout_of(g, t, tiling, "in"))
    for t in op.outputs:
        tot += alloc_bytes(g, layout_of(g, t, tiling, "out")) * (2 if fn == "embed" else 1)
    return tot


def leaf_key(g: Graph, op: Op, tiling: Tiling, impl: str | None = None) -> str:
    """shape-based key of a library leaf: kind, fn, per-input local shapes and dtypes (names-free, so
    measurements transfer between graphs and layers); impl: the implementation run (runtime/dispatch.capable_impls),
    default the dispatch default"""
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.shapes import tile_shape
    from autokernel.runtime.dispatch import _causal_geometry, _indexed_write_shard, library_op
    if impl == "sdpa_math_parts":
        from autokernel.mesh.ir import Unsupported
        raise Unsupported("sdpa_math_parts is retired")
    if op.phase == "opt":
        # an optimizer step runs its fused update itself (runtime/lib.py: adam / sgd), not a matched library leaf
        parts = ["opt", op.spec.get("fn", "")]
        for i in op.inputs:
            shp = tile_shape(g, layout_of(g, i, tiling, "in"))
            parts.append("x".join(map(str, shp)) + ":" + g.tensors[i].dtype)
        return "|".join(parts)
    op = library_op(g, op)
    parts = [op.kind, op.spec.get("fn", ""), str(bool(op.spec.get("causal", False)))]
    if op.kind in ("gather", "scatter"):
        parts += [str(op.spec.get(key, "")) for key in ("dim", "first", "point", "inplace")]
        if _indexed_write_shard(g, op, tiling):
            parts.append("indexed_shard")
    for i in op.inputs:
        lay = layout_of(g, i, tiling, "in")
        shp = tile_shape(g, lay)
        ren = op.spec.get("rename", {}).get(i, {})
        storage = "x".join(map(str, shp)) + ":" + g.tensors[i].dtype
        if op.kind == "scatter" and op.spec.get("fn") == "index_copy":
            parts.append(storage)
        else:
            parts.append(storage + ":" + ",".join(ren.get(a, a) for a in g.tensors[i].axes))
    if op.spec.get("fn") == "expr" and len(op.inputs) == len(op.outputs) == 1:
        # Only a pure view has the copy path measured by the library table. The axis positions,
        # extents and offsets distinguish it from other expressions with the same storage shapes.
        from autokernel.kernel.expr import Restrict, Tensor
        root = op.roots.get(op.outputs[0])
        views = []
        while isinstance(root, Restrict):
            views.append(root)
            root = root.x
        if views and isinstance(root, Tensor) and root.name == op.inputs[0]:
            axes = list(root.axes)
            restrictions = []
            for view in reversed(views):
                dim = axes.index(view.axis)
                extent = g.axes[view.part].size if view.part is not None else 0
                restrictions.append((dim, g.axes[view.axis].size, extent, view.offset))
                axes[dim:dim + 1] = [] if view.part is None else [view.part]
            shape = tile_shape(g, layout_of(g, op.outputs[0], tiling, "out"))
            parts[-1] = parts[-1].rsplit(":", 1)[0]
            parts.append(f"view:{restrictions}:{shape}:{g.tensors[op.outputs[0]].dtype}")
    if op.kind in ("attention", "attention_bwd") and op.spec.get("causal"):
        # a sharded query axis changes the causal work by *which* rows the unit holds (block / zigzag)
        qa = op.spec.get("query_axis", "s")
        qd = next((d.kind for _, a, d in tiling.map if a == qa), None)
        if qd is not None:
            parts.append(f"q:{qd}")
        if _causal_geometry(g, op, tiling) == "regions":
            ka = op.spec.get("key_axis", "k")
            kd = next((d.kind for u, a, d in tiling.map if a == ka and g.mesh.size(u) > 1), "full")
            parts.append(f"regions:{g.axes[qa].size}:{g.axes[ka].size}:{kd}")
    if op.kind == "attention":
        sp, cap, norm = op.spec.get("score_parts"), op.spec.get("softcap"), op.spec.get("norm", "softmax")
        if sp or cap or norm != "softmax":                   # the variant is part of what is measured
            parts.append(f"form:{list(map(list, sp or ()))}:{cap}:{norm}")
    from autokernel.mesh.ir import local_size
    from autokernel.runtime.dispatch import TAGGED, attention_roles, leaf_dispatch
    impl = impl or leaf_dispatch(g, op, tiling)
    if impl == "aten_flash_prefix":
        key_axis = op.spec["key_axis"]
        if local_size(g, op, tiling, key_axis) == g.axes[key_axis].size:
            # Full-capacity decode prices use the measured capture without the optional LSE writeback.
            # Keep the Q/K/V storage order in the key while dropping graph-specific axis names.
            storage = [part.rsplit(":", 1)[0] for part in parts[3:7]]
            order = []
            for tensor in op.inputs[:3]:
                physical, *roles = attention_roles(g, op, tensor)
                order.append("".join("bhkd"[next(i for i, axes in enumerate(roles) if a in axes)] for a in physical))
            parts[3:7] = storage
            parts.append("full_kv:" + ",".join(order))
    if impl in TAGGED:                                       # (the default implementations keep their earlier keys)
        parts.append(f"impl:{impl}")
    return "|".join(parts)


class MeasuredLeaves:
    """measured leaf rows (data/tables/<host>/leaf_measured*.jsonl): leaf key -> seconds"""

    def __init__(self, path=None):
        import json
        import os
        self.t = {}
        self.rows = {}
        self.launch_floor = 0.0
        if path and os.path.exists(path):
            for ln in open(path):
                if ln.startswith("{"):
                    r = json.loads(ln)
                    if r.get("probe") == "leaf" and "us" in r:
                        self.t[r["key"]] = r["us"] * 1e-6
                        self.rows[r["key"]] = r

    def __len__(self):
        return len(self.t)


_MEAS = {}
_NC_EFF = {}


def noncausal_attention_eff(machine_name, tc, hbm, sms):
    """the tensor-core fraction a non-causal softmax attention forward reaches on this machine on the SMs it keeps
    busy: the FLOP-weighted mean over the already-measured non-causal attention leaves (the measurement loop's rows)
    that the roofline puts in the compute-bound regime (FLOPs / tc >= bytes / hbm; a decode-shaped row measures
    bandwidth, not this), each row's time scaled by its own attn_waves -- one constant for the op class, applied to
    every shape and tiling alike (a ring's steps, a sequence shard, a head shard) together with that shape's
    attn_waves, so that tilings of the same work are priced on one footing; 1 (the roofline) without such rows.  No op is timed
    for it.  The shapes are read from the leaf key by axis names: heads in q, k and v; the head dim in q and k only;
    the queries in q only; the keys in k and v only; the value dim in v only"""
    from autokernel.mesh.ir import DTYPE_BYTES
    key = (machine_name, tc, hbm, sms)
    if key not in _NC_EFF:
        work = secs = 0.0
        for k, t in measured(machine_name).t.items():
            parts = k.split("|")
            if parts[:3] != ["attention", "", "False"] or len(parts) != 6:
                continue                         # (a variant -- score parts, softcap, sigmoid, a tagged impl -- or causal)
            dims, esize = [], 2
            for part in parts[3:]:
                shape, dtype, axes = part.split(":")
                dims.append(dict(zip(axes.split(","), map(int, shape.split("x")))))
                esize = DTYPE_BYTES.get(dtype, 2)
            q, kk, v = dims
            size = lambda d, names: math.prod(d[a] for a in names)          # noqa: E731
            h = size(q, q.keys() & kk.keys() & v.keys())
            dq, dv = size(q, (q.keys() & kk.keys()) - v.keys()), size(v, v.keys() - kk.keys())
            sq, sk = size(q, q.keys() - kk.keys()), size(kk, (kk.keys() & v.keys()) - q.keys())
            flops = 2 * sq * sk * h * (dq + dv)
            nbytes = esize * h * (sq * dq + sk * dq + sk * dv + sq * dv)
            if flops / tc < nbytes / hbm:
                continue
            work += flops
            secs += t * attn_waves(sq, h, sms)
        _NC_EFF[key] = work / (tc * secs) if secs > 0 else 1.0
    return _NC_EFF[key]


def measured(machine_name="h100"):
    if machine_name not in _MEAS:
        from autokernel import paths
        path = paths.table(machine_name, "leaf_measured")
        _MEAS[machine_name] = MeasuredLeaves(path)
        mm = _MEAS[machine_name]
        # Point index_copy_ on an owning shard issues one measured ATen GPU node.
        mm.launch_floor = min((t for key, t in mm.t.items()
                               if key.startswith("scatter|index_copy|False|")
                               and key.split("|")[5:7] == ["True", "True"]
                               and "|indexed_shard|" not in key), default=0.0)
    return _MEAS[machine_name]


_OP_TIME = weakref.WeakKeyDictionary()        # graph -> {(op_key, tiling, id(m), id(tab)): (roots, m, tab, seconds | Unsupported)}


def op_time(g: Graph, op: Op, tiling: Tiling, m, tab, *, weight_residency="rotation", impl=None) -> float:
    """seconds of one op on one unit (library leaf), graph-launch mode: a measured row for this exact
    local op if there is one, else the table / roofline model.  Memoized per graph (the search prices one (op, tiling)
    once per window candidate that contains it); an Unsupported answer is remembered and raised again."""
    from autokernel.mesh.classify import op_key
    from autokernel.mesh.ir import Unsupported
    if weight_residency != "rotation":
        warm = op_model(g, op, tiling, m, tab, weight_residency=weight_residency)
        if warm is None:
            raise Unsupported(f"{op.name}: no {weight_residency} library GEMM calibration")
        cold = op_model(g, op, tiling, m, tab)
        # Apply the residency delta to the cold execution's own price, including any exact leaf row.
        floor = measured(m.name.split("x")[0]).launch_floor
        return max(floor, op_time(g, op, tiling, m, tab) + (warm - cold))
    memo = _OP_TIME.get(g)
    if memo is None:
        memo = _OP_TIME[g] = {}
    key = (op_key(op), tiling, id(m), id(tab), impl)
    hit = memo.get(key)
    if hit is not None and hit[0] is op.roots and hit[1] is m and hit[2] is tab:
        if isinstance(hit[3], Unsupported):
            raise Unsupported(*hit[3].args)            # a fresh instance: no traceback accumulates across raises
        return hit[3]
    try:
        t = _op_time(g, op, tiling, m, tab, impl)
    except Unsupported as e:
        memo[key] = (op.roots, m, tab, e)
        raise
    memo[key] = (op.roots, m, tab, t)
    return t


def measured_time(g: Graph, op: Op, tiling: Tiling, m, impl=None) -> float | None:
    """seconds of op under tiling run by impl (default: the dispatch default) from its measured leaf row (leaf_key),
    plus the statistic writeback a full-capacity prefix capture leaves out; None without a row"""
    mm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h100")
    if not mm.t:
        return None
    key = leaf_key(g, op, tiling, impl)
    t = mm.t.get(key)
    if t is not None and "|full_kv:" in key:
        from autokernel.mesh.ir import layout_of

        stat, = tuple(op.stats) or tuple(op.spec["stats"])
        t += _prefix_stat_price(g, layout_of(g, stat, tiling, "out"), m)
    return t


def _op_time(g: Graph, op: Op, tiling: Tiling, m, tab, impl=None) -> float:
    """impl: a library implementation other than the dispatch default (runtime/dispatch.capable_impls)"""
    mm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h100")
    t = measured_time(g, op, tiling, m, impl)
    if t is not None:
        return t
    return max(op_model(g, op, tiling, m, tab, impl=impl), mm.launch_floor)


def _attention_rank_work(g, op, tiling):
    """Visible pairs and number of library calls on each rank's input regions."""
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.regions import owned
    from autokernel.runtime.dispatch import _attention_pieces

    layouts = {t: layout_of(g, t, tiling, "in") for t in op.inputs[:2]}
    for rank in range(g.mesh.world):
        pieces = _attention_pieces(g, op, {t: owned(g, layout, rank) for t, layout in layouts.items()})
        yield sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces), len(pieces)


def _attention_output_copies(g, op, tiling, m):
    """the library SDPA calls allocate their own outputs (aten has no out= variant); runtime/lib._put copies each into
    the plan's buffer: one read and one write of every output."""
    from autokernel.mesh.ir import layout_of
    return sum(_attention_output_copy(g, layout_of(g, t, tiling, "out"), m) for t in op.outputs)


def _attention_output_copy(g, layout, m):
    return stream_time(m, 2 * alloc_bytes(g, layout)) + m.launch("graph")


def _unread_statistic_saving(g, op, tiling, layout, m):
    """The price of producing a statistic output no one reads, for an implementation that can skip it
    (runtime/dispatch.SKIPS_UNREAD_STATISTIC): nothing when a measured row of the leaf already excludes it."""
    mm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h100")
    key = leaf_key(g, op, tiling) if mm.t else ""
    if key in mm.t and "|full_kv:" not in key:
        return 0.0
    return _prefix_stat_price(g, layout, m)


def _prefix_stat_price(g, layout, m):
    # ATen still produces its own statistic. Capture skips normalizing empty rows
    # (comparison and masked fill) and copying the statistic into the plan buffer.
    return 2 * m.launch("graph") + _attention_output_copy(g, layout, m)


def _cp_flash_time(g, op, tiling, frag, m):
    """Price static causal Flash calls and the copies assembling context-parallel query ranges."""
    from autokernel.runtime.dispatch import attention_roles, library_op

    op = library_op(g, op)
    q, k, v = frag.ins
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    rows, keys = (local_size(g, op, tiling, a) for a in (qa, ka))
    _, batch, heads, _, inner = attention_roles(g, op, q.tensor)
    instances = math.prod(local_size(g, op, tiling, a) for a in batch + heads)
    width = math.prod(local_size(g, op, tiling, a) for a in inner)
    flops_per_pair = 4 * width * instances
    query_bytes = alloc_bytes(g, q.layout) / rows
    kv_bytes = sum(alloc_bytes(g, p.layout) for p in (k, v)) / keys
    out_bytes = sum(alloc_bytes(g, p.layout) for p in frag.outs) / rows
    hbm, tc, launch = m.memories["hbm"].peak, m.gpu.compute["tc"], m.launch("graph")
    ranges = dict(frag.body.args).get("cp_ranges")

    def interval(start, length):
        pairs = length * (2 * start + length + 1) // 2
        compute = flops_per_pair * pairs / (tc * attn_waves(length, instances, m.gpu.sms))
        memory = (length * (query_bytes + out_bytes) + (start + length) * kv_bytes) / hbm
        if ranges is None:
            return max(compute, memory) + launch
        # Flash returns a value and FP32 statistic; both are copied into the concatenated query output.
        landing = stream_time(m, 2 * length * out_bytes)
        return max(compute, memory) + landing + 3 * launch

    if ranges is None:
        return interval(0, rows) + _attention_output_copies(g, op, tiling, m)
    return max(sum(interval(start, length) for _, start, length in rank) for rank in ranges) + \
        _attention_output_copies(g, op, tiling, m)


def _attention_bwd_passes(g, op, tiling, m):
    """a flash-style backward's two memory-bound passes around its fused kernel: rowsum(dO * O) before it (reads O and
    dO) and the conversion of the fp32 dQ accumulator after it (reads 4 and writes 2 bytes per dQ element)"""
    from autokernel.mesh.ir import layout_of
    if len(op.inputs) < 5:
        return 0.0
    q, o, do = op.inputs[0], op.inputs[3], op.inputs[4]
    nbytes = sum(alloc_bytes(g, layout_of(g, t, tiling, "in")) for t in (o, do)) + 3 * alloc_bytes(g, layout_of(g, q, tiling, "in"))
    return stream_time(m, nbytes) + 2 * m.launch("graph")


def _batched_gemm_body(g, op, m, batch, rows, cols, inner, extent):
    """One batched contraction, excluding launch. Only axes present in an operand cost bytes."""
    from autokernel.mesh.semantics import _leaf_axes as operand_axes

    traffic = sum(g.tensors[t].esize * extent(operand_axes(g, t, op))
                  for t in dict.fromkeys((*op.inputs, *op.outputs)))
    # tc is in FLOP/s. For wide math use one FP32 instruction per multiply-add.
    narrow = all(g.tensors[t].dtype in ("bf16", "fp16") for t in (*op.inputs, *op.outputs))
    macs_per_second = m.gpu.compute["tc"] / 2 if narrow else m.gpu.compute["ew"]
    return max(batch * rows * cols * inner / macs_per_second, stream_time(m, traffic))


def op_model(g: Graph, op: Op, tiling: Tiling, m, tab, sizes=None, *, weight_residency="rotation",
             impl=None) -> float | None:
    """sizes: local axis sizes overriding the tiling's (a serial op's step shape, price/serial.py)"""
    from autokernel.runtime.dispatch import library_op
    op = library_op(g, op)
    L = lambda a: sizes[a] if sizes and a in sizes else local_size(g, op, tiling, a)      # noqa: E731
    launch = m.launch("graph")
    hbm = m.memories["hbm"].peak
    tc = m.gpu.compute["tc"]
    k = op.kind
    if weight_residency != "rotation" and k != "einsum":
        return None
    if k == "einsum":
        # GEMM-shaped: output axes split into those of input 0 (M side) and input 1 (N side); contract K
        o = op.outputs[0]
        ren = op.spec.get("rename", {})
        oax = [ren.get(o, {}).get(a, a) for a in _leaf_axes(g, o)]
        in0 = {ren.get(op.inputs[0], {}).get(a, a) for a in _leaf_axes(g, op.inputs[0])}
        in1 = {ren.get(op.inputs[1], {}).get(a, a) for a in _leaf_axes(g, op.inputs[1])} if len(op.inputs) > 1 else set()
        Mx = math.prod(L(a) for a in oax if a in in0 and a not in in1) or 1
        Nx = math.prod(L(a) for a in oax if a in in1 and a not in in0) or 1
        Bx = math.prod(L(a) for a in oax if a in in0 and a in in1) or 1          # batch axes
        Kx = math.prod(L(a) for a in op.contract_axes) or 1
        if op.spec.get("fn") == "rmsnorm_dgain" or len(op.inputs) != 2 or Kx == 1:
            # Non-matrix reductions and degenerate contractions stream their operands.
            if weight_residency != "rotation":
                return None
            return stream_time(m, op_bytes(g, op, tiling)) + launch
        if Bx > 1:
            if weight_residency != "rotation":
                return None
            return _batched_gemm_body(g, op, m, Bx, Mx, Nx, Kx,
                                      lambda axes: math.prod(L(a) for a in axes)) + launch
        if ("NK_transpose", weight_residency, "bf16") in tab.gemm_rows and all(
                g.tensors[t].dtype == "bf16" for t in (*op.inputs, o)):
            from autokernel.mesh.semantics import _leaf_axes as operand_axes

            a, b, c = (tuple(axis for axis in operand_axes(g, t, op) if L(axis) != 1)
                       for t in (*op.inputs, o))
            ma = tuple(axis for axis in a if axis not in b)
            na = tuple(axis for axis in b if axis not in a)
            ka = tuple(axis for axis in a if axis in b)
            if (a, b, c) == (ma + ka, na + ka, ma + na):
                price = tab.gemm(Mx, Nx, Kx, b_layout="NK_transpose", residency=weight_residency)
                if price is not None:
                    return price
        if weight_residency != "rotation":
            return None
        if min(Mx, Nx) < 16:
            return stream_time(m, op_bytes(g, op, tiling)) + launch
        return tab.gemm(Mx, Nx, Kx)
    if k in ("attention", "attention_bwd"):
        from autokernel.runtime.dispatch import PREFIX_ATTN_IMPLS, _causal_geometry, attention_form, attention_roles, leaf_dispatch

        bwd = k == "attention_bwd"
        parts, cap, norm = ((), None, "softmax") if bwd else attention_form(op)
        causal = 0.5 if op.spec.get("causal") else 1.0
        qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
        s, kk = (L(qa) if qa is not None else 1), L(ka)       # no query axis: one query position (a decode step)
        geometry = _causal_geometry(g, op, tiling)
        # Reassociation can broadcast the first query across heads carried by another operand.
        instances = op.inputs[0] if bwd else op.outputs[0]
        _, batch_axes, heads, _, _ = attention_roles(g, op, instances)
        h = math.prod(L(a) for a in heads)
        batch = math.prod(L(a) for a in batch_axes)
        score_width = sum(math.prod(L(a) for a in attention_roles(g, op, op.inputs[i])[4])
                          for i in (1, *(ki for _, ki in parts)))
        value_width = math.prod(L(a) for a in attention_roles(g, op, op.inputs[2])[4])
        # Backward recomputes the score, forms dQ and dK, and contracts with V and dO for dP and dV.
        pair_flops = (6 * score_width + 4 * value_width) if bwd else 2 * (score_width + value_width)
        eff = 1.0
        # beyond the fused kernel (a whole leaf, not a serial step's share): the executor's copies of the library's own
        # outputs, and a flash-style backward's two memory passes (a measured table row already holds the latter)
        copies = 0.0 if sizes else _attention_output_copies(g, op, tiling, m)
        passes = _attention_bwd_passes(g, op, tiling, m) if bwd and not sizes else 0.0
        if op.spec.get("position_mask"):
            impl = impl or leaf_dispatch(g, op, tiling)
            if impl not in PREFIX_ATTN_IMPLS:
                from autokernel.mesh.ir import Unsupported
                raise Unsupported(f"{op.name}: no priced implementation for these position operands")
            from autokernel.mesh.ir import layout_of

            from autokernel.mesh.ir import layout_of

            kv_heads = math.prod(L(a) for a in attention_roles(g, op, op.inputs[1])[2])
            dim = math.prod(L(a) for a in attention_roles(g, op, op.inputs[1])[4])
            table = attention_decode_time(m, impl, batch, h, kv_heads, dim, kk) if s == 1 else None
            if table is not None:
                # the library call as measured (its own copies of a packed K / V included); clamp and write the
                # int32 lengths, compare and normalize LSE around it.  The packed call writes its value straight into
                # the plan's buffer when K / V have one head or as many as the queries (runtime/lib._aten_flash_prefix:
                # the in-place variant, as the table measured it): only the statistic is copied
                if impl == "aten_flash_prefix" and kv_heads in (1, h) and not sizes:
                    copies = sum(_attention_output_copy(g, layout_of(g, t, tiling, "out"), m) for t in op.outputs[1:])
                return table + copies + (5 + (g.tensors[op.inputs[-1]].dtype != "int64")) * launch
            pack = 0.0
            if impl == "aten_flash_prefix" and batch > 1:
                for tensor in op.inputs[1:3]:
                    local_heads = math.prod(L(a) for a in attention_roles(g, op, tensor)[2])
                    if local_heads > 1:
                        # Flattening B x K after a head/sequence transpose may materialize a packed operand.
                        pack += stream_time(m, 2 * alloc_bytes(g, layout_of(g, tensor, tiling, "in"))) + launch
            full = max(pair_flops * kk * h * batch / tc, op_bytes(g, op, tiling) / hbm)
            # Clamp and write the int32 lengths, compare and normalize LSE, and up to two Flash launches.
            return full + pack + copies + (6 + (g.tensors[op.inputs[-1]].dtype != "int64")) * launch
        if parts:
            impl = impl or leaf_dispatch(g, op, tiling)
            if impl not in ("fa3_qv", "flashinfer_mla"):
                from autokernel.mesh.ir import Unsupported
                raise Unsupported(f"{op.name}: no score-part implementation {impl}")
        if geometry == "regions":
            worst = max(pair_flops * pairs * h * batch / (tc * eff) + calls * launch
                        for pairs, calls in _attention_rank_work(g, op, tiling))
            # one kernel streams its operands while it computes: the slower of the two bounds it (roofline)
            return max(worst, op_bytes(g, op, tiling) / hbm) + launch + passes + copies
        if parts or cap or norm != "softmax":
            flops = pair_flops * s * kk * h * batch * causal
            impl = impl or leaf_dispatch(g, op, tiling)
            if impl == "flashinfer_mla":
                # _flashinfer_mla converts the returned FP32 log-sums from base 2 to natural logs.
                passes += stream_time(m, 2 * 4 * batch * h * s) + launch
            elif impl == "torch_chunked":
                # Standalone scores and probabilities. K and V are cast after head expansion.
                elements = 2 * s * kk
                if g.tensors[op.inputs[0]].esize < 4:
                    elements += kk * (score_width + value_width)
                passes += stream_time(m, 2 * 4 * batch * h * elements)
            return max(flops / (tc * eff), op_bytes(g, op, tiling) / hbm) + launch + passes + copies
        tabA = attn_table(m.name.split("x")[0] if hasattr(m, "name") else "h100")
        if tabA and s == kk and causal == 0.5:
            t = tabA.time(s, h, bwd=bwd)
            if t is not None:
                return t * batch + copies
        if geometry == "cp_ranges":
            total_pairs = kk * (kk + 1) // 2
            full = tabA.time(kk, h, bwd=bwd) if tabA else None
            if full is None:
                full = pair_flops * total_pairs * h / tc
            worst = max(full * pairs * batch / total_pairs + calls * launch
                        for pairs, calls in _attention_rank_work(g, op, tiling))
            return worst + stream_time(m, 2 * op_bytes(g, op, tiling)) + passes + copies
        flops = pair_flops * s * kk * h * causal * batch
        eff = 1.0
        if causal == 1.0 and not bwd:
            sms = m.gpu.sms
            eff = noncausal_attention_eff(m.name.split("x")[0] if hasattr(m, "name") else "h100", tc, hbm, sms) * \
                attn_waves(s, h * batch, sms)
        return max(flops / (tc * eff), op_bytes(g, op, tiling) / hbm) + launch + passes + copies
    if k == "elementwise" and op.spec.get("fn") == "expr":
        # the library runs the expression node by node (runtime/lib, fn expr): one kernel per operation, each reading
        # its operands and writing an output-sized value
        from autokernel.kernel.expr import Binary, Unary, from_json, walk
        from autokernel.mesh.ir import layout_of
        passes = sum(isinstance(n, (Binary, Unary)) for n in walk(from_json(op.spec["expr"])))
        out = sum(alloc_bytes(g, layout_of(g, t, tiling, "out")) for t in op.outputs)
        return stream_time(m, op_bytes(g, op, tiling) + 2 * max(0, passes - 1) * out) + max(1, passes) * launch
    if k in ("rowwise", "elementwise"):
        return stream_time(m, op_bytes(g, op, tiling)) + launch
    if k == "grouped_einsum":
        return grouped_time(g, op, tiling, m, tab)
    if k in ("gather", "scatter"):
        from autokernel.mesh.ir import layout_of

        def local_bytes(t, role="in"):
            return alloc_bytes(g, layout_of(g, t, tiling, role))

        if k == "gather":
            # The indexed reads scale with the output, not with the size of the table.
            out_bytes = local_bytes(op.outputs[0], "out")
            nbytes = 2 * out_bytes + sum(local_bytes(t) for t in op.inputs[1:])
            nlaunch = 1
            if op.spec["fn"] == "index":
                for t in op.inputs[1:]:
                    if g.tensors[t].dtype != "int64":
                        nbytes += local_bytes(t) + 8 * (local_bytes(t) // g.tensors[t].esize)
                        nlaunch += 1
                if len(op.inputs) != 2 or len(g.tensors[op.inputs[1]].axes) != 1:
                    nbytes += 2 * out_bytes
                    nlaunch += 1
        else:
            from autokernel.runtime.dispatch import _indexed_write_shard

            index_bytes, row_bytes = map(local_bytes, op.inputs[1:3])
            nbytes = index_bytes + 2 * row_bytes
            nlaunch = 1
            if _indexed_write_shard(g, op, tiling):
                # Global-to-local index, owner and bounds tests, and the select and where on one row.
                nbytes += 5 * row_bytes + 11 * index_bytes + 12  # one position and twelve bool reads/writes
                nlaunch += 11
            if not op.spec["inplace"]:
                nbytes += 2 * local_bytes(op.inputs[0])
                nlaunch += 1
        return stream_time(m, nbytes) + nlaunch * launch
    if k == "local_map":
        from autokernel.runtime.local_map import time
        return time(g, op, tiling, m)
    raise NotImplementedError(k)




def grouped_time(g: Graph, op: Op, tiling: Tiling, m, tab) -> float:
    """expert-grouped GEMM: every (token, slot) pair is one row of its expert's GEMM.  Rows a unit processes:
    all pairs of its tokens (token-sharded / replicated tilings) or the pairs routed to its experts (expert
    tiling, uniform expectation); the per-expert row count sets the GEMM efficiency.  The weight gradient
    (contract over the pairs) is a per-expert GEMM with the pairs as K."""
    L = lambda a: local_size(g, op, tiling, a)      # noqa: E731
    tok, ex, tk = op.spec["token_axis"], op.spec["expert_axis"], op.spec.get("topk_axis")
    S_tok, E = g.axes[tok].size, g.axes[ex].size
    topk = g.axes[tk].size if tk else 1
    E_loc = L(ex)
    rows_unit = S_tok * topk * (E_loc / E) if E_loc < E else L(tok) * topk        # pairs this unit processes
    rows_unit = max(1.0, rows_unit)
    rows_e = max(1.0, rows_unit / E_loc)                                          # pairs per local expert
    flt = [t for t in op.inputs if not g.tensors[t].dtype.startswith("int")]
    out = op.outputs[0]
    launch = m.launch("graph")
    if ex in g.tensors[out].axes:
        # weight gradient: per expert  dWe[e] = X_e^T dY_e  (M, N = the weight's dims, K = pairs)
        dims = [a for a in _leaf_axes(g, out) if a != ex]
        Mx = L(dims[0]) if dims else 1
        Nx = math.prod(L(a) for a in dims[1:]) or 1
        return E_loc * tab.gemm(Mx, Nx, int(rows_e)) + launch
    we = next(t for t in flt if ex in g.tensors[t].axes)
    Kx = math.prod(L(a) for a in op.contract_axes if a in _leaf_axes(g, we)) or 1
    Nx = math.prod(L(a) for a in _leaf_axes(g, out) if a not in (tok, tk)) or 1
    return E_loc * tab.gemm(int(rows_e), Nx, Kx) + launch


def _leaf_axes(g, t):
    out = []
    for a in g.tensors[t].axes:
        out += list(g.axes[a].parts) if g.axes[a].parts else [a]
    return out


# ----------------------------------------------------------------------------------------------- comm
NCCL_OF = dict(all_gather="nccl_all_gather", reduce_scatter="nccl_reduce_scatter", all_reduce="nccl_all_reduce",
               all_to_all="nccl_all_to_all", permute="nccl_all_to_all", dispatch="nccl_all_to_all",
               combine="nccl_all_to_all")


def prim_time(g: Graph, rs: Reshard, p: Prim, m, real="lib") -> float:
    """seconds of one reshard step executed by a library collective (graph mode).  `bytes` follows the
    table convention (tools/profile_subgroups.run_prim: the buffer each rank holds): all_gather = the gathered
    tensor (per device result), reduce_scatter / all_reduce = the tensor each device holds before, all_to_all /
    permute = the device's own shard (all_to_all_single exchanges a buffer of that size)."""
    if p.kind in ("identity", "slice", "embed"):
        return 0.0
    if p.kind == "all_to_all" and len(g.mesh.dims) == 1 and "zigzag" in (p.dist, p.dist2):
        from autokernel.mesh.transfer import derive_transfer
        from autokernel.price.transfer import lib_time

        return lib_time(g, derive_transfer(g, rs.tensor, rs.src, rs.dst), m)
    full = g.nbytes(rs.tensor)
    held = full
    for u, st in rs.src.per_unit:
        if st.kind == "S" and u != p.unit:
            held //= g.mesh.size(u)
    if p.kind in ("all_to_all", "permute"):
        held //= g.mesh.size(p.unit)
    if p.kind == "local_merge":
        # all-gather of (O, m, l) states + a rescale pass
        mv = m.movers["nccl_all_gather"]
        return mv.time(held + held // 64 * 2) + stream_time(m, held) + m.launch("graph")
    name = NCCL_OF[p.kind]
    if name not in m.movers:
        name = "nccl_all_gather"
    t = m.movers[name].time(held // 2 if p.kind == "permute" else held)      # block<->zigzag moves half
    # library collectives shard the leading dim in rank blocks: a non-leading sharded axis, a zigzag Dist,
    # an all-to-all or a permute costs a re-pack copy of the full local result (or of the input)
    lead = _leading_axis(g, rs.tensor)
    ax = p.axis if p.kind != "all_to_all" else None
    if p.kind in ("all_to_all", "permute") or (ax and ax != lead) or "zigzag" in (p.dist, p.dist2):
        t += stream_time(m, 2 * held) + m.launch("graph")
    return t


def _leading_axis(g, t):
    """the leaf axis a library collective shards t along (its leading one); None for a scalar (no axis to shard: a loss
    summed over its tokens, merged by an all-reduce)"""
    if not g.tensors[t].axes:
        return None
    a = g.tensors[t].axes[0]
    return g.axes[a].parts[0] if g.axes[a].parts else a


def reshard_time(g: Graph, rs: Reshard, m, real="lib") -> float:
    return sum(prim_time(g, rs, p, m, real) for p in rs.steps)


def _victim(g, op):
    """Contention calibration class of a structurally bound library leaf."""
    from autokernel.mesh.ir import Unsupported
    from autokernel.runtime.dispatch import library_op

    try:
        op = library_op(g, op)
    except Unsupported:
        return "hbm_528"
    if op.kind not in ("einsum", "grouped_einsum", "attention", "attention_bwd"):
        return "hbm_528"
    if op.kind == "einsum" and not op.contract_axes:
        return "hbm_528"
    if op.kind.startswith("attention") and min(g.axes[a].size for a in g.tensors[op.inputs[0]].axes) <= 16:
        return "hbm_528"  # decode attention streams the KV cache
    axes = {a for t in op.inputs + op.outputs for a in g.tensors[t].axes}
    size = math.prod(max(1, g.axes[a].size) for a in axes if not g.axes[a].parts)
    return "gemm_4096" if size >= 2048 ** 3 else "gemm_1024"


def contention(m, kind="nccl"):
    """(gamma on the overlapped GEMM, scale on the collective itself)"""
    return m.gamma("gemm_4096", "nccl_ag"), m.gamma("nccl_ag", "gemm_4096")


def gemm_rows_time(g: Graph, op: Op, tiling: Tiling, m, tab, rows: int, axis: str = None) -> float:
    """library GEMM time for `op` under `tiling` with `axis` (default: the first operand's leading axis) cut to `rows`
    (row-chunked execution: Σ over chunks of this at the chunk's row count): the GEMM dimension holding that axis
    scales with `rows`, its other axes (e.g. the sequence of a [b, s, e] row block) and the other dimensions keep their
    local sizes"""
    L = lambda a: local_size(g, op, tiling, a)      # noqa: E731
    o = op.outputs[0]
    ren = op.spec.get("rename", {})
    oax = [ren.get(o, {}).get(a, a) for a in _leaf_axes(g, o)]
    in0 = {ren.get(op.inputs[0], {}).get(a, a) for a in _leaf_axes(g, op.inputs[0])}
    in1 = {ren.get(op.inputs[1], {}).get(a, a) for a in _leaf_axes(g, op.inputs[1])}
    axis = axis or g.tensors[op.inputs[0]].axes[0]
    cut = {ren.get(t, {}).get(a, a) for t in (*op.inputs, o) for a in (g.axes[axis].parts or (axis,))}

    def dim(axes):
        if any(a in cut for a in axes):
            return max(1, rows) * math.prod(L(a) for a in axes if a not in cut)
        return math.prod(L(a) for a in axes) or 1
    Mx = dim([a for a in oax if a in in0 and a not in in1])
    Nx = dim([a for a in oax if a in in1 and a not in in0])
    Kx = dim(list(op.contract_axes))
    batch = dim([a for a in oax if a in in0 and a in in1])
    if batch > 1 and Kx > 1:
        # The caller charges each step's launch separately.
        return _batched_gemm_body(g, op, m, batch, Mx, Nx, Kx, dim)
    return tab.gemm(Mx, Nx, Kx)
