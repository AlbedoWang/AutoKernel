"""Leaf prices: seconds for one op under one tiling (library leaves: cuBLAS GEMM table, SDPA model,
rowwise / elementwise HBM roofline) and for one reshard primitive under one realization (NCCL tables, CE
curves).

Local shapes: every axis the tiling shards is divided by the unit dim's size (a contracted axis that is
sharded gives a smaller K and a partial output)."""
from __future__ import annotations

import math

from autokernel.mesh.ir import Graph, Op, Tiling, bytes_local
from autokernel.mesh.reshard import Prim, Reshard

ATTN_EFF = 0.55                 # fallback SDPA fraction of tensor-core peak when no table row is near
EW_EFF = 0.80                   # fraction of HBM peak for streaming kernels
GEMM_EFF_FALLBACK = 0.75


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


def attn_table(machine_name="h200"):
    if machine_name not in _ATTN:
        from autokernel import paths
        path = paths.table(machine_name, "attn_table")
        _ATTN[machine_name] = AttnTable(path)
    return _ATTN[machine_name]


def local_size(g: Graph, op: Op, tiling: Tiling, axis: str) -> int:
    n = g.axes[axis].size
    for u, a, d in tiling.map:
        if a == axis:
            n //= g.mesh.size(u)
    return n


def op_bytes(g: Graph, op: Op, tiling: Tiling) -> int:
    """bytes a unit reads + writes for the op under the tiling (inputs in required layouts, outputs produced)"""
    from autokernel.mesh.ir import layout_of
    tot = 0
    for i, t in enumerate(op.inputs):
        if i == 0 and op.spec.get("fn") == "embed":
            continue                       # an embedding lookup reads the rows it gathers (counted as the output), not the table
        tot += bytes_local(g, layout_of(g, t, tiling, "in"))
    for t in op.outputs:
        tot += bytes_local(g, layout_of(g, t, tiling, "out")) * (2 if op.spec.get("fn") == "embed" else 1)
    return tot


def leaf_key(g: Graph, op: Op, tiling: Tiling) -> str:
    """shape-based key of a library leaf: kind, fn, per-input local shapes and dtypes (names-free, so
    measurements transfer between graphs and layers)"""
    from autokernel.mesh.ir import layout_of
    from autokernel.runtime.dispatch import _causal_geometry, library_op
    op = library_op(g, op)
    parts = [op.kind, op.spec.get("fn", ""), str(bool(op.spec.get("causal", False)))]
    for i in op.inputs:
        lay = layout_of(g, i, tiling, "in")
        shp = []
        for a in g.tensors[i].axes:
            n = g.axes[a].size
            for u, st in lay.per_unit:
                if st.kind == "S" and (st.axis == a or (g.axes[a].parts and g.axes[a].parts[0] == st.axis)):
                    n //= g.mesh.size(u)
            shp.append(n)
        ren = op.spec.get("rename", {}).get(i, {})
        parts.append("x".join(map(str, shp)) + ":" + g.tensors[i].dtype + ":" + ",".join(ren.get(a, a) for a in g.tensors[i].axes))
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
    from autokernel.runtime.dispatch import TAGGED, leaf_dispatch
    impl = leaf_dispatch(g, op, tiling)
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
        if path and os.path.exists(path):
            for ln in open(path):
                if ln.startswith("{"):
                    r = json.loads(ln)
                    if r.get("probe") == "leaf" and "us" in r:
                        self.t[r["key"]] = r["us"] * 1e-6
                        self.rows[r["key"]] = r

    def cfg(self, key):
        """template kernel configuration recorded with a measured row (tgemm: [bm, bn, bk, warps, stages])"""
        r = self.rows.get(key)
        return r.get("cfg") if r else None

    def __len__(self):
        return len(self.t)


_MEAS = {}


def measured(machine_name="h200"):
    import os
    if machine_name not in _MEAS:
        from autokernel import paths
        path = paths.table(machine_name, "leaf_measured")
        _MEAS[machine_name] = MeasuredLeaves(path)
        for extra in filter(None, os.environ.get("AK_LEAF_EXTRA", "").split(",")):
            # leaf rows the measurement loop recorded (tools/loop.py): added to the shipped table
            ex = MeasuredLeaves(extra)
            _MEAS[machine_name].t.update(ex.t)
            _MEAS[machine_name].rows.update(ex.rows)
        if os.environ.get("AK_LIB_ONLY") == "1":
            # library leaves without the hand-written templates (runtime/lib.py AK_LIB_ONLY): their own measured rows
            # replace the template-backed ones
            lo = MeasuredLeaves(paths.table(machine_name, "leaf_measured_libonly"))
            _MEAS[machine_name].t.update(lo.t)
            _MEAS[machine_name].rows.update(lo.rows)
    return _MEAS[machine_name]


def op_time(g: Graph, op: Op, tiling: Tiling, m, tab) -> float:
    """seconds of one op on one unit (library leaf), graph-launch mode: a measured row for this exact
    local op if there is one, else the table / roofline model"""
    mm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h200")
    if mm.t:
        t = mm.t.get(leaf_key(g, op, tiling))
        if t is not None:
            return t
    return op_model(g, op, tiling, m, tab)


def op_model(g: Graph, op: Op, tiling: Tiling, m, tab, sizes=None) -> float:
    """sizes: local axis sizes overriding the tiling's (a serial op's step shape, price/serial.py)"""
    from autokernel.runtime.dispatch import library_op
    op = library_op(g, op)
    L = lambda a: sizes[a] if sizes and a in sizes else local_size(g, op, tiling, a)      # noqa: E731
    launch = m.launch("graph")
    hbm = m.memories["hbm"].peak
    tc = m.gpu.compute["tc"]
    k = op.kind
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
        if op.spec.get("fn") == "rmsnorm_dgain" or len(op.inputs) != 2 or Kx == 1 or Bx > 1 or min(Mx, Nx) < 16:
            # not a dense GEMM: batched / degenerate contractions run as one bandwidth-bound kernel
            return op_bytes(g, op, tiling) / (hbm * EW_EFF) + launch
        t = tab.gemm(Mx * Bx, Nx, Kx) if Bx == 1 else Bx * tab.gemm(Mx, Nx, Kx)
        return t
    if k in ("attention", "attention_bwd"):
        from autokernel.runtime.dispatch import _attention_pieces, _causal_geometry, attention_form, attention_roles

        bwd = k == "attention_bwd"
        parts, cap, norm = ((), None, "softmax") if bwd else attention_form(op)
        causal = 0.5 if op.spec.get("causal") else 1.0
        qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
        s, kk = L(qa), L(ka)
        geometry = _causal_geometry(g, op, tiling)
        _, batch_axes, heads, _, _ = attention_roles(g, op, op.inputs[0])
        h = math.prod(L(a) for a in heads)
        batch = math.prod(L(a) for a in batch_axes)
        score_width = sum(math.prod(L(a) for a in attention_roles(g, op, op.inputs[i])[4])
                          for i in (1, *(ki for _, ki in parts)))
        value_width = math.prod(L(a) for a in attention_roles(g, op, op.inputs[2])[4])
        # Backward recomputes the score, forms dQ and dK, and contracts with V and dO for dP and dV.
        pair_flops = (6 * score_width + 4 * value_width) if bwd else 2 * (score_width + value_width)
        eff = ATTN_EFF * (0.5 if cap or norm == "sigmoid" else 1.0)
        if geometry == "regions":
            from autokernel.mesh.ir import layout_of
            from autokernel.mesh.regions import owned

            layouts = {t: layout_of(g, t, tiling, "in") for t in op.inputs[:2]}
            worst = 0.0
            for rank in range(g.mesh.world):
                regions = {t: owned(g, layout, rank) for t, layout in layouts.items()}
                pieces = _attention_pieces(g, op, regions)
                pairs = sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces)
                worst = max(worst, pair_flops * pairs * h * batch / (tc * eff) + len(pieces) * launch)
            return worst + op_bytes(g, op, tiling) / hbm + launch
        if parts or cap or norm != "softmax":
            flops = pair_flops * s * kk * h * batch * causal
            return flops / (tc * eff) + op_bytes(g, op, tiling) / hbm + launch
        tabA = attn_table(m.name.split("x")[0] if hasattr(m, "name") else "h200")
        if tabA and s == kk and causal == 0.5:
            t = tabA.time(s, h, bwd=bwd)
            if t is not None:
                return t * batch
        if geometry == "cp_ranges":
            qmap = [(u, dd.kind) for u, a, dd in tiling.map if a == qa]
            # context parallel: this unit's query rows against the full keys.  Zigzag halves the causal
            # triangle exactly; Block gives the last unit (2f-1)/(2f) of it (the critical path)
            f = math.prod(g.mesh.size(u) for u, _ in qmap)
            zigzag = qmap[0][1] == "zigzag"
            # `full` is the whole S x S causal triangle: a zigzag unit does 1/f of it, the last Block unit
            # ((2f-1)/(2f^2)) S^2 of the S^2/2 triangle = (2f-1)/f^2
            frac = (1.0 / f) if zigzag else (2 * f - 1) / (f * f)
            full = tabA.time(kk, h, bwd=bwd) if tabA else None
            if full is None:
                full = pair_flops * kk * kk * h * 0.5 / (tc * ATTN_EFF)
            n_pieces = 3 if zigzag else 2
            return full * frac * batch + 2 * op_bytes(g, op, tiling) / (hbm * EW_EFF) + n_pieces * launch
        flops = pair_flops * s * kk * h * causal * batch
        return flops / (tc * ATTN_EFF) + op_bytes(g, op, tiling) / hbm + launch
    if k in ("rowwise", "elementwise"):
        return op_bytes(g, op, tiling) / (hbm * EW_EFF) + launch
    if k == "grouped_einsum":
        return grouped_time(g, op, tiling, m, tab)
    raise NotImplementedError(k)


GROUPED_OVERHEAD = 1.55         # grouped GEMM vs one dense GEMM of the same total work (tests/probe_grouped.py on
                                # H200: 139 / 149 / 163 us fwd / dX / dW vs 90 us dense at 16k pairs x 64 experts)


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
        return E_loc * tab.gemm(Mx, Nx, int(rows_e)) * GROUPED_OVERHEAD + launch
    we = next(t for t in flt if ex in g.tensors[t].axes)
    Kx = math.prod(L(a) for a in op.contract_axes if a in _leaf_axes(g, we)) or 1
    Nx = math.prod(L(a) for a in _leaf_axes(g, out) if a not in (tok, tk)) or 1
    return E_loc * tab.gemm(int(rows_e), Nx, Kx) * GROUPED_OVERHEAD + launch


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
    table convention: all_gather / all_to_all = the full tensor (per device result), reduce_scatter /
    all_reduce = the full tensor each device holds."""
    if p.kind in ("identity", "slice", "embed"):
        return 0.0
    full = g.nbytes(rs.tensor)
    held = full
    for u, st in rs.src.per_unit:
        if st.kind == "S" and u != p.unit:
            held //= g.mesh.size(u)
    if p.kind == "local_merge":
        # all-gather of (O, m, l) states + a rescale pass
        mv = m.movers["nccl_all_gather"]
        return mv.time(held + held // 64 * 2) + held / (m.memories["hbm"].peak * EW_EFF) + m.launch("graph")
    name = NCCL_OF[p.kind]
    if name not in m.movers:
        name = "nccl_all_gather"
    t = m.movers[name].time(held // 2 if p.kind == "permute" else held)      # block<->zigzag moves half
    # library collectives shard the leading dim in rank blocks: a non-leading sharded axis, a zigzag Dist,
    # an all-to-all or a permute costs a re-pack copy of the full local result (or of the input)
    lead = _leading_axis(g, rs.tensor)
    ax = p.axis if p.kind != "all_to_all" else None
    if p.kind in ("all_to_all", "permute") or (ax and ax != lead) or "zigzag" in (p.dist, p.dist2):
        t += 2 * held / (m.memories["hbm"].peak * EW_EFF) + m.launch("graph")
    return t


def _leading_axis(g, t):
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


def gemm_rows_time(g: Graph, op: Op, tiling: Tiling, m, tab, rows: int) -> float:
    """library GEMM time for `op` under `tiling` with the first operand's rows replaced by `rows`
    (row-chunked execution: Σ over chunks of this at the chunk's row count)"""
    L = lambda a: local_size(g, op, tiling, a)      # noqa: E731
    o = op.outputs[0]
    ren = op.spec.get("rename", {})
    oax = [ren.get(o, {}).get(a, a) for a in _leaf_axes(g, o)]
    in0 = {ren.get(op.inputs[0], {}).get(a, a) for a in _leaf_axes(g, op.inputs[0])}
    in1 = {ren.get(op.inputs[1], {}).get(a, a) for a in _leaf_axes(g, op.inputs[1])}
    Nx = math.prod(L(a) for a in oax if a in in1 and a not in in0) or 1
    Kx = math.prod(L(a) for a in op.contract_axes) or 1
    return tab.gemm(max(1, rows), Nx, Kx)
