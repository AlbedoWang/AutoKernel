"""T6 on the CUTLASS Hopper FMHA collective (PLAN_redesign D5: the prefill attention's inner loop is a library leaf, a
large tile covering the whole online-softmax stage, matched on the kernel program's structure, not on an op name).

match() takes the online-softmax stage codegen/softmax._match_stage found (two contractions joined by the coupled
max / sum / accumulator fields) and accepts it when the CTA tile is the collective's (128 query rows over two consumer
warpgroups, 64- or 128-key steps, head dim 64 / 128), the key loop covers the whole key axis, every head axis is shared
by Q, K and V (one tile per CTA), and the window's kernel graph *is* softmax attention -- with the scale read from the
score expression and causality from its mask -- verified in fp64 on a tiny instance.  The stage's post statements and
the program's epilogue (O = acc / l, the log-sum-exp, their stores) are the collective's tail plus the engine's stores of
its register results (emit_stage)."""
from __future__ import annotations

import math

import numpy as np

from autokernel.kernel.expr import Binary, Const, Mask, Reduce, Tensor, walk

BQ = 128                         # query rows per CTA: two consumer warpgroups x 64
STAGES_KV = 5                    # the collective's K / V ring (FmhaMainloopTmaWarpSpecialized default)
ALIGN = 1024                     # shared storage origin (128-byte swizzled TMA tiles)


def _scale(kg, dot):
    """the constant multiplying the score contraction (1.0 if none)"""
    scale = 1.0
    for n in kg.nodes():
        if isinstance(n, Binary) and n.op == "mul":
            if n.a.id == dot.id and isinstance(n.b, Const):
                scale = float(n.b.value)
            elif n.b.id == dot.id and isinstance(n.a, Const):
                scale = float(n.a.value)
    return scale


def _is_attention(kg, roles, scale, causal):
    """the kernel graph's roots equal softmax attention (and its log-sum-exp) for the roles, scale and mask (fp64)"""
    from autokernel.kernel.refeval import result
    rng = np.random.default_rng(0)
    q, k, v, o, lse = (roles[n] for n in ("Q", "K", "V", "O", "L"))
    # the boundary tensors carry their storage axes; a bound copy of an output axis (kernel/lower_ops' _fold_<i>,
    # KernelGraph.origins) is read as the axis it copies
    c = lambda a: kg.origins.get(a, a)       # noqa: E731
    row, rk, rd, col = (c(roles[n]) for n in ("row", "rk", "rd", "col"))
    heads = tuple(c(a) for a in roles["heads"])
    small = {a: min(n, 4) for a, n in kg.axes.items()}
    small[row] = small[rk] = min(kg.axes[row], kg.axes[rk], 8)
    env = {n: rng.standard_normal(tuple(small[a] for a in bt.axes)) for n, bt in kg.inputs.items()}

    def arranged(name, want):
        axes = list(kg.inputs[name].axes)
        return np.transpose(env[name], [axes.index(a) for a in want]).reshape(-1, small[want[-2]], small[want[-1]])
    hq = list(heads)
    Q, K, V = arranged(q, hq + [row, rd]), arranged(k, hq + [rk, rd]), arranged(v, hq + [rk, col])
    s = np.einsum("hqd,hkd->hqk", Q, K) * scale
    if causal:
        s = np.where(np.arange(s.shape[2])[None, :] <= np.arange(s.shape[1])[:, None], s, -np.inf)
    m = s.max(-1, keepdims=True)
    p = np.exp(s - m)
    total = p.sum(-1, keepdims=True)
    want = {o: (np.einsum("hqk,hkd->hqd", p, V) / total, hq + [row, col]), lse: ((m + np.log(total))[..., 0], hq + [row])}
    order = list(kg.order)
    roots = dict(list(kg.outputs.items()) + list(kg.stats.items()))
    for name, (ref, axes) in want.items():
        if name is None:
            continue
        got = np.asarray(result(roots[name], env, order, sizes=small))
        present = [a for a in order if a in axes]
        got = np.transpose(got.reshape([small[a] for a in present]), [present.index(a) for a in axes]).reshape(ref.shape)
        if not np.allclose(got, ref, rtol=1e-9, atol=1e-9):
            return False
    return True


def match(program, flat, s, index):
    """the FMHA-collective T6 selection for softmax._match_stage's result s, or None"""
    from autokernel.kernel.kir import _dots
    if s is None or "max" not in s or program.split or program.persistent or program.cluster_m != 1:
        return None
    # two consumer warpgroups on one 128-row tile, each a 64-row half: cooperative, or with their softmax and MMA
    # phases alternating (coop_pp: the collective's math warpgroup order barrier)
    if (program.cta is None or program.cta.get("pattern", "coop") not in ("coop", "coop_pp")
            or int(program.cta.get("consumer_wgs", 1)) != 2):
        return None
    if len(program.stages) != 1 or s["waits"]:
        return None
    stage = program.stages[0]
    M, K, D, N = (s[n] for n in ("M", "K", "D", "N"))
    row, col, rd, rk = (s[n] for n in ("row", "col", "rd", "rk"))
    kg = program.kg
    sizes = kg.axes
    if (M != BQ or K not in (64, 128) or D not in (64, 128) or N != D or stage.pre or stage.extent != sizes[rk]
            or sizes[row] % BQ or dict(program.grid).get(row) != BQ or rk in dict(program.grid)):
        return None
    q_load, k_load, v_load = (flat[i] for i in s["loads"])
    heads = tuple(a for a in q_load.out.axes if a not in (row, rd))
    if (set(k_load.out.axes) != set(heads) | {rk, rd} or set(v_load.out.axes) != set(heads) | {rk, col}
            or len(heads) > 2 or any(dict(program.grid).get(a) != 1 for a in heads)):
        return None                                     # one (batch, head) pair per CTA, shared by Q, K and V
    for st, feature in ((q_load, rd), (k_load, rd), (v_load, col)):
        if (st.attr.get("mover", "direct") != "direct" or kg.inputs[st.attr["tensor"]].dtype != "bf16"
                or st.attr["axes"][-1] != feature or st.attr.get("part") is not None):
            return None
    # the epilogue: the stage's post statements and the program's, ending in the stores of O and its statistic
    start = len(stage.pre) + len(stage.body)
    tail = flat[start:]
    stores = [st for st in tail if st.op == "STORE"]
    if any(st.op not in ("EW", "CONST", "STORE") for st in tail) or not 1 <= len(stores) <= 2:
        return None
    dots = _dots(kg, {})
    if len(dots) != 2:
        return None
    first = next((r for _, r in dots if r.axis != rk and kg.origins.get(r.axis, r.axis) != rk), None)
    if first is None:
        return None
    masks = [n for n in walk(list(kg.outputs.values()) + list(kg.stats.values())) if isinstance(n, Mask)]
    if len(masks) > 1:
        return None
    # The selected ports can rebind positions after lowering. This collective
    # only implements its own local causal triangle.
    if any(st.op == "EW" and st.attr.get("fn") == "mask"
           and any(st.attr[f"{axis}_map"] != ("block", 0) for axis in ("row", "col"))
           for st in flat):
        return None
    causal = bool(masks)
    if causal:
        mk = masks[0]
        if (mk.window is not None or mk.row_map != ("block", 0) or mk.col_map != ("block", 0)
                or {kg.origins.get(mk.row_axis, mk.row_axis), kg.origins.get(mk.col_axis, mk.col_axis)}
                != {kg.origins.get(row, row), kg.origins.get(rk, rk)}):
            return None
    outs = {}
    for st in stores:
        name, value = st.attr["tensor"], st.args[0]
        if st.attr["mover"] != "direct" or set(st.attr["storage"]) != set(st.attr["axes"]):
            return None
        if set(value.axes) == set(heads) | {row, col} and kg.dtypes.get(name, "bf16") == "bf16" and st.attr["storage"][-1] == col:
            outs["O"] = st
        elif set(value.axes) == set(heads) | {row} and kg.dtypes.get(name, "bf16") == "fp32":
            outs["L"] = st
        else:
            return None
    if "O" not in outs:
        return None
    scale = _scale(kg, first)
    roles = dict(Q=q_load.attr["tensor"], K=k_load.attr["tensor"], V=v_load.attr["tensor"], O=outs["O"].attr["tensor"],
                 L=outs["L"].attr["tensor"] if "L" in outs else None, row=row, rk=rk, rd=rd, col=col, heads=heads)
    try:
        if not _is_attention(kg, roles, scale, causal):
            return None
    except Exception:  # noqa: BLE001  (a graph the fp64 check cannot evaluate is not this tile's)
        return None
    q_tile = 2 * (BQ // 2) * D * 2                       # two Q stages, one per consumer warpgroup
    kv = STAGES_KV * K * D * 2
    epi_values = sorted({f.name for f in stage.fields} | {st.out.name for st in tail if st.out is not None})
    return dict(s, tile="T6", fmha=True, wgs=2, depth=STAGES_KV, BQ=BQ, causal=causal, scale=scale, heads=heads,
                O=index[id(outs["O"])], L=index[id(outs["L"])] if "L" in outs else None,
                epilogue=(index[id(tail[0])], index[id(tail[-1])] + 1), epi_values=tuple(epi_values),
                scratch=ALIGN + q_tile + kv + 1024, regs=168)


def declarations(selected):
    fusion = "cutlass::fmha::collective::CausalFusion" if selected["causal"] else "cutlass::fmha::collective::DefaultFusion"
    return (f"using AkFmha = cutlass::fmha::collective::FmhaMainloopTmaWarpSpecialized<cutlass::bfloat16_t, float, float, "
            f"cute::Shape<cute::Int<{selected['BQ']}>, cute::Int<{selected['K']}>, cute::Int<{selected['D']}>>, "
            f"akfmha::Stride, akfmha::Stride, akfmha::Stride, {fusion}>;\n"
            "using AkFmhaTile = akfmha::Tile<AkFmha>;")


def _strides(st, sizes):
    """element strides of a LOAD's / STORE's axes in its physical storage"""
    axes = st.attr["axes"]
    storage = st.attr.get("storage", axes)
    if st.op == "LOAD":
        physical = {a: sizes[b] for a, b in zip(axes, storage)}
        order = axes
    else:
        physical, order = {a: sizes[a] for a in storage}, storage
    out, acc = {}, 1
    for a in reversed(order):
        out[a] = acc
        acc *= physical[a]
    return out


def problem(selected, sizes):
    heads = selected["heads"]
    B = sizes[heads[0]] if len(heads) == 2 else 1
    H = sizes[heads[-1]] if heads else 1
    return B, H, sizes[selected["row"]], sizes[selected["rk"]], selected["D"]


def bind(selected, em):
    """launcher code: the collective's TMA descriptors (to_underlying_arguments) and the softmax scale"""
    flat = list(em.P.all_stmts())
    heads = selected["heads"]
    B, H, Sq, Sk, D = problem(selected, em.sizes)

    def stride(i, seq):
        st = flat[i]
        s = _strides(st, em.sizes)
        b = s[heads[0]] if len(heads) == 2 else 0
        h = s[heads[-1]] if heads else 0
        return f"akfmha::Stride{{{s[seq]}, cute::_1{{}}, cute::make_tuple({b}, {h})}}"
    q, k, v = selected["loads"]
    ptr = lambda i: f"reinterpret_cast<const cutlass::bfloat16_t*>(p.in[{em.inputs.index(flat[i].attr['tensor'])}])"  # noqa: E731
    scale = selected["scale"]
    return (f"{{ typename AkFmha::Arguments fa{{{ptr(q)}, {stride(q, selected['row'])}, {ptr(k)}, {stride(k, selected['rk'])}, "
            f"{ptr(v)}, {stride(v, selected['rk'])}}}; "
            f"p.fmha = AkFmha::to_underlying_arguments(akfmha::Problem{{{B}, {H}, {Sq}, {Sk}, {D}}}, fa, nullptr); "
            f"p.fmha.scale_softmax = {scale!r}f; p.fmha.scale_softmax_log2 = {scale * math.log2(math.e)!r}f; }}")


def emit_stage(em, selected, stage, outer, start, ind):
    """the whole stage plus its epilogue: the collective over this CTA's query tile, then the stores of the normalized
    O fragment (bf16 pairs) and the rows' log-sum-exp from registers"""
    flat = list(em.P.all_stmts())
    row, col = selected["row"], selected["col"]
    heads = selected["heads"]
    B, H, Sq, Sk, D = problem(selected, em.sizes)
    origin = {a: em.offset_var(a, outer) for a in (row, *heads)}
    j = ind + 1
    em.emit("{", ind)
    em.emit("using namespace cute;", j)
    em.emit(f"auto& fs = *reinterpret_cast<AkFmhaTile::SharedStorage*>((uintptr_t(SX) + {ALIGN - 1}) & ~uintptr_t({ALIGN - 1}));", j)
    bidb = f"(int)({origin[heads[0]]})" if len(heads) == 2 else "0"
    bidh = f"(int)({origin[heads[-1]]})" if heads else "0"
    em.emit(f"const auto blk = make_coord((int)(({origin[row]}) / {selected['BQ']}), _0{{}}, make_coord({bidb}, {bidh}));", j)
    em.emit(f"AkFmhaTile::run(p.fmha, akfmha::Problem{{{B}, {H}, {Sq}, {Sk}, {D}}}, blk, fs, "
            "[&](auto const& wg, auto& acc, auto& lse, auto const& mma) {", j)
    b = j + 1
    em.emit("auto thr = mma.get_thread_slice(threadIdx.x);", b)
    em.emit("auto rc = thr.partition_C(make_identity_tensor(take<0, 2>(typename AkFmha::TileShapePV{})));", b)
    em.emit("const int m0 = get<0>(wg) * get<0>(typename AkFmha::TileShapePV{});", b)

    def index_of(st, coords):
        strides = _strides(st, em.sizes)
        return " + ".join(f"(long long)({coords[a]}) * {strides[a]}LL" for a in st.attr["axes"])
    o_store = flat[selected["O"]]
    oi = em.outputs.index(o_store.attr["tensor"])
    coords = {a: origin[a] for a in heads}
    em.emit("CUTLASS_PRAGMA_UNROLL", b)
    em.emit("for (int i = 0; i < size(acc); i += 2) {", b)
    em.emit("const int r = m0 + get<0>(rc(i)), c = get<1>(rc(i)), c1 = get<1>(rc(i + 1));", b + 1)
    em.emit(f"auto* o = reinterpret_cast<__nv_bfloat16*>(p.out[{oi}]);", b + 1)
    em.emit(f"const long long g0 = {index_of(o_store, dict(coords, **{row: 'r', col: 'c'}))};", b + 1)
    em.emit(f"const long long g1 = {index_of(o_store, dict(coords, **{row: 'get<0>(rc(i + 1)) + m0', col: 'c1'}))};", b + 1)
    em.emit("if (g1 == g0 + 1 && !(g0 & 1)) *reinterpret_cast<__nv_bfloat162*>(o + g0) = "
            "__floats2bfloat162_rn(acc(i), acc(i + 1));", b + 1)
    em.emit("else { o[g0] = __float2bfloat16(acc(i)); o[g1] = __float2bfloat16(acc(i + 1)); }", b + 1)
    em.emit("}", b)
    if selected["L"] is not None:
        l_store = flat[selected["L"]]
        li = em.outputs.index(l_store.attr["tensor"])
        em.emit("auto rows = make_tensor(rc.data(), akfmha::rows_of(mma, rc.layout()));", b)
        em.emit("if (get<1>(rc(_0{})) == 0) {", b)
        em.emit("CUTLASS_PRAGMA_UNROLL", b + 1)
        em.emit("for (int i = 0; i < size<0>(rows); ++i) {", b + 1)
        em.emit("const int r = m0 + get<0>(rows(i, _0{}));", b + 2)
        em.emit(f"reinterpret_cast<float*>(p.out[{li}])[{index_of(l_store, dict(coords, **{row: 'r'}))}] = lse(i);", b + 2)
        em.emit("}", b + 1)
        em.emit("}", b)
    em.emit("});", j)
    em.emit("}", ind)
    em.sync(ind)
