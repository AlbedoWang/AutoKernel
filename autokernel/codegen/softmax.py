"""Select and emit KProg stages with pointwise weights and a streamed value contraction."""
from __future__ import annotations

import math

from autokernel.codegen.fold import g_fn, guard_expr, scale_expr
from autokernel.codegen.mma_sync import staged_waits
from autokernel.codegen.wgmma import ORDER_BYTES, emit_order

TMA_ALIGNMENT = 1024


def _match_stage(program, shapes, uses, index):
    if len(program.stages) != 1 or program.cta is None or program.cta.get("pattern", "coop") not in ("coop", "coop_pp"):
        return None
    stage = program.stages[0]
    body = stage.body
    if stage.extent % stage.tile:
        return None
    if any(st.op not in ("WAIT", "LOAD", "MMA", "CONST", "EW", "RED", "FOLD") for st in body):
        return None
    awaits = staged_waits(body, index)
    if awaits is None:
        return None
    mmas = [st for st in body if st.op == "MMA"]
    loads = [st for st in body if st.op == "LOAD"]
    folds = [st for st in body if st.op == "FOLD"]
    reds = [st for st in body if st.op == "RED"]
    if (len(mmas), len(loads)) != (2, 3):
        return None
    coupled = (len(folds), len(reds), len(stage.fields)) == (3, 2, 3)
    if not coupled and (len(folds), len(reds), len(stage.fields)) != (1, 0, 1):
        return None
    qk, pv = mmas
    rk = stage.axis
    rd = qk.attr["k"]
    if rd == rk or pv.attr["k"] != rk:
        return None
    q, k = sorted(qk.args, key=lambda v: rk in v.axes)
    if rk in q.axes or rk not in k.axes:
        return None
    batch = set(q.axes) & set(k.axes) - {rd}
    ma = set(q.axes) - batch - {rd}
    qbatch = set()
    if len(ma) > 1:
        # grouped-query attention: the query heads sharing one KV head are a second query-only axis; tiled to one
        # per CTA it is a fixed coordinate there, like a batch axis (its grid offset addresses it)
        wide = {a for a in ma if program.ext[a] != 1}
        if len(wide) == 1:
            qbatch, ma = ma - wide, wide
    if len(ma) != 1 or set(k.axes) - batch != {rd, rk} or any(program.ext[a] != 1 for a in batch):
        return None
    row, = ma
    by_name = {st.out.name: st for st in body if st.out is not None and st.op != "FOLD"}
    names = {st.out.name for st in loads}
    if q.name not in names or k.name not in names:
        return None
    vs = [v for v in pv.args if v.name in names - {q.name, k.name}]
    if len(vs) != 1:
        return None
    v = vs[0]
    p, = (x for x in pv.args if x != v)
    na = set(v.axes) - batch - {rk}
    if len(na) != 1 or set(v.axes) & set(qk.out.axes) != batch | {rk}:
        return None
    col, = na
    row_axes = batch | qbatch | {row}
    score_axes = row_axes | {rk}
    if (set(qk.out.axes) != score_axes or set(p.axes) != score_axes or set(pv.out.axes) != row_axes | {col}
            or any(st.attr.get("mover", "direct") not in ("direct", "staged") or program.kg.inputs[st.attr["tensor"]].dtype != "bf16"
                   or set(st.attr["axes"]) != set(st.out.axes) for st in loads)):
        return None
    by_source = {st.args[0].name: st for st in folds}
    acc = by_source.get(pv.out.name)
    if acc is None or acc.attr["kind"] != "sum" or acc.out.axes != pv.out.axes:
        return None
    fields = {f.name: f for f in stage.fields}
    if fields.keys() != {st.out.name for st in folds}:
        return None

    def expressions(target, seeds):
        found = set()

        def visit(value):
            if value.name in seeds:
                return True
            st = by_name.get(value.name)
            if st is None:
                return False
            # an elementwise value over a subset of the score axes (a row-state expression such as neg(max): the
            # sub/add normal forms of the same shift) is evaluated per score element from its broadcast operands
            if st.op != "CONST" and (st.op != "EW" or st.attr["fn"] in ("concat", "restrict")
                                     or not set(value.axes) <= score_axes):
                return False
            found.add(index[id(st)])
            return all(visit(arg) for arg in st.args)

        return tuple(sorted(found)) if visit(target) else None

    row_state = {}
    score, probability_inputs = qk.out, {qk.out.name}
    if coupled:
        rmax, rsum = sorted(reds, key=lambda st: st.attr["op"] != "max")
        if (rmax.attr["op"] != "max" or rsum.attr["op"] != "sum" or rsum.args != (p,)
                or any(st.attr["along"] != rk or set(st.out.axes) != row_axes for st in reds)
                or by_source.keys() != {rmax.out.name, rsum.out.name, pv.out.name}):
            return None
        mx, den = (by_source[st.out.name] for st in (rmax, rsum))
        if (mx.attr["kind"] != "max" or set(mx.out.axes) != row_axes
                or set(mx.attr["coupled"]) != {den.out.name, acc.out.name}
                or fields[den.out.name].g != fields[acc.out.name].g
                or any(st.attr["kind"] != "sum" or st.attr.get("norm") != mx.out.name or st.out.axes != st.args[0].axes
                       for st in (den, acc))):
            return None
        row_state = dict(max=index[id(mx)], den=index[id(den)])
        score = rmax.args[0]
        probability_inputs = {score.name, mx.out.name}
    elif acc.attr.get("norm") or fields[acc.out.name].init != 0:
        return None
    scores = expressions(score, {qk.out.name})
    probs = expressions(p, probability_inputs)
    if scores is None or probs is None or (coupled and not probs) or set(scores) & set(probs):
        return None
    covered = {index[id(st)] for st in loads + mmas + folds + reds} | set(scores) | set(probs)
    covered.update(awaits.values())
    if covered != {index[id(st)] for st in body}:
        return None
    body_ids = {id(st) for st in body}
    if any(not uses.get(st.out.name, set()) <= body_ids for st in body if st.out is not None and st.op != "FOLD"):
        return None
    M, K, D, N = program.ext[row], stage.tile, shapes[q.name][rd], program.ext[col]
    return dict(start=index[id(body[0])], end=index[id(body[-1])] + 1,
                stage_bytes=2 * K * (D + N), M=M, K=K, D=D, N=N, row=row, col=col, rd=rd, rk=rk,
                batch=tuple(a for a in q.axes if a in batch | qbatch),
                loads=tuple(index[id(by_name[x.name])] for x in (q, k, v)), waits=tuple(awaits.items()),
                qk=index[id(qk)], pv=index[id(pv)], score=score.name, prob=p.name, scores=scores, probs=probs,
                acc=index[id(acc)], **row_state)


def _storage_sizes(load, sizes):
    axes = load.attr["axes"]
    return {a: sizes[b] for a, b in zip(axes, load.attr.get("storage", axes))}


def _aligned_feature(load, feature, pitch):
    offset = load.attr.get("offset", 0) if load.attr.get("part") == feature else 0
    return load.attr["axes"][-1] == feature and pitch % 8 == 0 and offset % 8 == 0


def match(program, flat, shapes, uses, index, threads, cap=8):
    s = _match_stage(program, shapes, uses, index)
    if s is None:
        return None
    M, K, D, N = (s[n] for n in ("M", "K", "D", "N"))
    wgs = int(program.cta.get("consumer_wgs", 1))
    alternating = program.cta.get("pattern") == "coop_pp"
    if D not in (64, 128) or N not in (64, 128):
        return None
    if wgs in (1, 2) and M == 64 * wgs and K in (64, 128) and (not alternating or wgs == 2):
        if alternating:
            s["order_bytes"] = ORDER_BYTES
        return dict(s, tile="T6", wgs=wgs, depth=1, scratch=2 * M * D + s["stage_bytes"] + s.get("order_bytes", 0),
                    regs=(48 if "max" in s else 44) + K // 2 + K // 4 + N // 2)
    if alternating:
        return None
    depth = min(program.stages[0].pipeline, cap)
    warps = min(threads // 32, K // 16)
    if not 0 < M <= 16 or not 2 <= depth <= 8 or not warps or K % (16 * warps):
        return None
    for i, feature, width in zip(s["loads"], (s["rd"], s["rd"], s["col"]), (D, D, N)):
        load = flat[i]
        if load.attr["axes"][-1] != feature or program.kg.axes[feature] % width:
            return None
        # The warp tile reads Q scalars and copies K and V in 16-byte chunks.
        if i != s["loads"][0] and not _aligned_feature(load, feature, _storage_sizes(load, program.kg.axes)[feature]):
            return None
    row_fields = 2 if "max" in s else 0
    return dict(s, tile="T2", online_warp=True, warps=warps, depth=depth,
                scratch=max(depth * s["stage_bytes"], 4 * warps * 16 * (N + row_fields)),
                regs=44 + 2 * row_fields + D // 4 + K // (2 * warps) + N // 2)


def with_tma(selected, program, flat, cap=8):
    if selected is None:
        return None
    s, stage, sizes = selected, program.stages[0], program.kg.axes
    maps = []
    for i, row, feature, rows, width in zip(
            s["loads"], (s["row"], s["rk"], s["rk"]), (s["rd"], s["rd"], s["col"]),
            (s["M"], s["K"], s["K"]), (s["D"], s["D"], s["N"])):
        st = flat[i]
        physical = _storage_sizes(st, sizes)
        if sizes[feature] % width or not _aligned_feature(st, feature, physical[feature]):
            return None
        axes = tuple(a for a in st.attr["axes"] if physical[a] != 1 or a in (row, feature))
        r = axes.index(row)
        middle, leading = axes[r + 1:-1], axes[:r]
        dims = (physical[feature], math.prod(physical[a] for a in middle),
                physical[row], math.prod(physical[a] for a in leading))
        if max(dims) >= 2**31 or 2 * math.prod(dims[:3]) >= 2**40:
            return None
        maps.append(dict(tensor=st.attr["tensor"], dims=dims, row=row, feature=feature,
                         middle=middle, leading=leading, rows=rows, width=width))
    depth = min(stage.pipeline, cap, stage.extent // stage.tile)
    # SX is already 128-byte aligned. Reserve the maximum padding to a SW128 origin.
    scratch = TMA_ALIGNMENT - 128 + 2 * s["M"] * s["D"] + depth * s["stage_bytes"] + 8 * (depth + 1)
    scratch += s.get("order_bytes", 0)
    return dict(s, tma_loads=tuple(maps), depth=depth, scratch=scratch)


def bind(selected, inputs):
    lines = []
    for i, desc in enumerate(selected["tma_loads"]):
        dims = ", ".join(f"{n}ULL" for n in desc["dims"])
        src = inputs.index(desc["tensor"])
        lines.append(f"if (int rc = ak::make_online_map(&p.tma_online[{i}], p.in[{src}], {dims}, {desc['rows']})) return rc;")
    return " ".join(lines)


def _emit_expression(em, flat, ctx, ids, target, seeds, j):
    previous, em.reg_refs = em.reg_refs, dict(seeds)
    for i in ids:
        st = flat[i]
        if st.op == "CONST":
            em.s_CONST(st, ctx, j)
            continue
        name = f"v_{st.out.name}"
        em.emit(f"float {name};", j)
        em.reg_refs[st.out.name] = name
        em.emit("{", j)
        em.ew_body(st, ctx)(j + 1)
        em.emit("}", j)
    result = em.reg_refs[target]
    em.reg_refs = previous
    return result


def _emit_update(em, selected, flat, ctx, slots, score, store_probability, coordinates, g, b, masked=True):
    """masked: the scores can be -inf on a whole row (the -inf guards of the rescale and the probabilities); without a
    mask a row's maximum is finite after its first tile, and g(-inf - m) = 0 rescales the empty initial state"""
    coupled = "max" in selected
    if coupled:
        em.emit("float partial_max[2] = {-INFINITY, -INFINITY};", b)
        em.emit("#pragma unroll", b)
        em.emit(f"for (int i = 0; i < {slots}; ++i) {{", b)
        coordinates(b + 1)
        val = _emit_expression(em, flat, ctx, selected["scores"], selected["score"], {flat[selected["qk"]].out.name: score}, b + 1)
        em.emit(f"{score} = {val};", b + 1)
        em.emit(f"const int r = (i / 2) & 1; partial_max[r] = fmaxf(partial_max[r], {score});", b + 1)
        em.emit("}", b)
        em.emit("float alpha[2];", b)
        em.emit("#pragma unroll", b)
        em.emit("for (int r = 0; r < 2; ++r) {", b)
        em.emit("float m = fmaxf(partial_max[r], __shfl_xor_sync(0xffffffff, partial_max[r], 1));", b + 1)
        em.emit("m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));", b + 1)
        em.emit("m = fmaxf(maximum[r], m);", b + 1)
        em.emit(f"alpha[r] = {scale_expr('maximum[r]', 'm', g) if masked else g_fn(g) + '(maximum[r] - m)'};", b + 1)
        em.emit("maximum[r] = m; total[r] *= alpha[r];", b + 1)
        em.emit("}", b)
        em.emit("float partial_sum[2] = {0.f, 0.f};", b)
    em.emit("#pragma unroll", b)
    em.emit(f"for (int i = 0; i < {slots}; ++i) {{", b)
    coordinates(b + 1)
    refs = {selected["score"]: score}
    if coupled:
        em.emit("const int r = (i / 2) & 1;", b + 1)
        refs[flat[selected["max"]].out.name] = "maximum[r]"
    val = _emit_expression(em, flat, ctx, selected["probs"], selected["prob"], refs, b + 1)
    probability = guard_expr(val, "maximum[r]") if coupled and masked else val
    em.emit(f"const float p_i = {probability};", b + 1)
    if coupled:
        em.emit("partial_sum[r] += p_i;", b + 1)
    em.emit(store_probability, b + 1)
    em.emit("}", b)
    if coupled:
        em.emit("#pragma unroll", b)
        em.emit("for (int r = 0; r < 2; ++r) {", b)
        em.emit("float s = partial_sum[r] + __shfl_xor_sync(0xffffffff, partial_sum[r], 1);", b + 1)
        em.emit("total[r] += s + __shfl_xor_sync(0xffffffff, s, 2);", b + 1)
        em.emit("}", b)


def _masked(stage):
    """whether a stage's scores can be -inf on a whole row (a mask in its statements): only then can a row's maximum
    stay -inf through a tile, and its output need re-zeroing after the P.V product (0 * a masked value)"""
    def walk(stmts):
        for st in stmts:
            if st.op == "EW" and st.attr.get("fn") == "mask":
                return True
            if st.op == "LOOP" and walk(st.attr["stage"].pre + st.attr["stage"].body + st.attr["stage"].post):
                return True
        return False
    return walk(stage.pre + stage.body + stage.post)


def emit_stage(em, selected, stage, outer, start, ind):
    flat = list(em.P.all_stmts())
    M, K, D, N, wgs = (selected[n] for n in ("M", "K", "D", "N", "wgs"))
    row, col, rd, rk = (selected[n] for n in ("row", "col", "rd", "rk"))
    acc = flat[selected["acc"]].out
    coupled = "max" in selected
    g = None
    if coupled:
        mx, den = (flat[selected[n]].out for n in ("max", "den"))
        g = em.field_g[den.name]
    seeded = {st.out.name for st in stage.pre}
    init = {f.name: f.init for f in stage.fields}
    loopvar = f"q_{rk}"
    ctx = type(outer)(dict(outer.chunk, **{rk: K}), dict(outer.loopvar, **{rk: loopvar}))
    waits = dict(selected["waits"])
    q_load, k_load, v_load = selected["loads"]
    tma = selected.get("tma_loads")
    depth = selected["depth"]
    order_bytes = selected.get("order_bytes", 0)

    def fill(i, shared, a, b, width, n, ctx, j):
        wi = waits.get(i)
        if wi is not None:
            em.s_WAIT(flat[wi], ctx, j)
        st = flat[i]
        name = st.attr["tensor"]
        physical = _storage_sizes(st, em.sizes)
        stride, terms = 1, []
        for axis in reversed(st.attr["axes"]):
            coord = f"c_{axis}" if axis in (a, b) else None
            term = em._physical_coordinate(st, axis, ctx, coord)
            if coord is not None:
                term = f"({term})"
            terms.append(f"({term}) * {stride}LL")
            stride *= physical[axis]
        em.emit(f"for (int e = threadIdx.x; e < {n}; e += {em.nt}) {{", j)
        em.emit(f"const int c_{a} = e / {width}, c_{b} = e % {width};", j + 1)
        em.emit(f"{shared}(c_{a}, c_{b}) = static_cast<const Elem*>(p.in[{em.inputs.index(name)}])[{' + '.join(terms)}];",
                j + 1)
        em.emit("}", j)

    def transfer(map_index, load, dst, barrier, ctx, j):
        wait = waits.get(load)
        if wait is not None:
            em.wait_copy(flat[wait], ctx, j)
            em.emit("ak::fence_proxy_async_global();", j)
        desc = tma[map_index]
        st = flat[load]
        physical = _storage_sizes(st, em.sizes)

        def flatten(axes):
            stride, terms = 1, []
            for a in reversed(axes):
                terms.append(f"{stride}LL * ({em._physical_coordinate(st, a, ctx)})")
                stride *= physical[a]
            return " + ".join(terms) or "0"

        coords = ", ".join((em._physical_coordinate(st, desc["feature"], ctx), flatten(desc["middle"]),
                            em._physical_coordinate(st, desc["row"], ctx), flatten(desc["leading"])))
        em.emit(f"ak::load_online_tile<{desc['rows']}, {desc['width']}>({dst}, &p.tma_online[{map_index}], {barrier}, {coords});", j)

    def position(it):
        offset = f"({it} + {em.rotation(rk, K)}) % {stage.extent}" if rk in em.rotate else it
        return f"const long long {loopvar} = {start} + ({offset});"

    def prefetch(it, slot, j):
        em.emit("{", j)
        em.emit(position(it), j + 1)
        barrier = f"&bar[{slot}]"
        em.emit(f"ak::mbar_expect_tx({barrier}, {selected['stage_bytes']});", j + 1)
        transfer(1, k_load, f"slab.k[{slot}]", barrier, ctx, j + 1)
        transfer(2, v_load, f"slab.v[{slot}]", barrier, ctx, j + 1)
        em.emit("}", j)

    def coords(grid, axis, i, j):
        em.emit(f"const int c_{row} = get<0>({grid}({i}));", j)
        if axis is not None:
            em.emit(f"const int c_{axis} = get<1>({grid}({i}));", j)

    em.emit("{", ind)
    j = ind + 1
    em.emit("using namespace cute;", j)
    em.emit(f"using Tile = ak::OnlineSoftmaxTile<{M}, {K}, {D}, {N}, {wgs}, {depth if tma else 0}>;", j)
    if tma:
        mask = TMA_ALIGNMENT - 1
        em.emit(f"auto* storage = reinterpret_cast<unsigned char*>((uintptr_t(SX) + {mask}) & ~uintptr_t({mask}));", j)
    else:
        em.emit("auto* storage = SX;", j)
    em.emit("using Elem = Tile::Element; auto& slab = *reinterpret_cast<Tile::Storage*>(storage);", j)
    if order_bytes:
        emit_order(em, "storage + sizeof(Tile::Storage)", "threadIdx.x / 128", j)
    em.emit("auto sq = make_tensor(make_smem_ptr(slab.q), Tile::QLayout{});", j)
    em.emit("Tile::ScoreMma qk; Tile::ValueMma pv;", j)
    em.emit("auto tqk = qk.get_thread_slice(threadIdx.x); auto tpv = pv.get_thread_slice(threadIdx.x);", j)
    em.emit("auto id_qk = make_identity_tensor(take<0, 2>(Tile::ScoreShape{}));", j)
    em.emit("auto id_pv = make_identity_tensor(take<0, 2>(Tile::ValueShape{}));", j)
    em.emit("auto cqk = tqk.partition_C(id_qk); auto cpv = tpv.partition_C(id_pv);", j)
    em.emit("auto qa = tqk.make_fragment_A(tqk.partition_A(sq));", j)
    em.emit("auto output = partition_fragment_C(pv, take<0, 2>(Tile::ValueShape{}));", j)
    em.emit(f"static_assert(decltype(size<0>(output))::value == {N // 2} && decltype(size(output))::value == {N // 2});", j)
    for a in selected["batch"]:
        em.emit(f"const int c_{a} = 0;", j)
    if coupled:
        em.emit("float maximum[2], total[2];", j)
        em.emit("#pragma unroll", j)
        em.emit("for (int r = 0; r < 2; ++r) {", j)
        coords("cqk", None, "2 * r", j + 1)
        for value, name in ((mx, "maximum"), (den, "total")):
            rhs = em.ref(value) if value.name in seeded else em.lit(init[value.name])
            em.emit(f"{name}[r] = {rhs};", j + 1)
        em.emit("}", j)
    em.emit("#pragma unroll", j)
    em.emit("for (int i = 0; i < size(output); ++i) {", j)
    coords("cpv", col, "i", j + 1)
    rhs = em.ref(acc) if acc.name in seeded else em.lit(init[acc.name])
    em.emit(f"output(i) = {rhs};", j + 1)
    em.emit("}", j)
    if tma:
        padding = f" + {order_bytes}" if order_bytes else ""
        em.emit(f"auto* bar = reinterpret_cast<uint64_t*>(storage + sizeof(Tile::Storage){padding});", j)
        em.emit("if (threadIdx.x == 0) {", j)
        em.emit(f"for (int s = 0; s <= {depth}; ++s) ak::mbar_init(&bar[s], 1);", j + 1)
        em.emit("ak::fence_mbar_init();", j + 1)
        em.emit(f"ak::mbar_expect_tx(&bar[{depth}], {2 * M * D});", j + 1)
        transfer(0, q_load, "slab.q", f"&bar[{depth}]", outer, j + 1)
        em.emit(f"for (int pf = 0; pf < {depth}; ++pf)", j + 1)
        prefetch(f"(pf * {K}LL)", "pf", j + 1)
        em.emit("}", j)
        # Initialization must be visible to consumer threads before they test the phase.
        em.sync(j)
        em.emit(f"ak::mbar_wait(&bar[{depth}], 0);", j)
    else:
        fill(q_load, "sq", row, rd, D, M * D, outer, j)
    em.emit(f"for (long long it = 0; it < {stage.extent}; it += {K}) {{", j)
    b = j + 1
    em.emit(position("it"), b)
    if tma:
        em.emit(f"const int slot = (it / {K}) % {depth};", b)
        em.emit(f"ak::mbar_wait(&bar[slot], (it / {K * depth}) & 1);", b)
    slot = "slot" if tma else "0"
    em.emit(f"auto sk = make_tensor(make_smem_ptr(slab.k[{slot}]), Tile::KLayout{{}});", b)
    em.emit(f"auto sv = make_tensor(make_smem_ptr(slab.v[{slot}]), Tile::VLayout{{}});", b)
    em.emit("auto kb = tqk.make_fragment_B(tqk.partition_B(sk)); auto vb = tpv.make_fragment_B(tpv.partition_B(sv));", b)
    if not tma:
        fill(k_load, "sk", rk, rd, D, K * D, ctx, b)
        fill(v_load, "sv", col, rk, K, N * K, ctx, b)
        em.emit("ak::fence_proxy_async_smem();", b)
        em.sync(b)
    em.emit("auto scores = partition_fragment_C(qk, take<0, 2>(Tile::ScoreShape{}));", b)
    # the register A of P.V by its shape: make_fragment_A over the coordinate tensor orders ScaledBasis strides, which
    # some score tiles' A partitions mix with C<0> (CUTLASS 3.9: no such ordering; nvcc fails)
    em.emit("auto prob = make_tensor<typename Tile::ValueMma::FrgTypeA>(partition_shape_A(pv, take<0, 2>(Tile::ScoreShape{})));", b)
    em.emit(f"static_assert(decltype(size<0>(scores))::value == {K // 2} && decltype(size(scores))::value == {K // 2});", b)
    em.emit("static_assert(decltype(size<0>(prob))::value == 8 && decltype(size<1>(prob))::value == 1);", b)
    em.emit("static_assert(decltype(size(prob))::value == decltype(size(scores))::value);", b)
    if order_bytes:
        em.emit("order.wait();", b)
    em.emit("ak::gmma_tile<true>(qk, qa, kb, scores);", b)
    if order_bytes:
        em.emit("order.arrive();", b)
    _emit_update(em, selected, flat, ctx, "size(scores)", "scores(i)", "prob(i) = Elem(p_i);",
                 lambda j: coords("cqk", rk, "i", j), g, b, masked=_masked(stage))
    if coupled:
        em.emit("#pragma unroll", b)
        em.emit("for (int i = 0; i < size(output); ++i) output(i) *= alpha[(i / 2) & 1];", b)
    em.emit("warpgroup_fence_operand(prob);", b)
    if order_bytes:
        em.emit("order.wait();", b)
    em.emit("ak::gmma_tile<false>(pv, prob, vb, output);", b)
    if order_bytes:
        em.emit("order.arrive();", b)
    if coupled and _masked(stage):
        em.emit("#pragma unroll", b)
        em.emit("for (int i = 0; i < size(output); ++i) if (maximum[(i / 2) & 1] == -INFINITY) output(i) = 0.f;", b)
    em.sync(b)
    if tma:
        next_tile = f"(it + {K * depth})"
        em.emit(f"if (threadIdx.x == 0 && {next_tile} < {stage.extent})", b)
        prefetch(next_tile, "slot", b)
    em.emit("}", j)
    if tma:
        em.emit(f"if (threadIdx.x == 0) for (int s = 0; s <= {depth}; ++s) ak::mbar_inval(&bar[s]);", j)
    em.emit("#pragma unroll", j)
    em.emit("for (int i = 0; i < size(output); ++i) {", j)
    coords("cpv", col, "i", j + 1)
    em.emit(f"{em.ref(acc)} = output(i);", j + 1)
    em.emit("}", j)
    if coupled:
        em.emit("if ((threadIdx.x & 3) == 0) {", j)
        em.emit("#pragma unroll", j + 1)
        em.emit("for (int r = 0; r < 2; ++r) {", j + 1)
        coords("cqk", None, "2 * r", j + 2)
        em.emit(f"{em.ref(mx)} = maximum[r]; {em.ref(den)} = total[r];", j + 2)
        em.emit("}", j + 1)
        em.emit("}", j)
    em.sync(j)
    em.emit("}", ind)


def emit_warp_stage(em, selected, stage, outer, start, ind):
    flat = list(em.P.all_stmts())
    M, K, D, N, warps, depth = (selected[n] for n in ("M", "K", "D", "N", "warps", "depth"))
    row, col, rd, rk = (selected[n] for n in ("row", "col", "rd", "rk"))
    acc = flat[selected["acc"]].out
    coupled = "max" in selected
    g = None
    if coupled:
        mx, den = (flat[selected[n]].out for n in ("max", "den"))
        g = em.field_g[den.name]
    seed = {st.out.name for st in stage.pre}
    init = {f.name: em.lit(f.init) for f in stage.fields}
    waits = dict(selected["waits"])
    q_load, k_load, v_load = selected["loads"]
    loopvar = f"q_{rk}"
    ctx = type(outer)(dict(outer.chunk, **{rk: K}), dict(outer.loopvar, **{rk: loopvar}))
    rotation = em.rotation(rk, K) if rk in em.rotate else None
    kw = K // warps
    count = stage.extent // K

    def position():
        offset = f"(tile * {K}LL + {rotation}) % {stage.extent}" if rotation else f"tile * {K}LL"
        return f"const long long {loopvar} = {start} + {offset};"

    def wait(i, context, j):
        if i in waits:
            em.s_WAIT(flat[waits[i]], context, j)

    def address(i, context, coords):
        st = flat[i]
        operand = em.inputs.index(st.attr["tensor"])
        physical = _storage_sizes(st, em.sizes)
        stride, terms = 1, []
        for a in reversed(st.attr["axes"]):
            coord = f"({coords[a]})" if a in coords else None
            coordinate = em._physical_coordinate(st, a, context, coord)
            if coord is not None or st.attr.get("part") == a:
                coordinate = f"({coordinate})"
            terms.append(f"{coordinate} * {stride}LL")
            stride *= physical[a]
        return f"reinterpret_cast<const __nv_bfloat16*>(p.in[{operand}]) + {' + '.join(terms)}"

    def initial(value, coords):
        if value.name not in seed:
            return init[value.name]
        return f"(warp == 0 && {coords[row]} < {M} ? {em.ref(value, coords)} : {init[value.name]})"

    def score_coords(j):
        em.emit(f"const int c_{row} = rg + 8 * ((i / 2) & 1);", j)
        em.emit(f"const int c_{rk} = warp * KW + (i / 4) * 8 + 2 * lane_col + (i & 1);", j)

    em.emit("{", ind)
    j = ind + 1
    em.emit(f"constexpr int KW = {kw}, DS = {D}, VS = {N}, NW = {warps};", j)
    em.emit("const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;", j)
    em.emit("const int rg = lane >> 2, lane_col = lane & 3;", j)
    for a in selected["batch"]:
        em.emit(f"const int c_{a} = 0;", j)
    em.emit("auto pack = [](float lo, float hi) {", j)
    em.emit("__nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);", j + 1)
    em.emit("return *reinterpret_cast<const uint32_t*>(&v);", j + 1)
    em.emit("};", j)
    wait(q_load, outer, j)
    # each A-fragment register holds two neighbouring Q elements along the contraction axis: one 32-bit load when
    # that axis is the storage's innermost (an even extent and offset keep the pair 4-byte aligned), else the two
    # elements' raw bits (bf16 in, bf16 out: no float round trip)
    qst = flat[q_load]
    qphys = _storage_sizes(qst, em.sizes)
    paired = (qst.attr["axes"][-1] == rd and qphys[rd] % 2 == 0
              and (qst.attr.get("part") != rd or qst.attr.get("offset", 0) % 2 == 0))
    em.emit("uint32_t qa[DS / 16][4];", j)
    em.emit("#pragma unroll", j)
    em.emit("for (int d = 0; d < DS / 16; ++d) {", j)
    em.emit("#pragma unroll", j + 1)
    em.emit("for (int e = 0; e < 4; ++e) {", j + 1)
    em.emit("const int r = rg + 8 * (e & 1), x = 16 * d + 2 * lane_col + 8 * (e >> 1);", j + 2)
    em.emit("qa[d][e] = 0u;", j + 2)
    em.emit(f"if (r < {M}) {{", j + 2)
    em.emit(f"const auto* q = {address(q_load, outer, {row: 'r', rd: 'x'})};", j + 3)
    em.emit("qa[d][e] = *reinterpret_cast<const uint32_t*>(q);" if paired else
            "qa[d][e] = (uint32_t)__bfloat16_as_ushort(q[0]) | ((uint32_t)__bfloat16_as_ushort(q[1]) << 16);", j + 3)
    em.emit("}", j + 2)
    em.emit("}", j + 1)
    em.emit("}", j)
    if coupled:
        em.emit("float maximum[2], total[2];", j)
        em.emit("#pragma unroll", j)
        em.emit("for (int r = 0; r < 2; ++r) {", j)
        for value, dest in ((mx, "maximum"), (den, "total")):
            em.emit(f"{dest}[r] = {initial(value, {row: '(rg + 8 * r)'})};", j + 1)
        em.emit("}", j)
    em.emit("float output[VS / 8][4];", j)
    em.emit("#pragma unroll", j)
    em.emit("for (int n = 0; n < VS / 8; ++n) {", j)
    em.emit("#pragma unroll", j + 1)
    em.emit("for (int e = 0; e < 4; ++e)", j + 1)
    out_coord = {row: "(rg + 8 * (e >> 1))", col: "(8 * n + 2 * lane_col + (e & 1))"}
    em.emit(f"output[n][e] = {initial(acc, out_coord)};", j + 2)
    em.emit("}", j)

    em.emit("auto slot = [&](int tile) {", j)
    em.emit(f"return SX + (tile % {depth} * NW + warp) * (2 * KW * (DS + VS));", j + 1)
    em.emit("};", j)
    # K and V rows are whole 16-byte chunks from an aligned base (match: _aligned_feature): unconditional copies after
    # one uniform check of the bases (a misaligned binding traps instead of reading wrong data)
    bases = " | ".join(f"(uintptr_t)p.in[{em.inputs.index(flat[i].attr['tensor'])}]" for i in (k_load, v_load))
    em.emit(f"if (({bases}) & 15u) __trap();", j)
    movers = ((k_load, rd, D, "slot(tile)"), (v_load, col, N, "slot(tile) + 2 * KW * DS"))
    # a lane copies the same 16-byte column of every (32 / chunks)-th row: its source address is the tile-0 base plus
    # a row offset; the base is formed once (no 64-bit address arithmetic per copy), the tile's rows added per copy
    hoisted = rotation is None and all(32 % (w // 8) == 0 and kw * (w // 8) % 32 == 0 for _, _, w, _ in movers)
    if hoisted:
        ctx0 = type(outer)(dict(outer.chunk, **{rk: K}), dict(outer.loopvar, **{rk: f"q0_{rk}"}))
        em.emit(f"const long long q0_{rk} = {start};", j)
        for n, (i, feature, width, _) in enumerate(movers):
            per = width // 8
            st = flat[i]
            physical = _storage_sizes(st, em.sizes)
            axes = st.attr["axes"]
            stride = math.prod(physical[a] for a in axes[axes.index(rk) + 1:])
            em.emit(f"const __nv_bfloat16* const kv{n} = "
                    f"{address(i, ctx0, {rk: f'warp * KW + lane / {per}', feature: f'8 * (lane % {per})'})};", j)
            em.emit(f"constexpr long long KV{n} = {stride}LL;", j)
    em.emit("auto load = [&](int tile) {", j)
    em.emit(position(), j + 1)
    for n, (i, feature, width, dst) in enumerate(movers):
        wait(i, ctx, j + 1)
        if hoisted:
            per = width // 8
            em.emit("#pragma unroll", j + 1)
            em.emit(f"for (int it = 0; it < {kw * per // 32}; ++it) {{", j + 1)
            em.emit(f"const int r = it * {32 // per} + lane / {per}, x = lane % {per};", j + 2)
            em.emit(f"ak_cp16a({dst} + ak_swz<{per}>(r, x), "
                    f"kv{n} + ((long long)tile * {K} + it * {32 // per}) * KV{n});", j + 2)
            em.emit("}", j + 1)
            continue
        em.emit(f"for (int e = lane; e < KW * ({width} / 8); e += 32) {{", j + 1)
        em.emit(f"const int r = e / ({width} / 8), x = e % ({width} / 8);", j + 2)
        src = address(i, ctx, {rk: "warp * KW + r", feature: "8 * x"})
        em.emit(f"ak_cp16a({dst} + ak_swz<{width} / 8>(r, x), {src});", j + 2)
        em.emit("}", j + 1)
    em.emit("};", j)
    commit = 'asm volatile("cp.async.commit_group;" ::: "memory");'
    em.emit(f"for (int tile = 0; tile < {depth - 1}; ++tile) {{", j)
    em.emit(f"if (tile < {count}) load(tile);", j + 1)
    em.emit(commit, j + 1)
    em.emit("}", j)
    em.emit(f"for (int tile = 0; tile < {count}; ++tile) {{", j)
    b = j + 1
    em.emit(f'asm volatile("cp.async.wait_group {depth - 2};" ::: "memory");', b)
    em.emit("__syncwarp();", b)
    em.emit(f"if (tile + {depth - 1} < {count}) load(tile + {depth - 1});", b)
    em.emit(commit, b)
    em.emit(position(), b)
    em.emit("const auto* ks = slot(tile); const auto* vs = ks + 2 * KW * DS;", b)
    em.emit("float score[KW / 8][4] = {};", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int d = 0; d < DS / 16; ++d) {", b)
    em.emit("#pragma unroll", b + 1)
    em.emit("for (int k = 0; k < KW / 16; ++k) {", b + 1)
    em.emit("const int r = 16 * k + (lane & 7) + 8 * (lane >> 4);", b + 2)
    em.emit("const int x = 2 * d + ((lane >> 3) & 1);", b + 2)
    em.emit("uint32_t kb[4]; ak_ldm4<false>(kb, ks + ak_swz<DS / 8>(r, x));", b + 2)
    em.emit("ak_mma(score[2 * k], qa[d], kb[0], kb[1]);", b + 2)
    em.emit("ak_mma(score[2 * k + 1], qa[d], kb[2], kb[3]);", b + 2)
    em.emit("}", b + 1)
    em.emit("}", b)
    _emit_update(em, selected, flat, ctx, "KW / 2", "score[i / 4][i & 3]",
                 "score[i / 4][i & 3] = p_i;", score_coords, g, b, masked=_masked(stage))
    if coupled:
        em.emit("#pragma unroll", b)
        em.emit("for (int n = 0; n < VS / 8; ++n) {", b)
        em.emit("output[n][0] *= alpha[0]; output[n][1] *= alpha[0];", b + 1)
        em.emit("output[n][2] *= alpha[1]; output[n][3] *= alpha[1];", b + 1)
        em.emit("}", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int k = 0; k < KW / 16; ++k) {", b)
    em.emit("const auto* lo = score[2 * k]; const auto* hi = score[2 * k + 1];", b + 1)
    em.emit("uint32_t a[4] = {pack(lo[0], lo[1]), pack(lo[2], lo[3]), pack(hi[0], hi[1]), pack(hi[2], hi[3])};", b + 1)
    em.emit("#pragma unroll", b + 1)
    em.emit("for (int n = 0; n < VS / 16; ++n) {", b + 1)
    em.emit("const int r = 16 * k + (lane & 7) + 8 * ((lane >> 3) & 1);", b + 2)
    em.emit("const int x = 2 * n + (lane >> 4);", b + 2)
    em.emit("uint32_t vb[4]; ak_ldm4<true>(vb, vs + ak_swz<VS / 8>(r, x));", b + 2)
    em.emit("ak_mma(output[2 * n], a, vb[0], vb[1]);", b + 2)
    em.emit("ak_mma(output[2 * n + 1], a, vb[2], vb[3]);", b + 2)
    em.emit("}", b + 1)
    em.emit("}", b)
    if coupled and _masked(stage):
        em.emit("#pragma unroll", b)
        em.emit("for (int i = 0; i < VS / 2; ++i) {", b)
        em.emit("if (maximum[(i / 2) & 1] == -INFINITY) output[i / 4][i & 3] = 0.f;", b + 1)
        em.emit("}", b)
    em.emit("__syncwarp();", b)
    em.emit("}", j)

    # Reuse the retired ring to fold warp partials into the stage's shared contract fields.
    em.emit('asm volatile("cp.async.wait_group 0;" ::: "memory");', j)
    em.sync(j)
    em.emit("float* vals = reinterpret_cast<float*>(SX);", j)
    if coupled:
        em.emit("float* maxes = vals + NW * 16 * VS; float* sums = maxes + NW * 16;", j)
        em.emit("if (lane_col == 0) {", j)
        em.emit("maxes[warp * 16 + rg] = maximum[0]; maxes[warp * 16 + rg + 8] = maximum[1];", j + 1)
        em.emit("sums[warp * 16 + rg] = total[0]; sums[warp * 16 + rg + 8] = total[1];", j + 1)
        em.emit("}", j)
    em.emit("#pragma unroll", j)
    em.emit("for (int i = 0; i < VS / 2; ++i) {", j)
    em.emit("const int r = rg + 8 * ((i / 2) & 1), x = (i / 4) * 8 + 2 * lane_col + (i & 1);", j + 1)
    em.emit("vals[(warp * 16 + r) * VS + x] = output[i / 4][i & 3];", j + 1)
    em.emit("}", j)
    em.sync(j)
    em.emit(f"for (int i = threadIdx.x; i < {M} * VS; i += blockDim.x) {{", j)
    em.emit(f"const int c_{row} = i / VS, c_{col} = i % VS;", j + 1)
    em.emit("float y = 0.f;", j + 1)
    if coupled:
        em.emit(f"float m = {init[mx.name]}, s = 0.f;", j + 1)
        em.emit("#pragma unroll", j + 1)
        em.emit(f"for (int w = 0; w < NW; ++w) m = fmaxf(m, maxes[w * 16 + c_{row}]);", j + 1)
    em.emit("#pragma unroll", j + 1)
    em.emit("for (int w = 0; w < NW; ++w) {", j + 1)
    em.emit(f"const int r = w * 16 + c_{row};", j + 2)
    value = f"vals[r * VS + c_{col}]"
    if coupled:
        em.emit("const float mw = maxes[r];", j + 2)
        em.emit(f"const float weight = {scale_expr('mw', 'm', g)};", j + 2)
        em.emit("s += sums[r] * weight;", j + 2)
        value += " * weight"
    em.emit(f"y += {value};", j + 2)
    em.emit("}", j + 1)
    em.emit(f"{em.ref(acc)} = y;", j + 1)
    if coupled:
        em.emit(f"if (c_{col} == 0) {{ {em.ref(mx)} = m; {em.ref(den)} = s; }}", j + 1)
    em.emit("}", j)
    em.sync(j)
    em.emit("}", ind)
