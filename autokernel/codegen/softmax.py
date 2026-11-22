"""T6: a KProg stage with SS scores, row contract updates and RS value contraction."""
from __future__ import annotations

import math

from autokernel.codegen.fold import guard_expr, scale_expr
from autokernel.codegen.mma_sync import staged_waits

TMA_ALIGNMENT = 1024


def match(program, flat, shapes, uses, index):
    if len(program.stages) != 1 or program.cta is None or program.cta.get("pattern", "coop") != "coop":
        return None
    wgs = int(program.cta.get("consumer_wgs", 1))
    stage = program.stages[0]
    body = stage.body
    if wgs not in (1, 2) or stage.tile not in (64, 128) or stage.extent % stage.tile:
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
    if (len(mmas), len(loads), len(folds), len(reds), len(stage.fields)) != (2, 3, 3, 2, 3):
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
    row_axes = batch | {row}
    score_axes = row_axes | {rk}
    if (set(qk.out.axes) != score_axes or set(p.axes) != score_axes or set(pv.out.axes) != row_axes | {col}
            or any(st.attr.get("mover", "direct") not in ("direct", "staged") or program.kg.inputs[st.attr["tensor"]].dtype != "bf16"
                   or set(st.attr["axes"]) != set(st.out.axes) for st in loads)):
        return None
    rmax, rsum = sorted(reds, key=lambda st: st.attr["op"] != "max")
    if (rmax.attr["op"] != "max" or rsum.attr["op"] != "sum" or rsum.args != (p,)
            or any(st.attr["along"] != rk or set(st.out.axes) != row_axes for st in reds)):
        return None
    by_source = {st.args[0].name: st for st in folds}
    if by_source.keys() != {rmax.out.name, rsum.out.name, pv.out.name}:
        return None
    mx, den, acc = (by_source[st.out.name] for st in (rmax, rsum, pv))
    if (mx.attr["kind"] != "max" or set(mx.out.axes) != row_axes
            or set(mx.attr["coupled"]) != {den.out.name, acc.out.name}
            or any(st.attr["kind"] != "sum" or st.attr.get("norm") != mx.out.name or st.out.axes != st.args[0].axes
                   for st in (den, acc))):
        return None
    fields = {f.name for f in stage.fields}
    if fields != {st.out.name for st in folds}:
        return None

    def expressions(target, seeds):
        found = set()

        def visit(value):
            if value.name in seeds:
                return True
            st = by_name.get(value.name)
            if st is None:
                return False
            if st.op != "CONST" and (st.op != "EW" or st.attr["fn"] in ("concat", "restrict")
                                     or set(value.axes) != score_axes):
                return False
            found.add(index[id(st)])
            return all(visit(arg) for arg in st.args)

        return tuple(sorted(found)) if visit(target) else None

    score = rmax.args[0]
    scores = expressions(score, {qk.out.name})
    probs = expressions(p, {score.name, mx.out.name})
    if scores is None or not probs or set(scores) & set(probs):
        return None
    covered = {index[id(st)] for st in loads + mmas + folds + reds} | set(scores) | set(probs)
    covered.update(awaits.values())
    if covered != {index[id(st)] for st in body}:
        return None
    body_ids = {id(st) for st in body}
    if any(not uses.get(st.out.name, set()) <= body_ids for st in body if st.out is not None and st.op != "FOLD"):
        return None
    M, K, D, N = program.ext[row], stage.tile, shapes[q.name][rd], program.ext[col]
    if M != 64 * wgs or D not in (64, 128) or N not in (64, 128):
        return None
    regs = 48 + K // 2 + K // 4 + N // 2
    return dict(tile="T6", start=index[id(body[0])], end=index[id(body[-1])] + 1,
                scratch=2 * (M * D + K * D + N * K), stage_bytes=2 * (K * D + N * K), depth=1, regs=regs,
                M=M, K=K, D=D, N=N, wgs=wgs, row=row, col=col, rd=rd, rk=rk,
                batch=tuple(a for a in q.axes if a in batch),
                loads=tuple(index[id(by_name[x.name])] for x in (q, k, v)), waits=tuple(awaits.items()),
                qk=index[id(qk)], pv=index[id(pv)], score=score.name, prob=p.name, scores=scores, probs=probs,
                max=index[id(mx)], den=index[id(den)], acc=index[id(acc)])


def with_tma(selected, program, flat):
    if selected is None:
        return None
    s, stage, sizes = selected, program.stages[0], program.kg.axes
    maps = []
    for i, row, feature, rows, width in zip(
            s["loads"], (s["row"], s["rk"], s["rk"]), (s["rd"], s["rd"], s["col"]),
            (s["M"], s["K"], s["K"]), (s["D"], s["D"], s["N"])):
        st = flat[i]
        axes = tuple(a for a in st.attr["axes"] if sizes[a] != 1 or a in (row, feature))
        if axes[-1] != feature or sizes[feature] % width:
            return None
        r = axes.index(row)
        middle, leading = axes[r + 1:-1], axes[:r]
        dims = (sizes[feature], math.prod(sizes[a] for a in middle),
                sizes[row], math.prod(sizes[a] for a in leading))
        if max(dims) >= 2**31 or 2 * math.prod(dims[:3]) >= 2**40:
            return None
        maps.append(dict(tensor=st.attr["tensor"], dims=dims, row=row, feature=feature,
                         middle=middle, leading=leading, rows=rows, width=width))
    depth = min(stage.pipeline, stage.extent // stage.tile)
    # SX is already 128-byte aligned. Reserve the maximum padding to a SW128 origin.
    scratch = TMA_ALIGNMENT - 128 + 2 * s["M"] * s["D"] + depth * s["stage_bytes"] + 8 * (depth + 1)
    return dict(s, tma_loads=tuple(maps), depth=depth, scratch=scratch)


def bind(selected, inputs, rotation_tile):
    lines = []
    if rotation_tile > 1:
        lines.append(f"if (p.rot % {rotation_tile}) return (int)cudaErrorInvalidValue;")
    for i, desc in enumerate(selected["tma_loads"]):
        dims = ", ".join(f"{n}ULL" for n in desc["dims"])
        src = inputs.index(desc["tensor"])
        lines.append(f"if (int rc = ak::make_online_map(&p.tma_online[{i}], p.in[{src}], {dims}, {desc['rows']})) return rc;")
    return " ".join(lines)


def emit_stage(em, selected, stage, outer, start, ind):
    flat = list(em.P.all_stmts())
    M, K, D, N, wgs = (selected[n] for n in ("M", "K", "D", "N", "wgs"))
    row, col, rd, rk = (selected[n] for n in ("row", "col", "rd", "rk"))
    mx, den, acc = (flat[selected[n]].out for n in ("max", "den", "acc"))
    seeded = {st.out.name for st in stage.pre}
    init = {f.name: f.init for f in stage.fields}
    g = flat[selected["max"]].attr.get("g", "exp")
    loopvar = f"q_{rk}"
    ctx = type(outer)(dict(outer.chunk, **{rk: K}), dict(outer.loopvar, **{rk: loopvar}))
    waits = dict(selected["waits"])
    q_load, k_load, v_load = selected["loads"]
    tma = selected.get("tma_loads")
    depth = selected["depth"]

    def fill(i, shared, a, b, width, n, ctx, j):
        wi = waits.get(i)
        if wi is not None:
            em.s_WAIT(flat[wi], ctx, j)
        st = flat[i]
        name = st.attr["tensor"]
        stride, terms = 1, []
        for axis in reversed(st.attr["axes"]):
            base = em.offset_var(axis, ctx)
            term = f"({base} + c_{axis})" if axis in (a, b) else base
            terms.append(f"({term}) * {stride}LL")
            stride *= em.sizes[axis]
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

        def flatten(axes):
            stride, terms = 1, []
            for a in reversed(axes):
                terms.append(f"{stride}LL * ({em.offset_var(a, ctx)})")
                stride *= em.sizes[a]
            return " + ".join(terms) or "0"

        coords = ", ".join((em.offset_var(desc["feature"], ctx), flatten(desc["middle"]),
                            em.offset_var(desc["row"], ctx), flatten(desc["leading"])))
        em.emit(f"ak::load_online_tile<{desc['rows']}, {desc['width']}>({dst}, &p.tma_online[{map_index}], {barrier}, {coords});", j)

    def position(it):
        offset = f"({it} + p.rot) % {stage.extent}" if rk in em.rotate else it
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

    def expressions(ids, target, seeds, j):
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
        em.emit("auto* bar = reinterpret_cast<uint64_t*>(storage + sizeof(Tile::Storage));", j)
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
    em.emit("auto prob = tpv.make_fragment_A(tpv.partition_A(id_qk));", b)
    em.emit(f"static_assert(decltype(size<0>(scores))::value == {K // 2} && decltype(size(scores))::value == {K // 2});", b)
    em.emit("static_assert(decltype(size<0>(prob))::value == 8 && decltype(size<1>(prob))::value == 1);", b)
    em.emit("static_assert(decltype(size(prob))::value == decltype(size(scores))::value);", b)
    em.emit("ak::gmma_tile<true>(qk, qa, kb, scores);", b)
    em.emit("float partial_max[2] = {-INFINITY, -INFINITY};", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int i = 0; i < size(scores); ++i) {", b)
    coords("cqk", rk, "i", b + 1)
    val = expressions(selected["scores"], selected["score"], {flat[selected["qk"]].out.name: "scores(i)"}, b + 1)
    em.emit(f"scores(i) = {val};", b + 1)
    em.emit("const int r = (i / 2) & 1; partial_max[r] = fmaxf(partial_max[r], scores(i));", b + 1)
    em.emit("}", b)
    em.emit("float alpha[2];", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int r = 0; r < 2; ++r) {", b)
    em.emit("float m = fmaxf(partial_max[r], __shfl_xor_sync(0xffffffff, partial_max[r], 1));", b + 1)
    em.emit("m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));", b + 1)
    em.emit("m = fmaxf(maximum[r], m);", b + 1)
    em.emit(f"alpha[r] = {scale_expr('maximum[r]', 'm', g)};", b + 1)
    em.emit("maximum[r] = m; total[r] *= alpha[r];", b + 1)
    em.emit("}", b)
    em.emit("float partial_sum[2] = {0.f, 0.f};", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int i = 0; i < size(scores); ++i) {", b)
    coords("cqk", rk, "i", b + 1)
    em.emit("const int r = (i / 2) & 1;", b + 1)
    val = expressions(selected["probs"], selected["prob"], {selected["score"]: "scores(i)", mx.name: "maximum[r]"}, b + 1)
    em.emit(f"const float p_i = {guard_expr(val, 'maximum[r]')};", b + 1)
    em.emit("partial_sum[r] += p_i;", b + 1)
    # BF16 RS groups each thread's score values by two adjacent groups of eight key columns per instruction.
    em.emit("prob(i) = Elem(p_i);", b + 1)
    em.emit("}", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int r = 0; r < 2; ++r) {", b)
    em.emit("float s = partial_sum[r] + __shfl_xor_sync(0xffffffff, partial_sum[r], 1);", b + 1)
    em.emit("total[r] += s + __shfl_xor_sync(0xffffffff, s, 2);", b + 1)
    em.emit("}", b)
    em.emit("#pragma unroll", b)
    em.emit("for (int i = 0; i < size(output); ++i) output(i) *= alpha[(i / 2) & 1];", b)
    em.emit("warpgroup_fence_operand(prob);", b)
    em.emit("ak::gmma_tile<false>(pv, prob, vb, output);", b)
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
    em.emit("if ((threadIdx.x & 3) == 0) {", j)
    em.emit("#pragma unroll", j + 1)
    em.emit("for (int r = 0; r < 2; ++r) {", j + 1)
    coords("cqk", None, "2 * r", j + 2)
    em.emit(f"{em.ref(mx)} = maximum[r]; {em.ref(den)} = total[r];", j + 2)
    em.emit("}", j + 1)
    em.emit("}", j)
    em.sync(j)
    em.emit("}", ind)
