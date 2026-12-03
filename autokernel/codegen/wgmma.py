"""T1 selection and the GEMM skeleton's producer/consumer loop inside a KProg stage."""
from __future__ import annotations

import math

from autokernel.codegen.mma_sync import emit_epilogue, match_contraction, match_epilogue
from autokernel.kernel.kir import SMEM_BYTES

EPI_N = 32  # the GEMM skeleton's BF16 store subtile width
ORDER_BYTES = 16
INDEXED_GROUP_LIMIT = 512  # ak_grouped.cuh: two shared int32 tables of this length
INDEXED_CFG_KEYS = ("BM", "BN", "BK", "STAGES", "a_mmajor", "b_kmajor", "mode", "indexed")
MODE_DW = 1  # packed rows are on the contraction axis in the launch ABI


def _pipeline_bytes(stage_bytes, depth):
    return math.ceil((stage_bytes + 16) * depth / 128) * 128


def match_indexed(program, index):
    """Select a T1 contraction with a runtime group range on its M or K axis."""
    axis, group = program.indexed.axis, program.indexed.group
    if (program.split or program.cluster_m != 1 or len(program.stages) != 1 or program.cta is None
            or program.cta.get("pattern") != "coop"
            or int(program.cta.get("consumer_wgs", 1)) != 2 or dict(program.grid).get(group) != 1
            or not 1 <= program.kg.axes[group] <= INDEXED_GROUP_LIMIT):
        return None
    stage = program.stages[0]
    if (stage.pre or stage.post or len(stage.fields) != 1 or stage.fields[0].init != 0.0
            or [st.op for st in stage.body] != ["LOAD", "LOAD", "MMA", "FOLD"]
            or len(program.epi) != 1 or program.epi[0].op != "STORE"):
        return None
    lhs, rhs, mma, fold = stage.body
    store = program.epi[0]
    if (mma.attr["k"] != stage.axis or set(mma.args) != {lhs.out, rhs.out}
            or any(st.attr.get("mover", "direct") != "direct" for st in (lhs, rhs))
            or fold.attr["kind"] != "sum" or fold.attr.get("norm") or fold.args != (mma.out,)
            or store.args != (fold.out,) or len(store.args[0].axes) != 3 or store.args[0].axes[0] != group):
        return None
    _, m, n = store.args[0].axes
    if m not in lhs.out.axes:
        lhs, rhs = rhs, lhs
    k = stage.axis
    if set(lhs.out.axes) != {group, m, k} or set(rhs.out.axes) != {group, n, k}:
        return None
    along_k = k == axis
    b_kmajor = tuple(rhs.attr["axes"]) == (group, n, k)
    if along_k:
        if (tuple(lhs.attr["axes"]) != (k, m) or tuple(rhs.attr["axes"]) != (k, n)
                or tuple(store.attr["storage"]) != (group, m, n) or store.attr["mover"] != "direct"):
            return None
    elif (m != axis or tuple(lhs.attr["axes"]) != (m, k) or store.attr["mover"] != "indexed"
          or tuple(store.attr["storage"]) != (m, n)
          or tuple(rhs.attr["axes"]) not in ((group, k, n), (group, n, k))):
        return None
    A, B, out = (st.attr["tensor"] for st in (lhs, rhs, store))
    if (program.kg.inputs[A].dtype != "bf16" or program.kg.inputs[B].dtype != "bf16"
            or program.kg.dtypes.get(out) != "bf16"):
        return None
    BM, BN, BK = program.ext[m], program.ext[n], stage.tile
    depth = stage.pipeline
    if BM not in (128, 256) or BN not in (64, 128, 256) or BK not in (32, 64, 128) or depth < 2:
        return None
    stage_bytes = 2 * (BM + BN) * BK
    while depth > 2 and _pipeline_bytes(stage_bytes, depth) + 8 * INDEXED_GROUP_LIMIT > SMEM_BYTES:
        depth -= 1                 # the plan's pipeline is the deepest ring: the deepest one that fits
    outer, cols = (program.kg.axes[a] for a in (m if along_k else k, n))
    if min(outer, cols) < 1 or max(outer, cols) >= 2**31 or outer % 8 or cols % 8:
        return None
    scratch = _pipeline_bytes(stage_bytes, depth)
    if scratch + 8 * INDEXED_GROUP_LIMIT > SMEM_BYTES:
        return None
    start = index[id(stage.body[0])]
    store_i = index[id(store)]
    # A 40-register producer and two 232-register consumers share one CTA budget.
    return dict(tile="T1", indexed=True, start=start, end=store_i,
                depth=depth, regs=168, stage_bytes=stage_bytes, scratch=scratch,
                loads=(dict(load=index[id(lhs)], rows=BM, cols=BK), dict(load=index[id(rhs)], rows=BN, cols=BK)),
                dots=(dict(M=BM, N=BN, ma=(m,), na=(n,), mma=index[id(mma)], fold=index[id(fold)]),),
                batch=(), epilogue=(store_i, store_i + 1), epi_values=(fold.out.name,),
                A=A, B=B, out=out, m=m, n=n, k=k, along_k=along_k, b_kmajor=b_kmajor, BM=BM, BN=BN, BK=BK)


def match(program, flat, shapes, uses, index, cap=8):
    if (len(program.stages) != 1 or program.cta is None
            or any(st.op in ("MMA", "LOOP") for st in program.stages[0].post + program.epi)):
        return None
    pattern = program.cta.get("pattern", "coop")
    wgs = int(program.cta.get("consumer_wgs", 1))
    if pattern not in ("coop", "pingpong") or wgs not in (1, 2):
        return None
    stage = program.stages[0]
    pingpong = pattern == "pingpong"
    if pingpong:
        if wgs != 2 or not program.persistent or program.split or program.cluster_m != 1 or stage.pre:
            return None
        wgs = 1  # two consumer groups, but only one group's fragment per work tile
    selected = match_contraction(stage, program, shapes, uses, index, staged=True, cap=cap)
    if selected is None or selected["batch"] or len(selected["dots"]) not in (1, 2):
        return None
    dots = selected["dots"]
    dot = dots[0]
    M, N, K = dot["M"], dot["N"] * len(dots), stage.tile
    # Each consumer owns a 64-row atom. Producer and consumers share the register budget at the stage boundary.
    regs = math.ceil(M * N / (128 * wgs)) + 40
    if M % (64 * wgs) or N < 64 or N > 256 or N % 64 or K not in (32, 64, 128) or regs > 168:
        return None
    mma = flat[dot["mma"]]
    by_name = {flat[l["load"]].out.name: flat[l["load"]] for l in selected["loads"]}
    # The packed descriptor can start at a sliced slab. An inner slice would change its physical pitch.
    if any(st.attr.get("part") is not None and
           (st.attr["part"] != st.attr["axes"][0] or st.attr.get("mover", "direct") == "peer")
           for st in by_name.values()):
        return None
    a, b = [by_name[v.name] for v in mma.args]
    a_mmajor = tuple(a.attr["axes"]) == (stage.axis,) + dot["ma"]
    if not a_mmajor and tuple(a.attr["axes"]) != dot["ma"] + (stage.axis,):
        return None
    b_kmajor = tuple(b.attr["axes"]) == dot["na"] + (stage.axis,)
    if not b_kmajor and tuple(b.attr["axes"]) != (stage.axis,) + dot["na"]:
        return None
    if len(dots) == 2:
        other = dots[1]
        a2, b2 = flat[other["mma"]].args
        load2 = by_name[b2.name]
        if (a2 != mma.args[0] or b2 == mma.args[1] or b_kmajor or N % 128
                or any(dot[k] != other[k] for k in ("ma", "na", "M", "N"))
                or tuple(load2.attr["axes"]) != tuple(b.attr["axes"])):
            return None
        selected["B2"] = load2.attr["tensor"]
    if program.cluster_m > 1:
        cluster_axis = next((a for a in reversed(dot["ma"]) if a in dict(program.grid)), None)
        if (len(dots) != 1 or cluster_axis is None
                or (program.kg.axes[cluster_axis] // program.ext[cluster_axis]) % program.cluster_m):
            return None
        selected.update(cluster_m=program.cluster_m, cluster_axis=cluster_axis)
        for load in selected["loads"]:
            if flat[load["load"]] is b:
                load["multicast"] = program.cluster_m
    # A flattened named-axis tile must be one contiguous block of rows/columns for a single TMA tile.
    for value, axes in zip(mma.args, (dot["ma"], dot["na"])):
        partial = False
        for axis in reversed(axes):
            extent = shapes[value.name][axis]
            if partial and extent != 1:
                return None
            partial |= extent != program.kg.axes[axis]
    full_m = math.prod(program.kg.axes[x] for x in dot["ma"])
    full_n = math.prod(program.kg.axes[x] for x in dot["na"])
    full_k = program.kg.axes[stage.axis]
    if min(full_m, full_n, full_k) < 1 or max(full_m, full_n, full_k) >= 2**31:
        return None
    if (full_m if a_mmajor else full_k) % 8 or (full_k if b_kmajor else full_n) % 8:
        return None
    stage_bytes = 2 * (M + N) * K
    selected.update(tile="T1", wgs=wgs, regs=regs, stage_bytes=stage_bytes,
                    scratch=_pipeline_bytes(stage_bytes, selected["depth"]),
                    b_kmajor=b_kmajor, A=a.attr["tensor"], B=b.attr["tensor"],
                    full_m=full_m, full_n=full_n, full_k=full_k)
    if a_mmajor:
        selected["a_mmajor"] = True
    if a.attr.get("mover", "direct") == "peer":
        if a.attr["tensor"] == b.attr["tensor"]:
            return None
        selected["peer_a"] = dict(row=dot["ma"][0], rows_per_index=math.prod(program.kg.axes[x] for x in dot["ma"][1:]))
    if not stage.pre:
        selected = match_epilogue(stage, program, selected, index, 168)
    # the whole kernel is the T1 stage and its fused epilogue: the CTA's units can run inside one pipeline
    whole = ("epilogue" in selected
             and all(flat[load["load"]].attr.get("mover", "direct") in ("direct", "staged") for load in selected["loads"])
             and all(st.op != "STORE" or st.attr.get("mover", "direct") in ("direct", "progress", "push")
                     for st in stage.post + program.epi))
    if pingpong:
        if not whole:
            return None
        selected.update(pingpong=True, order_offset=selected["scratch"], scratch=selected["scratch"] + ORDER_BYTES)
    elif whole and program.persistent and not program.split and program.cluster_m == 1 and not stage.pre:
        # a persistent cooperative kernel walks its units inside one pipeline (the producer runs ahead into the next
        # unit while the consumers store the last one), as the hand-written GEMM's persistent schedule does
        selected["units"] = True
    if "epilogue" in selected:
        selected["epi_values"] += tuple(flat[d["fold"]].out.name for d in dots)
    return selected


def with_tma_store(selected, program, flat):
    if selected is None or "epilogue" not in selected or "B2" in selected:
        return None
    stores = [(i, flat[i]) for i in range(*selected["epilogue"]) if flat[i].op == "STORE"]
    if len(stores) != 1:
        return None
    i, st = stores[0]
    d = selected["dots"][0]
    if (st.attr["mover"] not in ("direct", "progress") or program.kg.dtypes.get(st.attr["tensor"], "bf16") != "bf16"
            or tuple(st.attr["storage"]) != d["ma"] + d["na"] or d["M"] > 256 or d["N"] % EPI_N):
        return None
    offset = math.ceil(selected["scratch"] / 128) * 128
    banks = 4 if selected.get("pingpong") else 2
    return dict(selected, tma_store=i, output=st.attr["tensor"], epi_offset=offset,
                scratch=offset + banks * d["M"] * EPI_N * 2)


def _paired_stores(em, selected, tail, ctx, d):
    """[(STORE, its global index)] when every store of the register epilogue writes bf16 directly with the fragment's
    innermost N axis innermost in storage (two neighbouring accumulator columns are two neighbouring elements)"""
    stores = [st for st in tail if st.op == "STORE"]
    inner = d["na"][-1] if d["na"] else None
    if not stores or inner is None or any(st.op not in ("STORE", "EW", "CONST", "SIGNAL") for st in tail):
        return []
    out = []
    for st in stores:
        sto = st.attr["storage"]
        if (st.attr["mover"] != "direct" or em.kg.dtypes.get(st.attr["tensor"], "bf16") != "bf16" or sto[-1] != inner
                or em.shape[st.args[0].name].get(inner, 1) % 2 or set(sto) != set(st.attr["axes"])):
            return []
        gst, acc = {}, 1
        for a in reversed(sto):
            gst[a] = acc
            acc *= em.sizes[a]
        out.append((st, " + ".join(f"(long long)({em.offset_var(a, ctx)} + c_{a}) * {gst[a]}LL" for a in st.attr["axes"])))
    return out


def map_count(selected):
    return 0 if selected is None else 2 + ("B2" in selected) + ("tma_store" in selected)


def declarations(selected):
    M = selected["dots"][0]["M"]
    N = sum(d["N"] for d in selected["dots"])
    K = selected["stage_bytes"] // (2 * (M + N))
    major = "true" if selected["b_kmajor"] else "false"
    dual = "true" if "B2" in selected else "false"
    a_layout = ", true" if selected.get("a_mmajor") else ""
    if selected["wgs"] == 1:
        a_layout = f", {'true' if a_layout else 'false'}, 1"
    return f"using AkT1 = ak::TmaCfg<{M}, {N}, {K}, {selected['depth']}, {major}, {dual}, {selected.get('cluster_m', 1)}{a_layout}>;"


def bind(selected, em):
    flat = list(em.P.all_stmts())
    by_name = {flat[load["load"]].out.name: flat[load["load"]] for load in selected["loads"]}

    def pointer(value):
        attr = by_name[value.name].attr
        base = f"p.in[{em.inputs.index(attr['tensor'])}]"
        offset = attr.get("offset", 0)
        if attr.get("part") is not None and offset:
            inner = math.prod(em.sizes[a] for a in attr["storage"][1:])
            return f"(static_cast<const cutlass::bfloat16_t*>({base}) + {offset * inner}LL)"
        return base

    checks = ""
    dots = selected["dots"]
    a, b = flat[dots[0]["mma"]].args
    b2 = f", {pointer(flat[dots[1]['mma']].args[1])}" if len(dots) == 2 else ""
    M, N, K = (selected[f"full_{a}"] for a in "mnk")
    ai = em.inputs.index(selected["A"])
    m = str(M)
    if "peer_a" in selected:
        rows_per_index = selected["peer_a"]["rows_per_index"]
        checks = (f"const AkSrc& peer_a = p.src[{ai}]; "
                      f"if (!p.in[{ai}] || !peer_a.peer || peer_a.blk < 1 || peer_a.n < 1 || "
                      f"{M}LL / {rows_per_index} != peer_a.blk * peer_a.n) return (int)cudaErrorInvalidValue; ")
        m = f"(int)(peer_a.blk * {rows_per_index})"
    bind = checks + f"int rc = AkT1::make_params(p.tma, {pointer(a)}, {pointer(b)}, {m}, {N}, {K}{b2}); if (rc) return rc;"
    if "tma_store" in selected:
        out = em.outputs.index(selected["output"])
        bind += (f" rc = ak::make_tmap_2d(&p.tma_out, p.out[{out}], {M}, {N}, {2 * N}ULL, "
                 f"{selected['dots'][0]['M']}, {EPI_N}, 0); if (rc) return rc;")
    return bind


def emit_order(em, address, group, ind):
    em.emit("using Order = cutlass::OrderedSequenceBarrier<1, 2>;", ind)
    em.emit(f"static_assert(sizeof(Order::SharedStorage) == {ORDER_BYTES});", ind)
    em.emit(f"auto& order_storage = *reinterpret_cast<Order::SharedStorage*>({address});", ind)
    em.emit(f"Order order(order_storage, {{{group}, 128u}});", ind)


def emit_stage(em, selected, stage, ctx, start, ind, coordinates=()):
    flat = list(em.P.all_stmts())
    dots = selected["dots"]
    d = dots[0]
    fields = [flat[dot["fold"]].out for dot in dots]
    dual = len(fields) == 2
    tail = flat[slice(*selected["epilogue"])] if "epilogue" in selected else ()
    signals = [st for st in tail if st.op == "SIGNAL"]
    waits = [flat[i] for i in selected.get("waits", ())]
    loop_waits = [st for st in waits if st.attr["axis"] == stage.axis]
    tile_waits = [st for st in waits if st.attr["axis"] != stage.axis]

    def await_inputs(events, context, j):
        if not events:
            return
        em.emit("if (threadIdx.x == 0) {", j)
        for wait in events:
            em.wait_copy(wait, context, j + 1)
        em.emit("}", j)
        em.emit("__syncwarp();", j)
        em.emit("ak::fence_proxy_async_global();", j)

    def origin(axes):
        stride, terms = 1, []
        for a in reversed(axes):
            terms.append(f"({em.offset_var(a, ctx)}) * {stride}LL")
            stride *= em.sizes[a]
        return " + ".join(terms) or "0LL"

    def tile_origin(j):
        for line in coordinates:
            em.emit(line.strip(), j)
        em.emit(f"const int pm = ({origin(d['ma'])}) / {d['M']}, pn = ({origin(d['na'])}) / {d['N']};", j)

    count = stage.extent // stage.tile
    consumers = 128 * selected["wgs"]
    pingpong = selected.get("pingpong", False)
    units = pingpong or selected.get("units", False)        # the unit loops are inside the stage
    clustered = selected.get("cluster_m", 1) > 1
    peer_a = selected.get("peer_a")
    em.emit("{", ind)
    j = ind + 1
    em.emit("using namespace cute; using C = AkT1; using Mainloop = C::Mainloop; using Pipeline = C::Pipeline;", j)
    em.emit("auto& ss = *reinterpret_cast<C::SharedStorage*>(SX);", j)
    em.emit("const int wg = threadIdx.x / 128;", j)
    maps = ("a", "b", "b2") if dual else ("a", "b")
    prefetch = " ".join(f"ak::prefetch_tmap(&p.tma.{m});" for m in maps if m != "a" or peer_a is None)
    tma_store = "tma_store" in selected
    if tma_store:
        prefetch += " ak::prefetch_tmap(&p.tma_out);"
    paired = _paired_stores(em, selected, tail, ctx, d) if not tma_store else []
    em.emit(f"if (threadIdx.x == 0) {{ {prefetch} }}", j)
    em.emit("Pipeline::Params pp; pp.role = wg == 0 ? Pipeline::ThreadCategory::Producer : Pipeline::ThreadCategory::Consumer;", j)
    tx_bytes = selected["stage_bytes"] - (2 * d["M"] * stage.tile if peer_a else 0)
    em.emit(f"pp.is_leader = threadIdx.x % 128 == 0; pp.num_consumers = {consumers}; pp.transaction_bytes = {tx_bytes};", j)
    em.emit("Pipeline pipeline(ss.pipeline, pp, C::ClusterShape{});", j)
    if pingpong:
        emit_order(em, f"SX + {selected['order_offset']}", "wg == 0 ? 0u : unsigned(wg - 1)", j)
    if clustered:
        em.emit("cute::cluster_sync();", j)
    else:
        em.sync(j)
    em.emit("Mainloop mainloop;", j)
    em.emit(f"auto problem = make_shape({selected['full_m']}, {selected['full_n']}, {selected['full_k']}, 1);", j)
    if not units:
        tile_origin(j)
    em.emit("if (wg == 0) {", j)
    em.emit("if (threadIdx.x < 32) {", j + 1)
    if not units:
        await_inputs(tile_waits, ctx, j + 2)
    em.emit("auto in = mainloop.load_init(problem, p.tma);", j + 2)
    em.emit("auto k_shape = shape<3>(get<0>(in));", j + 2)
    em.emit("auto state = cutlass::make_producer_start_state<Pipeline>();", j + 2)
    rank = "cute::block_rank_in_cluster()" if clustered else "0"
    if peer_a:
        ai = em.inputs.index(selected["A"])
        em.emit(f"const auto& sr = p.src[{ai}];", j + 2)
        em.emit(f"ak::PeerRows rows{{sr.peer, sr.blk * {peer_a['rows_per_index']}, {selected['full_k']}}};", j + 2)

    def prefetch(k, tiles, j):
        load = "load<true>" if peer_a else "load"
        extra = f", {rank}, rows, {k}" if peer_a else f", {rank}" if clustered else ""
        em.emit(f"auto k_iter = cute::make_coord_iterator(idx2crd((int)({k} / {stage.tile}), k_shape), k_shape);", j)
        em.emit(f"mainloop.{load}(p.tma, pipeline, state, in, make_coord(pm, pn, _, 0), k_iter, {tiles}, ss.tensors{extra});", j)
        em.emit(f"state.advance({tiles});", j)

    producer = j + 2
    if units:
        em.emit(f"for (int u_arg = blockIdx.x; u_arg < {em.grid_units}; u_arg += gridDim.x) {{", producer)
        producer += 1
        tile_origin(producer)
        await_inputs(tile_waits, ctx, producer)
    if loop_waits or stage.axis in em.rotate:
        em.emit(f"for (int tile = 0; tile < {count}; ++tile) {{", producer)
        kpos = f"tile * {stage.tile}LL"
        if stage.axis in em.rotate:
            kpos = f"({kpos} + {em.rotation(stage.axis, stage.tile)}) % {stage.extent}"
        em.emit(f"const long long kb = {start} + {kpos};", producer + 1)
        kctx = type(ctx)(dict(ctx.chunk, **{stage.axis: stage.tile}), dict(ctx.loopvar, **{stage.axis: "kb"}))
        await_inputs(loop_waits, kctx, producer + 1)
        prefetch("kb", 1, producer + 1)
        em.emit("}", producer)
    else:
        prefetch(start, count, producer)
    if units:
        em.emit("}", producer - 1)
    em.emit("if (threadIdx.x == 0) pipeline.producer_tail(state);" if peer_a else "mainloop.load_tail(pipeline, state);", j + 2)
    em.emit("}", j + 1)
    em.emit("} else {", j)
    body = j + 1
    lane = "threadIdx.x % 128" if pingpong else "threadIdx.x - 128"
    em.emit(f"const int mma_tid = {lane}; C::TiledMma tiled_mma; C::State state;", body)
    em.emit("auto thread = tiled_mma.get_thread_slice(mma_tid);", j + 1)
    em.emit("auto coords = thread.partition_C(make_identity_tensor(take<0, 2>(C::TileShape{})));", j + 1)
    if pingpong:
        em.emit(f"state.advance((wg - 1) * {count});", body)
        em.emit(f"for (int u_arg = blockIdx.x + (wg - 1) * gridDim.x; u_arg < {em.grid_units}; u_arg += 2 * gridDim.x) {{", body)
        body += 1
        tile_origin(body)
        em.emit("order.wait();", body)
    elif units:
        em.emit(f"for (int u_arg = blockIdx.x; u_arg < {em.grid_units}; u_arg += gridDim.x) {{", body)
        body += 1
        tile_origin(body)
    em.emit("auto acc = partition_fragment_C(tiled_mma, take<0, 2>(C::TileShape{}));", body)
    em.emit(f"mainloop.mma(pipeline, state, acc, {count}, mma_tid, ss.tensors, p.tma);", body)
    em.emit(f"mainloop.mma_tail(pipeline, state, {count});", body)
    if pingpong:
        em.emit(f"state.advance(2 * {count});", body)
        em.emit("order.arrive();", body)
    elif units:
        em.emit(f"state.advance({count});", body)
    if dual:
        em.emit("constexpr int V0 = size<0>(decltype(acc){}), Half = V0 / 2;", body)
        em.emit(f"static_assert(V0 == {d['N']});", body)
    epi_barrier = "wg + 1" if pingpong else "2"
    epi_sync = f"cutlass::arch::NamedBarrier::sync({consumers}, {epi_barrier});"
    if tma_store:
        em.emit(f"static_assert(size<0>(decltype(acc){{}}) == {4 * (d['N'] // 8)});", body)
        em.emit("CUTLASS_PRAGMA_UNROLL", body)
        em.emit(f"for (int col = 0; col < {d['N']}; col += {EPI_N}) {{", body)
        body += 1
        em.emit("if (mma_tid == 0) ak::tma_store_wait_read<1>();", body)
        em.emit(epi_sync, body)
        first_bank = "2 * (wg - 1) + " if pingpong else ""
        em.emit(f"auto* sb = reinterpret_cast<__nv_bfloat16*>(SX + {selected['epi_offset']}) + "
                f"({first_bank}((col / {EPI_N}) & 1)) * {d['M'] * EPI_N};", body)
        em.emit("CUTLASS_PRAGMA_UNROLL", body)
        em.emit(f"for (int i = 0; i < size(acc) * {EPI_N} / {d['N']}; ++i) {{", body)
        em.emit(f"const int v = (i / {EPI_N // 2}) * size<0>(decltype(acc){{}}) + i % {EPI_N // 2} + col / 2;", body + 1)
    else:
        em.emit("CUTLASS_PRAGMA_UNROLL", body)
        bound = "size(acc) / 2" if dual else "size(acc)"
        em.emit(f"for (int i = 0; i < {bound}; i += {2 if paired else 1}) {{", body)
    if paired:
        # a GMMA accumulator fragment holds two neighbouring columns of one row at (2j, 2j + 1): both elements run the
        # epilogue, then each output is written as one bf16x2 when the two land side by side (always, for this layout)
        for k, _ in enumerate(paired):
            em.emit(f"__nv_bfloat16 pr_{k}[2]; long long gi_{k}[2];", body + 1)
        em.emit("CUTLASS_PRAGMA_UNROLL", body + 1)
        em.emit("for (int h = 0; h < 2; ++h) {", body + 1)
        body += 1
        em.emit("const int i_ = i + h;", body + 1)
        if dual:
            em.emit("const int v = (i_ / Half) * V0 + i_ % Half;", body + 1)
    elif dual:
        em.emit("const int v = (i / Half) * V0 + i % Half;", body + 1)
    idx = "v" if dual or tma_store else "i_" if paired else "i"
    if tma_store:
        em.emit("const int mr = get<0>(coords(v)), nc = get<1>(coords(v));", body + 1)
    for axes, dim in ((d["ma"], 0), (d["na"], 1)):
        stride = 1
        for axis in reversed(axes):
            extent = em.shape[fields[0].name][axis]
            em.emit(f"const int c_{axis} = get<{dim}>(coords({idx})) / {stride} % {extent};", body + 1)
            stride *= extent
    accumulators = ("acc(v)", "acc(v + Half)") if dual else (f"acc({idx})",)

    def stage_store(st, _ctx):
        value = em.ref(st.args[0])
        return lambda k: em.emit(f"sb[mr * {EPI_N} + nc - col] = __float2bfloat16({value});", k)

    def pair_store(st, _ctx):
        k = next(n for n, (x, _) in enumerate(paired) if x is st)
        value = em.ref(st.args[0])
        return lambda j: em.emit(f"pr_{k}[h] = __float2bfloat16({value}); gi_{k}[h] = {paired[k][1]};", j)

    if tail:
        init = {f.name: f.init for f in stage.fields}
        refs = {f.name: f"({em.lit(init[f.name])} + {a})" for f, a in zip(fields, accumulators)}
        emit_epilogue(em, tail, ctx, refs, body + 1, stage_store if tma_store else pair_store if paired else None)
    else:
        for f, a in zip(fields, accumulators):
            em.emit(f"{em.ref(f)} += {a};", body + 1)
    if paired:
        em.emit("}", body)
        body -= 1
        for k, (st, _) in enumerate(paired):
            out = f"((__nv_bfloat16*)p.out[{em.outputs.index(st.attr['tensor'])}])"
            em.emit(f"if (gi_{k}[1] == gi_{k}[0] + 1 && !(gi_{k}[0] & 1)) "
                    f"*reinterpret_cast<__nv_bfloat162*>({out} + gi_{k}[0]) = __halves2bfloat162(pr_{k}[0], pr_{k}[1]);",
                    body + 1)
            em.emit(f"else {{ {out}[gi_{k}[0]] = pr_{k}[0]; {out}[gi_{k}[1]] = pr_{k}[1]; }}", body + 1)
    em.emit("}", body)
    if tma_store:
        em.emit("ak::fence_proxy_async_smem();", body)
        em.emit(epi_sync, body)
        em.emit("if (mma_tid == 0) {", body)
        em.emit(f"ak::tma_store_2d(&p.tma_out, sb, pn * {d['N']} + col, pm * {d['M']});", body + 1)
        em.emit("ak::tma_store_commit();", body + 1)
        em.emit("}", body)
        body -= 1
        em.emit("}", body)
        em.emit("if (mma_tid == 0) ak::tma_store_wait_all();", body)
    if units:
        for st in signals:
            em.s_SIGNAL(st, ctx, body, barrier=epi_sync, leader="mma_tid == 0")
        em.emit("}", body - 1)
    em.emit("}", j)
    if clustered:
        em.emit("cute::cluster_sync();", j)
        em.emit("if (threadIdx.x == 0) C::invalidate(ss.pipeline);", j)
    em.sync(j)
    em.emit("}", ind)
    if not units:
        for st in signals:
            em.s_SIGNAL(st, ctx, ind)


def emit_indexed(along_k):
    """Persistent T1 with the indexed bounds and store selected from KProg."""
    if along_k:
        destination = """
      const int row = tile.m * BM + get<0>(coords(i));
      if (row >= p.M || col >= p.N) continue;
      auto* dst = p.out + (long long)tile.group * p.bstride + (long long)row * p.ldo + col;"""
    else:
        destination = """
      const int sorted = tile.m * BM + get<0>(coords(i));
      if (sorted >= tile.row_end || col >= p.N) continue;
      const int row = p.inv[sorted];
      auto* dst = p.out + (long long)row * p.ldo + col;"""
    ragged_k = "true" if along_k else "false"
    batch = "0" if along_k else "tile.group"
    return f"""
template <class C, class Epi>
__global__ void __launch_bounds__(384, 1) ak_indexed_t1(const __grid_constant__ akg::GParams<C, Epi> p) {{
  using namespace cute;
  using Pipeline = typename C::Pipeline;
  using Mainloop = typename C::Mainloop;
  using Shape = typename C::TileShape;
  constexpr int BM = get<0>(Shape{{}}), BN = get<1>(Shape{{}}), BK = get<2>(Shape{{}});
  extern __shared__ __align__(128) unsigned char raw[];
  auto& ss = *reinterpret_cast<typename C::SharedStorage*>(raw);
  __shared__ int ends[akg::GMAX], counts[akg::GMAX];
  for (int g = threadIdx.x; g < p.G; g += blockDim.x) {{
    ends[g] = p.ends[g];
    counts[g] = p.cnt[g];
  }}
  if (threadIdx.x == 0) Mainloop::prefetch_tma_descriptors(p.ml);
  const int wg = cutlass::canonical_warp_group_idx();
  typename Pipeline::Params pp;
  pp.role = wg == 0 ? Pipeline::ThreadCategory::Producer : Pipeline::ThreadCategory::Consumer;
  pp.is_leader = threadIdx.x % 128 == 0;
  pp.num_consumers = 256;
  pp.transaction_bytes = p.ml.tma_transaction_bytes;
  Pipeline pipeline(ss.pipeline, pp, typename C::ClusterShape{{}});
  __syncthreads();
  const ak::IndexedRows<BM, BK, {ragged_k}> rows{{ends, counts, p.G,
      (p.M + BM - 1) / BM, (p.N + BN - 1) / BN, p.K}};
  Mainloop mainloop;
  if (wg == 0) {{
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (threadIdx.x < 32) {{
      auto in = mainloop.load_init(make_shape(p.M, p.N, p.K, p.L), p.ml);
      auto state = cutlass::make_producer_start_state<Pipeline>();
      auto k_shape = shape<3>(get<0>(in));
      for (int u = blockIdx.x; u < rows.units(); u += gridDim.x) {{
        const auto tile = rows.at(u);
        if (!tile.valid || !tile.count) continue;
        auto k_iter = cute::make_coord_iterator(idx2crd(tile.k0, k_shape), k_shape);
        mainloop.load(p.ml, pipeline, state, in, make_coord(tile.m, tile.n, _, {batch}), k_iter,
                      tile.count, threadIdx.x, 0, ss.tensors);
        state.advance(tile.count);
      }}
      mainloop.load_tail(pipeline, state);
    }}
  }} else {{
    cutlass::arch::warpgroup_reg_alloc<232>();
    const int tid = threadIdx.x - 128;
    using Consumer = typename C::Base;
    Consumer consumer;
    typename C::TiledMma mma;
    typename C::PipeState state;
    auto thread = mma.get_thread_slice(tid);
    auto identity = make_identity_tensor(take<0, 2>(Shape{{}}));
    auto coords = thread.partition_C(identity);
    for (int u = blockIdx.x; u < rows.units(); u += gridDim.x) {{
      const auto tile = rows.at(u);
      if (!tile.valid) continue;
      auto acc = partition_fragment_C(mma, take<0, 2>(Shape{{}}));
      if (tile.count) {{
        consumer.mma(pipeline, state, acc, tile.count, tid, ss.tensors, typename Consumer::Params{{}});
        consumer.mma_tail(pipeline, state, tile.count);
        state.advance(tile.count);
      }} else {{
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(acc); ++i) acc(i) = 0.f;
      }}
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(acc); i += 2) {{
        const int col = tile.n * BN + get<1>(coords(i));
{destination}
        float x, y;
        p.epi.pair(acc(i), acc(i + 1), row, col, x, y);
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(x, y);
      }}
    }}
  }}
}}
"""


def epi_struct(expr="a", fields=()):
    """scalar functor + a pair version for two adjacent columns (c, c+1) whose row-col tensors are read as one
    bf16x2 / float2 load"""
    decl = "".join(f"  const {ct}* t{i}; long long ld{i};\n" for i, (_, ct, _) in enumerate(fields))
    pre, e0, e1 = [], expr, expr
    for i, (_, ct, kind) in enumerate(fields):
        if kind != "rc":
            continue
        idx = f"(long long)r * ld{i} + c"
        if ct == "float":
            pre.append(f"const float2 q{i} = *reinterpret_cast<const float2*>(t{i} + {idx});")
            l0, l1 = f"q{i}.x", f"q{i}.y"
            src = f"t{i}[{idx}]"
        else:
            pre.append(f"const float2 q{i} = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(t{i} + {idx}));")
            l0, l1 = f"q{i}.x", f"q{i}.y"
            src = f"__bfloat162float(t{i}[{idx}])"
        e0 = e0.replace(src, l0)
        e1 = e1.replace(src, l1)
    e1 = e1.replace("[r]", "[r]")
    # in the second lane, column-indexed loads move to c + 1 and the accumulator is a1
    e1 = _second_lane(e1, fields)
    pair = ("  __device__ __forceinline__ void pair(float a0, float a1, int r, int c, float& o0, float& o1) const {\n"
            "    (void)r; (void)c;\n" + "".join(f"    {x}\n" for x in pre) +
            "    { const float a = a0; o0 = " + e0 + "; }\n"
            "    { const float a = a1; o1 = " + e1 + "; }\n  }\n")
    return ("struct Epi {\n" + decl +
            "  __device__ __forceinline__ float operator()(float a, int r, int c) const { (void)r; (void)c; return " + expr + "; }\n" +
            pair + "};\n")


def _second_lane(e, fields):
    """column-indexed (non row-col) loads of lane 1 read column c + 1"""
    for i, (_, ct, kind) in enumerate(fields):
        if kind == "col":
            e = e.replace(f"t{i}[c]", f"t{i}[c + 1]")
    return e


def indexed_source(sp):
    """Emit the packed-row launch entry for an indexed T1 program."""
    import hashlib


    uniq = "akgrp_" + hashlib.sha1(repr(sorted((k, str(v)) for k, v in sp.items() if k in
                                                (*INDEXED_CFG_KEYS, "expr", "fields"))).encode()).hexdigest()[:10]
    fields = [tuple(f) for f in sp.get("fields", [])]
    setf = "".join(f"  e.t{i} = reinterpret_cast<const {ct}*>(eptr[{i}]); e.ld{i} = eld[{i}];\n" for i, (_, ct, _) in enumerate(fields))
    b = lambda v: "true" if v else "false"  # noqa: E731
    body = emit_indexed(sp["mode"] == MODE_DW) if sp.get("indexed") else ""
    kernel = ", ak_indexed_t1<C, Epi>" if body else ""
    gdef = "#define AK_GROUPED_GATHER_RT\n"
    gfun = ("""__attribute__((visibility("default"))) int ak_gather_rows(unsigned long long X, long long ldx, unsigned long long src,
    unsigned long long out, long long rows, int K, int sms, unsigned long long stream) {
  return akg::gather_rows(reinterpret_cast<const void*>(X), ldx, reinterpret_cast<const long long*>(src), reinterpret_cast<void*>(out),
                          rows, K, sms, reinterpret_cast<cudaStream_t>(stream));
}
""")
    return f"""// generated by autokernel/codegen/wgmma.py
{gdef}#include "ak_grouped.cuh"
namespace {uniq} {{
{epi_struct(sp.get("expr", "a"), fields)}
using C = akg::GCfg<{sp["BM"]}, {sp["BN"]}, {sp["BK"]}, {sp["STAGES"]}, {b(sp["a_mmajor"])}, {b(sp["b_kmajor"])}>;
constexpr int MODE = {sp["mode"]};
{body}
}}
using namespace {uniq};
extern "C" {{
__attribute__((visibility("default"))) int ak_set_device(int d) {{ return (int)cudaSetDevice(d); }}
__attribute__((visibility("default"))) int ak_smem() {{ return C::kSmem; }}
__attribute__((visibility("default"))) int ak_grouped_launch(unsigned long long A, unsigned long long B, unsigned long long out, int M, int N,
    int K, int L, int G, unsigned long long ends, unsigned long long cnt, unsigned long long inv, long long ldo, long long bstride,
    const unsigned long long* eptr, const long long* eld, int grid, unsigned long long stream) {{
  if (G > akg::GMAX) return -2;
  Epi e{{}};
  (void)eptr; (void)eld;
{setf}  auto p = akg::make_gparams<C, Epi>(reinterpret_cast<const void*>(A), reinterpret_cast<const void*>(B), M, N, K, L,
                                     reinterpret_cast<void*>(out), ldo, e);
  p.G = G;
  p.ends = reinterpret_cast<const int*>(ends);
  p.cnt = reinterpret_cast<const int*>(cnt);
  p.inv = reinterpret_cast<const int*>(inv);
  p.bstride = bstride;
  return akg::launch_grouped<C, Epi, MODE{kernel}>(p, grid, reinterpret_cast<cudaStream_t>(stream));
}}
{gfun}}}
"""
