"""T1 selection and the GEMM skeleton's producer/consumer loop inside a KProg stage."""
from __future__ import annotations

import math

from autokernel.codegen.mma_sync import emit_epilogue, match_contraction, match_epilogue


def match(program, flat, shapes, uses, index):
    if (len(program.stages) != 1 or program.cta is None or program.cta.get("pattern", "coop") != "coop"
            or int(program.cta.get("consumer_wgs", 1)) != 2
            or any(st.op in ("MMA", "LOOP") for st in program.stages[0].post + program.epi)):
        return None
    stage = program.stages[0]
    selected = match_contraction(stage, program, shapes, uses, index, staged=True)
    if selected is None or selected["batch"] or len(selected["dots"]) not in (1, 2):
        return None
    # One wait per CTA input tile suffices when the event's storage row is invariant across the K loop.
    if any(flat[i].attr["axis"] == stage.axis for i in selected.get("waits", ())):
        return None
    dots = selected["dots"]
    dot = dots[0]
    M, N, K = dot["M"], dot["N"] * len(dots), stage.tile
    # The cooperative collective partitions M over two 64-row consumer warpgroups. With no setmaxnreg
    # transition, the producer and consumers return to the same register budget for ordinary KProg statements.
    regs = math.ceil(M * N / 256) + 40
    if M % 128 or N < 64 or N > 256 or N % 64 or K not in (32, 64, 128) or regs > 168:
        return None
    mma = flat[dot["mma"]]
    by_name = {flat[l["load"]].out.name: flat[l["load"]] for l in selected["loads"]}
    a, b = [by_name[v.name] for v in mma.args]
    if tuple(a.attr["axes"]) != dot["ma"] + (stage.axis,):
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
    if full_k % 8 or (not b_kmajor and full_n % 8):
        return None
    stage_bytes = 2 * (M + N) * K
    selected.update(tile="T1", regs=regs, stage_bytes=stage_bytes,
                    scratch=math.ceil((stage_bytes * stage.pipeline + 16 * stage.pipeline) / 128) * 128,
                    b_kmajor=b_kmajor, A=a.attr["tensor"], B=b.attr["tensor"],
                    full_m=full_m, full_n=full_n, full_k=full_k)
    selected = match_epilogue(stage, program, selected, index, 168)
    if "epilogue" in selected:
        selected["epi_values"] += tuple(flat[d["fold"]].out.name for d in dots)
    return selected


def declarations(selected):
    M = selected["dots"][0]["M"]
    N = sum(d["N"] for d in selected["dots"])
    K = selected["stage_bytes"] // (2 * (M + N))
    major = "true" if selected["b_kmajor"] else "false"
    dual = "true" if "B2" in selected else "false"
    return f"using AkT1 = ak::TmaCfg<{M}, {N}, {K}, {selected['depth']}, {major}, {dual}>;"


def bind(selected, inputs, rotation_tile):
    alignment = f"if (p.rot % {rotation_tile}) return (int)cudaErrorInvalidValue; " if rotation_tile > 1 else ""
    b2 = f", p.in[{inputs.index(selected['B2'])}]" if "B2" in selected else ""
    return (alignment + f"int rc = AkT1::make_params(p.tma, p.in[{inputs.index(selected['A'])}], p.in[{inputs.index(selected['B'])}], "
            f"{selected['full_m']}, {selected['full_n']}, {selected['full_k']}{b2}); if (rc) return rc;")


def emit_stage(em, selected, stage, ctx, start, ind):
    flat = list(em.P.all_stmts())
    dots = selected["dots"]
    d = dots[0]
    fields = [flat[dot["fold"]].out for dot in dots]
    dual = len(fields) == 2
    tail = flat[slice(*selected["epilogue"])] if "epilogue" in selected else ()

    def origin(axes):
        stride, terms = 1, []
        for a in reversed(axes):
            terms.append(f"({em.offset_var(a, ctx)}) * {stride}LL")
            stride *= em.sizes[a]
        return " + ".join(terms) or "0LL"
    count = stage.extent // stage.tile
    em.emit("{", ind)
    j = ind + 1
    em.emit("using namespace cute; using C = AkT1; using Mainloop = C::Mainloop; using Pipeline = C::Pipeline;", j)
    em.emit("auto& ss = *reinterpret_cast<C::SharedStorage*>(SX);", j)
    em.emit("const int wg = threadIdx.x / 128;", j)
    maps = ("a", "b", "b2") if dual else ("a", "b")
    prefetch = " ".join(f"ak::prefetch_tmap(&p.tma.{m});" for m in maps)
    em.emit(f"if (threadIdx.x == 0) {{ {prefetch} }}", j)
    em.emit("Pipeline::Params pp; pp.role = wg == 0 ? Pipeline::ThreadCategory::Producer : Pipeline::ThreadCategory::Consumer;", j)
    em.emit(f"pp.is_leader = threadIdx.x % 128 == 0; pp.num_consumers = 256; pp.transaction_bytes = {selected['stage_bytes']};", j)
    em.emit("Pipeline pipeline(ss.pipeline, pp, C::ClusterShape{});", j)
    em.sync(j)
    em.emit("Mainloop mainloop;", j)
    em.emit(f"auto problem = make_shape({selected['full_m']}, {selected['full_n']}, {selected['full_k']}, 1);", j)
    em.emit(f"const int pm = ({origin(d['ma'])}) / {d['M']}, pn = ({origin(d['na'])}) / {d['N']};", j)
    em.emit("if (wg == 0) {", j)
    em.emit("if (threadIdx.x < 32) {", j + 1)
    if selected.get("waits"):
        em.emit("if (threadIdx.x == 0) {", j + 2)
        for wi in selected["waits"]:
            em.wait_copy(flat[wi], ctx, j + 3)
        em.emit("}", j + 2)
        em.emit("__syncwarp();", j + 2)
        em.emit("ak::fence_proxy_async_global();", j + 2)
    em.emit("auto in = mainloop.load_init(problem, p.tma);", j + 2)
    em.emit("auto state = cutlass::make_producer_start_state<Pipeline>();", j + 2)
    em.emit(f"auto k_iter = cute::make_coord_iterator(idx2crd((int)({start} / {stage.tile}), shape<3>(get<0>(in))), shape<3>(get<0>(in)));", j + 2)
    em.emit(f"mainloop.load(p.tma, pipeline, state, in, make_coord(pm, pn, _, 0), k_iter, {count}, ss.tensors);", j + 2)
    em.emit(f"state.advance({count}); mainloop.load_tail(pipeline, state);", j + 2)
    em.emit("}", j + 1)
    em.emit("} else {", j)
    em.emit("const int mma_tid = threadIdx.x - 128; C::TiledMma tiled_mma; C::State state;", j + 1)
    em.emit("auto thread = tiled_mma.get_thread_slice(mma_tid);", j + 1)
    em.emit("auto coords = thread.partition_C(make_identity_tensor(take<0, 2>(C::TileShape{})));", j + 1)
    em.emit("auto acc = partition_fragment_C(tiled_mma, take<0, 2>(C::TileShape{}));", j + 1)
    em.emit(f"mainloop.mma(pipeline, state, acc, {count}, mma_tid, ss.tensors, p.tma);", j + 1)
    em.emit(f"mainloop.mma_tail(pipeline, state, {count});", j + 1)
    if dual:
        em.emit("constexpr int V0 = size<0>(decltype(acc){}), Half = V0 / 2;", j + 1)
        em.emit(f"static_assert(V0 == {d['N']});", j + 1)
    em.emit("CUTLASS_PRAGMA_UNROLL", j + 1)
    bound = "size(acc) / 2" if dual else "size(acc)"
    em.emit(f"for (int i = 0; i < {bound}; ++i) {{", j + 1)
    if dual:
        em.emit("const int v = (i / Half) * V0 + i % Half;", j + 2)
    idx = "v" if dual else "i"
    for axes, dim in ((d["ma"], 0), (d["na"], 1)):
        stride = 1
        for axis in reversed(axes):
            extent = em.shape[fields[0].name][axis]
            em.emit(f"const int c_{axis} = get<{dim}>(coords({idx})) / {stride} % {extent};", j + 2)
            stride *= extent
    accumulators = ("acc(v)", "acc(v + Half)") if dual else ("acc(i)",)
    if tail:
        init = {f.name: f.init for f in stage.fields}
        refs = {f.name: f"({em.lit(init[f.name])} + {a})" for f, a in zip(fields, accumulators)}
        emit_epilogue(em, tail, ctx, refs, j + 2)
    else:
        for f, a in zip(fields, accumulators):
            em.emit(f"{em.ref(f)} += {a};", j + 2)
    em.emit("}", j + 1)
    em.emit("}", j)
    em.sync(j)
    em.emit("}", ind)
    for st in tail:
        if st.op == "SIGNAL":
            em.s_SIGNAL(st, ctx, ind)
