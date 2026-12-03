"""T2: the cp.async / ldmatrix / mma.sync contraction from the skinny/decode emitters."""
from __future__ import annotations

import math


def staged_waits(body, index):
    """Pair each staged LOAD with its immediately preceding copy event."""
    waits = {}
    for i, st in enumerate(body):
        if st.op != "WAIT":
            continue
        load = body[i + 1] if i + 1 < len(body) else None
        if (load is None or load.op != "LOAD" or load.attr.get("mover") != "staged"
                or st.attr["tensor"] != load.attr["tensor"] or st.attr["axis"] != load.attr["axes"][0]
                or st.attr["event"] != "copy"):
            return None
        row = st.attr["axis"]
        offset = load.attr.get("offset", 0) if load.attr.get("part") == row else 0
        if st.attr.get("offset", 0) != offset or (offset and st.attr.get("part") != row):
            return None
        waits[index[id(load)]] = index[id(st)]
    if waits.keys() != {index[id(st)] for st in body if st.op == "LOAD" and st.attr.get("mover") == "staged"}:
        return None
    return waits


def _match_a_expressions(stage, mmas, loads, reductions, uses, index):
    """Bind the pointwise A expression and row statistics to their shared raw loads."""
    lhs = {st.args[0] for st in mmas.values()}
    if len(lhs) != 1 or any(st.args[1].name not in loads for st in mmas.values()):
        return None
    value, = lhs
    sources = {st.out.name: st for st in stage.body if st.op in ("EW", "CONST")}

    def pointwise(root):
        seen, inputs = set(), set()

        def visit(arg):
            if arg.name in loads:
                if set(arg.axes) != set(value.axes) and arg.axes != (stage.axis,):
                    return False
                inputs.add(arg.name)
                return True
            st = sources.get(arg.name)
            if st is None or arg.dtype != "fp32" or not set(arg.axes) <= set(value.axes):
                return False
            if st.op == "EW" and st.attr["fn"] in ("mask", "concat", "restrict"):
                return False
            if arg.name not in seen:
                seen.add(arg.name)
                return all(visit(child) for child in st.args)
            return True

        if not visit(root):
            return None
        return dict(value=root.name, inputs=tuple(n for n in loads if n in inputs),
                    stmts=tuple(sorted(index[id(sources[n])] for n in seen)))

    pre = pointwise(value)
    if pre is None:
        return None
    primary = next((n for n in pre["inputs"] if set(loads[n].out.axes) == set(value.axes)), None)
    if primary is None:
        return None
    stats = []
    for reduction, fold in reductions:
        root = reduction.args[0]
        if set(root.axes) != set(value.axes) or set(fold.out.axes) != set(value.axes) - {stage.axis}:
            return None
        expr = pointwise(root)
        if expr is None:
            return None
        stats.append(dict(expr, fold=index[id(fold)]))
    expressions = (pre, *stats)
    inputs = {n for expr in expressions for n in expr["inputs"]}
    if inputs.intersection(st.args[1].name for st in mmas.values()):
        return None
    if {i for expr in expressions for i in expr["stmts"]} != {index[id(st)] for st in sources.values()}:
        return None
    body_ids = {id(st) for st in stage.body}
    if any(not uses.get(name, set()) <= body_ids for name in sources):
        return None
    return primary, tuple(n for n in loads if n in inputs), pre if pre["stmts"] else None, tuple(stats)


def match_contraction(stage, program, shapes, uses, index, staged=False, prologue=False, cap=8):
    """Cover a complete sum stage, including sibling dots sharing operands.  The stage's pipeline is its deepest
    operand ring; cap makes it shallower (selection retries shallower rings that fit in shared memory)."""
    depth = min(stage.pipeline, cap)
    if (not stage.body or not 2 <= depth <= 8 or stage.tile < 16
            or stage.tile & (stage.tile - 1) or stage.extent % stage.tile):
        return None
    body = stage.body
    supported = ("WAIT", "LOAD", "MMA", "FOLD") if staged else ("LOAD", "MMA", "FOLD")
    if prologue:
        supported += ("EW", "CONST", "RED")
    if any(st.op not in supported for st in body):
        return None
    waits = staged_waits(body, index) if staged else {}
    if waits is None:
        return None
    loads = {st.out.name: st for st in body if st.op == "LOAD"}
    mmas = {st.out.name: st for st in body if st.op == "MMA"}
    reductions = {st.out.name: st for st in body if st.op == "RED"}
    folds = [st for st in body if st.op == "FOLD"]
    if not mmas or len(folds) != len(mmas) + len(reductions) or len({st.out.name for st in folds}) != len(folds):
        return None
    ids = {id(st) for st in body}
    if any(not uses.get(name, set()) <= ids for name in loads.keys() | mmas.keys() | reductions.keys()):
        return None
    if {f.name for f in stage.fields} - {st.out.name for st in folds}:
        return None
    stat_folds = []
    for fold in folds:
        if fold.attr["kind"] != "sum" or fold.attr.get("norm") or len(fold.args) != 1 or fold.out.axes != fold.args[0].axes:
            return None
        red = reductions.get(fold.args[0].name)
        if red is not None:
            if red.attr["op"] != "sum" or red.attr["along"] != stage.axis or uses[red.out.name] != {id(fold)}:
                return None
            stat_folds.append((red, fold))
    if len(stat_folds) != len(reductions):
        return None
    primary_name, side_inputs, pre, stats = None, (), None, ()
    if stat_folds or any(st.op in ("EW", "CONST") for st in body):
        a_exprs = _match_a_expressions(stage, mmas, loads, stat_folds, uses, index)
        if a_exprs is None:
            return None
        primary_name, side_inputs, pre, stats = a_exprs
    layouts, dots, batch_axes = {}, [], None
    for fold in folds:
        if fold.args[0].name in reductions:
            continue
        mma = mmas.get(fold.args[0].name)
        if mma is None:
            return None
        a, b = mma.args
        lhs = primary_name or a.name
        if mma.attr["k"] != stage.axis or uses[mma.out.name] != {id(fold)} or lhs not in loads or b.name not in loads:
            return None
        batch = tuple(x for x in mma.out.axes if x in a.axes and x in b.axes)
        ma = tuple(x for x in a.axes if x not in batch and x != stage.axis)
        na = tuple(x for x in b.axes if x not in batch and x != stage.axis)
        if not ma or not na or batch_axes is not None and batch_axes != batch:
            return None
        batch_axes = batch
        M, N = math.prod(shapes[a.name][x] for x in ma), math.prod(shapes[b.name][x] for x in na)
        for name, axes, is_a in ((lhs, ma, True), (b.name, na, False)):
            load = loads[name]
            value = load.out
            storage = tuple(load.attr["axes"])
            order = tuple(x for x in storage if x not in batch)
            mover = load.attr.get("mover", "direct")
            if (program.kg.inputs[load.attr["tensor"]].dtype != "bf16"
                    or (mover != "direct" and not (staged and (mover == "staged" or is_a and mover == "peer")))):
                return None
            if order == axes + (stage.axis,):
                row_axes, col_axes = axes, (stage.axis,)
            elif order == (stage.axis,) + axes and (not is_a or mover != "peer"):
                row_axes, col_axes = (stage.axis,), axes
            else:
                return None
            if (storage[-1] != col_axes[-1] or shapes[value.name][storage[-1]] % 8
                    or program.kg.axes[storage[-1]] % 8):
                return None
            rows = math.prod(shapes[value.name][x] for x in row_axes)
            cols = math.prod(shapes[value.name][x] for x in col_axes)
            layout = dict(load=index[id(load)], row_axes=row_axes, col_axes=col_axes,
                          rows=rows, cols=cols, rp=math.ceil(rows / 16) * 16, cp=1 << (max(16, cols) - 1).bit_length())
            if mover == "peer":
                layout["peer"] = True
            if value.name in layouts and layouts[value.name] != layout:
                return None
            layouts[value.name] = layout
        dots.append(dict(mma=index[id(mma)], fold=index[id(fold)], ma=ma, na=na, M=M, N=N,
                         mp=math.ceil(M / 16) * 16, np=math.ceil(N / 16) * 16))
    if primary_name is not None:
        primary = layouts[primary_name]
        for name in side_inputs:
            if name == primary_name:
                continue
            load = loads[name]
            mover = load.attr.get("mover", "direct")
            axes = tuple(load.attr["axes"])
            vector = axes == (stage.axis,)
            if (program.kg.inputs[load.attr["tensor"]].dtype != "bf16"
                    or (not vector and axes != tuple(loads[primary_name].attr["axes"]))
                    or (mover not in ("direct", "staged") and (mover != "peer" or vector))):
                return None
            layout = dict(primary, load=index[id(load)])
            layout.pop("peer", None)
            if vector:
                layout.update(row_axes=(), col_axes=(stage.axis,), rows=1, rp=16, cols=stage.tile, cp=stage.tile)
            if mover == "peer":
                layout["peer"] = True
            layouts[name] = layout
    if layouts.keys() != loads.keys():
        return None
    offset = 0
    for layout in layouts.values():
        layout["offset"] = offset
        offset += 2 * layout["rp"] * layout["cp"]
    selected = dict(start=index[id(body[0])], end=index[id(body[-1])] + 1, depth=depth,
                    stage_bytes=offset, loads=tuple(layouts.values()), dots=tuple(dots), batch=batch_axes)
    if waits:
        selected["waits"] = tuple(waits.values())
    if pre is not None:
        selected["prologue"] = dict(pre, primary=primary_name)
    if stats:
        selected["row_stats"] = stats
    return selected


def match(stage, program, shapes, uses, index, threads, cap=8):
    selected = match_contraction(stage, program, shapes, uses, index, staged=True, prologue=True, cap=cap)
    if selected is None:
        return None
    # cp.async moves eight BF16 elements from the physical row, including any slice offset.
    for load in (st for st in stage.body if st.op == "LOAD"):
        axes = load.attr["axes"]
        storage = load.attr.get("storage", axes)
        if (program.kg.axes[storage[-1]] % 8
                or (load.attr.get("part") == axes[-1] and load.attr.get("offset", 0) % 8)):
            return None
    regs = 48 + sum(8 * math.ceil((d["mp"] // 16) * (d["np"] // 16) / (threads // 32)) for d in selected["dots"])
    if "prologue" in selected:
        pre = selected["prologue"]
        regs += len(pre["stmts"]) + len(pre["inputs"])
    regs += sum(math.ceil(selected["dots"][0]["M"] / (threads // 32)) + len(st["stmts"]) + len(st["inputs"])
                for st in selected.get("row_stats", ()))
    if regs > 255:
        return None
    selected["regs"] = regs
    return match_epilogue(stage, program, selected, index, 255)


def match_epilogue(stage, program, selected, index, reg_limit):
    # Stores can consume these accumulators once every input read of the CTA has finished. A multi-batch
    # ring still has future global reads, so it retains the separate epilogue and its aliasing behavior.
    tail = stage.post + program.epi if stage is program.stages[-1] and not program.split else []
    dots, batch_axes = selected["dots"], selected["batch"]
    layout = (dots[0]["ma"], dots[0]["na"], dots[0]["M"], dots[0]["N"])
    if (math.prod(program.ext[a] for a in batch_axes) != 1
            or any((d["ma"], d["na"], d["M"], d["N"]) != layout for d in dots)):
        return selected
    matrix_folds = {d["fold"] for d in dots}
    folds = [st for st in stage.body if index[id(st)] in matrix_folds]
    axes = folds[0].out.axes
    available = {st.out.name for st in folds}
    stores, temporaries = set(), []
    for st in tail:
        if stores and st.op not in ("STORE", "SIGNAL"):
            return selected
        if st.op == "CONST":
            continue
        if st.op == "EW":
            if (st.out.axes != axes or st.out.dtype != "fp32" or st.attr["fn"] in ("concat", "restrict")
                    or any(v.dtype != "fp32" or not set(v.axes) <= set(axes) for v in st.args)):
                return selected
            available.add(st.out.name)
            temporaries.append(st.out.name)
        elif st.op == "STORE":
            if (st.args[0].name not in available or st.args[0].axes != tuple(st.attr["axes"])
                    or set(st.attr["storage"]) != set(st.attr["axes"])
                    or st.attr.get("mover", "direct") not in ("direct", "acc", "push", "progress")
                    or st.attr["tensor"] in stores):
                return selected
            stores.add(st.attr["tensor"])
        elif st.op == "SIGNAL":
            if st.attr["tensor"] not in stores:
                return selected
        else:
            return selected
    if stores:
        last = {v.name: i for i, st in enumerate(tail) for v in st.args}
        live, peak = set(), 0
        for i, st in enumerate(tail):
            if st.op == "EW":
                live.add(st.out.name)
            peak = max(peak, len(live))
            live = {name for name in live if last.get(name, i) > i}
        if selected["regs"] + peak <= reg_limit:
            selected.update(epilogue=(index[id(tail[0])], index[id(tail[-1])] + 1), epi_values=tuple(temporaries),
                            regs=selected["regs"] + peak)
    return selected


def emit_epilogue(em, tail, ctx, refs, ind, store_body=None):
    previous, em.reg_refs = em.reg_refs, dict(refs)
    store_body = store_body or em.store_body
    for st in tail:
        if st.op == "SIGNAL":
            continue
        if st.op == "CONST":
            em.s_CONST(st, ctx, ind)
            continue
        if st.op == "EW":
            value = f"EP_{st.out.name}"
            em.emit(f"float {value};", ind)
            em.reg_refs[st.out.name] = value
            printer = em.ew_body(st, ctx)
        else:
            printer = store_body(st, ctx)
        em.emit("{", ind)
        printer(ind + 1)
        em.emit("}", ind)
    em.reg_refs = previous


def _ring_value(layout, axis):
    if layout["row_axes"] == (axis,):
        row, col = "k_", "m_"
    else:
        row, col = ("m_" if layout["row_axes"] else "0"), "k_"
    return f"slot + {layout['offset']} + ak_swz<{layout['cp'] // 8}>({row}, {col} / 8)", f"{col} & 7"


def _emit_a_pointwise(em, expr, layouts, flat, ctx, axis, ind):
    previous, em.reg_refs = em.reg_refs, {}
    for name in expr["inputs"]:
        ref = f"pre_{name}"
        ptr, lane = _ring_value(layouts[name], axis)
        em.emit(f"const float {ref} = ak_ld(reinterpret_cast<const __nv_bfloat16*>({ptr}), {lane});", ind)
        em.reg_refs[name] = ref
    for i in expr["stmts"]:
        st = flat[i]
        if st.op == "CONST":
            em.s_CONST(st, ctx, ind)
        else:
            ref = f"pre_{st.out.name}"
            em.emit(f"float {ref};", ind)
            em.reg_refs[st.out.name] = ref
            em.ew_body(st, ctx)(ind)
    result = em.reg_refs[expr["value"]]
    em.reg_refs = previous
    return result


def _own_chunks(pre, layouts, axis):
    """the prologue can run on each thread's own copies: chunk i of every input is the chunk the same thread loaded
    (one pitch, lanes along the columns), so after its cp.async wait it needs no barrier (as the retired skinny skeleton did)"""
    primary = layouts[pre["primary"]]
    names = [pre["primary"], *pre["inputs"]]
    return (primary["row_axes"] != (axis,) and primary["cols"] % 8 == 0
            and all(layouts[n]["row_axes"] != (axis,) and layouts[n]["cp"] == primary["cols"] for n in names))


def _emit_prologue(em, pre, layouts, flat, ctx, axis, ind, sync=True):
    primary = layouts[pre["primary"]]
    rows, cols = primary["rows"], primary["cols"]
    transposed = primary["row_axes"] == (axis,)
    # 16-byte chunks: every input's chunk holds the same 8 elements when its lanes run along the same axis as the
    # primary's (a k-only factor broadcast over the rows too, its chunk in row 0)
    if cols % 8 == 0 and all((layouts[n]["row_axes"] == (axis,)) == transposed and
                             (layouts[n]["row_axes"] or not transposed) for n in pre["inputs"]):
        row, col = ("k_", "m_") if transposed else ("m_", "k_")
        em.emit(f"for (int i = threadIdx.x; i < {rows * cols // 8}; i += {em.nt}) {{", ind)
        em.emit(f"const int {row} = i / {cols // 8}, {col} = (i % {cols // 8}) * 8;", ind + 1)
        for name in pre["inputs"]:
            ptr, _ = _ring_value(layouts[name], axis)
            em.emit(f"const uint4 pq_{name} = *reinterpret_cast<const uint4*>({ptr});", ind + 1)
        em.emit("uint4 po_;", ind + 1)
        em.emit("#pragma unroll", ind + 1)
        em.emit("for (int v = 0; v < 8; ++v) {", ind + 1)
        previous, em.reg_refs = em.reg_refs, {}
        for name in pre["inputs"]:
            em.emit(f"const float pre_{name} = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&pq_{name})[v]);", ind + 2)
            em.reg_refs[name] = f"pre_{name}"
        for i in pre["stmts"]:
            st = flat[i]
            if st.op == "CONST":
                em.s_CONST(st, ctx, ind + 2)
            else:
                em.emit(f"float pre_{st.out.name};", ind + 2)
                em.reg_refs[st.out.name] = f"pre_{st.out.name}"
                em.ew_body(st, ctx)(ind + 2)
        result = em.reg_refs[pre["value"]]
        em.reg_refs = previous
        em.emit(f"reinterpret_cast<__nv_bfloat16*>(&po_)[v] = __float2bfloat16({result});", ind + 2)
        em.emit("}", ind + 1)
        ptr, _ = _ring_value(primary, axis)
        em.emit(f"*reinterpret_cast<uint4*>({ptr}) = po_;", ind + 1)
        em.emit("}", ind)
        if sync:
            em.sync(ind)
        return
    em.emit(f"for (int i = threadIdx.x; i < {rows * cols}; i += {em.nt}) {{", ind)
    row, col = ("k_", "m_") if primary["row_axes"] == (axis,) else ("m_", "k_")
    em.emit(f"const int {row} = i / {cols}, {col} = i % {cols};", ind + 1)
    result = _emit_a_pointwise(em, pre, layouts, flat, ctx, axis, ind + 1)
    ptr, lane = _ring_value(primary, axis)
    em.emit(f"ak_st(reinterpret_cast<__nv_bfloat16*>({ptr}), {lane}, {result});", ind + 1)
    em.emit("}", ind)
    em.sync(ind)


def emit_stage(em, selected, stage, ctx, start, ind):
    """Keep each warp's 16x16 accumulators across the entire serial loop, then materialize fields."""
    flat = list(em.P.all_stmts())
    layouts = {flat[l["load"]].out.name: l for l in selected["loads"]}
    seeded = {st.out.name for st in stage.pre}        # fields read from carried state before the loop
    depth, stride, tile = selected["depth"], selected["stage_bytes"], stage.tile
    count = stage.extent // tile
    batch = selected["batch"]
    waits = tuple(flat[i] for i in selected.get("waits", ()))
    pre = selected.get("prologue")
    stats = selected.get("row_stats", ())
    first_dot = selected["dots"][0]
    stat_rows = first_dot["M"]
    row_slots = math.ceil(stat_rows / em.nw)

    def tile_index(dot, slots):
        return f"warp * {slots} + j" if dot["mp"] == 16 else f"warp + j * {em.nw}"

    def coordinates(axes, shape, expr):
        result, stride = {}, 1
        for axis in reversed(axes):
            result[axis] = f"(({expr}) / {stride} % {shape[axis]})"
            stride *= shape[axis]
        return result

    def field(d, expr):
        fold = flat[d["fold"]]
        coord = coordinates(d["ma"], em.shape[fold.out.name], "mr")
        coord.update(coordinates(d["na"], em.shape[fold.out.name], "nc"))
        coord.update(coordinates(batch, em.shape[fold.out.name], "bi"))
        em.emit(f"{em.ref(fold.out, coord)} {expr};", ind + 4)

    def fragments(d, di, initialize, body=None):
        blocks = d["mp"] // 16 * (d["np"] // 16)
        slots = math.ceil(blocks / em.nw)
        em.emit("#pragma unroll", ind + 1)
        em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind + 1)
        em.emit(f"const int t = {tile_index(d, slots)}, m0 = (t / {d['np'] // 16}) * 16, n0 = (t % {d['np'] // 16}) * 16;", ind + 2)
        em.emit("#pragma unroll", ind + 2)
        em.emit("for (int e = 0; e < 8; ++e) {", ind + 2)
        em.emit("const int mr = m0 + (lane >> 2) + ((e & 3) >= 2 ? 8 : 0), nc = n0 + (e / 4) * 8 + (lane & 3) * 2 + (e & 1);", ind + 3)
        if initialize:
            em.emit(f"acc{di}[j][e] = 0.f;", ind + 3)
        em.emit(f"if (t < {blocks} && mr < {d['M']} && nc < {d['N']}) {{", ind + 3)
        if initialize:
            fold = flat[d["fold"]]
            init = next((f.init for f in stage.fields if f.name == fold.out.name), None)
            if fold.out.name not in seeded and init is not None:
                # the field's initial value (general.Emitter.stage leaves its shared copy unwritten)
                em.emit(f"acc{di}[j][e] = {em.lit(init)};", ind + 4)
            else:
                coord = coordinates(d["ma"], em.shape[fold.out.name], "mr")
                coord.update(coordinates(d["na"], em.shape[fold.out.name], "nc"))
                coord.update(coordinates(batch, em.shape[fold.out.name], "bi"))
                em.emit(f"acc{di}[j][e] = {em.ref(fold.out, coord)};", ind + 4)
        elif body is not None:
            body(ind + 4)
        else:
            field(d, f"= acc{di}[j][e]")
        em.emit("}", ind + 3)
        em.emit("}", ind + 2)
        em.emit("}", ind + 1)

    batch_shape = {a: em.ext(a, ctx) for a in batch}
    nb = math.prod(batch_shape.values())
    em.emit("{ const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;", ind)
    em.emit(f"for (int bi = 0; bi < {nb}; ++bi) {{", ind)
    # Wait once for rows that do not change as the ring advances.
    batch_indices = coordinates(batch, batch_shape, "bi")
    for wait in waits:
        row = wait.attr["axis"]
        if row == stage.axis:
            continue
        wait_ctx = ctx
        if row in batch_indices:
            row_start = f"({em.offset_var(row, ctx)} + {batch_indices[row]})"
            wait_ctx = type(ctx)(dict(ctx.chunk, **{row: 1}), dict(ctx.loopvar, **{row: row_start}))
        em.s_WAIT(wait, wait_ctx, ind + 1)
    for si, _ in enumerate(stats):
        em.emit(f"float stat{si}[{row_slots}] = {{}};", ind + 1)
    for di, d in enumerate(selected["dots"]):
        slots = math.ceil((d["mp"] // 16) * (d["np"] // 16) / em.nw)
        em.emit(f"float acc{di}[{slots}][8];", ind + 1)
        fragments(d, di, True)
    # every ring row is whole 16-byte chunks from an aligned base (match: innermost pitch and slice offset multiples of
    # 8 elements): unconditional copies after one uniform check of the bases (a misaligned binding traps)
    direct = sorted({em.inputs.index(flat[layout["load"]].attr["tensor"]) for layout in selected["loads"]
                     if not layout.get("peer")})
    if direct:
        em.emit(f"if (({' | '.join(f'(uintptr_t)p.in[{o}]' for o in direct)}) & 15u) __trap();", ind + 1)
    # A thread copies the same 16-byte column of every (threads / chunks-per-row)-th ring row (chunk i = thread +
    # k * threads): with one row axis and one column axis its source is a base formed once (tile 0, its first row)
    # plus the row and tile offsets, not a 64-bit address rebuilt from the coordinates per copy.
    hoisted = {}
    if stage.axis not in em.rotate:
        ctx0 = type(ctx)(dict(ctx.chunk, **{stage.axis: tile}), dict(ctx.loopvar, **{stage.axis: "kb0"}))
        for li, layout in enumerate(selected["loads"]):
            per = layout["cp"] // 8
            if (layout.get("peer") or len(layout["row_axes"]) != 1 or len(layout["col_axes"]) != 1
                    or em.nt % per or layout["rp"] * per % em.nt):
                continue
            load = flat[layout["load"]]
            axes = load.attr["axes"]
            storage = load.attr.get("storage", axes)
            coord = {layout["row_axes"][0]: f"(threadIdx.x / {per})", layout["col_axes"][0]: f"(threadIdx.x % {per} * 8)"}
            coord.update(batch_indices)
            terms, strides, gst = [], {}, 1
            for a, physical in zip(reversed(axes), reversed(storage)):
                terms.append(f"({em._physical_coordinate(load, a, ctx0, coord.get(a))}) * {gst}LL")
                strides[a] = gst
                gst *= em.sizes[physical]
            if not hoisted:
                em.emit(f"const long long kb0 = {start};", ind + 1)
            operand = em.inputs.index(load.attr["tensor"])
            em.emit(f"const __nv_bfloat16* const rb{li} = reinterpret_cast<const __nv_bfloat16*>(p.in[{operand}]) + "
                    f"{' + '.join(terms)};", ind + 1)
            hoisted[li] = (per, strides[layout["row_axes"][0]], strides.get(stage.axis, 0), operand)
    em.emit("auto load = [&](int q) {", ind + 1)
    kpos = f"q * {tile}LL"
    if stage.axis in em.rotate:
        kpos = f"({kpos} + {em.rotation(stage.axis, tile)}) % {stage.extent}"
    em.emit(f"const long long kb = {start} + {kpos};", ind + 2)
    prefetch_ctx = type(ctx)(dict(ctx.chunk, **{stage.axis: tile}), dict(ctx.loopvar, **{stage.axis: "kb"}))
    for wait in waits:
        if wait.attr["axis"] == stage.axis:
            em.s_WAIT(wait, prefetch_ctx, ind + 2)
    em.emit(f"unsigned char* slot = SX + (q % {depth}) * {stride};", ind + 2)
    for li, layout in enumerate(selected["loads"]):
        load = flat[layout["load"]]
        axes = load.attr["axes"]
        storage = load.attr.get("storage", axes)
        cp, rp = layout["cp"], layout["rp"]
        shape = em.shape[load.out.name]
        if li in hoisted:
            per, row_stride, k_stride, operand = hoisted[li]
            step = em.nt // per
            em.emit("#pragma unroll", ind + 2)
            em.emit(f"for (int it = 0; it < {rp * per // em.nt}; ++it) {{", ind + 2)
            em.emit(f"const int row = it * {step} + threadIdx.x / {per}, ch = threadIdx.x % {per};", ind + 3)
            em.emit(f"const bool valid = row < {layout['rows']} && ch * 8 < {layout['cols']};", ind + 3)
            dst = f"slot + {layout['offset']} + ak_swz<{per}>(row, ch)"
            em.emit(f"ak_cp16z({dst}, valid ? rb{li} + (q * {tile}LL * {k_stride}LL + (long long)(it * {step}) * "
                    f"{row_stride}LL) : reinterpret_cast<const __nv_bfloat16*>(p.in[{operand}]), valid);", ind + 3)
            em.emit("}", ind + 2)
            continue
        coord = coordinates(layout["row_axes"], shape, "row")
        coord.update(coordinates(layout["col_axes"], shape, "ch * 8"))
        coord.update(batch_indices)
        offset, gst = [], 1
        for a, physical in zip(reversed(axes), reversed(storage)):
            offset.append(f"({em._physical_coordinate(load, a, prefetch_ctx, coord[a])}) * {gst}LL")
            gst *= em.sizes[physical]
        em.emit(f"for (int i = threadIdx.x; i < {rp * cp // 8}; i += {em.nt}) {{", ind + 2)
        em.emit(f"const int row = i / {cp // 8}, ch = i % {cp // 8};", ind + 3)
        em.emit(f"const bool valid = row < {layout['rows']} && ch * 8 < {layout['cols']};", ind + 3)
        operand = em.inputs.index(load.attr["tensor"])
        dst = f"slot + {layout['offset']} + ak_swz<{cp // 8}>(row, ch)"
        if layout.get("peer"):
            row = axes[0]
            origin = em._physical_coordinate(load, row, prefetch_ctx, coord[row])
            em.emit("uint4 value = make_uint4(0, 0, 0, 0);", ind + 3)
            em.emit("if (valid) {", ind + 3)
            address = em._peer_address(operand, origin, gst // em.sizes[storage[0]], " + ".join(offset[:-1]) or "0",
                                       "__nv_bfloat16", ind + 4)
            em.emit(f"value = ak_ld16({address});", ind + 4)
            em.emit("}", ind + 3)
            em.emit(f"*reinterpret_cast<uint4*>({dst}) = value;", ind + 3)
        else:
            em.emit(f"const auto* src = reinterpret_cast<const __nv_bfloat16*>(p.in[{operand}]);", ind + 3)
            em.emit(f"ak_cp16z({dst}, src + (valid ? {' + '.join(offset)} : 0LL), valid);", ind + 3)
        em.emit("}", ind + 2)
    em.emit("};", ind + 1)
    em.emit(f"for (int q = 0; q < {depth - 1}; ++q) {{", ind + 1)
    em.emit(f"if (q < {count}) load(q);", ind + 2)
    em.emit('asm volatile("cp.async.commit_group;" ::: "memory");', ind + 2)
    em.emit("}", ind + 1)
    early = pre is not None and not stats and _own_chunks(pre, layouts, stage.axis)
    if early:
        # tile 0's prologue on this thread's own copies (the loop's first barrier publishes it)
        em.emit(f'asm volatile("cp.async.wait_group {depth - 2};" ::: "memory");', ind + 1)
        em.emit("{ unsigned char* slot = SX;", ind + 1)
        _emit_prologue(em, pre, layouts, flat, ctx, stage.axis, ind + 2, sync=False)
        em.emit("}", ind + 1)
    em.emit(f"for (int q = 0; q < {count}; ++q) {{", ind + 1)
    em.emit(f'asm volatile("cp.async.wait_group {depth - 2};" ::: "memory");', ind + 2)
    em.sync(ind + 2)
    em.emit(f"if (q + {depth - 1} < {count}) load(q + {depth - 1});", ind + 2)
    em.emit('asm volatile("cp.async.commit_group;" ::: "memory");', ind + 2)
    # (a prologue transforms the A tile in its ring slot: the slot is written then)
    em.emit(f"{'' if pre is not None else 'const '}unsigned char* slot = SX + (q % {depth}) * {stride};", ind + 2)
    for si, expr in enumerate(stats):
        em.emit("#pragma unroll", ind + 2)
        em.emit(f"for (int j = 0; j < {row_slots}; ++j) {{", ind + 2)
        em.emit(f"const int m_ = warp + j * {em.nw};", ind + 3)
        em.emit(f"if (m_ < {stat_rows}) for (int k_ = lane; k_ < {tile}; k_ += 32) {{", ind + 3)
        result = _emit_a_pointwise(em, expr, layouts, flat, ctx, stage.axis, ind + 4)
        em.emit(f"stat{si}[j] += {result};", ind + 4)
        em.emit("}", ind + 3)
        em.emit("}", ind + 2)
    if stats and pre is not None:
        em.sync(ind + 2)                 # every warp has read the raw A before it is transformed
    if pre is not None and not early:
        _emit_prologue(em, pre, layouts, flat, ctx, stage.axis, ind + 2)
    for di, d in enumerate(selected["dots"]):
        mma = flat[d["mma"]]
        lhs = mma.args[0].name if pre is None else pre["primary"]
        la, lb = layouts[lhs], layouts[mma.args[1].name]
        blocks = (d["mp"] // 16) * (d["np"] // 16)
        slots = math.ceil(blocks / em.nw)
        trans_a = la["row_axes"] == (stage.axis,)
        trans = lb["row_axes"] == (stage.axis,)
        if d["mp"] == 16:
            # one 16-row block (decode / skinny rows): every tile of the warp reads the same A fragment -- loaded once
            # per k step, the tiles' B fragments and MMAs inside (each tile's accumulator is its own)
            a_row = "kk * 16 + (lane & 7) + ((lane >> 4) << 3)" if trans_a else "(lane & 7) + (((lane >> 3) & 1) << 3)"
            a_col = "((lane >> 3) & 1)" if trans_a else "kk * 2 + (lane >> 4)"
            row = "kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)" if trans else "n0 + (lane & 7) + ((lane >> 4) << 3)"
            col = "n0 / 8 + (lane >> 4)" if trans else "kk * 2 + ((lane >> 3) & 1)"
            em.emit("#pragma unroll", ind + 2)
            em.emit(f"for (int kk = 0; kk < {tile // 16}; ++kk) {{", ind + 2)
            em.emit("uint32_t af[4];", ind + 3)
            em.emit(f"ak_ldm4<{'true' if trans_a else 'false'}>(af, slot + {la['offset']} + ak_swz<{la['cp'] // 8}>({a_row}, {a_col}));", ind + 3)
            em.emit("#pragma unroll", ind + 3)
            em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind + 3)
            em.emit(f"const int t = {tile_index(d, slots)};", ind + 4)
            em.emit(f"if (t < {blocks}) {{", ind + 4)
            em.emit(f"const int n0 = t * 16;", ind + 5)
            em.emit("uint32_t bf[4];", ind + 5)
            em.emit(f"ak_ldm4<{'true' if trans else 'false'}>(bf, slot + {lb['offset']} + ak_swz<{lb['cp'] // 8}>({row}, {col}));", ind + 5)
            em.emit(f"ak_mma(acc{di}[j], af, bf[0], bf[1]); ak_mma(acc{di}[j] + 4, af, bf[2], bf[3]);", ind + 5)
            em.emit("}", ind + 4)
            em.emit("}", ind + 3)
            em.emit("}", ind + 2)
            continue
        em.emit("#pragma unroll", ind + 2)
        em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind + 2)
        em.emit(f"const int t = {tile_index(d, slots)};", ind + 3)
        em.emit(f"if (t < {blocks}) {{", ind + 3)
        em.emit(f"const int m0 = t / {d['np'] // 16} * 16, n0 = t % {d['np'] // 16} * 16;", ind + 4)
        em.emit("#pragma unroll", ind + 4)
        em.emit(f"for (int kk = 0; kk < {tile // 16}; ++kk) {{", ind + 4)
        em.emit("uint32_t af[4], bf[4];", ind + 5)
        # Preserve the register order of A's (m0,k0), (m1,k0), (m0,k1), (m1,k1) quadrants.
        a_row = "kk * 16 + (lane & 7) + ((lane >> 4) << 3)" if trans_a else "m0 + (lane & 7) + (((lane >> 3) & 1) << 3)"
        a_col = "m0 / 8 + ((lane >> 3) & 1)" if trans_a else "kk * 2 + (lane >> 4)"
        em.emit(f"ak_ldm4<{'true' if trans_a else 'false'}>(af, slot + {la['offset']} + ak_swz<{la['cp'] // 8}>({a_row}, {a_col}));", ind + 5)
        row = "kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)" if trans else "n0 + (lane & 7) + ((lane >> 4) << 3)"
        col = "n0 / 8 + (lane >> 4)" if trans else "kk * 2 + ((lane >> 3) & 1)"
        em.emit(f"ak_ldm4<{'true' if trans else 'false'}>(bf, slot + {lb['offset']} + ak_swz<{lb['cp'] // 8}>({row}, {col}));", ind + 5)
        em.emit(f"ak_mma(acc{di}[j], af, bf[0], bf[1]); ak_mma(acc{di}[j] + 4, af, bf[2], bf[3]);", ind + 5)
        em.emit("}", ind + 4)
        em.emit("}", ind + 3)
        em.emit("}", ind + 2)
    if early:
        # the next tile's prologue on this thread's own copies, before the next iteration's barrier publishes it
        em.emit(f"if (q + 1 < {count}) {{", ind + 2)
        em.emit(f'asm volatile("cp.async.wait_group {depth - 2};" ::: "memory");', ind + 3)
        em.emit(f"unsigned char* slot = SX + ((q + 1) % {depth}) * {stride};", ind + 3)
        _emit_prologue(em, pre, layouts, flat, ctx, stage.axis, ind + 3, sync=False)
        em.emit("}", ind + 2)
    # A ring slot is refilled two iterations after it was read (load(q + depth - 1) targets the slot of q - 1), past
    # the next iteration's leading barrier: no barrier at the end of an iteration.  After the loop, one barrier before
    # anything else (a later stage's ring) reuses the slots.
    em.emit("}", ind + 1)
    em.sync(ind + 1)
    em.emit('asm volatile("cp.async.wait_group 0;" ::: "memory");', ind + 1)
    for si, expr in enumerate(stats):
        fold = flat[expr["fold"]]
        coord = coordinates(first_dot["ma"], em.shape[fold.out.name], "m_")
        coord.update(batch_indices)
        em.emit("#pragma unroll", ind + 1)
        em.emit(f"for (int j = 0; j < {row_slots}; ++j) {{", ind + 1)
        em.emit(f"const int m_ = warp + j * {em.nw}; float sum_ = stat{si}[j];", ind + 2)
        em.emit("for (int d = 16; d; d >>= 1) sum_ += __shfl_xor_sync(0xffffffff, sum_, d);", ind + 2)
        em.emit(f"if (lane == 0 && m_ < {stat_rows}) {em.ref(fold.out, coord)} += sum_;", ind + 2)
        em.emit("}", ind + 1)
    if stats:
        em.sync(ind + 1)
    for di, d in enumerate(selected["dots"]):
        fragments(d, di, False)
    if "epilogue" in selected:
        tail = flat[slice(*selected["epilogue"])]
        d = selected["dots"][0]
        seed = flat[d["fold"]].out

        def epilogue(j):
            coord = coordinates(d["ma"], em.shape[seed.name], "mr")
            coord.update(coordinates(d["na"], em.shape[seed.name], "nc"))
            coord.update(coordinates(batch, em.shape[seed.name], "bi"))
            for a, expr in coord.items():
                em.emit(f"const int c_{a} = {expr};", j)
            refs = {flat[x["fold"]].out.name: f"acc{di}[j][e]" for di, x in enumerate(selected["dots"])}
            emit_epilogue(em, tail, ctx, refs, j)
        fragments(d, 0, False, epilogue)
    em.sync(ind + 1)
    em.emit("}", ind)
    em.emit("}", ind)
    if "epilogue" in selected:
        for st in tail:
            if st.op == "SIGNAL":
                em.s_SIGNAL(st, ctx, ind)


HELPERS = r'''
__device__ __forceinline__ void ak_cp16(void* dst, const __nv_bfloat16* src, bool valid) {
  if (((uintptr_t)src & 15u) == 0) {
    unsigned address = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
  } else {
    *reinterpret_cast<uint4*>(dst) = valid ? ak_ld16(src) : make_uint4(0, 0, 0, 0);
  }
}
__device__ __forceinline__ void ak_cp16z(void* dst, const __nv_bfloat16* src, bool valid) {   // aligned; zero-fills
  unsigned address = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ak_cp16a(void* dst, const __nv_bfloat16* src) {   // src known 16-byte aligned
  unsigned address = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
}
template <int CH> __device__ __forceinline__ unsigned ak_swz(int row, int ch) {
  constexpr int mask = (CH < 8 ? CH : 8) - 1;
  return row * CH * 16 + (ch ^ (row & mask)) * 16;
}
template <bool TRANS> __device__ __forceinline__ void ak_ldm4(uint32_t* a, const void* ptr) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(ptr);
  if constexpr (TRANS)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ak_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
'''
