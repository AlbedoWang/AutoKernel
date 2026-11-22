"""T3 regions over mma.sync's four fp32 accumulator values per lane."""
from __future__ import annotations

import math

from autokernel.codegen.fold import fold_max_stmts, fold_sum_stmt


def match(stmts, start, shapes, fields, uses, index, threads):
    mma = stmts[start]
    a, b = mma.args
    k = mma.attr["k"]
    batch = tuple(x for x in mma.out.axes if x in a.axes and x in b.axes)
    ma = tuple(x for x in a.axes if x != k and x not in batch)
    na = tuple(x for x in b.axes if x != k and x not in batch)
    if not ma or not na or any(v.dtype != "fp32" for v in (*mma.args, mma.out)):
        return None
    matrix = mma.out.axes
    row = tuple(x for x in matrix if x not in na)
    produced = {mma.out.name: mma.out}
    stores = set()
    j = start + 1
    while j < len(stmts):
        st = stmts[j]
        if stores and st.op not in ("STORE", "SIGNAL"):
            break
        if st.op == "CONST":
            pass
        elif st.op == "EW":
            if (st.out.dtype != "fp32" or st.out.axes not in (matrix, row) or st.attr["fn"] in ("concat", "restrict")
                    or any(v.dtype != "fp32" or not set(v.axes) <= set(st.out.axes) for v in st.args)):
                break
            produced[st.out.name] = st.out
        elif st.op == "RED":
            if (len(na) != 1 or st.attr["along"] != na[0] or st.args[0].axes != matrix
                    or st.args[0].name not in produced or st.out.axes != row or st.out.dtype != "fp32"):
                break
            produced[st.out.name] = st.out
        elif st.op == "FOLD":
            if (st.args[0].name not in produced or st.out.axes != st.args[0].axes or st.out.axes not in (row, matrix)
                    or st.out.dtype != "fp32" or st.attr["kind"] == "max" and st.out.axes != row):
                break
            dependencies = list(st.attr.get("coupled", ()))
            if st.attr.get("norm"):
                dependencies.append(st.attr["norm"])
            if any(name not in fields for name in dependencies):
                break
            if len({fields[name].g for name in st.attr.get("coupled", ())}) > 1:
                break
            if any(not set(row) <= set(fields[name].axes) for name in st.attr.get("coupled", ())):
                break
            if st.attr.get("norm") and not set(fields[st.attr["norm"]].axes) <= set(st.out.axes):
                break
        elif st.op == "STORE":
            if (st.args[0].name not in produced or st.args[0].axes != tuple(st.attr["axes"])
                    or set(st.attr["storage"]) != set(st.attr["axes"])
                    or st.attr.get("mover", "direct") not in ("direct", "acc", "push", "progress")
                    or st.attr["tensor"] in stores):
                break
            stores.add(st.attr["tensor"])
        elif st.op == "SIGNAL":
            if st.attr["tensor"] not in stores:
                break
        else:
            break
        j += 1
    region = stmts[start:j]
    if not any(st.op in ("EW", "RED", "FOLD", "STORE") for st in region[1:]):
        return None
    M, N, K = math.prod(shapes[a.name][x] for x in ma), math.prod(shapes[b.name][x] for x in na), shapes[a.name][k]
    mp, np, kb = math.ceil(M / 16) * 16, math.ceil(N / 8) * 8, min(64, math.ceil(K / 16) * 16)
    slots = math.ceil((mp // 16) * (np // 8) / (threads // 32))
    ids = {id(st) for st in region}
    internal = {name for name in produced if uses.get(name, set()) <= ids}
    last = {name: max([i for i, st in enumerate(region) if any(a.name == name for a in st.args)] + [0])
            if name in internal else len(region) for name in produced}
    live, peak = {}, 0
    for i, st in enumerate(region):
        if st.out is not None and st.op in ("MMA", "EW", "RED"):
            live[st.out.name] = slots * (4 if st.out.axes == matrix else 2)
        peak = max(peak, sum(live.values()))
        live = {name: n for name, n in live.items() if last[name] > i}
    if peak + 48 > 255:
        return None
    scratch = max(2 * (mp + math.ceil(N / 16) * 16) * kb, 4 * mp * (np // 8))
    return dict(start=index[id(mma)], end=index[id(region[-1])] + 1, ma=ma, na=na, batch=batch,
                M=M, N=N, K=K, mp=mp, np=np, kb=kb, slots=slots, scratch=scratch,
                registers=tuple(sorted(internal)), regs=48 + peak)


def emit(em, selected, region, ctx, ind):
    """Called inside the seed MMA's batch loop, with FR_<seed>[slot][4] still in registers."""
    seed = region[0].out
    matrix, ma, na = seed.axes, selected["ma"], selected["na"]
    row = tuple(a for a in matrix if a not in na)
    nt, slots = selected["np"] // 8, selected["slots"]
    blocks = selected["mp"] // 16 * nt
    values = {seed.name: seed}

    def lanes(value, body):
        is_row = value.axes == row
        em.emit("#pragma unroll", ind)
        em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind)
        em.emit(f"const int t = threadIdx.x / 32 + j * {em.nw}, lane = threadIdx.x & 31;", ind + 1)
        em.emit("#pragma unroll", ind + 1)
        em.emit(f"for (int e = 0; e < {2 if is_row else 4}; ++e) {{", ind + 1)
        row_part = "e" if is_row else "e / 2"
        em.emit(f"const int mr = t / {nt} * 16 + (lane >> 2) + ({row_part}) * 8;", ind + 2)
        if not is_row:
            em.emit(f"const int nc = t % {nt} * 8 + (lane & 3) * 2 + (e & 1);", ind + 2)
        guard = f"t < {blocks} && mr < {selected['M']}" + ("" if is_row else f" && nc < {selected['N']}")
        em.emit(f"if ({guard}) {{", ind + 2)
        for axes, expr in ((ma, "mr"), (na, "nc")):
            if is_row and axes == na:
                continue
            stride = 1
            for a in reversed(axes):
                em.emit(f"const int c_{a} = ({expr}) / {stride} % {em.shape[seed.name][a]};", ind + 3)
                stride *= em.shape[seed.name][a]
        body(ind + 3, is_row)
        em.emit("}", ind + 2)
        em.emit("}", ind + 1)
        em.emit("}", ind)

    def refs(is_row):
        return {name: f"FR_{name}[j][{'e / 2' if v.axes == row and not is_row else 'e'}]"
                for name, v in values.items()}

    for st in region[1:]:
        if st.op == "SIGNAL":
            continue
        if st.op == "CONST":
            em.s_CONST(st, ctx, ind)
            continue
        if st.op in ("EW", "RED"):
            values[st.out.name] = st.out
            em.emit(f"float FR_{st.out.name}[{slots}][{2 if st.out.axes == row else 4}];", ind)
        if st.op == "EW":
            printer = em.ew_body(st, ctx)

            def element(j, is_row):
                previous, em.reg_refs = em.reg_refs, refs(is_row)
                printer(j)
                em.reg_refs = previous
            lanes(st.out, element)
        elif st.op == "RED":
            maximum = st.attr["op"] == "max"
            initial = "(-INFINITY)" if maximum else "0.f"

            def combine(a, b):
                return f"fmaxf({a}, {b})" if maximum else f"({a} + {b})"
            em.emit("#pragma unroll", ind)
            em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind)
            em.emit(f"const int t = threadIdx.x / 32 + j * {em.nw}, lane = threadIdx.x & 31;", ind + 1)
            em.emit(f"if (t < {blocks}) {{", ind + 1)
            em.emit("#pragma unroll", ind + 2)
            em.emit("for (int r = 0; r < 2; ++r) {", ind + 2)
            em.emit(f"float v = {initial};", ind + 3)
            em.emit("#pragma unroll", ind + 3)
            em.emit("for (int c = 0; c < 2; ++c) {", ind + 3)
            em.emit(f"if (t / {nt} * 16 + (lane >> 2) + r * 8 < {selected['M']} && "
                    f"t % {nt} * 8 + (lane & 3) * 2 + c < {selected['N']}) "
                    f"v = {combine('v', f'FR_{st.args[0].name}[j][r * 2 + c]')};", ind + 4)
            em.emit("}", ind + 3)
            for shift in (1, 2):
                em.emit(f"v = {combine('v', f'__shfl_xor_sync(0xffffffffu, v, {shift})')};", ind + 3)
            em.emit("if ((lane & 3) == 0) reinterpret_cast<float*>(SX)[t * 16 + (lane >> 2) + r * 8] = v;", ind + 3)
            em.emit("}", ind + 2)
            em.emit("}", ind + 1)
            em.emit("}", ind)
            em.sync(ind)
            em.emit("#pragma unroll", ind)
            em.emit(f"for (int j = 0; j < {slots}; ++j) {{", ind)
            em.emit(f"const int t = threadIdx.x / 32 + j * {em.nw}, lane = threadIdx.x & 31;", ind + 1)
            em.emit(f"if (t < {blocks}) {{", ind + 1)
            em.emit("#pragma unroll", ind + 2)
            em.emit("for (int r = 0; r < 2; ++r) {", ind + 2)
            em.emit(f"float v = {initial};", ind + 3)
            em.emit(f"for (int n = 0; n < {nt}; ++n) v = "
                    f"{combine('v', f'reinterpret_cast<const float*>(SX)[(t / {nt} * {nt} + n) * 16 + (lane >> 2) + r * 8]')};", ind + 3)
            em.emit(f"FR_{st.out.name}[j][r] = v;", ind + 3)
            em.emit("}", ind + 2)
            em.emit("}", ind + 1)
            em.emit("}", ind)
            em.sync(ind)
        elif st.op == "FOLD":
            maximum = st.attr["kind"] == "max"
            if maximum:
                base = next((em.field_g[name] for name in st.attr.get("coupled", ())), "exp")
                em.emit(f"float* SC_{st.out.name} = reinterpret_cast<float*>(SX + {em.scratch_scale(st.out)});", ind)

            def update(j, is_row):
                if is_row:
                    em.emit(f"if (t % {nt} == 0 && (lane & 3) == 0) {{", j)
                    j += 1
                v = refs(is_row)[st.args[0].name]
                if maximum:
                    off = " + ".join(f"c_{a} * {n}" for a, n in em.strides(st.out).items()) or "0"
                    for line in fold_max_stmts(em.ref(st.out), v, f"SC_{st.out.name}[{off}]", base):
                        em.emit(line, j)
                else:
                    norm = em.ref(em.field_val[st.attr["norm"]]) if st.attr.get("norm") else None
                    em.emit(fold_sum_stmt(em.ref(st.out), v, norm=norm), j)
                if is_row:
                    em.emit("}", j - 1)
            lanes(st.out, update)
            em.sync(ind)
            if maximum:
                em.rescale_fields(st, ind, fixed=selected["batch"])
        elif st.op == "STORE":
            printer = em.store_body(st, ctx)

            def output(j, is_row):
                if is_row:
                    em.emit(f"if (t % {nt} == 0 && (lane & 3) == 0) {{", j)
                    j += 1
                previous, em.reg_refs = em.reg_refs, refs(is_row)
                printer(j)
                em.reg_refs = previous
                if is_row:
                    em.emit("}", j - 1)
            lanes(st.args[0], output)
        else:
            raise ValueError(f"unsupported fragment statement {st.op}")
    # Values used after this region retain the existing named-axis shared-memory contract.
    for name, value in values.items():
        if name in selected["registers"]:
            continue

        def store(j, is_row, value=value):
            guard = f"if (t % {nt} == 0 && (lane & 3) == 0) " if is_row else ""
            em.emit(f"{guard}{em.ref(value)} = FR_{value.name}[j][e];", j)
        lanes(value, store)
    em.sync(ind)
