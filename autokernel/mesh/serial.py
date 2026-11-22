"""CPU construction of the regions and persistent scratch used by a serial library leaf."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from autokernel.mesh.ir import Illegal
from autokernel.mesh.regions import _runs, intersect, owned, with_axis
from autokernel.mesh.steps import out_layout, step_layout, step_source, step_x_ranges
from autokernel.mesh.transfer import derive_transfer


def _shape(region):
    return tuple(sum(hi - lo for lo, hi in ranges) for _, ranges in region)


def _logical_region(g, region):
    """Expand each physical dimension's runs into their logical-axis ranges."""
    out = {}
    for axis, spans in region:
        lead, *tail = g.leaf_axes(axis)
        stride = math.prod(g.axes[a].size for a in tail)
        if any(lo % stride or hi % stride for lo, hi in spans):
            raise Illegal("packed carry interval cuts a composite axis")
        out[lead] = tuple((lo // stride, hi // stride) for lo, hi in spans)
        out.update((a, ((0, g.axes[a].size),)) for a in tail)
    return out


def _copy(tile, sub):
    # The executor binds RegionCopy to actual tensors; reject impossible offset maps here.
    try:
        for axis, ranges in sub:
            _runs(dict(tile)[axis], ranges)
    except ValueError as error:
        raise Illegal(str(error)) from error
    return tile, sub


def _serial_state(g, op, tl, real, program, mover):
    """The existing SerialExec geometry/allocation pass, without torch, device state or allocation."""
    if mover not in ("ce", "nccl"):
        raise Illegal(f"{op.name}: unsupported serial mover {mover}")
    sp = program.plan
    c, T = sp.chunks, sp.T
    B = c + 2 if real.route == "neighbor" else 2
    tax = {t: g.tensor_axis_containing(t, sp.axis, op)[0] for t in op.inputs + op.outputs}
    attn = op.kind in ("attention", "attention_bwd")
    lse = op.kind == "attention" and op.spec.get("norm", "softmax") == "softmax" \
        and sp.out_rule[op.outputs[0]] in ("accumulate", "partial")
    partials = [o for o, rule in sp.out_rule.items() if rule == "partial"]
    accs = [o for o, rule in sp.out_rule.items() if rule == "accumulate"]
    site = real.merge_site if partials else None
    merge_contract = None
    if op.kind == "attention" and op.spec.get("norm", "softmax") == "softmax":
        from autokernel.mesh.partial import partial_contract
        from autokernel.mesh.frag import _contract_to_json
        from autokernel.codegen.fold import normalized_fields
        values = [o for o in op.outputs if o not in op.stats]
        stats = [o for o in op.outputs if o in op.stats]
        if len(values) != 1 or len(stats) != 1:
            raise Illegal(f"{op.name}: a normalized library leaf requires its value and statistic outputs")
        contract = partial_contract(g, op, values[0], op.spec.get("key_axis", "k"))
        try:
            _, _, value = normalized_fields(contract)
        except ValueError as error:
            raise Illegal(f"{op.name}: {error}") from error
        if value is None:
            raise Illegal(f"{op.name}: normalized serial output has no value field")
        merge_contract = _contract_to_json(contract)
    ce = mover == "ce" and real.route == "owner" and bool(sp.arrive) and T > c
    ce_push = mover == "ce" and site == "owner_acc" and T > c
    xr = {(r, s): step_x_ranges(g, sp, r, s) for r in range(g.mesh.world) for s in range(T)}
    need = {(r, s, t): with_axis(owned(g, step_layout(g, tl, t, s), r), tax[t], xr[r, s])
            for r in range(g.mesh.world) for s in range(T) for t in sp.arrive}
    transfers = {(s, t): derive_transfer(g, t, step_source(sp, tl, g, t, s, real.route), step_layout(g, tl, t, s))
                 for s in range(c, T) for t in sp.arrive}
    ranks = []
    for rank in range(g.mesh.world):
        grp = g.mesh.group(rank, sp.along)
        home = {t: owned(g, sp.ins_first[t], rank) for t in op.inputs}
        fin = {o: owned(g, out_layout(g, tl, o, real), rank) for o in op.outputs}
        base = {o: owned(g, out_layout(g, tl.base(), o), rank) for o in op.outputs}
        ins = {(s, t): need[rank, s, t] if t in sp.arrive else
               with_axis(home[t], tax[t], xr[rank, s]) if tax[t] else home[t]
               for s in range(T) for t in op.inputs}
        vals = {(s, o): with_axis(base[o], tax[o], xr[rank, s]) if tax[o] else base[o]
                for s in range(T) for o in op.outputs}
        fetches, pulls = {}, {}
        for s in range(c, T):
            for t in sp.arrive:
                src = {}
                for r in grp:
                    nd = need[r, s, t]
                    moves = [m for m in transfers[s, t].moves if m.dst == r and intersect(m.region, nd) is not None]
                    if len(moves) != 1 or intersect(moves[0].region, nd) != nd or moves[0].src not in grp:
                        raise Illegal(f"{op.name} {t} step {s}: rank {r} has {len(moves)} sources")
                    src[r] = moves[0].src
                dropped = {r for r in grp if real.route == "owner" and (r, s) in sp.skip}
                recv = None if rank in dropped else src[rank]
                owner = real.route == "owner" or s < 2 * c
                held = home[t] if owner else need[rank, s - c, t]
                sends = tuple((r, *_copy(held, need[r, s, t]), None if owner else (s - c) % B)
                              for r in grp if src[r] == rank and r not in dropped)
                fetches[s, t] = recv, sends, len(dropped) < len(grp)
                if recv is not None and real.route == "owner":
                    pulls[s, t] = _copy(owned(g, sp.ins_first[t], recv), need[rank, s, t])
        for (s, t), reg in ins.items():
            if t not in sp.arrive or s < c:
                _copy(home[t], reg)
        for (s, o), reg in vals.items():
            if sp.out_rule[o] == "store" or (o in partials and site == "collective"):
                _copy(fin[o], reg)
        allocations = []

        def alloc(name, shape, dtype, space="local"):
            allocations.append((name, tuple(shape), dtype, space))

        if T > c:
            for j, t in enumerate(sp.arrive):
                for slot in range(B):
                    alloc(f"stage:{j}:{slot}", _shape(need[rank, c, t]), g.tensors[t].dtype)
        for j, o in enumerate(op.outputs):
            if o in accs:
                alloc(f"acc:{j}", _shape(fin[o]), "fp32")
            size = max(math.prod(_shape(vals[s, o])) for s in range(T))
            dtype = "fp32" if attn or o in accs or o in partials else g.tensors[o].dtype
            alloc(f"work:{j}", (size,), dtype)
        packed, pack_dtype = [], None
        if partials and site != "collective":
            n = 0
            for o in partials:
                shape = _shape(vals[0, o])
                packed.append((o, n, shape))
                n += math.prod(shape)
            dtypes = {g.tensors[o].dtype for o in partials}
            pack_dtype = "fp32" if lse or site == "carry" or len(dtypes) > 1 else dtypes.pop()
            for name in ("pack:0", "pack:1", "rx"):
                alloc(name, (n,), pack_dtype)
            if ce_push:
                alloc("rx_all", ((T - c) * n,), pack_dtype, "symm")
                alloc("flags", (T,), "int32", "flags")
            if site == "owner_acc":
                for j, o in enumerate(op.outputs):
                    if o in partials:
                        alloc(f"acc:{j}", _shape(fin[o]), "fp32")
                        for s in range(c):
                            _copy(fin[o], with_axis(fin[o], tax[o], xr[rank, s]))
            else:
                for j in range(c):
                    alloc(f"carry:{j}", (n,), "fp32")
                for s in range(T - c, T):
                    for o in partials:
                        _copy(fin[o], vals[s, o])
        if merge_contract is not None:
            oo, lo = values[0], stats[0]
            sizes = {o: max(math.prod(_shape(reg)) for reg in (fin[o], *(vals[s, o] for s in range(T)))) for o in (oo, lo)}
            for prefix in (("merge", "delivery:merge") if site == "owner_acc" else ("merge",)):
                for name in ("m", "a", "b", "s", "input", "state"):
                    alloc(f"{prefix}:{name}", (sizes[lo],), "fp32")
                alloc(f"{prefix}:value", (max(sizes.values()),), "fp32")
                alloc(f"{prefix}:mask", ((sizes[lo] + 3) // 4,), "int32")
        ranks.append(tuple((k, tuple(v.items()) if isinstance(v, dict) else tuple(v)) for k, v in
                           dict(home=home, fin_reg=fin, base_reg=base, in_regions=ins, val_regions=vals,
                                fetches=fetches, pulls=pulls, allocations=allocations, packed=packed).items()))
    return dict(B=B, ce=ce, ce_push=ce_push, tax=tuple(tax.items()), ranks=tuple(ranks), merge_contract=merge_contract,
                x_ranges=tuple(tuple(xr[r, s] for s in range(T)) for r in range(g.mesh.world)))


@dataclass(frozen=True)
class CarriedKernel:
    seconds: float
    spec: dict
    state: tuple
    fields: tuple = ()            # (state key, named axes, shape, identity kind)
    finalize: dict | None = None
    finalize_seconds: float = 0.0
    bases: tuple = ()             # rank -> step -> packed mask position words


def _regional_positions(g, kg, desc, masks):
    """Project the frozen physical regions back to logical mask axes."""
    from autokernel.kernel.expr import Mask, replace as replace_expr
    axes = {a for m in masks for a in (m.row_axis, m.col_axis)}
    layouts = {}
    for name, port in kg.inputs.items():
        i, shape = 0, []
        for ax in g.tensors[name].axes:
            leaves = g.leaf_axes(ax)
            shape.append((ax, port.axes[i:i + len(leaves)], leaves))
            i += len(leaves)
        if i != len(port.axes):
            raise Illegal("regional input storage rank differs from the lowered operand")
        layouts[name] = tuple(shape)
    ranks = []
    for rec, steps in zip(desc["ranks"], desc["x_ranges"]):
        by_step = [dict() for _ in steps]
        for (s, tensor), region in dict(rec)["in_regions"]:
            expected = layouts[tensor]
            if tuple(a for a, _ in region) != tuple(a for a, _, _ in expected):
                raise Illegal("regional input storage order differs from the lowered operand")
            for (_, rs), (_, logical, physical) in zip(region, expected):
                if sum(hi - lo for lo, hi in rs) != math.prod(kg.axes[a] for a in logical):
                    raise Illegal("regional input size differs from the lowered operand")
                for axis in axes.intersection(logical):
                    if axis != logical[0]:
                        raise Illegal("a regional mask axis must lead its physical dimension")
                    stride = math.prod(g.axes[a].size for a in physical[1:])
                    if any(lo % stride or hi % stride for lo, hi in rs):
                        raise Illegal("a regional mask interval cuts a composite row")
                    spans = tuple((lo // stride, hi // stride) for lo, hi in rs)
                    if sum(hi - lo for lo, hi in spans) != kg.axes[axis]:
                        raise Illegal("a regional mask must cover the local logical axis")
                    prev = by_step[s].setdefault(axis, spans)
                    if prev != spans:
                        raise Illegal("multiple positions for one logical mask axis")
        if any(set(step) != axes for step in by_step):
            raise Illegal("regional mask axis has no input region")
        ranks.append(tuple(by_step))
    if not masks:
        return kg, ()
    count = {a: max(len(step[a]) for rank in ranks for step in rank) for a in axes}
    if any(m.row_map != ("block", 0) or m.col_map != ("block", 0) for m in masks):
        raise Illegal("mask already carries a non-global position map")
    bound = {m.id: Mask(m.x, m.row_axis, m.col_axis, ("regions", count[m.row_axis]),
                        ("regions", count[m.col_axis]), m.window) for m in masks}
    roots = dict(zip(kg.roots, replace_expr(list(kg.roots.values()), bound)))
    return replace(kg, outputs={n: roots[n] for n in kg.outputs}, stats={n: roots[n] for n in kg.stats}), tuple(ranks)


def _position_words(spec, ranks):
    if not ranks:
        return ()
    ports = spec.get("position_regions", ())
    out = []
    for rank in ranks:
        row = []
        for step in rank:
            words = [0] * spec["nbase"]
            for axis, at, count in ports:
                pos, pairs = 0, []
                for lo, hi in step[axis]:
                    pairs.append((pos + hi - lo, lo - pos))
                    pos += hi - lo
                for i, (end, delta) in enumerate(pairs + [pairs[-1]] * (count - len(pairs))):
                    words[at + 2 * i:at + 2 * i + 2] = (end, delta)
            row.append(tuple(words))
        out.append(tuple(row))
    return tuple(out)


def _carried_finalize(program, stage, denominator):
    from autokernel.kernel.tir import TStmt, TVal

    post = [st for st in stage.post if st.op != "STORE"]
    epi = post + program.epi
    if any(st.op not in ("CONST", "EW", "STORE") for st in epi):
        return None
    state = list(stage.pre)
    total, = (st.out for st in state if st.out.name == denominator)
    zero = TVal("carry_zero", "frag", ())
    empty = TVal("carry_empty", "frag", total.axes)
    safe = TVal("carry_total", "frag", total.axes)
    state.extend((TStmt("CONST", zero, attr={"value": 0.0}), TStmt("EW", empty, (total, zero), {"fn": "eq"}),
                  TStmt("EW", safe, (total, empty), {"fn": "add"})))
    epi = state + [replace(st, args=tuple(safe if a.name == denominator else a for a in st.args)) for st in epi]
    inputs = {st.attr["tensor"]: program.kg.inputs[st.attr["tensor"]] for st in stage.pre}
    return replace(program, kg=replace(program.kg, inputs=inputs), stages=[], epi=epi)


def carried_spec(g, op, frag, machine):
    """Construct a regional update and, for normalized fields, a separate finalizer."""
    from autokernel.codegen.general import EngineError, program_spec
    from autokernel.kernel.cost import kernel_time
    from autokernel.kernel.enum_kernel import enumerate_plans
    from autokernel.kernel.expr import Concat, Mask, Reduce, Restrict
    from autokernel.kernel.lower_ops import _leaf_axes, lower
    from autokernel.kernel.lower_plan import lower_plan

    from autokernel.codegen.fold import normalized_fields
    from autokernel.kernel.expr import walk

    desc = dict(frag.body.args)
    sp = frag.steps.plan
    rule = set(sp.out_rule.values())
    if (rule != {"accumulate"} and (rule != {"partial"} or desc["step_real"].merge_site != "carry")):
        return None
    normalized = desc.get("merge_contract") is not None
    if any(g.tensors[t].dtype != "bf16" for t in op.inputs):
        return None
    axes = {sp.axis} if rule == {"accumulate"} else set(sp.partial_axis.values())
    if len(axes) != 1:
        return None
    fold_axis, = axes
    widths = {sum(hi - lo for lo, hi in reg) for row in desc["x_ranges"] for reg in row}
    if len(widths) != 1 or not min(widths):
        return None
    tl = desc["tiling"].base()
    kg = lower(g, [op.name], {op.name: tl})
    nodes = list(walk(kg.roots.values()))
    if (kg.grouped or sp.axis not in kg.axes or fold_axis not in kg.axes or set(kg.roots) != set(op.outputs)
            or set(kg.inputs) != set(op.inputs) or any(isinstance(n, (Concat, Restrict)) for n in nodes)):
        return None
    if not normalized and any(not isinstance(r, Reduce) or r.op != "sum" or r.axis != fold_axis for r in kg.roots.values()):
        return None
    width = next(iter(widths))
    sizes = dict(kg.axes, **{sp.axis: width})
    kg = replace(kg, axes=sizes, key=f"{kg.key}:{sp.axis}:{width}")
    storage = {t: _leaf_axes(g, t) for t in op.outputs}
    for rec in desc["ranks"]:
        for (_, tensor), region in dict(rec)["val_regions"]:
            if any(a not in sizes for a in storage[tensor]):
                return None
            if _shape(region) != tuple(math.prod(sizes[a] for a in g.leaf_axes(ax)) for ax, _ in region):
                return None
    masks = [n for n in nodes if isinstance(n, Mask)]
    if len(masks) > 1 or masks and not normalized:
        return None
    kg, positions = _regional_positions(g, kg, desc, masks)
    hooks = (f"carry_in:{fold_axis}", f"carry_out:{fold_axis}")
    plans = enumerate_plans(kg, machine, hooks=hooks, quick=True, warp=True, topk=2,
                            required_tile="T6" if normalized else None)
    best = None
    for entry in plans.kept:
        plan = entry.plan
        if plan.engine != "warp" or plan.split > 1:
            continue
        program = lower_plan(plan)
        if len(program.stages) != 1 or program.stages[0].axis != fold_axis:
            continue
        stage = program.stages[0]
        finish, fields = None, ()
        if normalized:
            if {st.attr["tensor"] for st in program.epi if st.op == "STORE"} != set(op.outputs):
                continue
            try:
                maximum, denominator, value = normalized_fields(stage.contract)
            except ValueError:
                continue
            if value is None or {f.name for f in stage.fields} != {a.name for a in (maximum, denominator, value)}:
                continue
            finish = _carried_finalize(program, stage, denominator.name)
            if finish is None:
                continue
            names = {f.name: f"field:{i}" for i, f in enumerate(stage.fields)}
            fields = tuple((names[f.name], f.axes, tuple(sizes[a] for a in f.axes), f.kind) for f in stage.fields)
        else:
            direct = {st.out.name for st in program.all_stmts() if st.op == "LOAD"}
            if any(v.name not in direct for st in program.all_stmts() if st.op == "MMA" for v in st.args):
                continue
            if (any(f.kind != "sum" or f.norm for f in stage.fields)
                    or len(program.epi) != len(op.outputs) or any(st.op != "STORE" for st in program.epi)
                    or any(st.op != "STORE" for st in stage.post)):
                continue
            names = {st.args[0].name: st.attr["tensor"] for st in program.epi}
            if len(names) != len(stage.fields) or any(f.name not in names or f.axes != storage[names[f.name]] for f in stage.fields):
                continue
        state = tuple((names[f.name], f"carry_in:{f.name}", f"carry_out:{f.name}") for f in stage.fields)
        update = replace(stage, post=[st for st in stage.post if st.op == "STORE"])
        if normalized and any(st.op == "STORE" for st in stage.body):
            continue
        try:
            spec = program_spec(replace(program, stages=[update], epi=[]))
            seconds, _ = kernel_time(plan, machine, spec=spec)
            if normalized and "T6" not in spec["selection"]["tiles"]:
                continue
            finish_spec = program_spec(finish, storage) if finish is not None else None
            finish_seconds = kernel_time(plan, machine, spec=finish_spec)[0] if finish_spec else 0.0
        except (Illegal, EngineError):
            continue
        if best is None or seconds * sp.T + finish_seconds < best.seconds * sp.T + best.finalize_seconds:
            best = CarriedKernel(seconds, spec, state, fields, finish_spec, finish_seconds, _position_words(spec, positions))
    return best
