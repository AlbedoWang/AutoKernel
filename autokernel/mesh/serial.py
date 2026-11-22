"""CPU construction of the regions and persistent scratch used by a serial library leaf."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from autokernel.mesh.ir import Illegal
from autokernel.mesh.regions import _runs, owned, region_copy, subset, with_axis
from autokernel.mesh.steps import out_layout, step_layout, step_x_ranges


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
        return region_copy(tile, sub)
    except ValueError as error:
        raise Illegal(str(error)) from error


def _serial_fetch_sources(program, homes, slots):
    """Match each send to its owner's tile or a region still held in the sender's staging slots."""
    staged = {rank: {} for rank in homes}
    for s in range(program.T):
        arrivals = {}
        for rank in homes:
            arrivals[rank] = {}
            for piece in program.steps[rank][s].fetch:
                slot = piece.slot if piece.slot is not None else s % slots
                key = piece.tensor, slot
                arrivals[rank][key] = piece.region
                # The collective can overwrite this slot while sending.
                staged[rank].pop(key, None)
        for row in program.steps.values():
            for piece in row[s].fetch:
                rank, = piece.src
                if rank not in homes:
                    continue
                home = homes[rank][piece.tensor]
                if subset(piece.region, home):
                    yield s, piece, home, None
                    continue
                for (tensor, slot), region in staged[rank].items():
                    if tensor == piece.tensor and subset(piece.region, region):
                        yield s, piece, region, slot
                        break
                else:
                    raise Illegal(f"{piece.tensor} step {s}: rank {rank} does not hold its send region")
        for rank, received in arrivals.items():
            staged[rank].update(received)


def _attention_merge_shapes(stat, value, prefix="merge"):
    """Scratch for folding normalized value/statistic rectangles on the host backend."""
    stats = tuple((f"{prefix}:{name}", (stat,), "fp32") for name in ("m", "a", "b", "s", "input", "state"))
    return (*stats, (f"{prefix}:value", (max(stat, value),), "fp32"),
            (f"{prefix}:mask", ((stat + 3) // 4,), "int32"))


def _serial_state(g, op, tl, real, program, mover):
    """The existing SerialExec geometry/allocation pass, without torch, device state or allocation."""
    from autokernel.mesh.frag import _contract_to_json
    from autokernel.mesh.partial import _serial_normalizer
    from autokernel.runtime.dispatch import _regional_output_dtype

    if mover not in ("ce", "nccl"):
        raise Illegal(f"{op.name}: unsupported serial mover {mover}")
    sp = program.plan
    c, T = sp.chunks, sp.T
    B = c + 2 if real.route == "neighbor" else 2
    tax = {t: g.tensor_axis_containing(t, sp.axis, op)[0] for t in op.inputs + op.outputs}
    partials = [o for o, rule in sp.out_rule.items() if rule == "partial"]
    accs = [o for o, rule in sp.out_rule.items() if rule == "accumulate"]
    site = real.merge_site if partials else None
    contract = _serial_normalizer(g, op, sp)
    merge_contract = _contract_to_json(contract) if contract is not None else None
    ce = mover == "ce" and real.route == "owner" and bool(sp.arrive) and T > c
    ce_push = mover == "ce" and site == "owner_acc" and T > c
    xr = {(r, s): step_x_ranges(g, sp, r, s) for r in range(g.mesh.world) for s in range(T)}
    need = {(r, s, t): with_axis(owned(g, step_layout(g, tl, t, s), r), tax[t], xr[r, s])
            for r in range(g.mesh.world) for s in range(T) for t in sp.arrive}
    home_tiles = [{t: owned(g, sp.ins_first[t], rank) for t in op.inputs} for rank in range(g.mesh.world)]
    send_counts = {}
    for s, piece, held, slot in _serial_fetch_sources(program, dict(enumerate(home_tiles)), B):
        copy = _copy(held, piece.region)
        if ce and slot is not None:
            raise Illegal(f"{piece.tensor} step {s}: CE fetch requires the owner's tile")
        if not ce:
            key = piece.src[0], s, piece.tensor
            send_counts[key] = send_counts.get(key, 0) + math.prod(copy["shape"])
    send_capacity = [{} for _ in home_tiles]
    for (source, _, tensor), count in send_counts.items():
        dtype = g.tensors[tensor].dtype
        capacity = send_capacity[source]
        capacity[dtype] = max(capacity.get(dtype, 0), count)

    ranks = []
    for rank in range(g.mesh.world):
        home = home_tiles[rank]
        fin = {o: owned(g, out_layout(g, tl, o, real), rank) for o in op.outputs}
        base = {o: owned(g, out_layout(g, tl.base(), o), rank) for o in op.outputs}
        ins = {(s, t): need[rank, s, t] if t in sp.arrive else
               with_axis(home[t], tax[t], xr[rank, s]) if tax[t] else home[t]
               for s in range(T) for t in op.inputs}
        vals = {(s, o): with_axis(base[o], tax[o], xr[rank, s]) if tax[o] else base[o]
                for s in range(T) for o in op.outputs}
        dense = {}
        for (s, t), reg in ins.items():
            if t not in sp.arrive or s < c:
                copy = _copy(home[t], reg)
                if any(len(runs) > 1 for runs in copy["runs"]):
                    dense[t] = copy["shape"]
        for (s, o), reg in vals.items():
            if sp.out_rule[o] == "store" or (o in partials and site == "collective"):
                _copy(fin[o], reg)
        allocations = []

        def alloc(name, shape, dtype, space="local"):
            allocations.append((name, tuple(shape), dtype, space))

        for t, shape in dense.items():
            alloc(f"dense:{t}", shape, g.tensors[t].dtype)
        for dtype, count in sorted(send_capacity[rank].items()):
            alloc(f"fetch:send:{dtype}", (count,), dtype)
        if T > c:
            for j, t in enumerate(sp.arrive):
                for slot in range(B):
                    alloc(f"stage:{j}:{slot}", _shape(need[rank, c, t]), g.tensors[t].dtype)
        for j, o in enumerate(op.outputs):
            if o in accs:
                alloc(f"acc:{j}", _shape(fin[o]), "fp32")
            size = max(math.prod(_shape(vals[s, o])) for s in range(T))
            dtype = _regional_output_dtype(op, g.tensors[o].dtype, sp.out_rule[o])
            alloc(f"work:{j}", (size,), dtype)
        packed, pack_dtype = [], None
        if partials and site != "collective":
            n = 0
            for o in partials:
                shape = _shape(vals[0, o])
                packed.append((o, n, shape))
                n += math.prod(shape)
            dtypes = {g.tensors[o].dtype for o in partials}
            pack_dtype = "fp32" if contract is not None or site == "carry" or len(dtypes) > 1 else dtypes.pop()
            for name in ("pack:0", "pack:1", "rx"):
                alloc(name, (n,), pack_dtype)
            if ce_push:
                alloc("rx_all", ((T - c) * n,), pack_dtype, "symm")
                alloc("flags", (T,), "int32", "flags")
            if site == "owner_acc":
                for j, o in enumerate(op.outputs):
                    if o in partials:
                        alloc(f"acc:{j}", _shape(fin[o]), "fp32")
                        # Every sender delivers one of this owner's output chunks.
                        copies = [_copy(fin[o], vals[s, o]) for s in range(c)]
                        if contract is not None:
                            size = max((math.prod(copy["shape"]) for copy in copies
                                        if any(len(runs) > 1 for runs in copy["runs"])), default=0)
                            if size:
                                alloc(f"delivery:target:{j}", (size,), "fp32")
            else:
                for j in range(c):
                    alloc(f"carry:{j}", (n,), "fp32")
                for s in range(T - c, T):
                    for o in partials:
                        _copy(fin[o], vals[s, o])
        if merge_contract is not None:
            oo, = (o for o in op.outputs if o not in op.stats)
            lo, = (o for o in op.outputs if o in op.stats)
            sizes = {o: max(math.prod(_shape(reg)) for reg in (fin[o], *(vals[s, o] for s in range(T)))) for o in (oo, lo)}
            for prefix in (("merge", "delivery:merge") if site == "owner_acc" else ("merge",)):
                for name, shape, dtype in _attention_merge_shapes(sizes[lo], sizes[oo], prefix):
                    alloc(name, shape, dtype)
        ranks.append(tuple((k, tuple(v.items()) if isinstance(v, dict) else tuple(v)) for k, v in
                           dict(home=home, fin_reg=fin, base_reg=base, in_regions=ins, val_regions=vals,
                                allocations=allocations, packed=packed).items()))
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


def _mask_axis_reads(g, mask, rename=None):
    """Logical mask axes and the storage axes that supply their positions."""
    from autokernel.kernel.expr import Tensor, walk
    from autokernel.mesh.semantics import _leaf_axes

    axes = {mask.row_axis, mask.col_axis}
    rename = rename or {}
    for node in walk(mask.x):
        if isinstance(node, Tensor) and axes.intersection(node.axes):
            name = rename.get(node.name, node.name)
            storage = _leaf_axes(g, name)
            if len(storage) != len(node.axes):
                raise Illegal(f"{name}: mask read does not match its storage rank")
            for logical, physical in zip(node.axes, storage):
                if logical in axes:
                    yield name, logical, physical


def _project_mask_axes(g, sizes, positions, region, reads):
    physical = _logical_region(g, region)
    for axis, storage in reads:
        spans = physical[storage]
        if sum(hi - lo for lo, hi in spans) != sizes[axis]:
            raise Illegal("a regional mask must cover the local logical axis")
        if positions.setdefault(axis, spans) != spans:
            raise Illegal("multiple positions for one logical mask axis")


def _regional_positions(g, kg, desc, masks):
    """Project the frozen physical regions through each mask operand's read view."""
    from autokernel.kernel.expr import Mask, replace as replace_expr

    if not masks:
        return kg, ()
    axes = {a for m in masks for a in (m.row_axis, m.col_axis)}
    reads = {}
    for m in masks:
        for name, axis, storage in _mask_axis_reads(g, m):
            reads.setdefault(name, set()).add((axis, storage))
    ranks = []
    for rec, steps in zip(desc["ranks"], desc["x_ranges"]):
        by_step = [dict() for _ in steps]
        for (s, tensor), region in dict(rec)["in_regions"]:
            if tensor in reads:
                _project_mask_axes(g, kg.axes, by_step[s], region, reads[tensor])
        if any(set(step) != axes for step in by_step):
            raise Illegal("regional mask axis has no input region")
        ranks.append(tuple(by_step))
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


def _carried_finalize(program, stage, denominator, invariants):
    from autokernel.kernel.tir import TStmt, TVal

    ports = {f"carry_in:{f.name}" for f in stage.fields}
    state = [st for st in stage.pre if st.op == "LOAD" and st.attr["tensor"] in ports]
    if {st.attr["tensor"] for st in state} != ports:
        return None
    epi = [st for st in stage.post if st.op != "STORE"] + program.epi
    values = {st.out.name for st in state}
    inputs = {st.attr["tensor"]: program.kg.inputs[st.attr["tensor"]] for st in state}
    for st in epi:
        if st.op == "LOAD":
            tensor = st.attr["tensor"]
            if tensor not in invariants or st.attr["mover"] != "direct":
                return None
            inputs[tensor] = program.kg.inputs[tensor]
        elif st.op not in ("CONST", "EW", "STORE"):
            return None
        if any(a.name not in values for a in st.args):
            return None
        if st.out is not None:
            values.add(st.out.name)
    if denominator is not None:
        total, = (st.out for st in state if st.out.name == denominator)
        zero = TVal("carry_zero", "frag", ())
        empty = TVal("carry_empty", "frag", total.axes)
        safe = TVal("carry_total", "frag", total.axes)
        state.extend((TStmt("CONST", zero, attr={"value": 0.0}), TStmt("EW", empty, (total, zero), {"fn": "eq"}),
                      TStmt("EW", safe, (total, empty), {"fn": "add"})))
        epi = [replace(st, args=tuple(safe if a.name == denominator else a for a in st.args)) for st in epi]
    return replace(program, kg=replace(program.kg, inputs=inputs), stages=[], epi=state + epi)


def carried_spec(g, op, frag, machine):
    """Construct a regional update and the epilogue that consumes its completed state."""
    from autokernel.codegen.general import EngineError, program_spec
    from autokernel.kernel.cost import kernel_time
    from autokernel.kernel.enum_kernel import enumerate_plans
    from autokernel.kernel.expr import Concat, Mask, Restrict, Tensor
    from autokernel.kernel.lower_ops import _leaf_axes, lower, out_axes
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
    width = next(iter(widths))
    sizes = dict(kg.axes, **{sp.axis: width})
    kg = replace(kg, axes=sizes, key=f"{kg.key}:{sp.axis}:{width}")
    storage = {t: out_axes(g, kg, t) for t in op.outputs}
    views = {t: {bt.axes} for t, bt in kg.inputs.items()}
    for node in nodes:
        if isinstance(node, Tensor):
            if node.name not in views:
                return None
            views[node.name].add(node.axes)
    input_shapes = {t: {tuple(sizes[a] for a in view) for view in axes} for t, axes in views.items()}
    invariants = {t for t, axes in views.items() if all(sp.axis not in view and fold_axis not in view for view in axes)}
    for rec in desc["ranks"]:
        saved = dict(rec)
        home = dict(saved["home"])
        for (_, tensor), region in saved["in_regions"]:
            shape = _shape(tuple(_logical_region(g, region).items()))
            if input_shapes[tensor] != {shape}:
                return None
            if region != home[tensor]:
                invariants.discard(tensor)
        for (_, tensor), region in saved["val_regions"]:
            if any(a not in sizes for a in storage[tensor]):
                return None
            extents = dict(zip(_leaf_axes(g, tensor), (sizes[a] for a in storage[tensor])))
            if _shape(region) != tuple(math.prod(extents[a] for a in g.leaf_axes(ax)) for ax, _ in region):
                return None
    masks = [n for n in nodes if isinstance(n, Mask)]
    if len(masks) > 1 or masks and not normalized:
        return None
    kg, positions = _regional_positions(g, kg, desc, masks)
    hooks = (f"carry_in:{fold_axis}", f"carry_out:{fold_axis}")
    plans = enumerate_plans(kg, machine, hooks=hooks, quick=True, topk=2)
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
        stores = [st for st in program.epi if st.op == "STORE"]
        if len(stores) != len(op.outputs) or {st.attr["tensor"] for st in stores} != set(op.outputs):
            continue
        total = None
        if normalized:
            try:
                maximum, denominator, value = normalized_fields(stage.contract)
            except ValueError:
                continue
            if value is None or {f.name for f in stage.fields} != {a.name for a in (maximum, denominator, value)}:
                continue
            total = denominator.name
        elif any(f.kind not in ("sum", "max") or f.norm for f in stage.fields):
            continue
        direct = {st.args[0].name: st.attr["tensor"] for st in stores}
        if (not normalized and len(stores) == len(program.epi) and len(direct) == len(stage.fields)
                and all(st.op == "STORE" for st in stage.post)
                and all(f.kind == "sum" and f.name in direct and f.axes == storage[direct[f.name]] for f in stage.fields)):
            names = direct
        else:
            finish = _carried_finalize(program, stage, total, invariants)
            if finish is None:
                continue
            names = {f.name: f"field:{i}" for i, f in enumerate(stage.fields)}
            fields = tuple((names[f.name], f.axes, tuple(sizes[a] for a in f.axes), f.kind) for f in stage.fields)
        state = tuple((names[f.name], f"carry_in:{f.name}", f"carry_out:{f.name}") for f in stage.fields)
        regional_stage = replace(stage, post=[st for st in stage.post if st.op == "STORE"])
        update = replace(program, stages=[regional_stage], epi=[])
        loads = {st.attr["tensor"] for st in update.all_stmts() if st.op == "LOAD"}
        inputs = {t: port for t, port in program.kg.inputs.items() if t in loads}
        if loads != inputs.keys() or not {src for _, src, _ in state} <= loads:
            continue
        try:
            spec = program_spec(replace(update, kg=replace(update.kg, inputs=inputs)))
            if set(spec["outputs"]) != {dest for _, _, dest in state} or set(spec["inputs"]) != loads:
                continue
            seconds, _ = kernel_time(plan, machine, spec=spec)
            finish_spec = program_spec(finish, storage) if finish is not None else None
            finish_seconds = kernel_time(plan, machine, spec=finish_spec)[0] if finish_spec else 0.0
        except (Illegal, EngineError):
            continue
        if best is None or seconds * sp.T + finish_seconds < best.seconds * sp.T + best.finalize_seconds:
            best = CarriedKernel(seconds, spec, state, fields, finish_spec, finish_seconds, _position_words(spec, positions))
    return best
