"""CPU construction of the regions and persistent scratch used by a serial library leaf."""
from __future__ import annotations

import math
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.mesh.regions import _runs, intersect, owned, with_axis
from autokernel.mesh.steps import out_layout, step_layout, step_source, step_x_ranges
from autokernel.mesh.transfer import derive_transfer


def _shape(region):
    return tuple(sum(hi - lo for lo, hi in ranges) for _, ranges in region)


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


def carried_spec(g, op, frag, machine):
    """Construct a regional kernel for outputs that are already raw sum fields."""
    from autokernel.codegen.general import EngineError, program_spec
    from autokernel.kernel.cost import kernel_time
    from autokernel.kernel.enum_kernel import enumerate_plans
    from autokernel.kernel.expr import Concat, Mask, Reduce, Restrict
    from autokernel.kernel.lower_ops import _leaf_axes, lower
    from autokernel.kernel.lower_plan import lower_plan

    desc = dict(frag.body.args)
    sp = frag.steps.plan
    rule = set(sp.out_rule.values())
    if (rule != {"accumulate"} and (rule != {"partial"} or desc["step_real"].merge_site != "carry")):
        return None
    if desc.get("merge_contract") is not None or any(g.tensors[t].dtype != "bf16" for t in op.inputs):
        return None
    widths = {sum(hi - lo for lo, hi in reg) for row in desc["x_ranges"] for reg in row}
    if len(widths) != 1 or not min(widths):
        return None
    tl = desc["tiling"].base()
    kg = lower(g, [op.name], {op.name: tl})
    if (kg.grouped or sp.axis not in kg.axes or set(kg.roots) != set(op.outputs)
            or any(not isinstance(r, Reduce) or r.op != "sum" or r.axis != sp.axis for r in kg.roots.values())
            or any(isinstance(n, (Mask, Concat, Restrict)) for n in kg.nodes())):
        return None
    width = next(iter(widths))
    sizes = dict(kg.axes, **{sp.axis: width})
    kg = replace(kg, axes=sizes, key=f"{kg.key}:{sp.axis}:{width}")
    # Confirm the named-axis ordering against the actual regional views, including composite ports.
    for rec in desc["ranks"]:
        saved = dict(rec)
        for direction in ("in_regions", "val_regions"):
            for (_, tensor), region in saved[direction]:
                axes = _leaf_axes(g, tensor)
                if any(a not in sizes for a in axes):
                    return None
                shape = tuple(math.prod(sizes[a] for a in g.leaf_axes(ax)) for ax, _ in region)
                if _shape(region) != shape:
                    return None
    if any(tuple(bt.axes) != _leaf_axes(g, t) for t, bt in kg.inputs.items()):
        return None
    hooks = (f"carry_in:{sp.axis}", f"carry_out:{sp.axis}")
    plans = enumerate_plans(kg, machine, hooks=hooks, quick=True, warp=True, topk=2)
    best = None
    for entry in plans.kept:
        plan = entry.plan
        if plan.engine != "warp" or plan.split > 1:
            continue
        program = lower_plan(plan)
        stage = next(s for s in program.stages if s.axis == sp.axis)
        direct = {st.out.name for st in program.all_stmts() if st.op == "LOAD"}
        if any(v.name not in direct for st in program.all_stmts() if st.op == "MMA" for v in st.args):
            continue
        if (any(f.kind != "sum" or f.norm for f in stage.fields)
                or len(program.epi) != len(op.outputs) or any(st.op != "STORE" for st in program.epi)
                or any(st.op != "STORE" for st in stage.post)):
            continue
        names = {st.args[0].name: st.attr["tensor"] for st in program.epi}
        if len(names) != len(stage.fields) or any(f.name not in names or f.axes != _leaf_axes(g, names[f.name]) for f in stage.fields):
            continue
        state = tuple((names[f.name], f"carry_in:{f.name}", f"carry_out:{f.name}") for f in stage.fields)
        program = replace(program, epi=[])
        try:
            spec = program_spec(program)
            seconds, _ = kernel_time(plan, machine, spec=spec)
        except (Illegal, EngineError):
            continue
        if best is None or seconds < best[0]:
            best = seconds, spec, state
    return best
