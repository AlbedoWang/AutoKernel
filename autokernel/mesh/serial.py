"""CPU construction of the regions and persistent scratch used by a serial library leaf."""
from __future__ import annotations

import math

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
    from autokernel.runtime.dispatch import _operand_size, attention_roles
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
        contract = partial_contract(g, op, op.outputs[0], op.spec.get("key_axis", "k"))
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
        allocations, stat4 = [], []

        def alloc(name, shape, dtype, space="local"):
            allocations.append((name, tuple(shape), dtype, space))

        if T > c:
            for j, t in enumerate(sp.arrive):
                for slot in range(B):
                    alloc(f"stage:{j}:{slot}", _shape(need[rank, c, t]), g.tensors[t].dtype)
        for j, o in enumerate(op.outputs):
            if o not in accs:
                continue
            shape = _shape(fin[o])
            if attn:
                axes, batch, head, seq, inner = attention_roles(g, op, o)
                sizes = {a: _operand_size(shape, g, op, o, a) for a in axes}
                shape = (math.prod(sizes[a] for a in batch), math.prod(sizes[a] for a in head),
                         *(sizes[a] for a in seq + inner))
                if len(shape) == 3:
                    stat4.append(o)
                    shape += (1,)
            alloc(f"acc4:{j}" if attn else f"acc:{j}", shape, "fp32")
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
            oo, lo = op.outputs
            sizes = {o: max(math.prod(_shape(reg)) for reg in (fin[o], *(vals[s, o] for s in range(T)))) for o in (oo, lo)}
            for prefix in (("merge", "delivery:merge") if site == "owner_acc" else ("merge",)):
                for name in ("m", "a", "b", "s", "input", "state"):
                    alloc(f"{prefix}:{name}", (sizes[lo],), "fp32")
                alloc(f"{prefix}:value", (max(sizes.values()),), "fp32")
                alloc(f"{prefix}:mask", ((sizes[lo] + 3) // 4,), "int32")
        ranks.append(tuple((k, tuple(v.items()) if isinstance(v, dict) else tuple(v)) for k, v in
                           dict(home=home, fin_reg=fin, base_reg=base, in_regions=ins, val_regions=vals,
                                fetches=fetches, pulls=pulls, allocations=allocations, packed=packed, stat4=stat4).items()))
    return dict(B=B, ce=ce, ce_push=ce_push, tax=tuple(tax.items()), ranks=tuple(ranks), merge_contract=merge_contract,
                x_ranges=tuple(tuple(xr[r, s] for s in range(T)) for r in range(g.mesh.world)))
