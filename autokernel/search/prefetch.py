"""L2 residency alternatives and their per-consumer local transfers."""
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from functools import cache
from itertools import combinations
from math import isclose

from autokernel.kernel.cost import _program_time
from autokernel.mesh.frag import prefetch_bytes, xfer_frag
from autokernel.mesh.ir import Illegal, Unsupported, alloc_bytes
from autokernel.mesh.schedule import Realization
from autokernel.price.frag import _priced
from autokernel.price.leaf import op_time
from autokernel.price.serial import serial_time
from autokernel.price.steps import hook_time
from autokernel.runtime.dispatch import _saved_library_op
from autokernel.search.real import Real
from autokernel.search.repeated import CandidateOccurrence


def enabled(machine):
    """L2 prefetch is part of the space on every machine with the mover"""
    return "hbm_l2_prefetch" in machine.movers


def _operands(spec):
    stats = spec["stats"]
    return {stats["operands"][i]["name"] for row in stats["meta"]["tiles"]
            if row["loaded"] and row["iters"]
            for i in ((row["operand"],) if "operand" in row else tuple(i for i, _ in row.get("operands", ())))}


def _io_bytes(g, cand):
    return sum(alloc_bytes(g, lay) for lay in cand.ins.values()) + sum(cand.out_bytes.values())


def _landed(machine, nbytes):
    """the share of the cold -> warm read-time gap an L2 prefetch of nbytes closes (the mover's measured landing
    table, autokernel/probes/l2.py; the last measured share beyond it)"""
    import math
    tab = machine.movers["hbm_l2_prefetch"].landing
    if not tab or nbytes <= tab[0][0]:
        return tab[0][1] if tab else 0.0
    for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
        if nbytes <= x1:
            return y0 + (y1 - y0) * math.log(nbytes / x0) / math.log(x1 / x0)
    return tab[-1][1]


def _partly(cold, warm, landed):
    return cold - landed * (cold - warm)


def _price(g, cand, machine, table, resident=()):
    """Price a candidate's bound execution with a different input residency: the warm execution's gain over the cold
    one, scaled by the share of it the prefetch lands (_landed)."""
    template = cand.template if isinstance(cand, CandidateOccurrence) else cand
    frag = template.frag
    args = dict(frag.body.args)
    landed = _landed(machine, sum(prefetch_bytes(g, cand.ins[t], machine) for t in resident)) if resident else 0.0
    if frag.body.impl == "gen":
        names = {actual: t for t, actual in cand.names.items()} if cand is not template else {}
        cold_body, cold_detail = _program_time(args["spec"], machine, "sm90")
        body, detail = _program_time(args["spec"], machine, "sm90",
                                     resident_inputs={names.get(t, t) for t in resident})
        body, t_hbm = _partly(cold_body, body, landed), _partly(cold_detail["t_hbm"], detail["t_hbm"], landed)
        hooks, world, chunks, kwargs = template.kernel.hook_ctx
        time, link = hook_time(hooks, body, machine, W=world, chunks=chunks, **kwargs)
        return time, link, min(time, t_hbm)

    op = g.op_by_name(cand.op)
    weight_residency = "warm" if resident else "rotation"
    hbm = machine.memories["hbm"].peak
    if frag.steps is None:
        cold = op_time(g, op, cand.tiling, machine, table)
        time = _partly(cold, op_time(g, op, cand.tiling, machine, table, weight_residency=weight_residency), landed)
        saved = landed * sum(prefetch_bytes(g, cand.ins[t], machine) for t in resident)
        return time, 0.0, min(time, (_io_bytes(g, cand) - saved) / hbm)
    if frag.steps.source != "serial":
        raise Unsupported(f"{cand.op}: warm pricing for a library candidate with an absorbed edge")
    step = cand.step_real
    real = Real(cand.step_mover, "step", step.route, step.merge_site)
    def serial(residency):
        return serial_time(g, op, cand.tiling, frag.steps.plan, real, machine, table, B=args["B"], program=frag.steps,
                           ranks=args["ranks"], impl=frag.body.impl, weight_residency=residency)[:2]
    time, link = serial(weight_residency)
    if resident:
        cold, cold_link = serial("rotation")
        time, link = _partly(cold, time, landed), _partly(cold_link, link, landed)
    # Keep the serial candidate's HBM charge. Its footprint includes the step program's traffic.
    return time, link, min(cand.time if resident else time, _io_bytes(g, cand) / hbm)


def extend(problem, machine, table):
    """Extend the original columns in place, retaining their identities and relative order."""
    p, g = problem, problem.g
    mover = machine.movers["hbm_l2_prefetch"]
    p.l2_budget = int(machine.gpu.l2_usable_frac * machine.gpu.l2_bytes)
    p.l2_gamma = machine.gamma("hbm_528", "hbm_132")
    p.prefetch = {}
    p._prefetch_pricing = (machine, table)
    p._prefetch_cold = {}
    p.hbm_service = []
    p.residency_sizes = Counter()
    warm_service = []
    nominal_hbm = machine.memories["hbm"].peak

    @cache
    def resident_bytes(layout):
        return prefetch_bytes(g, layout, machine)

    @cache
    def sources(layout):
        t = layout.tensor
        if layout in p.resident.get(t, ()) or p.fixed_inputs.get(t) == layout:
            return (-1,)
        op = g.producer(t)
        if op is None:
            return ()
        return tuple(sorted({p.cands[j].seg for j in p.by_op[op.name] if p.cands[j].outs.get(t) == layout}))

    @cache
    def options(layout, seg):
        result = []
        for producer in sources(layout):
            for depth in range(1, min(p.d_max, seg) + 1):
                if producer >= 0 and seg - depth <= producer:
                    continue
                frag = xfer_frag(g, layout.tensor, layout, layout, Realization("prefetch", depth),
                                 producer, (seg,), p.phase_of_seg, machine=machine)
                result.append(_priced(frag, mover.time(resident_bytes(layout))))
        return tuple(result)

    # a cluster's occurrences (search/repeated.py) take their warm variants from their representative's: one variant
    # priced once, tied to its occurrences through one decision variable (repeat_key), each occurrence prefetching at
    # its own segment
    occurrences = defaultdict(list)
    for k, c in enumerate(p.cands):
        if isinstance(c, CandidateOccurrence):
            occurrences[id(c.template)].append(k)

    def add(variant, part, busy):
        ci = len(p.cands)
        p.cands.append(variant)
        warm_service.append(busy)
        for op in (variant.op, *variant.cover_tilings):
            p.by_op[op].append(ci)
        for t in part:
            key = (variant.ins[t], variant.seg)
            p.prefetch.setdefault(key, (options(*key), []))[1].append(ci)
        return ci

    count = len(p.cands)
    for i in range(count):
        cold = p.cands[i]
        template = cold.template if isinstance(cold, CandidateOccurrence) else cold
        frag = template.frag
        impl = frag.body.impl if frag is not None else None
        spec = dict(frag.body.args)["spec"] if impl == "gen" else None
        kernel = getattr(template, "kernel", None)
        selected = spec is not None and "selection" in spec and kernel is not None
        detail = getattr(kernel, "detail", None) or {}
        read_write_bytes = _io_bytes(g, cold)
        p.hbm_service.append(min(cold.time, detail.get("t_hbm", read_write_bytes / nominal_hbm)))
        if cold is not template:
            continue                                   # (its representative's variants cover it)
        resident = tuple(t for t, lay in cold.ins.items() if t not in cold.modes and resident_bytes(lay))
        if selected:
            resident = tuple(t for t in resident if t in _operands(spec))
        p.residency_sizes[len(resident)] += 1
        if not resident or frag is None or g.op_by_name(cold.op).phase != "fwd":
            continue
        feasible = tuple(t for t in resident if options(cold.ins[t], cold.seg))
        if selected:
            subsets = (part for k in range(1, len(feasible) + 1) for part in combinations(feasible, k)
                       if sum(resident_bytes(cold.ins[t]) for t in part) <= p.l2_budget)
        elif impl == "lib" and not (cold.cover_tilings or cold.modes or cold.edges):
            op = _saved_library_op(g, g.op_by_name(cold.op), frag)
            if op.kind != "einsum" or len(op.inputs) != 2 or op.inputs[1] not in feasible:
                continue
            subsets = ((op.inputs[1],),)
        else:
            continue
        for part in subsets:
            try:
                time, link, busy = _price(g, cold, machine, table, part)
            except Unsupported:
                continue
            if time >= cold.time and link >= cold.link and busy >= p.hbm_service[i]:
                continue                               # (it only adds the prefetch)
            variant = copy(cold)
            variant.__dict__.pop("repeat_key", None)
            variant.time, variant.link = time, link
            variant.prefetched = part
            f = variant.frag
            variant.frag = _priced(replace(f, body=replace(f.body, args=(*f.body.args, ("prefetched", part)))),
                                   variant.time, variant.link)
            ci = add(variant, part, busy)
            p._prefetch_cold[ci] = i
            if occurrences.get(id(cold)):
                variant.repeat_key = ci
                for k in occurrences[id(cold)]:
                    occurrence = p.cands[k]
                    cj = add(CandidateOccurrence(variant, occurrence.names, occurrence.seg),
                             tuple(occurrence.names.get(t, t) for t in part), busy)
                    p._prefetch_cold[cj] = k
    p.hbm_service.extend(warm_service)


def audit_prices(p, picks):
    """Check the cold and warm model paths independently of the stored objective rows."""
    for i in picks:
        warm = p.cands[i]
        if not warm.prefetched:
            continue
        cold_id = p._prefetch_cold[i]
        cold = p.cands[cold_id]
        for j, cand in ((cold_id, cold), (i, warm)):
            expected = _price(p.g, cold, *p._prefetch_pricing, cand.prefetched)
            actual = (cand.time, cand.link, p.hbm_service[j])
            if any(not isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(expected, actual, strict=True)):
                raise Illegal(f"{cand.name}: residency price {actual} differs from bound execution {expected}")


def account(problem, selected, picks):
    """Recompute the HBM and L2 rows using the selected columns and transfers."""
    p = problem
    expected = {(p.cands[i].ins[t], p.cands[i].seg) for i in picks for t in p.cands[i].prefetched}
    found = set()
    hbm, l2 = [0.0] * len(p.seq), [0] * len(p.seq)
    for i in picks:
        hbm[p.cands[i].seg] += p.hbm_service[i]
    for key, index in selected:
        frag = p.prefetch[key][0][index]
        if key in found:
            raise Illegal(f"duplicate L2 prefetch for {frag.key}")
        found.add(key)
        cost = dict(frag.body.args)["price"][0] * p.l2_gamma
        hbm[frag.place._first_issue] += cost
        for s in frag.place.live:
            l2[s] += frag.buffers[0].bytes
    if found != expected or any(n > p.l2_budget for n in l2):
        raise Illegal("selected prefetch connections or L2 capacity do not match the solver rows")
    return hbm, l2
