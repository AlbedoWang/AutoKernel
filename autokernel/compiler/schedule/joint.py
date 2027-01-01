"""Price the actual multi-layer schedule and jointly select lowered programs and bounded queue orders."""
from collections import Counter, defaultdict
from dataclasses import replace
from graphlib import TopologicalSorter
from itertools import combinations, product
from math import prod

import os
import gurobipy as gp

from autokernel.price.leaf import ATTN_Q_TILE
from autokernel.compiler import cost
from autokernel.compiler.topology import collective_time, p2p_time, pair_price, remote
from autokernel.compiler.ir.tasks import Compute, Move
from autokernel.compiler.ir.geometry import ivs, project
from autokernel.compiler.physical.layout import axis_map
from autokernel.compiler.physical.repeated import RepeatedPlan
from autokernel.compiler.physical.transfers import _direct_exchanges, _gradient_nodes
from autokernel.compiler.schedule.prefetch import _fill_gaps
from autokernel.compiler.schedule.queues import _decode, _endpoints, _phase


def _partition(run, output):
    sources, forward = set(), set()
    for i, node in enumerate(run.nodes):
        tasks = [run.tasks[j] for j in node.tasks]
        if all(isinstance(t, Move) and t.tensor in run.case.params for t in tasks):
            if node.deps or node.kind not in ("ce", "nccl"):
                raise ValueError("stack input must be an independent transfer")
            sources.add(i)
        elif any(output in (run.case.class_of[o] for o in run.g.op_by_name(t.op).outputs)
                 if isinstance(t, Compute) else t.tensor == output for t in tasks):
            forward.add(i)
    todo = list(forward)
    while todo:
        for p in run.nodes[todo.pop()].deps - forward:
            forward.add(p)
            todo.append(p)
    phases = [forward - sources, set(range(len(run.nodes))) - sources - forward]
    loads = [set().union(*(run.nodes[k].deps for k in part)) & sources for part in phases]
    if set.union(*loads) != sources or not all(phases):
        raise ValueError("missing consumers or empty phase")
    return phases, loads


def _physical(run, phases, loads, layers):
    """Price materialized layout copies and the actual phase-local receivers used by the executor."""
    g, blocks = run.g, run.blocks
    world = prod(dict(run.plan.mesh).values())
    physical = RepeatedPlan.from_run(run)
    sizes, packs, deliveries = physical._traffic(phases, loads, layers)
    rp, layout = physical.rp, physical.L
    nodes = [replace(n, dur=t) for n, t in zip(run.nodes, run.solo, strict=True)]

    def stream(size):
        return cost.stream_time(blocks.m, size) + blocks.launch

    def repack(d, t, b):
        tile = layout.tile(d, t, b)
        maps = [axis_map(at, ivs(g, b, x), ivs(g, b, x)) for x, at in zip(tile.axes, tile.atoms, strict=True)]
        if all(len(m) == 1 for m in maps):
            return 0.
        return sum(stream(2 * g.tensors[t].esize * prod(n for _, _, n in combo)) for combo in product(*maps))

    retained, fixed = physical.retained, physical.fixed
    for k, node in enumerate(nodes):
        if node.kind != "nccl":
            continue
        # Overlap a host-local group with EFA, without changing the serialized plan.
        if not run.serial and remote(tuple(d for _, d in node.res)):
            node.res = tuple(("efa", d) for _, d in node.res)
        n = len(node.res)
        first = run.tasks[node.tasks[0]]
        if (node.res[0][0] == "efa" and node.name.startswith("nccl:rotation ") and first.coverage is None
                and len({run.tasks[j].tensor for j in node.tasks}) == 1):
            # The unbundled exchange packs even a single remote send into ordinary CUDA storage.
            node.dur += stream(2 * run._wire(node))
        if node.name.startswith("nccl:all-gather ") and first.tensor in run.case.params:
            held = run._wire(node) * n / (n - 1)
            members = tuple(d for _, d in node.res)
            node.dur = collective_time(blocks.m, "all_gather", round(held), members)
            if k not in physical.direct_gathers:
                scatter = Counter()
                for j in node.tasks:
                    mv = run.tasks[j]
                    scatter[mv.dst] += stream(2 * cost.nbytes(g, mv.tensor, mv.box))
                node.dur += max(scatter.values())

    private = dict(_direct_exchanges(physical)) if remote(range(world)) else {}
    for k, direct in private.items():
        node = nodes[k]
        size = run._wire(node)
        node.dur = _collective_time(blocks.m, node, size)
        if not direct:
            node.dur += stream(2 * size) + (len(node.tasks) // 2 - 1) * blocks.launch

    for active in phases:
        for k in sorted(active):
            node = nodes[k]
            if node.kind != "compute":
                continue
            if k in physical.fused:
                members, inputs, outputs, _ = physical.fused[k]
                dev = run.tasks[members[0]].dev
                states = physical.partial_outputs.get(k, {})
                node.dur += sum(repack(dev, t, box) for t, box in inputs + outputs if (t, box) not in states)
                continue
            copies = set()
            for j in node.tasks:
                task = run.tasks[j]
                op = g.op_by_name(task.op)
                for p, _ in rp.reads[j]:
                    if p.maker not in node.tasks and p.cov is None:
                        box = project(g, op, task.region, p.tensor)
                        copies.add((task.dev, p.tensor, box))
                for out, p in zip(op.outputs, rp.writes[j]):
                    if p.cov is None and (out not in op.stats or out in blocks.live):
                        copies.add((task.dev, p.tensor, p.box))
            node.dur += sum(repack(*args) for args in copies)
            node.dur += sum(stream(2 * size) for size in packs.get(k, ()))
    for k, count in physical._flag_launches().items():
        nodes[k].dur += count * blocks.launch
    if retained:
        loads[1] = {k for k in loads[1] if run.tasks[nodes[k].tasks[0]].tensor not in retained}
    for k in fixed:
        nodes[k].dur = 0.
    paired = {}
    if remote(range(world)) and layers > 1:
        from autokernel.compiler.physical.exchange import layout as exchange_layout

        repeated = loads[0] & loads[1]
        slots, _ = exchange_layout(g, run.tasks, physical.s1["nodes"], world, layers, repeated | fixed)
        for k, node in enumerate(nodes):
            if node.kind != "nccl" or len(node.res) != 2 or k in fixed:
                continue
            op = node.name.split()[0]
            if k in slots:
                size = slots[k][3]
                kind = "direct" if private.get(k) else op
                _, seconds, pressure = pair_price(kind, size)
                # The measured path already includes one send staging and one delivery or sum.
                chunks = 1 if op == "nccl:reduce-scatter" else len(node.tasks) // 2
                node.dur = seconds + (chunks - 1) * (1 if k in private else 2) * blocks.launch
                paired[k] = seconds, pressure, size
            elif remote(tuple(d for _, d in node.res)):
                size = cost.pair_payload(g, [run.tasks[j] for j in node.tasks])
                price = pair_price(op, size) if size else None
                if price and price[0] == "nccl":
                    paired[k] = price[1], price[2], size
                elif price and k in repeated and op == "nccl:rotation":
                    node.dur = _collective_time(blocks.m, node, size) + 2 * stream(2 * size)
    # Charge a complete replicated send batch once, including all source
    # copies and the actual receiver views. The first reader needs the batch.
    leaders = {}
    for k, group in physical.gather_batches.items():
        leaders[k] = group[0]
        if k != group[0]:
            nodes[k].dur = 0.
            paired[k] = (0., 0., 0)
            continue
        members = tuple(d for _, d in nodes[k].res)
        shards = [run.tasks[nodes[i].tasks[0]] for i in group]
        sizes_in = [cost.nbytes(g, mv.tensor, mv.box) for mv in shards]
        library = collective_time(blocks.m, "all_gather", sum(sizes_in) * len(members), members)
        delivery = max(sum(stream(2 * size) for size in deliveries[k, d]) for d in members)
        nodes[k].dur = library + sum(stream(2 * size) for size in sizes_in) + delivery
        paired[k] = (library, 0., sum(sizes_in) * (len(members) - 1))
    if leaders:
        loads[0].difference_update(leaders.keys() - set(leaders.values()))
        for k in phases[0]:
            nodes[k].deps = {leaders.get(p, p) for p in nodes[k].deps}
    for k in _gradient_nodes(physical, private):
        nodes[k].res = tuple(("gradient", d) for _, d in nodes[k].res)
    return nodes, (sizes, paired)


def _collective_time(m, node, payload):
    """Library-only portion of the materialized node. Invert _wire's per-rank payload convention."""
    n = len(node.res)
    kind = node.name.split()[0].removeprefix("nccl:").replace("-", "_")
    size = payload if kind == "rotation" else round(payload * n / (n - 1) / (2 if kind == "all_reduce" else 1))
    return collective_time(m, kind, size, tuple(d for _, d in node.res))


def _region(run, nodes, transfers, phases, loads, side, following, cold):
    """Compute queue-service constraints and the HBM traffic of overlapping peer transfers in microseconds."""
    sizes, paired = transfers
    work, traffic, link = Counter(), Counter(), Counter()
    payload_time, packing, network = Counter(), Counter(), Counter()
    release, contended = {}, set()
    m = run.blocks.m
    active = phases[side] | (loads[following] if following is not None else set())
    for k, stage in ([(i, following) for i in sorted(active)] + ([(i, side) for i in sorted(loads[side])] if cold else [])):
        node = nodes[k]
        for resource in node.res:
            work[resource] += node.dur * 1e6
        if node.kind == "ce":
            for j in node.tasks:
                task = run.tasks[j]
                size = sizes[stage, j] if task.tensor in run.case.params else cost.nbytes(run.g, task.tensor, task.box)
                for resource in node.res:
                    traffic[resource] += size * 1e6 / m.memories["hbm"].peak
                    link[resource] += size * 1e6 / m.movers["peer_ce"].curve.peak
        elif node.kind == "nccl" and not run.serial:
            pressure = 0.
            if k in paired:
                library, pressure, payload = paired[k]
                per_rank = None
            elif node.name.startswith("nccl:p2p "):
                signature, payload, per_rank = run._p2p(node)
                library = p2p_time(signature, payload)
                if library is None:
                    raise ValueError(("missing P2P measurement", signature, payload))
            else:
                per_rank = None
                payload = run._wire(node)
                library = _collective_time(m, node, payload)
            local = not remote(tuple(d for _, d in node.res))
            if not local:
                release[k] = min(library, run.blocks.launch)
                if per_rank is not None:
                    contended.add(k)
            for resource in node.res:
                if not local:
                    network[resource[1]] += library * 1e6
                if per_rank is not None:
                    # The call is group-wide. Staging and NCCL memory traffic depend on the local messages.
                    traffic[resource] += 3 * per_rank[resource[1]] * 1e6 / m.memories["hbm"].peak
                    continue
                traffic[resource] += max(2 * payload / m.memories["hbm"].peak, pressure * library) * 1e6
                if local:
                    wire = payload * 1e6 / m.movers["peer_ce"].curve.peak
                    link[resource] += wire
                    payload_time[resource[1]] += min(wire, library * 1e6)
                # Send concatenation, receive copies and any final local fold share the GPU with compute.
                extra = max(0., node.dur - library) * 1e6
                if local:
                    packing[resource[1]] += extra
                else:
                    traffic[resource] += extra
    lines = {(1., 0.)}
    if payload_time:
        # Use the machine's NCCL proxy (leaf.contention) for the link-active part, excluding launches and packing.
        # In one unit of simultaneous service, a victim finishes 1/gc compute and 1/ga collective work.
        # Thus C + beta A fits in the span if beta <= ga (1 - 1/gc) for every victim.
        # The dual bound A + sum(alpha_i C_i) uses the reverse directional slowdown.
        longest = Counter()
        beta = {d: 1. for d in payload_time}
        reverse = payload_time.copy()
        for k in sorted(phases[side]):
            node = nodes[k]
            for eng, d in node.res:
                if eng != "compute" or d not in payload_time:
                    continue
                kind = (cost._victim(run.g, run.g.op_by_name(run.tasks[node.tasks[0]].op))
                        if node.kind == "compute" else "hbm_528")
                longest[d] = max(longest[d], node.dur * 1e6)
                gc = max(1., m.gamma(kind, "nccl_ag"))
                ga = max(1., m.gamma("nccl_ag", kind))
                beta[d] = min(beta[d], ga * (1 - 1 / gc))
                reverse[d] += node.dur * 1e6 * min(1., gc * (1 - 1 / ga))
        for d, service in payload_time.items():
            # A late rank delays the whole library call, including startup and synchronization.
            # Only the unblocked part can also incur link-active contention. Packing is separate.
            library_us = max(0., work["nccl", d] - packing[d])
            blocked = min(library_us, longest[d])
            lost = blocked + beta[d] * min(service, library_us - blocked)
            lines.add((0., packing[d] + max(reverse[d], work["compute", d] + lost)))
            # In mixed queues use the larger of the two NCCL pressures, counting the overlap only once.
            traffic["nccl", d] = packing[d] + max(traffic["nccl", d], lost)
    for d in sorted(d for engine, d in work if engine == "compute"):
        queues = [r for r in (("copy", d), ("copy_src", d), ("nccl", d), ("efa", d), ("gradient", d)) if work[r] > 0]
        if work["nccl", d]:
            lines.add((0., link["nccl", d] + max(link["copy", d], link["copy_src", d])))
        # Over a span t, two queues busy for c and q overlap for at least c + q - t.
        for n in range(1, len(queues) + 1):
            for subset in combinations(queues, n):
                share = min(1., sum(traffic[r] / work[r] for r in subset))
                lines.add((1 - share, share * work["compute", d] + sum(traffic[r] for r in subset)))
    def occupied(ids):
        busy = Counter()
        for k in sorted(ids):
            for resource in nodes[k].res:
                if resource[0] != "compute":
                    busy[resource] += nodes[k].dur * 1e6
        return busy

    floor = 0.
    if following is not None:
        active_work, incoming = occupied(phases[side]), occupied(loads[following])
        if cold:
            for resource, busy in incoming.items():
                active_work[resource] += 2 * busy
            floor = max(active_work.values(), default=0.)
        else:
            incoming_end = max((n.finish for n in _window(nodes, loads[following])[1]), default=0.) * 1e6
            floor = max([incoming_end] + [active_work[r] + t for r, t in incoming.items()])
    # Separate streams can overlap staging and local folds but share one NIC per rank.
    if any(e == "gradient" for e, _ in work):
        floor = max(floor, max(network.values(), default=0.))
    # Model admission separately from ongoing service. The launch of a new
    # communication kernel may have to wait out a full wave of attention.
    occupied = set()
    if any(e in ("efa", "gradient") for e, _ in work):
        for k in phases[side]:
            if nodes[k].kind != "compute":
                continue
            task = run.tasks[nodes[k].tasks[0]]
            op = run.g.op_by_name(task.op)
            if contended and op.kind == "einsum":
                contended.add(k)
            if op.kind in ("attention", "attention_bwd"):
                q = op.inputs[0]
                box = project(run.g, op, task.region, q)
                rows = prod(sum(h-l for l,h in ivs(run.g, box, a)) for a in cost.leaves(run.g, q)[:-1])
                if rows >= ATTN_Q_TILE * m.gpu.sms:
                    occupied.add(k)
    return floor, sorted(lines), occupied, release, contended


def _window(nodes, active):
    ids = sorted(active)
    local = {k: j for j, k in enumerate(ids)}
    subset = [replace(nodes[k], deps={local[p] for p in nodes[k].deps & active}) for k in ids]
    cost.schedule(subset)
    return local, subset


def _deadlines(nodes, active, loads):
    needs, required = {}, {}
    for k in TopologicalSorter({i: nodes[i].deps & active for i in sorted(active)}).static_order():
        needs[k] = nodes[k].deps & loads
        for p in nodes[k].deps & active:
            needs[k].update(needs[p])
        if nodes[k].deps & loads:
            work = Counter()
            for p in sorted(needs[k]):
                for resource in nodes[p].res:
                    work[resource] += nodes[p].dur * 1e6
            required[k] = max(work.values())
    return required


def _total(spans, layers):
    steady, turn, reverse, final, cold = spans
    return cold + (layers - 2) * steady + (layers - 1) * reverse + turn + final


def _charge(t, envelope):
    floor, lines, *_ = envelope
    return max(a * max(t, floor) + b for a, b in lines)


_REGIONS = ((0, 0, False), (0, 1, False), (1, 1, False), (1, None, False), (0, 0, True))


def _admit(nodes, deps, slots, occupied, release, contended):
    """Apply attention launch waits and the same one-pass P2P/GEMM admission as ScheduledGraph._overlap."""
    if not occupied and not contended:
        return max(t + nodes[k].dur for k, t in slots.items())
    free, finish = Counter(), {}
    # Each rank already serializes its own GEMMs and its NCCL peer batches.
    # Only the other queue can still be active at a nominal start. Charge
    # the later launch once, taking the slowest rank, without feeding back delays.
    busy, delay = Counter(), {}
    for k in sorted(contended.intersection(slots), key=lambda i: (slots[i], nodes[i].kind == "nccl")):
        node = nodes[k]
        wait = max(busy[d] for _, d in node.res) - slots[k]
        delay[k] = min(node.dur, max(0., wait))
        for _, d in node.res:
            busy[d] = max(busy[d], slots[k] + node.dur)
    windows = defaultdict(list)
    for k in sorted(occupied, key=slots.get):
        windows[nodes[k].res[0][1]].append(k)
    for k in sorted(slots, key=lambda k: (slots[k], nodes[k].order)):
        node = nodes[k]
        start = max(slots[k], max(free[r] for r in node.res),
                    max((finish[p] for p in deps[k]), default=0.))
        if k in release:
            for _, d in node.res:
                for a in windows[d]:
                    end = finish.get(a, slots[a] + nodes[a].dur)
                    if end - nodes[a].dur < start + release[k] and start < end:
                        start = end
        finish[k] = start + node.dur + delay.get(k, 0.)
        for r in node.res:
            free[r] = finish[k]
    return max(finish.values())


def _score(nodes, phases, loads, regions, layers):
    raw = [vars(n) for n in nodes]
    times = []
    for (side, following, cold), envelope in zip(_REGIONS, regions, strict=True):
        active = phases[side]
        upcoming = loads[following] if following is not None else set()
        deps = {i: nodes[i].deps & active for i in active | upcoming}
        acquire = {k: sorted(nodes[k].deps & loads[side]) for k in active} if cold else None
        slots, current = _fill_gaps(raw, deps, active, upcoming, acquire)
        finish = _admit(nodes, deps, slots, *envelope[2:])
        times.append(_charge((finish - min([0., *current.values()])) * 1e6, envelope))
    return _total(times, layers)


def _early_sends(nodes, controls, phases, loads, regions, layers):
    """Price earlier releases of independent collective operands before CTA-heavy attention."""
    best = _score(nodes, phases, loads, regions, layers)
    occupied = set.union(*(r[2] for r in regions))
    for active in phases:
        if not active & occupied:
            continue
        parents = {k: nodes[k].deps & active for k in active}
        for i, j in controls:
            if i in active and j in active:
                parents[j].add(i)
        targets = defaultdict(set)
        for k in sorted(active):
            if nodes[k].kind == "nccl" and nodes[k].res[0][0] in ("efa", "gradient"):
                targets[nodes[k].name].add(k)
        for group in targets.values():
            early, todo = set(group), list(group)
            while todo:
                needed = parents[todo.pop()] - early
                todo.extend(needed)
                early.update(needed)
            if early & occupied:
                continue
            original = sorted(active, key=lambda k: nodes[k].order)
            ranks = [nodes[k].order for k in original]
            candidate = sorted(original, key=lambda k: k not in early)
            for k, order in zip(candidate, ranks, strict=True):
                nodes[k].order = order
            value = _score(nodes, phases, loads, regions, layers)
            if value < best:
                best = value
            else:
                for k, order in zip(original, ranks, strict=True):
                    nodes[k].order = order
    return best


def _candidate(model, index, run, layers, boundary, radius):
    phases, loads = _partition(run, boundary[0])
    nodes, sizes = _physical(run, phases, loads, layers)
    regions = [_region(run, nodes, sizes, phases, loads, *region) for region in _REGIONS]
    controls = list(_endpoints(run, *boundary))
    parts, solutions = [], []
    for side, active in enumerate(phases):
        local, subset = _window(nodes, active)
        guard = [(local[i], local[j]) for i, j in controls if i in active and j in active]
        parts.append((local, subset, guard))
        solutions.append(_phase(model, f"{index}_{side}", run.tasks, subset, guard, radius))

    local, forward, _ = parts[0]
    demand = _deadlines(nodes, phases[0], loads[0])
    wait = max([0.] + [v - forward[local[k]].start * 1e6 for k, v in demand.items()])
    incoming = _window(nodes, loads[0])[1]
    offset = model.addVar(lb=0., ub=max((n.finish * 1e6 for n in incoming), default=0.), name=f"initial{index}")
    offset.Start = wait
    for k, volume in sorted(demand.items()):
        model.addConstr(offset + solutions[0][0][local[k]] >= volume)

    def spans(pos, startup):
        f, b = (s[pos] for s in solutions)
        return f, f, b, b, f + startup

    def costs(pos, startup):
        return [_charge(t, r) for t, r in zip(spans(pos, startup), regions, strict=True)]

    lower = _total(costs(-2, 0.), layers)
    seed = costs(-1, wait)
    upper = _total(seed, layers)
    end = model.addVar(lb=lower, ub=upper, name=f"stack{index}")
    end.Start = upper
    service = []
    for j, (span, region) in enumerate(zip(spans(1, offset), regions, strict=True)):
        segment = model.addVar(name=f"service{index}_{j}")
        segment.Start = seed[j]
        model.addConstr(segment >= _charge(0., region))
        for a, b in region[1]:
            model.addConstr(segment >= a * span + b)
        service.append(segment)
    model.addConstr(end >= _total(service, layers))

    def realize():
        def price_order():
            if any(r[2] for r in regions):
                return _early_sends(nodes, controls, phases, loads, regions, layers)
            return _score(nodes, phases, loads, regions, layers)

        original = price_order()
        before = [n.order for n in nodes]
        order = sorted(set.union(*loads), key=lambda k: nodes[k].order)
        for (mapping, subset, guard), solution in zip(parts, solutions, strict=True):
            ids = list(mapping)
            order.extend(ids[j] for j in _decode(subset, run.tasks, guard, solution))
        for pos, k in enumerate(order):
            nodes[k].order = (pos, k)
        trial = price_order()
        for node, old, scheduled in zip(run.nodes, before, nodes, strict=True):
            node.order = scheduled.order if trial <= original else old
        cost.schedule(run.nodes)
        return min(trial, original)

    return end, lower, upper, realize


def _schedule(runs, layers, boundary, *, radius=3, time_limit=120, threads=6):
    """Joint choice and queue search. Retain each original if concrete peer placement would be worse."""
    if not runs or layers < 3 or radius < 0:
        raise ValueError("need a nonempty shortlist, at least three layers and a nonnegative queue radius")
    with gp.Model("stack") as model:
        cross_host = remote(range(prod(dict(runs[0].plan.mesh).values())))
        model.Params.Threads = len(os.sched_getaffinity(0)) if cross_host else threads
        model.Params.TimeLimit = time_limit
        model.Params.MIPGap = 1e-8
        model.Params.IntFeasTol = 1e-8
        model.Params.Seed = 0
        choices = [_candidate(model, i, run, layers, boundary, radius) for i, run in enumerate(runs)]
        lower = min(c[1] for c in choices)
        seed = min(range(len(choices)), key=lambda i: choices[i][2])
        best = model.addVar(lb=lower, ub=choices[seed][2], name="selected")
        selected = model.addVars(len(choices), vtype="B", name="choose")
        best.Start = choices[seed][2]
        model.addConstr(selected.sum() == 1)
        for i, (end, _, upper, _) in enumerate(choices):
            selected[i].Start = int(i == seed)
            model.addConstr(best >= end - (upper - lower) * (1 - selected[i]))
            model.addConstr(best <= end)
        model.setObjective(best)
        model.optimize()
        if not model.SolCount:
            raise RuntimeError(("no feasible schedule", model.Status))
        if sum(z.X > .5 for z in selected.values()) != 1:
            raise ValueError("expected one selected schedule")
        scores = [realize() for _, _, _, realize in choices]
    return sorted(zip(scores, runs, strict=True), key=lambda pair: pair[0])
