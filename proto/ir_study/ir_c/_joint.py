"""Price the actual multi-layer schedule and jointly select lowered programs and bounded queue orders."""
from collections import Counter
from dataclasses import replace
from graphlib import TopologicalSorter
from itertools import combinations, product
from math import prod

import gurobipy as gp

from proto.ir_study.common import cost
from proto.ir_study.common.plan import Compute, Move
from proto.ir_study.h100_anchor.execute import axis_map, ivs, project
from proto.ir_study.h100_anchor.plans import report_json
from proto.ir_study.h100_anchor.stack import Stack, _fill_gaps
from proto.ir_study.ir_c._queues import _decode, _endpoints, _phase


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


def _physical(run, phases, loads):
    """Price materialized layout copies and the actual phase-local receivers used by the executor."""
    g, blocks = run.g, run.blocks
    world = prod(dict(run.plan.mesh).values())
    executor = Stack(run.case, run.plan, report_json(run.report()), blocks, 0, world)
    sizes, packs = executor._traffic(phases, loads)
    rp, layout = executor.rp, executor.L
    nodes = [replace(n, dur=t) for n, t in zip(run.nodes, run.solo, strict=True)]

    def stream(size):
        return cost.stream_time(blocks.m, size) + blocks.launch

    def repack(d, t, b):
        tile = layout.tile(d, t, b)
        maps = [axis_map(at, ivs(g, b, x), ivs(g, b, x)) for x, at in zip(tile.axes, tile.atoms, strict=True)]
        if all(len(m) == 1 for m in maps):
            return 0.
        return sum(stream(2 * g.tensors[t].esize * prod(n for _, _, n in combo)) for combo in product(*maps))

    for node in nodes:
        if node.kind != "nccl":
            continue
        n = len(node.res)
        first = run.tasks[node.tasks[0]]
        if node.name.startswith("nccl:all-gather ") and first.tensor in run.case.params:
            # A lookahead receiver is double-buffered and cannot alias the permanent send buffer.
            scatter = Counter()
            for j in node.tasks:
                mv = run.tasks[j]
                scatter[mv.dst] += stream(2 * cost.nbytes(g, mv.tensor, mv.box))
            held = run._wire(node) * n / (n - 1)
            node.dur = cost.mover_time(blocks.m, cost.NCCL_OF["all_gather"], held, n) + max(scatter.values())

    for active in phases:
        for k in sorted(active):
            node = nodes[k]
            if node.kind != "compute":
                continue
            if k in executor.fused:
                members, inputs, outputs, _ = executor.fused[k]
                dev = run.tasks[members[0]].dev
                states = executor.partial_outputs.get(k, {})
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
    # Stack publishes on the producer queue and waits on the consumer queue. Each side
    # batches its flags into one graph launch, even for a fan-out to several peers.
    waits, writes = set(), set()
    for k, p, _, _ in executor._remote_edges():
        if k in executor.phase and executor.phase.get(p) == executor.phase[k]:
            waits.add(k)
            writes.add(p)
    for batch in (waits, writes):
        for k in batch:
            nodes[k].dur += blocks.launch
    return nodes, sizes


def _collective_time(m, node, payload):
    """Library-only portion of the materialized node. Invert _wire's per-rank payload convention."""
    n = len(node.res)
    kind = node.name.split()[0].removeprefix("nccl:").replace("-", "_")
    if kind == "rotation":
        return cost.piece_time(m, "nccl", payload, n)
    size = round(payload * n / (n - 1) / (2 if kind == "all_reduce" else 1))
    return cost.mover_time(m, cost.NCCL_OF[kind], size, n)


def _region(run, nodes, sizes, phases, loads, side, following, cold):
    """Compute queue-service constraints and the HBM traffic of overlapping peer transfers in microseconds."""
    work, traffic, link = Counter(), Counter(), Counter()
    payload_time, packing = Counter(), Counter()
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
            payload = run._wire(node)
            library = _collective_time(m, node, payload)
            for resource in node.res:
                traffic[resource] += 2 * payload * 1e6 / m.memories["hbm"].peak
                wire = payload * 1e6 / m.movers["peer_ce"].curve.peak
                link[resource] += wire
                payload_time[resource[1]] += min(wire, library * 1e6)
                # Send concatenation, receive copies and any final local fold share the GPU with compute.
                packing[resource[1]] += max(0., node.dur - library) * 1e6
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
        queues = [r for r in (("copy", d), ("copy_src", d), ("nccl", d)) if work[r] > 0]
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
    return floor, sorted(lines)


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
    floor, lines = envelope
    return max(a * max(t, floor) + b for a, b in lines)


_REGIONS = ((0, 0, False), (0, 1, False), (1, 1, False), (1, None, False), (0, 0, True))


def _score(nodes, phases, loads, regions, layers):
    raw = [vars(n) for n in nodes]
    times = []
    for (side, following, cold), envelope in zip(_REGIONS, regions, strict=True):
        active = phases[side]
        upcoming = loads[following] if following is not None else set()
        deps = {i: nodes[i].deps & active for i in active | upcoming}
        acquire = {k: sorted(nodes[k].deps & loads[side]) for k in active} if cold else None
        slots, current = _fill_gaps(raw, deps, active, upcoming, acquire)
        finish = max(t + nodes[k].dur for k, t in slots.items())
        times.append(_charge((finish - min([0., *current.values()])) * 1e6, envelope))
    return _total(times, layers)


def _candidate(model, index, run, layers, boundary, radius):
    phases, loads = _partition(run, boundary[0])
    nodes, sizes = _physical(run, phases, loads)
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
        original = _score(nodes, phases, loads, regions, layers)
        order = sorted(set.union(*loads), key=lambda k: nodes[k].order)
        for (mapping, subset, guard), solution in zip(parts, solutions, strict=True):
            ids = list(mapping)
            order.extend(ids[j] for j in _decode(subset, run.tasks, guard, solution))
        for pos, k in enumerate(order):
            nodes[k].order = (pos, k)
        trial = _score(nodes, phases, loads, regions, layers)
        if trial <= original:
            for node, scheduled in zip(run.nodes, nodes, strict=True):
                node.order = scheduled.order
            cost.schedule(run.nodes)
        return min(trial, original)

    return end, lower, upper, realize


def _schedule(runs, layers, boundary, *, radius=3, time_limit=120, threads=6):
    """Joint choice and queue search. Retain each original if concrete peer placement would be worse."""
    if not runs or layers < 3 or radius < 0:
        raise ValueError("need a nonempty shortlist, at least three layers and a nonnegative queue radius")
    with gp.Model("stack") as model:
        model.Params.Threads = threads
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
