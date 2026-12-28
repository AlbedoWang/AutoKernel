"""Bounded disjunctive queue scheduling for already lowered training plans."""
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from itertools import combinations, groupby, pairwise

import gurobipy as gp

from proto.ir_study.common import cost
from proto.ir_study.common.plan import Move
from proto.ir_study.common.topology import remote


def _endpoints(run, output, grad):
    """Preserve compressed arrival and release edges when reordering device copies."""
    # A collective can be the first or last move on several queues. Select
    # endpoints per destination in the same order as cost._boundary_deps.
    groups = defaultdict(list)
    for i, task in enumerate(run.tasks):
        if isinstance(task, Move) and task.tensor in (output, grad):
            k = run.node_of[i]
            groups[task.tensor, task.dst, run.nodes[k].res[0][0]].append(k)
    for (tensor, _, _), group in groups.items():
        endpoint = min if tensor == grad else max
        edge = endpoint(group, key=lambda k: run.nodes[k].order)
        for k in sorted(set(group) - {edge}):
            yield (edge, k) if tensor == grad else (k, edge)


def _queues(nodes, tasks):
    """Bind matching runs on multiple devices to one order bit. Keep peer staggering within runs."""
    ordered = sorted(range(len(nodes)), key=lambda i: nodes[i].order)
    counts, first = Counter(), {}
    streams = defaultdict(list)
    for k in ordered:
        node = nodes[k]
        streams[node.res[0][0]].append(k)
        for engine, rank in node.res:
            if engine == "compute":
                for p in node.deps:
                    if nodes[p].res[0] == ("copy", rank):
                        first.setdefault(p, counts[rank])
                counts[rank] += 1

    def key(i):
        node = nodes[i]
        task = tasks[node.tasks[0]]
        return node.kind, task.step, getattr(task, "op", None), getattr(task, "tensor", None), first.get(i)

    queues = defaultdict(dict)
    for engine, seq in streams.items():
        for j, (_, run) in enumerate(groupby(seq, key)):
            for k in run:
                for resource in nodes[k].res:
                    queues[resource].setdefault((engine, j), []).append(k)
    return queues


def _paths(deps, durations):
    order = list(TopologicalSorter(dict(enumerate(deps))).static_order())
    before, after, reach = [0.] * len(deps), [0.] * len(deps), [0] * len(deps)
    for k in order:
        for p in deps[k]:
            reach[k] |= reach[p] | (1 << p)
            before[k] = max(before[k], before[p] + durations[p])
    for k in reversed(order):
        for p in deps[k]:
            after[p] = max(after[p], after[k] + durations[k])
    return before, after, reach


def _ready_order(nodes, active, controls):
    """Schedule ready work at its first available slot, breaking ties by longest remaining path."""
    deps = {k: nodes[k].deps & active for k in sorted(active)}
    for i, j in controls:
        if i in active and j in active:
            deps[j].add(i)
    tail = {k: nodes[k].dur for k in deps}
    for k in reversed(tuple(TopologicalSorter(deps).static_order())):
        for i in deps[k]:
            tail[i] = max(tail[i], nodes[i].dur + tail[k])

    ready, finish, free = [], {}, defaultdict(float)
    graph = TopologicalSorter(deps)
    graph.prepare()
    while graph.is_active():
        for k in graph.get_ready():
            at = max((finish[i] for i in deps[k]), default=0.)
            heappush(ready, (at, -tail[k], nodes[k].order, k))
        at, priority, order, k = heappop(ready)
        slot = max(free[r] for r in nodes[k].res)
        if at < slot:
            heappush(ready, (slot, priority, order, k))
            continue
        finish[k] = at + nodes[k].dur
        for resource in nodes[k].res:
            free[resource] = finish[k]
        graph.done(k)
        yield k


def _conflicts(nodes, queues, durations, controls, radius):
    fixed = [set(n.deps) for n in nodes]
    for i, j in controls:
        fixed[j].add(i)
    pairs = defaultdict(set)
    for queue in queues.values():
        keys = list(queue)
        for j, a in enumerate(keys):
            for i, k in pairwise(queue[a]):
                fixed[k].add(i)
            # Beyond 2r+1 there is always a run ordered between the two endpoints.
            for b in keys[j + 1:j + 2 * radius + 2]:
                if b[1] - a[1] > radius:
                    fixed[queue[b][0]].add(queue[a][-1])
                else:
                    pairs[a, b].add((queue[a][-1], queue[b][0], queue[b][-1], queue[a][0]))
    reach = _paths(fixed, durations)[2]
    for key, links in list(pairs.items()):
        if any(reach[last] & (1 << first) for _, _, last, first in links):
            for i, j, _, _ in links:
                fixed[j].add(i)
            del pairs[key]
    return fixed, pairs, _paths(fixed, durations)[:2]


def _phase(model, label, tasks, nodes, controls, radius):
    queues = _queues(nodes, tasks)
    d = [n.dur * 1e6 for n in nodes]
    fixed, pairs, (lo, tail) = _conflicts(nodes, queues, d, controls, radius)
    upper = max(n.finish for n in nodes) * 1e6
    lower = max(max(a + b + c for a, b, c in zip(lo, d, tail, strict=True)),
                max(sum(d[k] for run in q.values() for k in run) for q in queues.values()))
    hi = [upper - b - c for b, c in zip(d, tail, strict=True)]
    start = model.addVars(len(nodes), lb=lo, ub=hi, name=f"s{label}")
    end = model.addVar(lb=lower, ub=upper, name=f"end{label}")
    end.Start = upper
    for i, n in enumerate(nodes):
        start[i].Start = n.start * 1e6
        for j in sorted(fixed[i]):
            model.addConstr(start[i] >= start[j] + d[j])
        model.addConstr(end >= start[i] + d[i] + tail[i])
    swap = {}
    for (a, b), links in sorted(pairs.items()):
        x = model.addVar(vtype="B", name=f"{label}_{a[0]}_{a[1]}_{b[1]}")
        swap[a, b] = x
        x.Start = 0
        for i, j, k, h in sorted(links):
            model.addConstr(start[j] >= start[i] + d[i] - max(0., hi[i] + d[i] - lo[j]) * x)
            model.addConstr(start[h] >= start[k] + d[k] - max(0., hi[k] + d[k] - lo[h]) * (1 - x))
    # Equal start times do not force a transitive order. A reversed pair spans
    # at most radius slots, so every directed triangle lies within 2 * radius.
    if remote({rank for _, rank in queues}):
        triples = set()
        for runs in queues.values():
            keys = list(runs)
            for i, a in enumerate(keys):
                for b, c in combinations(keys[i + 1:i + 2 * radius + 1], 2):
                    if (a, c) in swap or ((a, b) in swap and (b, c) in swap):
                        triples.add((a, b, c))
        for a, b, c in sorted(triples):
            ab, bc, ac = swap.get((a, b), 0), swap.get((b, c), 0), swap.get((a, c), 0)
            model.addConstr(ab + bc >= ac)
            model.addConstr(ab + bc <= 1 + ac)
    # Prefix and suffix work are affine in the same queue-order bits.
    for runs in queues.values():
        work = {a: sum(d[i] for i in ids) for a, ids in runs.items()}
        total, prefix = sum(work.values()), 0.
        for a, ids in runs.items():
            offset = gp.LinExpr(prefix)
            for b in runs:
                if (a, b) in swap:
                    offset += work[b] * swap[a, b]
                if (b, a) in swap:
                    offset -= work[b] * swap[b, a]
            model.addConstr(start[ids[0]] >= offset)
            model.addConstr(end >= start[ids[-1]] + d[ids[-1]] + total - offset - work[a])
            prefix += work[a]
    return start, end, swap, lower, upper


def _decode(nodes, tasks, controls, solution):
    """Recover FIFO dependencies from order bits, including ties at zero-duration nodes."""
    start, end, swap, _, _ = solution
    predecessors = {k: set(n.deps) for k, n in enumerate(nodes)}
    for a, b in controls:
        predecessors[b].add(a)
    flips = {key for key, bit in swap.items() if bit.X > .5}
    for resource, queue in _queues(nodes, tasks).items():
        order = list(queue)
        positions = [j + sum((a, b) in flips for b in order[j + 1:]) - sum((b, a) in flips for b in order[:j])
                     for j, a in enumerate(order)]
        if sorted(positions) != list(range(len(order))):
            raise ValueError(("inconsistent queue orientations", resource))
        for p, k in pairwise(k for _, g in sorted(zip(positions, order, strict=True)) for k in queue[g]):
            predecessors[k].add(p)
    sorter = TopologicalSorter(predecessors)
    sorter.prepare()
    choices, result = [], []
    while sorter.is_active():
        for k in sorter.get_ready():
            heappush(choices, (start[k].X, nodes[k].order, k))
        k = heappop(choices)[2]
        nodes[k].order = (len(result), k)
        result.append(k)
        sorter.done(k)
    cost.schedule(nodes)
    if max(n.finish for n in nodes) * 1e6 > end.X + 1e-4:
        raise ValueError("decoded queue schedule exceeds the primal bound")
    return result
