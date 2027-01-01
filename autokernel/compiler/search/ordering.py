"""Compare inherited, ready-list and original queue orders for a lowered candidate."""
from autokernel.compiler import cost
from autokernel.compiler.schedule.joint import _REGIONS, _partition, _physical, _region, _score
from autokernel.compiler.schedule.queues import _endpoints, _ready_order
from autokernel.compiler.search.neighborhood import _lift


def _order(run, parent, program, proposed, layers, boundary):
    phases, loads = _partition(run, boundary[0])
    nodes, sizes = _physical(run, phases, loads, layers)
    regions = [_region(run, nodes, sizes, phases, loads, *region) for region in _REGIONS]

    def score():
        return _score(nodes, phases, loads, regions, layers)

    baseline = score()
    best = baseline, [n.order for n in nodes]
    order = sorted(set.union(*loads), key=lambda k: nodes[k].order)
    controls = list(_endpoints(run, *boundary))
    for active in phases:
        order.extend(_ready_order(nodes, active, controls))
    for pos, k in enumerate(order):
        nodes[k].order = pos, k
    value = score()
    if value < best[0]:
        best = value, [n.order for n in nodes]
    if parent is not None:
        changed = set()
        for x, y in zip(program.mappings, proposed.mappings, strict=True):
            if x.splits != y.splits:
                changed.update(d.axis for d in set(x.splits) ^ set(y.splits))
        _lift(parent, run, changed, boundary)
        for node, prior in zip(nodes, run.nodes, strict=True):
            node.order = prior.order
        value = score()
        if value < best[0]:
            best = value, [n.order for n in nodes]
    for node, priority in zip(run.nodes, best[1], strict=True):
        node.order = priority
    cost.schedule(run.nodes)
    return best[0], run, baseline
