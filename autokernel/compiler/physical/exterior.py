"""Storage and submission boundaries around a repeated region."""
from collections import Counter, defaultdict

from autokernel.compiler.physical.plan import PhysicalPlan
from autokernel.compiler.topology import remote


def typed_storage(plan: PhysicalPlan):
    """Separate aliased value views by dtype. Partial accumulators retain their contiguous arena."""
    offsets = Counter()
    typed = {}
    for (rank, _), tiles in sorted(plan.L.tiles.items()):
        for tile in tiles:
            key = tile.dtype, rank
            typed[id(tile)] = offsets[key]
            offsets[key] += (tile.nbytes + 255) // 256 * 256
    sizes = {dt: max(n for (dtype, _), n in offsets.items() if dtype == dt)
             for dt in sorted({dt for dt, _ in offsets}, key=str)}
    fields = {id(t): (t, p.dev) for pieces in plan.rp.writes.values() for p in pieces for t in (p.buf or [])}
    bases = {d: min((t.offset for t, r in fields.values() if r == d), default=0) for d in range(plan.world)}
    for tile, rank in fields.values():
        tile.offset -= bases[rank]
    size = max((t.offset + t.nbytes for t, _ in fields.values()), default=256)
    return typed, sizes, size


def _boundary_transfers(out, middle, pairing):
    """Move independent RDMA reads and terminal gradient folds across the stack."""
    early, late = set(), set()
    if not remote(range(out.world)):
        return early, late
    nodes = out.s1["nodes"]
    users = defaultdict(set)
    for k, parents in out.deps.items():
        for parent in parents:
            users[parent].add(k)
    # Leave cross-rank flag lifetimes inside their original section.
    flags = {i for k, p, _, _ in out._remote_edges() for i in (k, p)}
    for k in middle - flags:
        node = nodes[k]
        if node["kind"] != "nccl" or not remote([d for _, d in node["res"]]):
            continue
        names = {out.plan.tasks[j].tensor for j in node["tasks"]}
        if not out.deps[k] and names <= set(out.case.params):
            early.add(k)
        elif names <= pairing.keys() and all(
            f in middle and f not in flags and nodes[f]["kind"] == "merge" and not users[f]
            and all(out.plan.tasks[j].tensor in names for j in nodes[f]["tasks"])
            for f in users[k]
        ):
            late.add(k)
            late.update(users[k])
    return early, late


def sections(plan: PhysicalPlan, entry, adjoint, loss, pairing):
    """Split the exterior at the stack's forward and backward cuts, retaining queue order."""
    roots = {k for i, k in plan.node_of.items() if any(p.tensor == entry for p in plan.rp.writes[i])}
    final = {k for i, k in plan.node_of.items() if any(p.tensor == adjoint for p, _ in plan.rp.reads[i])}
    while True:
        r = roots.union(*(plan.deps[k] for k in roots))
        f = final | {k for k, ds in plan.deps.items() if ds & final}
        if (r, f) == (roots, final):
            break
        roots, final = r, f
    assert roots and final and roots.isdisjoint(final)
    orders = [[], [], []]
    for engine, k in plan.order:
        orders[0 if k in roots else 2 if k in final else 1].append((engine, k))
    early, late = _boundary_transfers(plan, set(plan.deps) - roots - final, pairing)
    before = [item for item in orders[1] if item[1] in early]
    after = [item for item in orders[1] if item[1] in late]
    orders[1] = [item for item in orders[1] if item[1] not in early | late]
    producers = {k for i, k in plan.node_of.items() if any(p.tensor == loss for p in plan.rp.writes[i])}
    cut, = [i + 1 for i, (queue, k) in enumerate(orders[1]) if queue == "compute" and k in producers]
    return orders, before, after, cut
