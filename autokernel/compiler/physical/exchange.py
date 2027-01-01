"""Group peer traffic and assign symmetric offsets without opening the transport."""
from collections import defaultdict

from autokernel.compiler.cost import nbytes, pair_payload
from autokernel.compiler.topology import WORLD, pair_price, remote


def _exchange_batches(ex, nodes):
    """Combine ready private reductions or independent, retained parameter transfers."""
    from autokernel.compiler.ir.tasks import Merge

    readers = defaultdict(set)
    for j, reads in ex.rp.reads.items():
        for part, _ in reads:
            readers[part].add(j)

    def private(i):
        src, box = ex.rp.reads[i][0]
        others = readers[src] - {i}
        if src.box != box or len(src.buf) != 1 or len(others) != 1:
            return False
        j, = others
        return isinstance(ex.plan.tasks[j], Merge) and ex.rp.base(j) is src

    groups = defaultdict(list)
    for k, node in enumerate(nodes):
        if node["kind"] != "nccl" or len(node["res"]) != 2 or len(node["tasks"]) != 2:
            continue
        ranks = tuple(d for _, d in node["res"])
        if not remote(ranks):
            continue
        op = node["name"].split()[0]
        if k in ex.phase and op == "nccl:all-reduce" and all(private(i) for i in node["tasks"]):
            groups[op, ranks, ex.phase[k], tuple(node["deps"])].append(k)
        elif (k in ex.fetch_phase[0] and not node["deps"] and op in ("nccl:p2p", "nccl:rotation")
              and all(ex.plan.tasks[i].tensor in ex.retained for i in node["tasks"])):
            groups[op, ranks, None, ()].append(k)
    batches = {}
    for (op, _, _, _), ids in groups.items():
        if len(ids) < 2:
            continue
        ids.sort(key=lambda k: nodes[k]["order"])
        js = [j for k in ids for j in nodes[k]["tasks"]]
        size = pair_payload(ex.g, [ex.plan.tasks[j] for j in js])
        price = pair_price(op, size) if size else None
        if not price or price[0] != "nvshmem" or price[1] >= sum(nodes[k]["dur"] for k in ids):
            continue
        for k in ids:
            batches[k] = ids[0], js
    return batches


def layout(g, tasks, nodes, world, layers, repeated):
    # All ranks plan the same offsets. Disjoint pairs can share an offset.
    cursor = [0] * world
    slots = {}
    if layers < 2:
        return slots, 0
    for k, node in enumerate(nodes):
        if k in repeated or node["kind"] != "nccl" or len(node["res"]) != 2:
            continue
        left, right = sorted(d for _, d in node["res"])
        if not remote((left, right)):
            continue
        op = node["name"].split()[0]
        moves = [tasks[j] for j in node["tasks"]]
        if op == "nccl:reduce-scatter":
            # Contracted partial sums share one producer and one scatter of the leading tensor.
            moves = [m for m in moves if m.tensor == moves[0].tensor]
        size = pair_payload(g, moves)
        if not size:
            continue
        price = pair_price(op, size)
        if price is None or price[0] != "nvshmem":
            continue
        stride = (size + 8 + 255) // 256 * 256
        start = max(cursor[left], cursor[right])
        slots[k] = left, right, start, size, stride
        cursor[left] = cursor[right] = start + (4 + layers % 2) * stride
    return slots, max(cursor)


def _input_permutations(ex, layers, base):
    """Equal-sized remote permutations of resident input shards, one send and receive per member."""
    slots = {}
    if ex.world != 2 * WORLD or layers < 2:
        return slots, base
    cursor = [base] * ex.world
    for k, node in enumerate(ex.s1["nodes"]):
        ranks = {d for _, d in node["res"]}
        if (len(ranks) <= 2 or node["deps"] or k not in ex.phase
                or not node["name"].startswith("nccl:p2p ")):
            continue
        moves = [ex.plan.tasks[j] for j in node["tasks"]]
        t = moves[0].tensor
        if (t not in ex.plan.inputs or t in ex.case.params or ex.g.tensors[t].dtype != "bf16"
                or any(m.tensor != t or m.coverage is not None for m in moves)):
            continue
        edges = [m for m in moves if remote((m.src, m.dst))]
        dst = {m.src: m.dst for m in edges}
        if len(edges) != len(ranks) or set(dst) != ranks or set(dst.values()) != ranks:
            continue
        sizes = {nbytes(ex.g, t, m.box) for m in edges}
        if len(sizes) != 1 or not min(sizes):
            continue
        size, = sizes
        stride = (size + 8 + 255) // 256 * 256
        start = max(cursor[d] for d in ranks)
        for d in ranks:
            cursor[d] = start + (4 + layers % 2) * stride
        if ex.rank in ranks:
            slots[k] = dst[ex.rank], start, size, stride
    return slots, max(cursor)


def _reduction_groups(ex):
    """Factor aligned two-host sums into local shards exchanged by fixed peers."""
    from collections import Counter

    groups = {}
    uses = Counter()
    for k, node in enumerate(ex.s1["nodes"]):
        if not node["name"].startswith("nccl:all-reduce "):
            continue
        local = tuple(sorted(d for _, d in node["res"] if d < WORLD))
        if not local or sorted(d - WORLD for _, d in node["res"] if d >= WORLD) != list(local):
            continue
        moves = [ex.plan.tasks[i] for i in node["tasks"]]
        t, box = moves[0].tensor, moves[0].box
        if ex.g.tensors[t].dtype != "bf16" or any((m.tensor, m.box) != (t, box) for m in moves):
            continue
        size = nbytes(ex.g, t, box)
        if size % (2 * len(local)):
            continue
        groups[k] = local, size // len(local)
        uses.update(local)
    # All sums are ordered on one stream. A later exchange with the same peer
    # acknowledges its previous add before either rank can reuse that receive slot.
    # This must also hold across the last and first exchanges of graph replays.
    return groups if all(n >= 2 for n in uses.values()) else {}
