"""Select shared transfers, retained weights and gradient destinations from the physical layout."""
from collections import Counter, defaultdict

from autokernel.compiler.cost import _rank_blocks, nbytes
from autokernel.compiler.ir.geometry import ivs, project
from autokernel.compiler.ir.tasks import Box, Compute, Move
from autokernel.compiler.topology import remote


def _cross_phase(ex):
    """Values and partial accumulators needed after a layer's forward arena is reused."""
    values = set(ex.plan.inputs) | set(ex.plan.outputs)
    saved, cursor = {}, Counter()
    for i in range(len(ex.plan.tasks)):
        if not ex.phase.get(ex.node_of[i]):
            continue
        for p, _ in ex.rp.reads[i]:
            if p.maker is None or ex.phase.get(ex.node_of[p.maker], True):
                continue
            if p.cov is None:
                values.add(p.tensor)
            else:
                # Several in-place merge stages can share one accumulator.
                for tile in p.buf or ():
                    if id(tile) not in saved:
                        saved[id(tile)] = cursor[p.dev]
                        cursor[p.dev] += (tile.nbytes + 255) // 256 * 256
    return values, saved, cursor


def _direct_exchanges(ex):
    """Private peer partials can be produced into and consumed from ordinary NCCL buffers."""
    _, saved, _ = _cross_phase(ex)
    users = defaultdict(set)
    for j, task in enumerate(ex.plan.tasks):
        if isinstance(task, Move):
            for piece, _ in ex.rp.reads[j]:
                for tile in piece.buf or ():
                    users[id(tile)].add(ex.node_of[j])
    for k, node in enumerate(ex.s1["nodes"]):
        js = node["tasks"]
        if (not node["name"].startswith("nccl:rotation ") or len(node["res"]) != 2
                or not remote([d for _, d in node["res"]]) or ex.plan.tasks[js[0]].coverage is None):
            continue
        direct = len(js) == 2
        for j in js:
            (src, box), = ex.rp.reads[j]
            dst, = ex.rp.writes[j]
            if (len(src.buf) != 1 or len(dst.buf) != 1 or users[id(dst.buf[0])]
                    or users[id(src.buf[0])] != {k} or not isinstance(ex.plan.tasks[src.maker], Compute)):
                break
            if id(dst.buf[0]) in saved:
                break
            tile = src.buf[0]
            direct &= id(tile) not in saved
            direct &= all(ivs(ex.g, box, a) == intervals
                          for a, intervals in zip(tile.axes[1:], tile.atoms[1:], strict=True))
            direct &= len(ivs(ex.g, box, tile.axes[0])) == 1
        else:
            yield k, direct


def _gradient_nodes(ex, exchanges):
    """Only private exchanges ending in terminal gradient folds use the gradient stream."""
    if not exchanges:
        return set()
    users = defaultdict(set)
    for k, parents in ex.deps.items():
        for parent in parents:
            users[parent].add(k)
    nodes = ex.s1["nodes"]
    group = set()
    for k in exchanges:
        folds = users[k]
        if folds and all(not users[f] and nodes[f]["kind"] == "merge"
                         and all(getattr(ex.plan.tasks[j], "tensor", None) in ex.case.paired
                                 and ex.rp.writes[j][0].cov is None for j in nodes[f]["tasks"])
                         for f in folds):
            group.add(k)
            group.update(folds)
    return group


def _reuse(ex, layers):
    """Identify repeated RDMA reads in a training stack before placing its prefetches."""
    if not remote(range(ex.world)):
        return set(), set()
    nodes = ex.s1["nodes"]
    transfers = {k: {ex.plan.tasks[j].tensor for j in n["tasks"]} for k, n in enumerate(nodes)
                 if n["kind"] == "nccl" and remote([d for _, d in n["res"]])}
    fixed = {k for k, ts in transfers.items() if ts <= set(ex.case.inputs) - {"X0", "dX1"}
             and not nodes[k]["deps"] and nodes[k]["name"].startswith("nccl:all-gather ")}
    fwd, bwd = ex.fetch_phase
    shared = {t for k in fwd & bwd for t in transfers.get(k, ())}
    names = shared.difference(ex.plan.tasks[j].tensor for k in fwd ^ bwd for j in nodes[k]["tasks"])
    # Matching reads and transfer sets imply identical packed receivers on every rank.
    reads = [defaultdict(set), defaultdict(set)]
    saved, _, live = _cross_phase(ex)
    for i, task in enumerate(ex.plan.tasks):
        side = ex.phase.get(ex.node_of[i])
        if side is None:
            continue
        for p, box in ex.rp.reads[i]:
            if p.tensor in shared and isinstance(task, Compute):
                reads[side][p.tensor].add((task.dev, box))

    # A backward-only fetch can subsume the part of a forward exchange
    # referenced by the backward graph. Drop only whole redundant launches.
    from autokernel.compiler.ir.geometry import covers
    fresh = defaultdict(lambda: defaultdict(list))
    for k in bwd - fwd:
        for j in nodes[k]["tasks"]:
            mv = ex.plan.tasks[j]
            if mv.tensor in shared:
                fresh[mv.tensor][mv.dst].append(mv.box)
    redundant = set()
    for t, supplied in fresh.items():
        for d, box in ex.plan.inputs[t]:
            supplied[d].append(box)
        if reads[1][t] and all(covers(ex.g, supplied[d], box) for d, box in reads[1][t]):
            redundant.add(t)
    bwd.difference_update(k for k in fwd & bwd if k in transfers and transfers[k] <= redundant)
    names = {t for t in names if reads[0][t] and reads[0][t] == reads[1][t]}
    # A packed collective can be elided only as a whole on every rank.
    before = None
    while names != before:
        before = names.copy()
        for k in fwd & bwd:
            ts = transfers.get(k, set())
            if not ts <= names:
                names.difference_update(ts)
    # Bound each receiver by the full enclosing tile. Account for the temporary arena,
    # persistent layer values, BF16 shards and four FP32 Adam/gradient buffers.
    receivers = Counter()
    for (d, t), tiles in ex.static.tiles.items():
        if t in ex.case.params:
            receivers[d] += sum(tl.nbytes for tl in tiles) * (layers if t in names else 2)
        elif t in saved:
            live[d] += sum((tl.nbytes + 255) // 256 * 256 for tl in tiles)
    per_layer = max(live.values(), default=0) + 9 * max(ex.s1["weight_bytes"].values())
    if max(ex.static.size.values()) + layers * per_layer + max(receivers.values(), default=0) > ex.blocks.m.gpu.hbm_bytes:
        names.clear()
    return names, fixed


def _direct_gathers(ex, retained):
    """Full, rank-ordered parameter gathers with an exclusive phase receiver.

    Every reader must depend on the same gather, including readers of the
    local shard. Otherwise the local prefetch cannot be removed.
    """
    if not retained:
        return {}
    ranks, tasks, nodes = tuple(range(ex.world)), ex.plan.tasks, ex.s1["nodes"]
    direct = {}
    for k in ex.fetch_phase[0] & ex.fetch_phase[1]:
        node = nodes[k]
        if len(node["res"]) != ex.world or not node["name"].startswith("nccl:all-gather "):
            continue
        moves = [tasks[j] for j in node["tasks"]]
        t = moves[0].tensor
        if t not in retained or len(moves) != ex.world * (ex.world - 1):
            continue
        parts = dict(ex.plan.inputs[t])
        if (set(parts) != set(ranks) or len(parts) != len(ex.plan.inputs[t])
                or not _rank_blocks(ex.g, t, [parts[d] for d in ranks])
                or any(nbytes(ex.g, t, b) * ex.world != nbytes(ex.g, t, Box()) for b in parts.values())):
            continue
        if (any(m.tensor != t or m.src == m.dst or m.box != parts[m.src] for m in moves)
                or len({(m.src, m.dst) for m in moves}) != len(moves)):
            continue
        # Each layer has a distinct, dense receiver which is retained through backward.
        for j, task in enumerate(tasks):
            if not isinstance(task, Compute):
                continue
            op = ex.g.op_by_name(task.op)
            if t in op.inputs and (k not in nodes[ex.node_of[j]]["deps"]
                                   or project(ex.g, op, task.region, t) != Box()):
                break
        else:
            direct[k] = t
    return direct


def _gather_batches(ex):
    """Group equal-shard broadcasts, including all-to-alls with identical sends per source."""
    batches = defaultdict(list)
    tasks = ex.plan.tasks
    for k in sorted(ex.fetch_phase[0]):
        node = ex.s1["nodes"][k]
        if node["kind"] != "nccl" or k in ex.direct_gathers or node["deps"]:
            continue
        members = tuple(sorted(d for _, d in node["res"]))
        op = node["name"].split()[0]
        if len(members) <= 2 or not remote(members) or op not in ("nccl:all-gather", "nccl:all-to-all"):
            continue
        js = node["tasks"]
        t = tasks[js[0]].tensor
        if t not in ex.retained or any(tasks[j].tensor != t for j in js):
            continue
        pieces = {(tasks[j].src, ex.rp.reads[j][0][1]) for j in js}
        edges = {(tasks[j].src, tasks[j].dst) for j in js}
        if (len(pieces) != len(members) or len(edges) != len(js)
                or edges != {(a, b) for a in members for b in members if a != b}
                or len({nbytes(ex.g, t, box) for _, box in pieces}) != 1
                or any(len(ex.static.meeting(d, t, box)) != 1 for d, box in pieces)):
            continue
        batches[members, ex.dtypes[t], op].append(k)
    return {k: group for group in batches.values() if len(group) > 1 for k in group}


def _boundary_transfers(out, middle):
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
    flags = {i for k, p, _, _ in out.physical._remote_edges() for i in (k, p)}
    for k in middle - flags:
        node = nodes[k]
        if node["kind"] != "nccl" or not remote([d for _, d in node["res"]]):
            continue
        names = {out.plan.tasks[j].tensor for j in node["tasks"]}
        if not out.deps[k] and names <= set(out.case.params):
            early.add(k)
        elif names <= out.pairing.keys() and all(
            f in middle and f not in flags and nodes[f]["kind"] == "merge" and not users[f]
            and all(out.plan.tasks[j].tensor in names for j in nodes[f]["tasks"])
            for f in users[k]
        ):
            late.add(k)
            late.update(users[k])
    return early, late
