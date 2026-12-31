"""Physical alternatives for compatible projections in a distributed training graph."""
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from graphlib import CycleError, TopologicalSorter
from itertools import product

import torch

from autokernel.kernel.expr import Binary, Tensor
from proto.ir_study.common import cost
from proto.ir_study.common.builders import project
from proto.ir_study.common.plan import Compute, Merge
from proto.ir_study.common.topology import collective_time, pair_price, remote
from proto.ir_study.ir_c._neighborhood import _lift


def _siblings(case):
    """Group projections by input. An input adjoint need not have a weight adjoint."""
    g = case.g
    mm = {op.inputs: op for name in case.ops if (op := g.op_by_name(name)).kind == "einsum"
          and not op.spec.get("fn") and len(op.inputs) == 2 and len(op.outputs) == 1}
    projections = defaultdict(list)
    for (_, w), op in mm.items():
        if w in case.params:
            projections[w].append(op)
    siblings = defaultdict(list)
    for w, uses in projections.items():
        if len(uses) != 2 or {op.phase for op in uses} != {"fwd", "bwd"}:
            continue
        fwd, dx = uses if uses[0].phase == "fwd" else reversed(uses)
        x = fwd.inputs[0]
        dw = mm.get((dx.inputs[0], x))
        grad = case.class_of[dw.outputs[0]] if dw and dw.phase == "bwd" else None
        if case.paired.get(grad) != w:
            dw = grad = None
        siblings[x].append((fwd.name, dw.name if dw else None, dx.name, w, grad))
    for group in siblings.values():
        if len(group) > 1:
            fwd, dw, dx, weights, grads = zip(*group, strict=True)
            yield fwd, tuple(n for n in dw if n), dx, weights, tuple(t for t in grads if t)


def _sum(case, inputs):
    """Find a closed tree of elementwise additions with no observable intermediate."""
    if len(set(inputs)) != len(inputs):
        return []
    g = case.g
    readers = Counter(t for name in case.ops for t in g.op_by_name(name).inputs)
    live, chain = set(inputs), []
    for name in case.ops:
        op = g.op_by_name(name)
        if op.kind != "elementwise" or len(op.outputs) != 1 or len(set(op.inputs)) != 2:
            continue
        if not all(x in live and readers[x] == 1 and x not in case.outputs for x in op.inputs):
            continue
        out, = op.outputs
        expr = op.roots.get(out)
        if not (isinstance(expr, Binary) and expr.op == "add" and isinstance(expr.a, Tensor)
                and isinstance(expr.b, Tensor) and {expr.a.name, expr.b.name} == set(op.inputs)
                and expr.a.axes == expr.b.axes == cost.leaves(g, out)):
            continue
        live.difference_update(op.inputs)
        live.add(case.class_of[out])
        chain.append(name)
    return chain if len(live) == 1 else []


def _shared_scatters(run, *, packed=False):
    """Count closed adjoint sums with identical scatter destinations, or actually shared launches."""
    targets = defaultdict(set)
    moved, incompatible = set(), set()
    for group in run.groups:
        moved.add(group.tensor)
        if ("nccl:reduce-scatter" not in group.options
                or packed and group.chosen != "nccl:reduce-scatter"):
            incompatible.add(group.tensor)
            continue
        for j in group.moves:
            mv = run.tasks[j]
            targets[group.tensor].add((mv.src, mv.dst, mv.box, run.node_of[j] if packed else None))
    count = 0
    for _, _, dx, _, _ in _siblings(run.case):
        outputs = [run.case.class_of[run.g.op_by_name(name).outputs[0]] for name in dx]
        # Match _edits: local summands join the closed sum after the scatter.
        terms = [t for t in outputs if t in moved]
        if len(terms) < 2 or incompatible.intersection(terms):
            continue
        first = targets[terms[0]]
        if first and all(targets[t] == first for t in terms[1:]) and _sum(run.case, outputs):
            count += 1
    return count


def _matrices(ex, wanted):
    """Use the executor's stride and receiver checks before joining products on any rank."""
    ex._cut()
    if not wanted:
        return {}
    ex.active = None
    base, orders = ex.L, ex._matrix_orders()
    result = {}
    for d in range(ex.world):
        ex.rank, ex.L, ex.matrix_orders = d, base, orders.copy()
        ex.bind(torch.empty(base.size[d], device="meta", dtype=torch.uint8), None, None)
        ex._receiver_geometry()
        for i in wanted[d]:
            ex.L = ex.layouts[ex.phase[ex.node_of[i]]]
            views = ex._matrix(i, {})
            if views is not None and views[0].dtype == torch.bfloat16:
                a, b, y = views
                result[i] = (a.size(0), b.size(1), a.size(1))
    return result


def _messages(run, tensors):
    """Coalesce only messages using the same two-rank communicator and the same primitive."""
    g, tasks, machine, launch = run.g, run.tasks, run.blocks.m, run.blocks.launch
    by_rank = defaultdict(list)
    for gr in run.groups:
        if gr.tensor in tensors and len(gr.members) == 2 and remote(gr.members) and gr.chosen in (
                "nccl:rotation", "nccl:all-reduce"):
            by_rank[gr.members, gr.chosen].append(gr)
    batches = []
    for (ranks, op), groups in by_rank.items():
        if (len(groups) < 2 or len({gr.tensor for gr in groups}) != len(groups)
                or len({g.tensors[gr.tensor].dtype for gr in groups}) != 1
                or len({tasks[gr.moves[0]].coverage is None for gr in groups}) != 1):
            continue
        if not all(len(gr.moves) == 2 and len({cost.nbytes(g, gr.tensor, tasks[j].box) for j in gr.moves}) == 1
                   for gr in groups):
            continue
        size = sum(cost.nbytes(g, gr.tensor, tasks[gr.moves[0]].box) for gr in groups)
        kind = op.removeprefix("nccl:").replace("-", "_")
        secs = collective_time(machine, kind, size, ranks) + 2 * cost.stream_time(machine, 2 * size) + (len(groups)+1) * launch
        batches.append(([j for gr in groups for j in gr.moves], secs))
    return batches


def _edits(run, rp, shapes, ids, group):
    g, bl, tasks = run.g, run.blocks, run.tasks
    machine = bl.m
    fwd, dw, dx, weights, grads = group
    def transfer(size):
        return cost.stream_time(machine, 2 * size) + bl.launch

    def products(ops, axis):
        if len(ops) < 2 or any(ids.get((name, d)) is None for name in ops for d in range(run.mesh.world)):
            return
        batches = []
        for d in range(run.mesh.world):
            js = [ids[name, d] for name in ops]
            if any(j not in shapes for j in js):
                return
            dims = list(zip(*(shapes[j] for j in js), strict=True))
            if any(len(set(v)) != 1 for k, v in enumerate(dims) if k != axis):
                return
            if axis != 2:
                operand = 0 if axis == 1 else 1
                shared = {project(g, op, tasks[j].region, op.inputs[operand])
                          for j in js for op in [g.op_by_name(tasks[j].op)]}
                if len(shared) != 1:
                    return
            m, n, k = (sum(v) if i == axis else v[0] for i, v in enumerate(dims))
            # Stack._products aligns the joined BF16 row stride to 16 bytes.
            extra = 0.
            if axis == 1 and (pad := -n % 8):
                n += pad
                extra = transfer(pad * k * 2)
            if axis == 2 and (pad := -k % 8):
                k += pad
                extra = transfer(pad * m * 2) + transfer(pad * n * 2)
            secs = bl.tab.gemm(m, n, k, b_layout="NK_transpose") if axis == 1 else None
            if secs is None:
                secs = bl.tab.gemm(m, n, k)
            # Concatenated operands and split outputs for a shared input. A dot over
            # concatenated contraction axes produces the sum directly in the leading partial.
            if axis == 2:
                secs += transfer(m*k*2) + transfer(n*k*2)
            else:
                secs += transfer((n if axis == 1 else m)*k*2) + transfer(m*n*2) + (len(js)-1)*bl.launch
            batches.append((js, secs + extra))
        return batches

    for tensors in (weights, grads):
        if batch := _messages(run, tensors):
            yield batch

    for ops, axis in ((fwd, 1), (dw, 0)):
        batch = products(ops, axis)
        if batch:
            yield batch

    outputs = [run.case.class_of[g.op_by_name(name).outputs[0]] for name in dx]
    chain = _sum(run.case, outputs)
    # Locally complete summands need no scatter. Keep them outside the
    # concatenated product and fold them once, after the shared reduction.
    local = set(outputs).difference(gr.tensor for gr in run.groups)
    dx = [name for name, t in zip(dx, outputs, strict=True) if t not in local]
    outputs = [t for t in outputs if t not in local]
    batches = products(dx, 2)
    if not chain or not batches:
        return
    # Each distributed adjoint must have the same private rank-ordered slots.
    scatters = defaultdict(dict)
    for gr in run.groups:
        if gr.tensor not in outputs:
            continue
        if gr.chosen != "nccl:reduce-scatter" or gr.tensor in scatters[gr.members]:
            return
        slots = {tasks[i].dst: tasks[i].box for i in gr.moves}
        if not cost._rank_blocks(g, gr.tensor, [slots[d] for d in gr.members]):
            return
        scatters[gr.members][gr.tensor] = gr
    if sorted(d for members in scatters for d in members) != list(range(run.mesh.world)):
        return
    readers = defaultdict(set)
    for j, pieces in rp.reads.items():
        for piece, _ in pieces:
            readers[piece].add(j)
    for ranks, index in scatters.items():
        if index.keys() != set(outputs):
            return
        groups = [index[t] for t in outputs]
        layout = [{(tasks[i].src, tasks[i].dst, tasks[i].box) for i in gr.moves} for gr in groups]
        if any(s != layout[0] for s in layout):
            return
        batches.append(([i for gr in groups for i in gr.moves], groups[0].seconds))
        for d in ranks:
            adds = [ids.get((name, d)) for name in chain]
            if None in adds:
                return
            merges = []
            for name, gr in zip(dx, groups, strict=True):
                source, = rp.writes[ids[name, d]]
                own = [i for i in gr.moves if tasks[i].dst == d]
                slot = tasks[own[0]].box
                if source.cov is None or cost.nbytes(g, gr.tensor, source.box) != len(ranks)*cost.nbytes(g, gr.tensor, slot):
                    return
                candidates = [p for p in rp.held[d, gr.tensor] if p.cov is None and p.box == slot]
                if len(candidates) != 1 or not isinstance(tasks[candidates[0].maker], Merge):
                    return
                i = candidates[0].maker
                if rp.base(i) is not source or {p.maker for p, _ in rp.reads[i] if p is not source} != set(own):
                    return
                sends = {j for j in gr.moves if tasks[j].src == d}
                if (readers[source] != {i, *sends} or any(rp.reads[j][0][0] is not source for j in sends)
                        or not readers[candidates[0]] <= set(adds)):
                    return
                merges.append(i)
            if (any(rp.writes[j][0].box != slot for j in adds)
                    or any(not readers[rp.writes[j][0]] <= set(adds) for j in adds[:-1])):
                return
            fold = merges + adds
            extra = [(p, box) for j in adds for p, box in rp.reads[j] if p.maker not in fold]
            if (len(extra) != len(local) or {p.tensor for p, _ in extra} != local
                    or any(p.cov is not None or box != slot or p.box != slot
                           or g.tensors[p.tensor].dtype != g.tensors[outputs[0]].dtype for p, box in extra)):
                return
            size = cost.nbytes(g, outputs[0], slot)
            batches.append((fold, transfer(size) + len(extra) * (cost.stream_time(machine, 3 * size) + bl.launch)))
    yield batches


def _contract(run, rp, batches, boundary):
    """Contract the physical queues. Every logical task is retained exactly once."""
    trial = copy(run)
    trial.nodes, trial.node_of = [], {}
    used = {i for js, _ in batches for i in js}
    if len(used) != sum(len(js) for js, _ in batches):
        raise ValueError("physical alternatives must partition their logical work")

    def add(node, js, seconds):
        k = len(trial.nodes)
        trial.nodes.append(replace(node, tasks=js, dur=seconds, deps=set()))
        trial.node_of.update((i, k) for i in js)

    readers = defaultdict(set)
    for j, pieces in rp.reads.items():
        for p, _ in pieces:
            readers[p].add(j)
    for k, node in enumerate(run.nodes):
        remaining = [j for j in node.tasks if j not in used]
        if not remaining:
            continue
        add(node, remaining, run.solo[k])
        if len(remaining) != len(node.tasks):
            if node.kind != "compute":
                raise ValueError("partial collective contraction")
            # Re-price a pointwise kernel after the reduction has absorbed its sum tree.
            fused = trial.nodes[-1]
            internal = {p for j in remaining for p in rp.writes[j]
                        if readers[p] and readers[p] <= set(remaining) and p.tensor not in run.plan.outputs}
            saved = sum(cost.nbytes(run.g, p.tensor, p.box) for p in internal)
            saved += sum(cost.nbytes(run.g, p.tensor, box) for j in remaining for p, box in rp.reads[j]
                         if p.maker in remaining)
            fused.saved = (len(remaining)-1) * run.blocks.launch + saved / run.blocks.m.memories["hbm"].peak
            fused.dur = sum(run.blocks.compute(run.tasks[j].op, run.tasks[j].region) for j in remaining) - fused.saved
    for js, seconds in batches:
        node = run.nodes[run.node_of[js[0]]]
        if any(run.nodes[run.node_of[j]].res != node.res for j in js):
            raise ValueError("incompatible queue membership")
        add(node, js, seconds)
    for i, k in trial.node_of.items():
        trial.nodes[k].deps.update(trial.node_of[p.maker] for p, _ in rp.reads[i]
                                  if p.maker is not None and trial.node_of[p.maker] != k)
    for k, deps in cost._boundary_deps(run.case, run.plan, trial.node_of, trial.nodes, *boundary).items():
        trial.nodes[k].deps.update(deps)
    trial.solo = tuple(n.dur for n in trial.nodes)
    try:
        TopologicalSorter({i: n.deps for i, n in enumerate(trial.nodes)}).prepare()
    except CycleError:
        return None
    _lift(run, trial, set(), boundary)
    return trial


def _transports(run, boundary):
    """Revisit legal transports whose costs change under contraction or direct peer delivery."""
    yield run
    if run.serial:
        return
    gradients = {run.case.class_of[run.g.op_by_name(name).outputs[0]]
                 for _, _, dx, _, _ in _siblings(run.case) for name in dx}
    routes = {tuple(sorted(gr.moves)): gr.chosen for gr in run.groups}
    scatter, exchange = {}, {}
    for group in run.groups:
        if "nccl:reduce-scatter" not in group.options:
            continue
        key = tuple(sorted(group.moves))
        if group.tensor in gradients:
            scatter[key] = "nccl:reduce-scatter"
        if remote(group.members) and "nccl:rotation" in group.options:
            exchange[key] = "nccl:rotation"
    native = cost._native_routes(run.groups)
    preferred = {tuple(sorted(g.moves)): "nccl:p2p" for g in run.groups
                 if "nccl:p2p" in g.options and min(g.options, key=g.options.get) == "nccl:p2p"}
    seen = [routes]
    for policy, reduce, peer in product(({}, native, preferred), (False, True), (False, True)):
        choices = {**routes, **policy, **(exchange if peer else {}), **(scatter if reduce else {})}
        if choices not in seen:
            seen.append(choices)
            trial = cost._Run(run.case, run.plan, run.blocks, choices, serial=False)
            _lift(run, trial, set(), boundary)
            yield trial


def _duplex(run, ex):
    """Opposite sends of the same activation can use a single measured exchange."""
    peers = defaultdict(list)
    for node in run.nodes:
        if len(node.tasks) != 1 or not node.name.startswith("nccl:p2p "):
            continue
        j, = node.tasks
        mv = run.tasks[j]
        if mv.coverage is not None or mv.tensor in run.plan.inputs or any(ex.phase.get(p) for p in node.deps):
            continue
        peers[node.res, mv.tensor].append(j)
    for js in peers.values():
        if len(js) == 2 and (size := cost.pair_payload(run.g, [run.tasks[j] for j in js])):
            price = pair_price("p2p", size)
            if price and price[0] == "nvshmem":
                yield js, price[1]


def _alternatives(run, ex):
    if run.serial or not remote(range(run.mesh.world)):
        return
    groups = list(_siblings(run.case))
    ids, wanted = {}, defaultdict(list)
    names = {name for group in groups for ops in group[:3] for name in ops}
    for j, task in enumerate(run.tasks):
        if isinstance(task, Compute):
            key = task.op, task.dev
            ids[key] = j if key not in ids else None
            if task.op in names:
                wanted[task.dev].append(j)
    shapes = _matrices(ex, wanted)
    if pairs := list(_duplex(run, ex)):
        yield (pairs,)
    for group in groups:
        yield tuple(_edits(run, ex.rp, shapes, ids, group))
    # The direct inputs and outputs of a common reader or producer can be
    # packed even when they have different widths. Keep parameter groups separate.
    activations = {gr.tensor for gr in run.groups} - set(run.case.params) - set(run.case.paired)
    covered = set()
    messages = []
    for name in run.case.ops:
        op = run.g.op_by_name(name)
        for ports in (op.inputs, tuple(run.case.class_of[o] for o in op.outputs)):
            batch = _messages(run, activations.intersection(ports))
            if batch and not any(j in covered for js, _ in batch for j in js):
                messages.append(batch)
                covered.update(j for js, _ in batch for j in js)
    if messages:
        yield tuple(messages)


def _parameter_stack(run):
    """Check the executor's actual parameter tiles before a run occupies a shortlist slot."""
    from proto.ir_study.h100_anchor.plans import report_json
    from proto.ir_study.h100_anchor.stack import Stack

    ex = Stack(run.case, run.plan, report_json(run.report()), run.blocks, 0, run.mesh.world)
    for t in run.case.params:
        for rank, box in run.plan.inputs.get(t, ()):
            tiles = ex.L.tiles[rank, t]
            if len(tiles) != 1 or not tiles[0].holds(ex.g, box):
                print("incompatible parameter storage", t, rank, len(tiles), flush=True)
                return None
    return ex


def _choices(run, *, layers, boundary, width):
    """Rank independent packing edits for one legal transport and retain the unbundled plan."""
    from proto.ir_study.ir_c._refine import _order

    ex = _parameter_stack(run)
    if ex is None:
        return []
    groups = list(_alternatives(run, ex))

    def evaluate(decision):
        edits = [batch for group, bits in zip(groups, decision)
                 for update, use in zip(group, bits, strict=True) if use for batch in update]
        trial = _contract(run, ex.rp, edits, boundary)
        if trial is not None:
            score, trial, _ = _order(trial, None, None, None, layers, boundary)
            return score, decision, trial

    beam = [()]
    for group in groups:
        ranked = []
        for prefix in beam:
            for bits in product((False, True), repeat=len(group)):
                result = evaluate(prefix + (bits,))
                if result is not None:
                    ranked.append(result[:2])
        beam = [bits for _, bits in sorted(ranked)[:width]]
    decisions = set(beam)
    decisions.add(tuple((False,) * len(group) for group in groups))
    return [result for key in sorted(decisions) if (result := evaluate(key)) is not None]


def packed_candidates(owners, layers, boundary, width):
    """Compare physical realizations of this solve's shortlist before joint scheduling."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context

    for run, program in list(owners.items()):
        for alternative in _transports(run, boundary):
            owners[alternative] = program
    evaluate = partial(_choices, layers=layers, boundary=boundary, width=width)
    workers = min(len(owners), 48, len(os.sched_getaffinity(0)))
    ranked = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for i, rows in enumerate(pool.map(evaluate, owners)):
            for score, key, trial in rows:
                ranked.append((score, i, key, trial))
    if not ranked:
        raise ValueError("no physical realization meets the parameter storage constraints")
    from proto.ir_study.ir_c._refine import _partitioned

    programs = list(owners.values())
    selected, counts = {}, Counter()
    for score, i, key, trial in sorted(ranked):
        group = _partitioned(trial.g, programs[i]), _shared_scatters(trial, packed=True)
        if counts[group] < width:
            selected[trial] = programs[i]
            counts[group] += 1
            print("packed", score, "partitioned", group, "owner", i, "edits", key, flush=True)
    return selected
