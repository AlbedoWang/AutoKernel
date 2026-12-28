"""Search from spatial programs generated in this invocation under the multi-layer objective."""
import os
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

from autokernel.mesh.ir import Illegal
from proto.ir_study.common import cost
from proto.ir_study.ir_c._joint import _REGIONS, _partition, _physical, _region, _schedule, _score
from proto.ir_study.ir_c._neighborhood import (_coarser, _joins, _layouts, _lift, _rotations, _storage, _subsets,
                                               _sums, _tiles)
from proto.ir_study.ir_c._queues import _endpoints, _ready_order
from proto.ir_study.ir_c.coarsen import _reduction_partitions
from proto.ir_study.ir_c.lns import Moves, _log_search
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import US, MacroView, SpatialMILP, skeleton_programs, solve_pareto_skeletons


def _replicas(space, program):
    options = {w for w, ds in program.params if ds and len(space.case.g.tensors[w].axes) == 1}
    for change in _subsets(options):
        yield replace(program, params=tuple((w, () if w in change else ds) for w, ds in program.params))


def _trial(space, parent, program, proposed, layers, boundary):
    try:
        plan = lower(space.case, space.mesh, proposed)
        base = cost._Run(space.case, plan, space.blocks)
    except Illegal:
        return None
    if space.case.paired and space.blocks.fallback:
        raise ValueError(("unpriced library call", space.blocks.fallback))
    # An independent transfer can use a gap in the preceding layer. Its best engine can differ
    # from the isolated plan even when the dependent collectives retain their implementation.
    routes = [(choices, serial) for _, choices, serial in cost._routes(base)]
    for choices, serial in tuple(routes):
        if choices and not serial:
            dependent = {ids: opt for ids, opt in choices.items()
                         if any(base.nodes[base.node_of[i]].deps for i in ids)}
            if dependent and dependent != choices:
                routes.append((dependent, False))
    trials = []
    for choices, serial in routes:
        run = cost._Run(space.case, plan, space.blocks, choices, serial=serial) if choices else base
        trials.append(_order(run, parent, program, proposed, layers, boundary))
    return min(trials, key=lambda row: row[0])


def _order(run, parent, program, proposed, layers, boundary):
    phases, loads = _partition(run, boundary[0])
    nodes, sizes = _physical(run, phases, loads)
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
        for x, y in zip(program.families, proposed.families, strict=True):
            if x.digits != y.digits:
                changed.update(d.axis for d in set(x.digits) ^ set(y.digits))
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


def _prefetch_starts(space, start, lambdas, limit):
    """Also price transfers that cannot be issued from the layer's resident weights."""
    view = MacroView(space, prune=True)
    problem = SpatialMILP(view)
    with problem.m as model:
        model.addConstr(problem.T >= problem.CE)
        dependent = 0.
        for t, i, j in view.pairs:
            if t not in space.case.params:
                for weight, pair in problem.variants(t, i, j):
                    peak = sum(max((s for (e, _), s in pair.busy.items() if e == engine), default=0.)
                               for engine in ("copy", "compute", "nccl"))
                    dependent += peak * US * weight
        for lam in lambdas:
            model.setObjective(problem.T + lam * dependent + 1e-3 * problem.Comm)
            model.reset()
            problem.start(start["sel"], start["mat"], start["z"])
            rows, stats, _ = problem.pool_run(limit, 50, 5, mode=0)
            print("prefetch", lam, stats, flush=True)
            for row in rows:
                _, program = skeleton_programs(view, row["sel"], row["mat"])
                yield program, row["z"]


def _copy_space(space):
    """A smaller spatial relaxation without collective binaries or duplicated sum sites.
    Every layout it proposes still competes under all transfer policies during stack replay."""
    projected = copy(space)
    projected.options = {m: [x for x in opts if x.merge != "replicated"] for m, opts in space.options.items()}
    projected.prod, projected.need = projected._classes()
    projected.pairs = {key: replace(pair, nccl=None) for key, pair in space.pairs.items()
                       if key[1] in projected.prod[key[0]]}
    return projected


def _starts(space, lambdas, limit):
    skeletons, base, _ = solve_pareto_skeletons(space, lambdas=lambdas, time_limit_per_solve=limit)
    yield base["free"]["program"], base["free"]["z"]
    yield base["default"]["program"], base["default"]["z"]
    for s in skeletons:
        yield s.program, s.z
    yield from _prefetch_starts(space, base["free"], lambdas, limit)


def _shortlist(space, layers, boundary, width):
    """Start with this graph's spatial solves and keep only physically replayed programs."""
    moves = Moves(space.cg, space.mesh)
    # Workers lower and price programs. Keep the spatial MILP's options and pair tables in the parent.
    trial_space = SimpleNamespace(case=space.case, mesh=space.mesh, blocks=space.blocks)
    frontier, seen, initial = {}, set(), {}

    def best():
        return sorted(frontier, key=lambda p: frontier[p][0])

    def consider(proposals, parent=None):
        batch = list(dict.fromkeys(p for p in proposals if p not in seen))
        seen.update(batch)
        program, prior = parent if parent is not None else (None, None)
        evaluate = partial(_trial, trial_space, prior, program, layers=layers, boundary=boundary)
        for proposal, result in zip(batch, pool.map(evaluate, batch), strict=True):
            if result is not None:
                frontier[proposal] = result[:2]
                initial[proposal] = result[2]
                if len(frontier) > width:
                    del frontier[best()[-1]]

    lambdas, limit = (0., .25, .6, 1., 2.), 20
    starts = list(_starts(space, lambdas, limit))
    # Retain the copy-only relaxation even when collective binaries yield several layouts.
    if any(pair.nccl for pair in space.pairs.values()):
        starts.extend(_starts(_copy_space(space), lambdas, limit))
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(48, available)
    print("training scoring workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = {}
        for index, (program, placement) in enumerate(starts):
            params = tuple((w, space.placements[w][k]) for w, k in placement.items())
            seed = replace(program, params=params)
            if seed not in seen and seed not in pending:
                pending[seed] = None
                pending.update(dict.fromkeys(_tiles(moves, seed)))
            if index == 0:
                pending.update(dict.fromkeys(_rotations(moves, seed)))
            if len(pending) >= 2 * workers or index + 1 == len(starts):
                consider(pending)
                pending.clear()
                print("spatial", index, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)

        for expand, args in ((_layouts, (moves,)), (_storage, (space.case, space.mesh)), (_replicas, (space,)),
                             (_coarser, (space.case, space.mesh)), (_sums, (space,)), (_joins, (space.case,))):
            parents = [(p, frontier[p][1]) for p in best()[:2]]
            for program, run in parents:
                consider(expand(*args, program), (program, run))
            print(expand.__name__, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)
    _log_search("generated", seen)
    _log_search("scored", initial)
    for program in best():
        rank = 1 + sum(v < initial[program] for v in initial.values())
        print("shortlist", initial[program], "raw rank", rank, "scheduled", frontier[program][0], flush=True)
    return {frontier[p][1]: p for p in best()}


def _refine(space, layers, boundary, *, width=5):
    """Keep each grouping's shortlist for a single joint queue solve."""
    owners = {}
    for cg in _reduction_partitions(space.cg):
        candidate = space if cg is space.cg else SpatialSpace(cg, space.mesh, space.m, space.tab)
        owners.update(_shortlist(candidate, layers, boundary, width))
    return [(score, owners[run], run) for score, run in _schedule(list(owners), layers, boundary)]
