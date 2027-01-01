"""Search from spatial programs generated in this invocation under the multi-layer objective."""
import math
import os
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from types import SimpleNamespace

from autokernel.mesh.ir import Illegal
from autokernel.compiler import cost
from autokernel.compiler.topology import WORLD
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.topology import remote
from autokernel.compiler.schedule.joint import _REGIONS, _partition, _physical, _region, _schedule, _score
from autokernel.compiler.search.neighborhood import (_coarser, _consumer_splits, _gather_layout, _gradient_owners, _joins, _layouts, _lift,
                                               _rotations, _shared_reads, _storage, _subsets, _sums, _tiles)
from autokernel.compiler.schedule.queues import _endpoints, _ready_order
from autokernel.compiler.search.coarsen import _reduction_partitions, macro_program
from autokernel.compiler.ir.block import is_spatial, timed
from autokernel.compiler.search.lns import Moves, _log_search
from autokernel.compiler.lower import lower
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.compiler.search.spatial_milp import _static_spmd, US, MacroView, SpatialMILP, skeleton_programs, solve_pareto_skeletons


def _replicas(space, program):
    if not remote(range(math.prod(n for _, n in space.mesh))):
        options = {w for w, ds in program.parameter_placement if ds and len(space.case.g.tensors[w].axes) == 1}
        for change in _subsets(options):
            yield replace(program, parameter_placement=tuple((w, () if w in change else ds) for w, ds in program.parameter_placement))
        return
    options = {}
    for w, current in program.parameter_placement:
        if len(space.case.g.tensors[w].axes) != 1:
            continue
        for digits in space.placements[w]:
            if digits != current:
                options.setdefault(tuple(d.role for d in digits), {})[w] = digits
    for layout in options.values():
        for change in _subsets(layout):
            yield replace(program, parameter_placement=tuple((w, layout[w] if w in change else ds) for w, ds in program.parameter_placement))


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
    # The single-stream route screen cannot see a hole on the other fabric.
    if any(remote(g.members) for g in base.groups):
        local = {ids: opt for unit in cost.reducing_units(base.groups).values() for ids, opt in unit.items()}
        if local and (local, False) not in routes:
            routes.append((local, False))
        # A collective may absorb a Merge that a cheaper send/recv leaves on compute.
        native = cost._native_routes(base.groups)
        if any(g.chosen == "nccl:p2p" and len(g.options) > 1 for g in base.groups):
            routes.extend(({**choices, **native}, serial) for choices, serial in tuple(routes))
        # Replay the same graph with sparse peer exchanges as well as native RS.
        # The local fold remains a normal Merge on the consumer's compute queue.
        exchange = {tuple(sorted(g.moves)): "nccl:rotation" for g in base.groups
                    if "nccl:reduce-scatter" in g.options and "nccl:rotation" in g.options}
        if exchange:
            routes.extend(({**choices, **exchange}, False) for choices, serial in tuple(routes) if not serial)
        # Native and exchange overrides can produce identical maps. Replay each once.
        unique = {}
        for choices, serial in routes:
            unique.setdefault((frozenset(choices.items()), serial), (choices, serial))
        routes = unique.values()
    trials = []
    for choices, serial in routes:
        run = cost._Run(space.case, plan, space.blocks, choices, serial=serial) if choices else base
        trials.append(_order(run, parent, program, proposed, layers, boundary))
    return min(trials, key=lambda row: row[0])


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
                               for engine in ("copy", "compute", "nccl", "efa"))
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
    projected.options = {m: [x for x in opts if x.reduction != "replicated"] for m, opts in space.options.items()}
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


def _distributed_starts(space):
    """Also solve the additive projection without replicating contractions.
    This only seeds the normal joint search. It need not be feasible.
    """
    view = MacroView(space, prune=True)
    problem = SpatialMILP(view, additive=True)
    with problem.m as model:
        required = {axis for axis, size in space.mesh if size > 1}
        for macro in space.cg.macros:
            if not any(space.g.op_by_name(n).kind in CONTRACTING for n in macro.ops):
                continue
            choices = view.options[macro.name]
            split = [required.issubset(d.role for d in opt.splits) for opt in choices]
            if any(split):
                for r, used in enumerate(split):
                    if not used:
                        problem.x[macro.name, r].ub = 0
        row = problem.run(120.)
        print("distributed contractions", model.Status, model.Runtime, model.SolCount, flush=True)
        if row is not None:
            print("distributed objective", row["objective"], "gap", row["gap"], flush=True)
            _, program = skeleton_programs(view, row["sel"], row["mat"])
            yield program, row["z"]


def _locality_starts(space, aligned_starts):
    """Additional starts only. Partition an internal contraction axis within a host
    and keep the boundary partition across hosts. Reuse the full problem's pairs.
    """
    split = space.case.sharded
    if not split or len(space.mesh) != 2 or space.mesh[-1][1] != WORLD:
        return
    (outer, hosts), (inner, local) = space.mesh
    boundary = {a for t in space.case.inputs for a in leaves(space.g, t)}
    clusters = {}
    for macro in space.cg.macros:
        if not macro.is_contracting or split not in macro.axes:
            continue
        for axis in sorted(set(macro.axes) - boundary):
            key = {(split, outer, hosts), (axis, inner, local)}
            opts = [o for o in space.options[macro.name]
                    if {(d.axis, d.role, d.n) for d in o.splits} == key]
            if opts:
                clusters.setdefault(axis, {})[macro.name] = opts
    def projected(choices):
        restricted = copy(space)
        restricted.options = {**space.options, **choices}
        restricted.prod, restricted.need = restricted._classes()
        restricted.pairs = {(t, i, j): p for (t, i, j), p in space.pairs.items()
                            if i in restricted.prod[t] and j in restricted.need[t]}
        yield from _distributed_starts(restricted)

    # The boundary layout avoids moving activations between projections.
    # Keep the weight placements, gradient reductions and other macros free.
    params, grads = set(space.case.params), set(space.case.paired)
    aligned = {}
    for macro in space.cg.macros:
        if not (params.intersection(macro.inputs) or grads.intersection(macro.outputs)):
            continue
        opts = [o for o in space.options[macro.name]
                if tuple((d.role, d.n) for d in o.splits) == space.mesh
                and all(d.axis == split and not d.zigzag for d in o.splits)]
        if opts:
            aligned[macro.name] = opts
    if aligned:
        print("boundary-aligned parameters", sorted(aligned), flush=True)
        aligned_starts.extend(projected(aligned))

    # The branches of a closed sum can have different reduction axes.
    # Match the local contributor groups and the final scatter slots.
    from autokernel.compiler.search.packing import _siblings, _sum
    shared = {}
    for _, _, dx, _, _ in _siblings(space.case):
        terms = [space.case.class_of[space.g.op_by_name(n).outputs[0]] for n in dx]
        adds = _sum(space.case, terms)
        if not adds:
            continue
        patch = {}
        for name in (*dx, *adds):
            macro = space.cg.op_to_macro[name]
            axes = space.g.op_by_name(name).contract_axes if name in dx else (split,)
            opts = [o for o in space.options[macro] if o.reduction != "replicated"
                    and len(o.splits) == 2 and not any(d.zigzag for d in o.splits)
                    and o.splits[0].axis == split and o.splits[0].role == outer
                    and o.splits[1].axis in axes and o.splits[1].role == inner]
            if not opts:
                break
            patch[macro] = opts
        else:
            shared.update(patch)
    if shared:
        print("aligned adjoint sums", sorted(shared), flush=True)
        aligned_starts.extend(projected(shared))

    # Try each shared axis and a single joint start for disjoint contractions.
    together = {}
    for axis in sorted(clusters, key=lambda a: (-space.g.axes[a].size, a)):
        choices = clusters[axis]
        if len(choices) < 2 or set(choices) <= together.keys():
            continue
        print("intra-host axis", axis, sorted(choices), flush=True)
        yield from projected(choices)
        together = {**choices, **together}
    if together and together not in clusters.values():
        print("intra-host groups", sorted(together), flush=True)
        yield from projected(together)
        # A parameter-free consumer can expose different axes from its producers.
        # Keep those consumers free to choose their own partition in an extra start.
        anchored = {m.name: together[m.name] for m in space.cg.macros
                    if m.name in together and (params.intersection(m.inputs) or grads.intersection(m.outputs))}
        if anchored and anchored != together and anchored not in clusters.values():
            print("intra-host parameter groups", sorted(anchored), flush=True)
            yield from projected(anchored)


def _recombined_starts(space, lambdas, limit):
    """Recombine layouts observed in this invocation, keeping all parameter placement choices."""
    import time
    start = time.monotonic()
    seeds = []
    for candidate in (space, _copy_space(space)):
        view = MacroView(candidate, prune=True)
        extra = []
        base = _static_spmd(view, 8, limit, print, extra)
        for row in (base["free"], base["default"], *extra):
            _, program = skeleton_programs(view, row["sel"], row["mat"])
            seeds.append((program, row["z"]))
    seeds.extend(_distributed_starts(space))
    aligned = []
    seeds.extend(_locality_starts(space, aligned))
    print("additive starts", len(seeds) + len(aligned), "elapsed", time.monotonic()-start, flush=True)
    yield from seeds
    yield from aligned
    # A bounded sweep of a larger domain need not recover the layouts of
    # the smaller one. Expand only when alignment adds a new macro option.
    observed = {}
    for pool in (seeds, aligned):
        before = sum(map(len, observed.values()))
        for program, _ in pool:
            for family in macro_program(space.cg, program).mappings:
                observed.setdefault(family.op, set()).add(family.splits)
        if sum(map(len, observed.values())) == before:
            continue
        restricted = copy(space)
        restricted.options = {op: [o for o in opts if op not in observed or o.splits in observed[op]]
                              for op, opts in space.options.items()}
        restricted.prod, restricted.need = restricted._classes()
        restricted.pairs = {(t, i, j): p for (t, i, j), p in space.pairs.items()
                            if i in restricted.prod[t] and j in restricted.need[t]}
        print("options and pairs full to restricted",
              [(sum(map(len, s.options.values())),len(s.pairs)) for s in (space, restricted)], flush=True)
        for subproblem in (restricted, _copy_space(restricted)):
            yield from _starts(subproblem, lambdas, limit)
            print("restricted sweep elapsed", time.monotonic()-start, flush=True)


def _partitioned(g, program):
    """Whether every contraction divides its work over the whole mesh."""
    return all(math.prod(d.n for d in f.splits if is_spatial(d)) == g.mesh.world
               for f in program.mappings if g.op_by_name(f.op).kind in CONTRACTING)


def _shortlist(space, layers, boundary, width):
    """Start with this graph's spatial solves and keep only physically replayed programs."""
    moves = Moves(space.cg, space.mesh)
    # Workers lower and price programs. Keep the spatial MILP's options and pair tables in the parent.
    trial_space = SimpleNamespace(case=space.case, mesh=space.mesh, blocks=space.blocks)
    frontier, seen, initial = {}, set(), {}
    distributed = remote(range(math.prod(size for _, size in space.mesh)))
    if distributed:
        from autokernel.compiler.search.packing import _parameter_stack, _shared_scatters

    # A replicated projection can win before compatible products and reductions
    # are packed. Give each family its own beam until the joint physical solve.
    def best(limit=width):
        ranked = sorted(frontier, key=lambda p: frontier[p][0])
        result = []
        for group in sorted({frontier[p][2] for p in ranked}):
            result.extend([p for p in ranked if frontier[p][2] == group][:limit])
        return result

    def submit(proposals, parent=None):
        if distributed:
            proposals = (variant for p in proposals for variant in (p, _gradient_owners(space.case, p)))
        batch = list(dict.fromkeys(p for p in proposals if p not in seen))
        seen.update(batch)
        program, prior = parent if parent is not None else (None, None)
        evaluate = partial(_trial, trial_space, prior, program, layers=layers, boundary=boundary)
        return zip(batch, pool.map(evaluate, batch), strict=True)

    def consider(trials):
        for proposal, result in trials:
            if result is not None:
                tiles = [(f.op, d.axis, d.n, d.shift) for f in proposal.mappings for _, d in timed(f.splits)]
                print("priced", result[0], result[2], len(tiles), tiles, flush=True)
                initial[proposal] = result[2]
                group = (_partitioned(space.g, proposal), _shared_scatters(result[1])) if distributed else False
                peers = [p for p in frontier if frontier[p][2] == group]
                if len(peers) == width:
                    worst = max(reversed(peers), key=lambda p: frontier[p][0])
                    if result[0] >= frontier[worst][0]:
                        continue
                if distributed and _parameter_stack(result[1]) is None:
                    continue
                if len(peers) == width:
                    del frontier[worst]
                frontier[proposal] = result[0], result[1], group

    lambdas, limit = (0., .25, .6, 1., 2.), 20
    if distributed:
        starts = list(_recombined_starts(space, lambdas, limit))
    else:
        starts = list(_starts(space, lambdas, limit))
        if any(pair.nccl for pair in space.pairs.values()):
            starts.extend(_starts(_copy_space(space), lambdas, limit))
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    workers = min(48, available)
    print("training scoring workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = {}
        for index, (program, placement) in enumerate(starts):
            params = tuple((w, space.placements[w][k]) for w, k in placement.items())
            seed = replace(program, parameter_placement=params)
            print("seed", index, "duplicate", seed in seen or seed in pending, flush=True)
            if seed not in seen and seed not in pending:
                pending[seed] = None
                if distributed:
                    pending[_gather_layout(space, seed)] = None
                    pending.update(dict.fromkeys(_consumer_splits(moves, seed)))
                    pending.update(dict.fromkeys(_shared_reads(space, moves, seed)))
                pending.update(dict.fromkeys(_tiles(moves, seed)))
                if distributed:
                    pending.update(dict.fromkeys(_sums(space, seed)))
            if index == 0:
                pending.update(dict.fromkeys(_rotations(moves, seed)))
            # The distributed seeds are independent. Avoid draining the worker pool at each batch.
            if (not distributed and len(pending) >= 2 * workers) or index + 1 == len(starts):
                consider(submit(pending))
                pending.clear()
                print("spatial", index, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)

        for expand, args in ((_layouts, (moves,)), (_storage, (space.case, space.mesh)), (_replicas, (space,)),
                             (_coarser, (space.case, space.mesh)), (_sums, (space,)), (_joins, (space.case,))):
            parents = [(p, frontier[p][1]) for p in best(2)]
            # The parent set is fixed for a whole round. Submit all its batches
            # before draining in order, preserving deduplication and tie breaks.
            jobs = [submit(expand(*args, program), (program, run)) for program, run in parents]
            for trials in jobs:
                consider(trials)
            print(expand.__name__, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)
        if remote(range(math.prod(moves.dims.values()))):
            parents = [(p, frontier[p][1]) for p in best(2)]
            jobs = [submit(_tiles(moves, program, run), (program, run)) for program, run in parents]
            for trials in jobs:
                consider(trials)
            print("subgroup tiles", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)
    _log_search("generated", seen)
    _log_search("scored", initial)
    for program in best():
        rank = 1 + sum(v < initial[program] for v in initial.values())
        print("shortlist", initial[program], "raw rank", rank, "scheduled", frontier[program][0],
              "partitioned", frontier[program][2], flush=True)
    return {frontier[p][1]: p for p in best()}


def _refine(space, layers, boundary, *, width=5):
    """Keep each grouping's shortlist for a single joint queue solve."""
    owners = {}
    for cg in _reduction_partitions(space.cg):
        candidate = space if cg is space.cg else SpatialSpace(cg, space.mesh, space.m, space.tab)
        owners.update(_shortlist(candidate, layers, boundary, width))
    distributed = remote(range(math.prod(n for _, n in space.mesh)))
    if distributed:
        from autokernel.compiler.search.packing import _shared_scatters, packed_candidates
        owners = packed_candidates(owners, layers, boundary, width)
    scheduled = _schedule(list(owners), layers, boundary)
    if distributed:
        for score, trial in scheduled:
            print("joint replay", score, "partitioned", _partitioned(trial.g, owners[trial]),
                  "scatters", _shared_scatters(trial, packed=True), "nodes", len(trial.nodes), flush=True)
        # Store actual prefetch and staging costs in the replay of the selected program.
        run = scheduled[0][1]
        phases, loads = _partition(run, boundary[0])
        nodes, _ = _physical(run, phases, loads, layers)
        for node, placed in zip(run.nodes, nodes, strict=True):
            node.dur = placed.dur
        cost.schedule(run.nodes)
    return [(score, owners[run], run) for score, run in scheduled]
