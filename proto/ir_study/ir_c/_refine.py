"""Search from spatial programs generated in this invocation under the multi-layer objective."""
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from proto.ir_study.common import cost
from proto.ir_study.ir_c._joint import _REGIONS, _partition, _physical, _region, _schedule, _score
from proto.ir_study.ir_c._neighborhood import _coarser, _layouts, _lift, _storage, _subsets, _sums, _tiles
from proto.ir_study.ir_c.lns import Moves
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons


def _replicas(space, program):
    options = {w for w, ds in program.params if ds and len(space.case.g.tensors[w].axes) == 1}
    for change in _subsets(options):
        yield replace(program, params=tuple((w, () if w in change else ds) for w, ds in program.params))


def _time(run, layers, boundary):
    phases, loads = _partition(run, boundary[0])
    nodes, sizes = _physical(run, phases, loads)
    regions = [_region(run, nodes, sizes, phases, loads, *region) for region in _REGIONS]
    return _score(nodes, phases, loads, regions, layers)


def _trial(space, parent, program, proposed, layers, boundary):
    try:
        plan = lower(space.case, space.mesh, proposed)
    except Illegal:
        return None
    report = cost.price(space.case, plan, space.m, space.tab, space.blocks)
    if space.blocks.fallback:
        raise ValueError(("unpriced library call", space.blocks.fallback))
    fixed = {tuple(sorted(g.moves)): g.chosen for g in report.groups}
    run = cost._Run(space.case, plan, space.blocks, fixed)
    original = _time(run, layers, boundary)
    if parent is None:
        return original, run
    baseline = [n.order for n in run.nodes]
    changed = set()
    for x, y in zip(program.families, proposed.families, strict=True):
        if x.digits != y.digits:
            changed.update(d.axis for d in set(x.digits) ^ set(y.digits))
    _lift(parent, run, changed, boundary)
    projected = _time(run, layers, boundary)
    if original < projected:
        for node, order in zip(run.nodes, baseline, strict=True):
            node.order = order
        cost.schedule(run.nodes)
    return min(original, projected), run


def _refine(space, layers, boundary, *, width=5):
    """Start with this graph's spatial solves and keep only physically replayed programs."""
    moves = Moves(space.cg, space.mesh)
    frontier, seen = {}, set()

    def best():
        return sorted(frontier, key=lambda p: frontier[p][0])[:width]

    def consider(proposal, parent=None):
        if proposal in seen:
            return
        seen.add(proposal)
        program, prior = parent if parent is not None else (None, None)
        result = _trial(space, prior, program, proposal, layers, boundary)
        if result is not None:
            frontier[proposal] = result
            if len(frontier) > width:
                del frontier[max(reversed(frontier), key=lambda p: frontier[p][0])]

    skeletons, base, _ = solve_pareto_skeletons(space, time_limit_per_solve=20)
    starts = [(base["free"]["program"], base["free"]["z"])]
    starts.extend((s.program, s.z) for s in skeletons)
    for index, (program, placement) in enumerate(starts):
        params = tuple((w, space.placements[w][k]) for w, k in placement.items())
        seed = replace(program, params=params)
        consider(seed)
        for candidate in _tiles(moves, seed):
            consider(candidate)
        print("spatial", index, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)

    for expand, args in ((_layouts, (moves,)), (_storage, (space.case, space.mesh)), (_replicas, (space,)),
                         (_coarser, (space.case, space.mesh)), (_sums, (space,))):
        parents = [(p, frontier[p][1]) for p in best()[:2]]
        for program, run in parents:
            for proposal in expand(*args, program):
                consider(proposal, (program, run))
        print(expand.__name__, "seen", len(seen), "scores", [frontier[p][0] for p in best()], flush=True)
    owners = {frontier[p][1]: p for p in best()}
    return [(score, owners[run], run) for score, run in _schedule(list(owners), layers, boundary)]
