"""Refine a shortlist of existing S1 runs under the multi-layer objective."""
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from proto.ir_study.common import cost
from proto.ir_study.ir_c._joint import _REGIONS, _partition, _physical, _region, _schedule, _score
from proto.ir_study.ir_c._neighborhood import _coarser, _layouts, _lift, _storage, _subsets, _sums
from proto.ir_study.ir_c.lns import Moves
from proto.ir_study.ir_c.lower import lower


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


def _refine(space, candidates, layers, boundary, *, width=5):
    """One expansion per transform. Only lowered plans passing the actual S1 contract reach the solver."""
    moves = Moves(space.cg, space.mesh)
    frontier = {}
    for program, run in candidates:
        value = _time(run, layers, boundary)
        if program not in frontier or value < frontier[program][0]:
            frontier[program] = value, run
    seen = set(frontier)

    def best():
        return sorted(frontier, key=lambda p: frontier[p][0])[:width]

    for expand in (lambda p: _layouts(moves, p),
                   lambda p: _storage(space.case, space.mesh, p),
                   lambda p: _replicas(space, p),
                   lambda p: _coarser(space.case, space.mesh, p),
                   lambda p: _sums(space, p)):
        for program in best()[:2]:
            for proposal in expand(program):
                if proposal in seen:
                    continue
                seen.add(proposal)
                result = _trial(space, frontier[program][1], program, proposal, layers, boundary)
                if result is not None:
                    frontier[proposal] = result
        frontier = {p: frontier[p] for p in best()}
    owners = {run: program for program, (_, run) in frontier.items()}
    return [(score, owners[run], run) for score, run in _schedule(list(owners), layers, boundary)]
