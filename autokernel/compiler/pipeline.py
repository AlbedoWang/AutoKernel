"""Compile a traced region. All passes operate on the same space and scheduled candidates."""
from collections.abc import Callable
from functools import partial

from autokernel.compiler.search.candidate import ScheduledProgram
from autokernel.compiler.search.coarsen import _reduction_partitions
from autokernel.compiler.search.exterior import exterior_candidates
from autokernel.compiler.search.forward import forward_candidates
from autokernel.compiler.search.refine import _shortlist, schedule_candidates
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.mesh.ir import Illegal


def _compile(
    space: SpatialSpace,
    propose: Callable[[SpatialSpace], list[ScheduledProgram]],
    finalize: Callable[[list[ScheduledProgram]], list[ScheduledProgram]] | None = None,
) -> list[ScheduledProgram]:
    # Partition order is also the tie break. Pool the shortlists before joint scheduling.
    candidates = []
    for cg in _reduction_partitions(space.cg):
        part = space if cg is space.cg else SpatialSpace(cg, space.mesh, space.m, space.tab)
        candidates.extend(propose(part))
    return finalize(candidates) if finalize else candidates


def compile_stack(space: SpatialSpace, layers, boundary, *, width=5) -> list[ScheduledProgram]:
    propose = partial(_shortlist, layers=layers, boundary=boundary, width=width)
    finalize = partial(schedule_candidates, layers=layers, boundary=boundary, width=width)
    return _compile(space, propose, finalize)


def compile_layer(space: SpatialSpace, layers, build_case) -> ScheduledProgram:
    """Paired gradients require scheduling across repeated forward and backward regions."""
    if space.case.paired:
        winner = compile_stack(space, layers, ("X1", "dX1"))[0]
        print("selected stack score", winner.score, flush=True)
        return winner
    candidates = _compile(space, partial(forward_candidates, build_case=build_case))
    return min(candidates, key=lambda c: c.score)


def compile_exterior(space: SpatialSpace) -> tuple[int, list[ScheduledProgram]]:
    candidates = _compile(space, exterior_candidates)
    if not candidates:
        raise Illegal("no executable exterior in the search budget")
    best = min(range(len(candidates)), key=lambda i: candidates[i].score)
    print("selected", best, "objectives", [c.score for c in candidates], flush=True)
    return best, candidates
