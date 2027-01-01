"""Search a non-repeated region with fixed boundary layouts."""
import time
from dataclasses import replace

from autokernel.compiler import cost
from autokernel.compiler.lower import lower
from autokernel.compiler.search.candidate import ScheduledProgram
from autokernel.compiler.search.spatial_milp import MacroView, SpatialMILP, skeleton_programs
from autokernel.mesh.ir import Illegal


def exterior_candidates(space) -> list[ScheduledProgram]:
    print(space.counts(), flush=True)
    view = MacroView(space, prune=True)
    solver = SpatialMILP(view, 8, additive=True, default_gprime=False, zigzag=False)
    # Constrain the gradient boundary during lowering. Price as a single, unrepeated graph.
    ext = replace(space.case, paired={})
    blocks = cost.Blocks(ext, space.m, space.tab)
    deadline = time.monotonic() + 120
    while (remaining := deadline - time.monotonic()) > 0:
        row = solver.run(remaining)
        if row is None:
            break
        _, program = skeleton_programs(view, row["sel"], row["mat"])
        params = tuple((w, space.placements[w][i]) for w, i in row["z"].items())
        program = replace(program, parameter_placement=params)
        try:
            plan = lower(space.case, space.mesh, program)
            run = cost._select(ext, plan, blocks)
            run.report()
        except Illegal as err:
            print("infeasible joint movement", err, flush=True)
            solver.cut(row["sel"])
            continue
        print("legal exterior", row, flush=True)
        return [ScheduledProgram(row["objective"], program, run)]
    return []
