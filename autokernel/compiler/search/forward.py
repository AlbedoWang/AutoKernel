"""Forward-only spatial seeds followed by the existing local search."""
from autokernel.compiler import cost
from autokernel.compiler.lower import lower
from autokernel.compiler.search import lns
from autokernel.compiler.search.candidate import ScheduledProgram
from autokernel.compiler.search.spatial_milp import solve_pareto_skeletons


def forward_candidates(space, build_case) -> list[ScheduledProgram]:
    cs, mesh = space.case, space.mesh
    skeletons, base, stats = solve_pareto_skeletons(space)
    print("spatial", {k: stats[k] for k in ("pairs", "vars", "binaries", "rows", "nonzeros")}, flush=True)
    free = base["free"]["macro_program"]
    seeds = [free, base["default"]["macro_program"], *(s.macro_program for s in skeletons)]
    seeds.extend(lns._time_seeds(lns.Moves(space.cg, mesh), free))
    beam, trace = lns._search_stage2(build_case, space.cg, mesh, space.m, space.tab, list(dict.fromkeys(seeds)))
    if not beam:
        raise ValueError("no legal inference program")
    print("stage 2", trace["final"], "T4", trace["t4"])
    if trace["t4"].get("ok") is False:
        raise ValueError(trace["t4"])
    program = beam[0].unpacked
    plan = lower(cs, mesh, program)
    run = cost._select(cs, plan, space.blocks)
    return [ScheduledProgram(run.report().makespan, program, run)]
