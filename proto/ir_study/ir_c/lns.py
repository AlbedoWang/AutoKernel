"""Bindings for the original study's evaluation pool and expert comparisons."""
from dataclasses import replace
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal
from autokernel.compiler.ir.block import OpMapping, BlockProgram
from autokernel.compiler.lower import computed, lower
from autokernel.compiler.search.milp import fuse
from autokernel.compiler.search.lns import (
    _check_small, _coordinate, _ENV, _evaluate, _evaluate_fused, _init, _kernels, _log_search, _no_fallback,
    _Pool, _search_stage2, _select, _spatial, _time_seeds, ATTEMPTS, blame, Candidate, canonical, FINAL_TOP,
    HOT, HOT_K, hotspots, m4, M4_EVERY, Moves, NEIGHBOURS, OPERATORS, own_kernels, PROCESSES, REGION_SIZES,
    Result, signature_hash, STALL_REL, STALL_ROUNDS, TRANSFER,
)
from proto.ir_study.common.cases import case


class S1Pool(_Pool):
    def __init__(self, case_name, mesh, processes=PROCESSES, size="full", fused=True):
        super().__init__(case, case_name, mesh, processes, size, fused)


def t4(cs, mesh, prog):
    return _check_small(case, cs, mesh, prog)


def search_stage2(cg, mesh, m, tab, seeds, beam_width=12, budget_seconds=240.0, procs=PROCESSES, seed=0, fused=True):
    return _search_stage2(case, cg, mesh, m, tab, seeds, beam_width, budget_seconds, procs, seed, fused,
                          neighbours=NEIGHBOURS, stall_rounds=STALL_ROUNDS, m4_every=M4_EVERY)


def random_macro_program(cg, mesh, rng, moves=None):
    """a development seed until Stage 1 (M2) provides them: every MacroOp the case's default G' computes (its members
    computed under case.choice) at a uniformly drawn spatial option (spatial.macro_digits, SpatialSpace's options),
    merge consumer; no time digit, route, fence or weight start"""
    mv = moves or Moves(cg, tuple(tuple(d) for d in mesh))
    ops = set(computed(cg.case, cg.case.choice))
    return BlockProgram(tuple(OpMapping(mc.name, rng.choice(mv.options(mc.name)), "consumer")
                         for mc in cg.macros if set(mc.ops) <= ops))


def own_signature(cs, mesh, prog, m, tab, blocks):
    """the signature hash of an op program as an expert is compared: milp.fuse, its own params, lowered"""
    fused, _ = fuse(cs, mesh, prog, m, tab, blocks)
    return signature_hash(cs, lower(cs, mesh, fused))


def _expert_signature(k):
    from proto.ir_study.ir_c import experts as E
    e = _ENV
    _, _, make = E.programs(e["cs"], e["mesh"])[k]
    try:
        prog = make()
        return {own_signature(e["cs"], e["mesh"], p, e["m"], e["tab"], e["blocks"])
                for p in (prog, replace(prog, parameter_placement=()))}
    except (Illegal, ValueError, IndexError):
        return set()


def expert_signatures(cs, mesh, procs=PROCESSES):
    """the signature hashes of every expert (experts.programs) that lowers: own_signature at its own params and with
    params () (weights where read, a seed's convention), in `procs` worker processes"""
    from proto.ir_study.ir_c import experts as E
    mesh = tuple(tuple(d) for d in mesh)
    with Pool(procs, initializer=_init, initargs=(case, cs.name, mesh, cs.size)) as pool:
        return set().union(*pool.map(_expert_signature, range(len(E.programs(cs, mesh))), chunksize=1))
