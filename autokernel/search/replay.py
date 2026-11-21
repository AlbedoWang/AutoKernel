"""Assemble a selected solution and reconcile its exported executions with the solver's rows."""
from __future__ import annotations

import math

from autokernel.mesh.frag import frag_from_json
from autokernel.mesh.ir import Illegal


def replay(program, problem, sol, mem_model):
    from autokernel.runtime.alloc import allocate
    from autokernel.search.mesh_problem import evaluate
    from dataclasses import replace
    from autokernel.mesh.placement import Place

    def identity(frag):
        return replace(frag, key=frag.key[:5] if frag.kind == "xfer" else frag.key,
                       place=Place(0, (), ()), buffers=tuple(replace(b, live=("run",)) for b in frag.buffers)).digest

    found = set()

    def visit(value):
        if isinstance(value, dict):
            if "digest" in value and "body" in value and "place" in value:
                frag = frag_from_json(value)
                # Export can extend a materialization's lifetime after selected view/keep paths are resolved.
                found.add(identity(frag))
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)
    visit([task.args for task in program.tasks])
    chosen = [problem.cands[i].frag for i in set(sol["pick"].values())]
    chosen += [problem.xfers[i].frag for i in sol["real"].values() if i is not None and problem.xfers[i].frag is not None
               and (problem.xfers[i].real.kind != "ident" or "views" in dict(problem.xfers[i].frag.body.args))]
    for f in chosen:
        if f is not None and identity(f) not in found:
            raise Illegal(f"{f.key}: assembled program lost its selected fragment")
    total, detail = evaluate(problem, sol["pick"], sol["res"], sol["real"], sol["keep"], sol["recompute"],
                             mem_model=mem_model, return_detail=True, strict=True)
    for field, absolute in (("comp", 1e-10), ("comm", 1e-10), ("mem", 1.0)):
        for seg, (actual, expected) in enumerate(zip(detail[field], sol[field])):
            if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=absolute):
                raise Illegal(f"segment {seg}: assembled {field} {actual} differs from solver {expected}")
    if not math.isclose(total, sol["obj"], rel_tol=1e-6, abs_tol=1e-9):
        raise Illegal(f"assembled time {total} differs from solver objective {sol['obj']}")
    for seg, actual in enumerate(map(max, zip(detail["comp"], detail["comm"]))):
        if not math.isclose(actual, sol["t"][seg], rel_tol=1e-6, abs_tol=1e-9):
            raise Illegal(f"segment {seg}: assembled time {actual} differs from solver {sol['t'][seg]}")
    for seg, bound in enumerate(sol["mem"]):
        actual = sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= seg <= b.live[1])
        if actual > bound + 1:
            raise Illegal(f"segment {seg}: assembled buffers {actual} exceed solver memory {bound}")
    _, arenas, _ = allocate(program.buffers, len(program.segments))
    if sum(arenas.values()) > max(sol["mem"], default=0) + 1:
        raise Illegal(f"assembled arena {sum(arenas.values())} exceeds solver memory bound {max(sol['mem'])}")
    return detail
