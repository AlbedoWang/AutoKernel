"""Cumulative execution ablation on the just-frozen C8 automatic selection.

Use only this experiment's fresh graph. There is no candidate ranking or search here.
The last row is the original selection with its actual physical queues.
"""
import gzip
import pickle
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from autokernel.price.machine import load
from proto.ir_study.common import cost
from proto.ir_study.common.cases import SEARCH_MESHES
from proto.ir_study.h100_anchor import plans
from proto.ir_study.ir_c._joint import _schedule
from proto.ir_study.ir_c._refine import _order
from proto.ir_study.ir_c.ir import TIME, timed
from proto.ir_study.ir_c.lower import lower

from fixed import freeze


def sequence(source, out):
    with gzip.open(source / "case.pkl.gz", "rb") as f:
        cs = pickle.load(f)
    final, schedule, record = plans.load(source / "winner.json")
    mesh = SEARCH_MESHES["8"]
    if cs.name != "C8" or final.mesh != mesh:
        raise ValueError((cs.name, final.mesh))
    blocks = cost.Blocks(cs, *load("h100x8"))
    space = SimpleNamespace(case=cs, mesh=mesh, blocks=blocks)
    full = plans.program_from_json(record["program"])
    if any(d.shift or f.routes for f in full.families for _, d in timed(f.digits)):
        raise ValueError("a shifted or routed tile needs its own transport control")
    whole = replace(full, families=tuple(
        replace(f, digits=tuple(d for d in f.digits if d.role not in TIME)) for f in full.families))
    for name, program, collective in (("spatial", plans.unfused(whole), True),
                                      ("fusion", whole, True),
                                      ("copies", whole, False),
                                      ("temporal", full, False)):
        plan = lower(cs, mesh, program)
        if (plan.inputs, plan.outputs) != (final.inputs, final.outputs):
            raise ValueError((name, "changed boundary"))
        run = cost._Run(cs, plan, blocks)
        if collective:
            # Some point-to-point moves have no collective equivalent. Preserve
            # these exact copies and use NCCL only where the group supports it.
            choices = {tuple(sorted(g.moves)): "nccl:" + g.kind for g in run.groups
                       if "nccl:" + g.kind in g.options}
            run = cost._Run(cs, plan, blocks, choices, serial=True)
        if name == "temporal":
            if plan.tasks != final.tasks:
                raise ValueError("full task graph changed during replay")
            if [(g.moves, g.chosen) for g in run.groups] != [(g["moves"], g["chosen"]) for g in schedule["groups"]]:
                raise ValueError("last transition must change queue order alone")
        print(name, len(plan.tasks), Counter(g.chosen for g in run.groups), flush=True)
        freeze(out / name / "winner.json", space, program, run)
        if name == "copies":
            # Isolate the effect of tiling after giving the whole plan its
            # own queue optimization. Keep every transfer on the same engine.
            boundary = ("X1", "dX1")
            _order(run, None, None, program, 4, boundary)
            _, scheduled = _schedule([run], 4, boundary)[0]
            freeze(out / "joint" / "winner.json", space, program, scheduled)


if __name__ == "__main__":
    sequence(Path(sys.argv[1]), Path(sys.argv[2]))
