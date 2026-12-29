"""Fixed 8-way AP and TorchTitan placements for the C8 four-layer training ablation."""
import gzip
import json
import pickle
import sys
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from autokernel.price.machine import load
from proto.ir_study.common import cost
from proto.ir_study.common.cases import SEARCH_MESHES, leaves
from proto.ir_study.h100_anchor import e2e, plans
from proto.ir_study.ir_c._joint import _schedule
from proto.ir_study.ir_c._neighborhood import _joins
from proto.ir_study.ir_c._refine import _trial
from proto.ir_study.ir_c.ir import Digit, Family, Program
from proto.ir_study.ir_c.lower import lower


def placement(cs, mesh, source):
    if cs.name != "C8" or source not in ("ap", "tt"):
        raise ValueError((cs.name, source))
    (role, world), = mesh
    names = {cs.traced.meta["torch"]["sources"][w][1].split(".")[-2]: w for w in cs.params}
    head = leaves(cs.g, names["k_proj"])[0]
    ff = leaves(cs.g, names["gate_proj"])[0]
    hidden = leaves(cs.g, "X0")[-1]

    def split(axis):
        return (Digit(axis, world, role),)

    weights = {}
    for name, w in names.items():
        axes = leaves(cs.g, w)
        if len(axes) == 1:
            weights[w] = ()
        elif source == "ap" and name == "o_proj":
            weights[w] = split(hidden)
        else:
            weights[w] = split(ff if ff in axes else head)

    families = []
    for name in cs.ops:
        op = cs.g.op_by_name(name)
        if ff in op.iter_axes:
            axis = ff
        elif head in op.iter_axes and (op.kind != "einsum" or source == "tt"):
            axis = head
        else:
            axis = cs.sharded
        if axis not in op.iter_axes:
            raise ValueError((name, axis, op.iter_axes))
        grad = cs.class_of[op.outputs[0]]
        replicated = grad in cs.paired and not weights[cs.paired[grad]]
        families.append(Family(name, split(axis), "replicated" if replicated else "consumer"))
    return Program(tuple(families), tuple(weights.items()))


def freeze(path, space, program, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(label="winner", name="winner", case=space.case.name, mesh="8",
                  program=plans.program_json(program), plan=plans.plan_json(run.plan),
                  s1=plans.report_json(run.report()))
    with path.open("x") as f:
        json.dump(record, f)
    e2e._check(path, space.case, space.mesh)


def build(graph, out, source):
    start = monotonic()
    with gzip.open(graph, "rb") as f:
        cs = pickle.load(f)
    mesh = SEARCH_MESHES["8"]
    space = SimpleNamespace(case=cs, mesh=mesh, blocks=cost.Blocks(cs, *load("h100x8")))
    raw = placement(cs, mesh, source)
    base = cost._Run(cs, lower(cs, mesh, raw), space.blocks)
    choices = {tuple(sorted(g.moves)): "nccl:" + g.kind for g in base.groups}
    plain = cost._Run(cs, base.plan, space.blocks, choices, serial=True)
    print(source, [(g.tensor, g.chosen) for g in plain.groups])
    freeze(out / "plain" / "winner.json", space, raw, plain)
    print("plain_s", monotonic() - start)

    # Preserve each operator's spatial partition and the static weights.
    program = next(_joins(cs, raw), raw)
    _, run, _ = _trial(space, None, None, program, 4, ("X1", "dX1"))
    _, scheduled = _schedule([run], 4, ("X1", "dX1"))[0]
    freeze(out / "optimized" / "winner.json", space, program, scheduled)
    print("both_s", monotonic() - start)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
