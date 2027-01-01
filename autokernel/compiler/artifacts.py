"""Stable JSON encoding of Block IR, its task graph and its queued schedule."""
import json
from dataclasses import asdict

from autokernel.compiler.ir.block import AxisSplit, OpMapping, BlockProgram
from autokernel.compiler.ir.tasks import Box, Compute, Merge, Move, TaskGraph


def program_json(prog: BlockProgram):
    """Keep the existing on-disk keys and their order independent of the compiler's names."""
    return dict(
        families=[dict(op=m.op, digits=tuple(asdict(d) for d in m.splits), merge=m.reduction,
                       kernel=m.kernel, routes=m.routing) for m in prog.mappings],
        params=[[w, [asdict(d) for d in ds]] for w, ds in prog.parameter_placement],
        choice=list(prog.graph_selection),
        fences=list(prog.fences),
    )


def program_from_json(d) -> BlockProgram:
    def splits(items):
        return tuple(AxisSplit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"]) for x in items)

    mappings = tuple(OpMapping(f["op"], splits(f["digits"]), f["merge"], f["kernel"],
                               tuple(tuple(r) for r in f["routes"])) for f in d["families"])
    return BlockProgram(mappings, tuple((w, splits(ds)) for w, ds in d["params"]),
                        tuple(tuple(c) for c in d["choice"]), tuple(d["fences"]))


def box_json(b):
    return [[a, [list(iv) for iv in ivs]] for a, ivs in b.ranges]


def box_from(j):
    return Box(tuple((a, tuple(tuple(iv) for iv in ivs)) for a, ivs in j))


def cov_json(cov):
    if cov is None:
        return None
    return {"box": box_json(cov)} if isinstance(cov, Box) else {"boxes": [box_json(b) for b in cov]}


def cov_from(j):
    if j is None:
        return None
    return box_from(j["box"]) if "box" in j else tuple(box_from(b) for b in j["boxes"])


def task_json(t):
    if isinstance(t, Compute):
        return dict(kind="compute", dev=t.dev, op=t.op, region=box_json(t.region), step=t.step, kernel=t.kernel)
    if isinstance(t, Merge):
        return dict(kind="merge", dev=t.dev, tensor=t.tensor, box=box_json(t.box), step=t.step, kernel=t.kernel)
    return dict(kind="move", tensor=t.tensor, box=box_json(t.box), src=t.src, dst=t.dst, step=t.step, via=t.via,
                coverage=cov_json(t.coverage))


def task_from(j):
    if j["kind"] == "compute":
        return Compute(j["dev"], j["op"], box_from(j["region"]), j["step"], j["kernel"])
    if j["kind"] == "merge":
        return Merge(j["dev"], j["tensor"], box_from(j["box"]), j["step"], j["kernel"])
    return Move(j["tensor"], box_from(j["box"]), j["src"], j["dst"], j["step"], j["via"], cov_from(j["coverage"]))


def plan_json(plan):
    places = lambda d: {t: [[dev, box_json(b)] for dev, b in v] for t, v in d.items()}      # noqa: E731
    return dict(case=plan.case, mesh=[list(x) for x in plan.mesh], name=plan.name, choice=plan.choice,
                inputs=places(plan.inputs), outputs=places(plan.outputs), tasks=[task_json(t) for t in plan.tasks])


def plan_from(j):
    places = lambda d: {t: [(dev, box_from(b)) for dev, b in v] for t, v in d.items()}      # noqa: E731
    return TaskGraph(j["case"], tuple(tuple(x) for x in j["mesh"]), [task_from(t) for t in j["tasks"]],
                places(j["inputs"]), places(j["outputs"]), dict(j["choice"]), j["name"])


def report_json(r):
    return dict(makespan=r.makespan, critical=r.critical, breakdown=r.breakdown, busy=r.busy,
                peak_bytes=r.peak_bytes, weight_bytes=r.weight_bytes, **schedule_fields(r))


def schedule_fields(r):
    """Launch order and movement choices shared by in-memory and frozen schedules."""
    return dict(groups=[dict(tensor=g.tensor, step=g.step, moves=g.moves, members=list(g.members), n=g.n, kind=g.kind,
                             options=g.options, ce_into=g.ce_into, chosen=g.chosen) for g in r.groups],
                nodes=[dict(name=n.name, kind=n.kind, res=[list(x) for x in n.res], order=list(n.order), tasks=n.tasks,
                            deps=sorted(n.deps), dur=n.dur, saved=n.saved, start=n.start, finish=n.finish,
                            after=n.after) for n in r.nodes])


def record(winner, name, mesh):
    return dict(label=name, name=name, case=winner.run.case.name, mesh=mesh,
                program=program_json(winner.program), plan=plan_json(winner.run.plan),
                s1=report_json(winner.run.report()))


def load(path):
    """(TaskGraph, the S1 report dict, the record) of a JSON this module wrote"""
    with open(path) as f:
        d = json.load(f)
    return plan_from(d["plan"]), d["s1"], d
