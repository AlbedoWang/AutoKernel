"""Full-layer IR C search, plan freeze and checked execution on one H100x8 node."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from autokernel import paths
from autokernel.mesh.ir import Mesh
from autokernel.price.machine import load
from proto.ir_study.common.cases import BATCH, CONFIGS, MESH_NAMES, case, mesh_name
from proto.ir_study.common.cost import nbytes, price
from proto.ir_study.common.plan import Box
from proto.ir_study.h100_anchor import plans
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import _reduction_partitions, coarsen
from proto.ir_study.ir_c.ir import timed
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons
from proto.ir_study.ir_c.weights import program_weights


def _inference_plan(space):
    cs, mesh = space.case, space.mesh
    skeletons, base, _ = solve_pareto_skeletons(space)
    free = base["free"]["macro_program"]
    seeds = [free, base["default"]["macro_program"], *(s.macro_program for s in skeletons)]
    seeds.extend(lns._time_seeds(lns.Moves(space.cg, mesh), free))
    beam, trace = lns.search_stage2(space.cg, mesh, space.m, space.tab, list(dict.fromkeys(seeds)))
    if not beam:
        raise ValueError("no legal inference program")
    print("stage 2", trace["final"], "T4", trace["t4"])
    if trace["t4"].get("ok") is False:
        raise ValueError(trace["t4"])
    program = beam[0].unpacked
    plan = lower(cs, mesh, program)
    report = price(cs, plan, space.m, space.tab, space.blocks)
    return dict(label="winner", name="winner", case=cs.name, mesh=mesh_name(mesh),
                program=plans.program_json(program), plan=plans.plan_json(plan), s1=plans.report_json(report))


def _check(path, cs, mesh):
    from proto.ir_study.h100_anchor.execute import Replay, target_of

    plan, s1, record = plans.load(path)
    program = plans.program_from_json(record["program"])
    if target_of([path], False) != (cs.name, mesh) or (plan.case, plan.mesh) != (cs.name, mesh):
        raise ValueError("plan target mismatch")
    inputs, outputs = cs.io(mesh, plan.inputs)
    if plan.outputs != outputs or any(plan.inputs[t] != b for t, b in inputs.items()):
        raise ValueError("boundary or gradient layout mismatch")
    world = Mesh(mesh).world
    for w in program_weights(cs, program):
        if len(cs.g.tensors[w].axes) > 1:
            sizes = [0] * world
            for rank, box in plan.inputs[w]:
                sizes[rank] += nbytes(cs.g, w, box)
            if any(size * world != nbytes(cs.g, w, Box()) for size in sizes):
                raise ValueError(f"{w} is not evenly sharded: {sizes}")
    if sorted(i for node in s1["nodes"] for i in node["tasks"]) != list(range(len(plan.tasks))):
        raise ValueError("schedule does not partition the plan tasks")
    Replay(cs, plan)
    print("selected", "choice", dict(program.choice), "time", [f.op for f in program.families if timed(f.digits)])


def _search(out, name, mesh):
    start = time.monotonic()
    cs = case(name, "full")
    ex = cs.g.extraction
    if ex is None:
        raise ValueError("expected an extracted e-graph")
    print("source", cs.model, BATCH[cs.model], CONFIGS[cs.model]["full"], mesh, "h100x8")
    tables = Path(paths.table("h100", "leaf_measured")).parent
    for path in [Path(paths.machine_json("h100x8")), Path(paths.subgroup_table("h100x8")),
                 *sorted(tables.glob("*.jsonl"))]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    print("e-graph", "ops", len(cs.ops), "alternative classes",
          sum(len(ops) > 1 for ops in cs.alternatives.values()), "residents", len(ex.residents))
    m, tab = load("h100x8")
    cg = coarsen(cs)
    if cs.paired:
        record = plans._training_plan(SpatialSpace(cg, mesh, m, tab), 4, "winner")
    else:
        candidates = (_inference_plan(SpatialSpace(group, mesh, m, tab)) for group in _reduction_partitions(cg))
        record = min(candidates, key=lambda r: r["s1"]["makespan"])
    pending = out / "pending.json"
    pending.write_text(json.dumps(record))
    _check(pending, cs, mesh)
    winner = pending.rename(out / "winner.json")
    print("frozen", hashlib.sha256(winner.read_bytes()).hexdigest(), winner, "build_to_freeze_s", time.monotonic()-start)
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    parser.add_argument("--case", choices=("C4", "C6", "C7", "C8"), default="C8")
    parser.add_argument("--mesh", choices=MESH_NAMES, default="8")
    parser.add_argument("--rotary", type=Path, help="native export for checked execution (required for C7/C8)")
    parser.add_argument("--search-only", action="store_true", help="stop after CPU replay and plan freeze")
    args = parser.parse_args()
    if not args.search_only and (args.rotary or args.case in ("C7", "C8")):
        if not args.rotary or not args.rotary.is_file():
            parser.error("execution requires an existing --rotary export")
    mesh = MESH_NAMES[args.mesh]
    args.out.mkdir(parents=True)
    log = args.out / "search.log"
    print("search log", log, flush=True)
    with log.open("x", buffering=1) as stream, redirect_stdout(stream):
        winner = _search(args.out, args.case, mesh)
    print("frozen plan", winner, flush=True)
    if not args.search_only:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={Mesh(mesh).world}",
               "-m", "proto.ir_study.h100_anchor.execute", str(args.out / "results.jsonl"), str(winner)]
        if args.rotary:
            cmd.extend(("--rotary", str(args.rotary)))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
