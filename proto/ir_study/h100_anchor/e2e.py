"""Full-layer IR C search and freeze on H100 meshes, with direct single-host replay."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

from autokernel import paths
from autokernel.mesh.ir import Mesh
from autokernel.price.machine import load
from proto.ir_study.common.builders import covers
from proto.ir_study.common.cases import BATCH, CONFIGS, SEARCH_MESHES, WORLD, case, mesh_name
from proto.ir_study.common.cost import nbytes, price
from proto.ir_study.common.plan import Box, Move
from proto.ir_study.common.topology import profile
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
    skeletons, base, stats = solve_pareto_skeletons(space)
    print("spatial", {k: stats[k] for k in ("pairs", "vars", "binaries", "rows", "nonzeros")}, flush=True)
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
        elif world > WORLD:
            places = plan.inputs[w]
            shards = {box for _, box in places}
            if (len(places) != world or len(dict(places)) != world or len(shards) < 2
                    or not covers(cs.g, list(shards), Box())
                    or any(nbytes(cs.g, w, b) * len(shards) != nbytes(cs.g, w, Box()) for b in shards)):
                raise ValueError(f"{w} is not evenly partitioned across at least two shards")
    if sorted(i for node in s1["nodes"] for i in node["tasks"]) != list(range(len(plan.tasks))):
        raise ValueError("schedule does not partition the plan tasks")
    if world > WORLD:
        for node in s1["nodes"]:
            for j in node["tasks"]:
                task = plan.tasks[j]
                if isinstance(task, Move) and task.src // WORLD != task.dst // WORLD and node["kind"] != "nccl":
                    raise ValueError(f"cross-node move {j} requires NCCL")
    Replay(cs, plan)
    print("selected", "choice", dict(program.graph_selection), "time", [f.op for f in program.mappings if timed(f.splits)])


def _search(out, name, mesh, layers=4):
    start = time.monotonic()
    cs = case(name, "full", mesh)
    ex = cs.g.extraction
    if ex is None:
        raise ValueError("expected an extracted e-graph")
    print("source", cs.model, BATCH[cs.model], CONFIGS[cs.model]["full"], mesh, "h100x8")
    if Mesh(mesh).world > WORLD:
        path = profile
        print("measured EFA", WORLD, "ranks per host", hashlib.sha256(path.read_bytes()).hexdigest(), path)
    tables = Path(paths.table("h100", "leaf_measured")).parent
    for path in [Path(paths.machine_json("h100x8")), Path(paths.subgroup_table("h100x8")),
                 *sorted(tables.glob("*.jsonl"))]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    print("e-graph", "ops", len(cs.ops), "alternative classes",
          sum(len(ops) > 1 for ops in cs.alternatives.values()), "residents", len(ex.residents))
    m, tab = load("h100x8")
    cg = coarsen(cs)
    if cs.paired:
        with gzip.open(out / "case.pkl.gz", "xb") as f:
            pickle.dump(cs, f, protocol=5)
        record = plans._training_plan(SpatialSpace(cg, mesh, m, tab), layers, "winner")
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
    parser.add_argument("--mesh", choices=SEARCH_MESHES, default="8")
    parser.add_argument("--rotary", type=Path, help="native export for checked execution (required for C7/C8)")
    parser.add_argument("--search-only", action="store_true", help="stop after CPU replay and plan freeze")
    args = parser.parse_args()
    mesh = SEARCH_MESHES[args.mesh]
    if not args.search_only and Mesh(mesh).world > WORLD:
        parser.error("multi-node meshes require --search-only")
    if not args.search_only and (args.rotary or args.case in ("C7", "C8")):
        if not args.rotary or not args.rotary.is_file():
            parser.error("execution requires an existing --rotary export")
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
