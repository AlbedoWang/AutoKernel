"""Full-layer Block IR search and freeze on H100 meshes, with direct single-host replay."""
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
from autokernel.compiler import artifacts
from autokernel.compiler.check import check_schedule
from autokernel.compiler.ir.block import timed
from autokernel.compiler.pipeline import compile_layer
from autokernel.compiler.search.coarsen import coarsen
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.compiler.topology import WORLD, profile
from workloads.cases import BATCH, CONFIGS, SEARCH_MESHES, case, mesh_name, target_of


def _check(path, cs, mesh):
    plan, s1, record = artifacts.load(path)
    program = artifacts.program_from_json(record["program"])
    if target_of([path], False) != (cs.name, mesh) or (plan.case, plan.mesh) != (cs.name, mesh):
        raise ValueError("plan target mismatch")
    check_schedule(cs, mesh, program, plan, s1)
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
    selected = compile_layer(SpatialSpace(cg, mesh, m, tab), layers, case)
    record = artifacts.record(selected, "winner", mesh_name(mesh))
    pending = out / "pending.json"
    pending.write_text(json.dumps(record))
    _check(pending, cs, mesh)
    winner = pending.rename(out / "winner.json")
    print("frozen", hashlib.sha256(winner.read_bytes()).hexdigest(), winner, "build_to_freeze_s", time.monotonic()-start)
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory")
    parser.add_argument("--case", choices=("llama_prefill", "deepseek_v3_prefill", "deepseek_v3_decode",
                                           "llama_layer_train"), default="llama_layer_train")
    parser.add_argument("--mesh", choices=SEARCH_MESHES, default="8")
    parser.add_argument("--rotary", type=Path, help="native export for checked execution (required for decode and training)")
    parser.add_argument("--search-only", action="store_true", help="stop after CPU replay and plan freeze")
    args = parser.parse_args()
    mesh = SEARCH_MESHES[args.mesh]
    if not args.search_only and Mesh(mesh).world > WORLD:
        parser.error("multi-node meshes require --search-only")
    if not args.search_only and (args.rotary or args.case in ("deepseek_v3_decode", "llama_layer_train")):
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
               "-m", "examples.execute", str(args.out / "results.jsonl"), str(winner)]
        if args.rotary:
            cmd.extend(("--rotary", str(args.rotary)))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
