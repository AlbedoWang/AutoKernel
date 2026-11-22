"""MLA on the mechanism fixture's H100 shape, using the current MILP and CUDA G5 path.

Run with torchrun --nproc_per_node=8 -m tests.gpu.test_mla_extraction --out <records>.
The two restricted arms fix the attention form and the associated resident reads.
The unrestricted arm uses the same candidates, prices, layouts and solver settings.
The historical hand-written graphs run through the same solver with their cuts fixed.
"""
import argparse
import json
import os
from pathlib import Path

from tests.helpers.mla_manual import ALTERNATIVES


def _restrict_form(p, form):
    from gurobipy import quicksum

    from autokernel.kernel.expr import Tensor, walk
    from autokernel.mesh.classify import classify
    from autokernel.mesh.egraph import value_sources

    g = p.g
    reads = {name: {node.name for node in walk(root) if isinstance(node, Tensor)}
             for name, root in g.definitions.items()}
    attention = {}
    for op in g.ops:
        if not p.by_op[op.name]:
            continue
        match = classify(g, op)
        if match is not None and match.roles.get("scores"):
            attention[op.name] = match.roles

    allowed = {}
    for op, roles in attention.items():
        scores = roles["scores"]
        widths = tuple(g.axes[axis].size for _, _, axis in scores)
        if form == "asw" and widths == (g.axes["d"].size,) and not roles["shared_value"]:
            key, value = scores[0][1], roles["value"]
            cache = (g.extraction.residents.get(key), g.extraction.residents.get(value))
            if (reads.get(cache[0]) == {"C", "W_UK", "Kr"} and reads.get(cache[1]) == {"C", "W_UV"}):
                allowed[op] = cache
        if form == "abs" and widths == (g.axes["r"].size, g.axes["dr"].size) and roles["shared_value"]:
            if "C" in value_sources(g, scores[0][1]) and "Kr" in value_sources(g, scores[1][1]):
                allowed[op] = ()
    if not allowed:
        raise AssertionError(f"no constructed MLA candidates for {form}")

    visible_outputs = {name for op in map(g.op_by_name, allowed) for name in op.outputs if name not in op.stats}

    def transfers_from(names):
        return [i for i, xf in enumerate(p.xfers) if not xf.via_need and xf.src.tensor in names]

    attention_reads = transfers_from(visible_outputs)
    projection_reads = []
    if form == "abs":
        projections = ({"Wq", "W_UK"}, {"Wq"}, {"W_UV", "Wo"})
        for leaves in projections:
            names = {name for name, inputs in reads.items() if inputs == leaves
                     and (leaves != {"Wq"} or "dr" in g.tensors[name].axes)}
            projections_from = transfers_from(names)
            if not projections_from:
                raise AssertionError(f"no resident projection for {sorted(leaves)}")
            projection_reads.append(projections_from)

    def rows(_, model, x, y):
        model.update()
        active = {op: quicksum(x[i] for i in p.by_op[op]) for op in attention}
        model.addConstr(quicksum(active[op] for op in allowed) == 1)
        model.addConstr(quicksum(v for op, v in active.items() if op not in allowed) == 0)
        model.addConstr(quicksum(y[i] for i in attention_reads) >= 1)
        for op, cache in allowed.items():
            for name in cache:
                model.addConstr(active[op] <= model.getVarByName(f"mat[{name}]"))
        for reads_from in projection_reads:
            model.addConstr(quicksum(y[i] for i in reads_from) >= 1)

    return rows


def _solve(graph, inputs, workload, machine_name, out):
    from gurobipy import GRB

    from autokernel.mesh.egraph import Extraction
    from autokernel.price.machine import load
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import load_calib
    from autokernel.search.problem import build
    from autokernel.search.space import FULL
    from tests.helpers.mla_manual import build as manual_graph

    machine, tables = load(machine_name)
    calib = load_calib(machine)
    problem_options = dict(gen=None, space=FULL, calib=calib, **inputs)
    solutions = {}

    def solve(name, problem):
        solution = milp.solve(problem, gap=0.0)
        fields = ("obj", "status", "gap", "secs", "comp", "comm", "mem", "t", "nvars", "ncons")
        solutions[name] = {key: solution[key] for key in fields} if solution is not None else None
        (out / "solve.json").write_text(json.dumps(solutions, indent=1))
        if solution is None or solution["status"] != GRB.OPTIMAL:
            raise AssertionError(f"MLA {name}: solver did not prove an optimum")
        assignment = export.from_solution(problem, solution)
        plan = export.plan_to_json(assignment)
        plan.update(workload=workload, pred_us=solution["obj"] * 1e6, machine=machine_name, gen="none", space="full")
        (out / f"{name}.json").write_text(json.dumps(plan, indent=1))

    for form in ALTERNATIVES:
        fixed = manual_graph(form, B=workload["B"], N=workload["N"], mesh=graph.mesh.dims)
        fixed.extraction = Extraction({}, {}, {}, {})  # every op in the reference graph has mandatory coverage
        solve(f"manual_{form}", build(fixed, machine, tables, **problem_options))

    problem = build(graph, machine, tables, **problem_options)
    for form in (*ALTERNATIVES, "unrestricted"):
        problem.extra_rows = _restrict_form(problem, form) if form in ALTERNATIVES else None
        solve(form, problem)

    manual = min(solutions[f"manual_{form}"]["obj"] for form in ALTERNATIVES)
    restricted = min(solutions[form]["obj"] for form in ALTERNATIVES)
    unrestricted = solutions["unrestricted"]["obj"]
    tolerance = 1e-9
    comparison = dict(manual_min_s=manual, restricted_min_s=restricted, unrestricted_s=unrestricted,
                      tolerance_s=tolerance, restricted_matches_manual=abs(restricted - manual) <= tolerance,
                      unrestricted_not_worse=unrestricted <= restricted + tolerance)
    (out / "solve.json").write_text(json.dumps({**solutions, "comparison": comparison}, indent=1))
    print(json.dumps(comparison), flush=True)
    return comparison["restricted_matches_manual"] and comparison["unrestricted_not_worse"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    fixture = Path(__file__).parents[1] / "fixtures" / "plans" / "mech" / "mla_abs.json"
    record = json.loads(fixture.read_text())
    if os.environ.setdefault("AK_MACHINE", record["machine"]) != record["machine"]:
        raise ValueError(f"MLA fixture requires AK_MACHINE={record['machine']}")

    import torch
    import torch.distributed as dist

    from autokernel.runtime.harness import run
    from autokernel.runtime.lower import lower
    from autokernel.runtime.nccl_env import configure_nccl
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload

    spec = {k: v for k, v in record["workload"].items() if k != "variant"}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world == spec["world"] and "H100" in torch.cuda.get_device_name(local_rank)
    torch.cuda.set_device(local_rank)
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))

    graph, inputs = workload(spec)
    bad = 0
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        bad += not _solve(graph, inputs, spec, record["machine"], out)
    dist.barrier()
    for form in (*ALTERNATIVES, "unrestricted"):
        data = json.loads((out / f"{form}.json").read_text())
        assignment = plan_from_json(data)
        plan = lower(graph, assignment, pred_us=data["pred_us"])
        result = run(graph, assignment, plan, rank, world, seed=0, do_graph=False,
                     tol=5e-2, tag=f"MLA {form}", out=out / "g5.jsonl")
        bad += result["status"] != "OK"
        dist.barrier()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
