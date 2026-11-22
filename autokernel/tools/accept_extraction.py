"""PLAN_redesign §6 P2 acceptance (CPU, solver only): MLA written once, graph rewrites in the MILP.

Five solves of the same machine, prices, candidates and solver settings (library kernels, the FULL space, gap 0):
  manual_asw / manual_abs   the two historical hand-written graphs (tests/helpers/mla_manual.py), every op mandatory
  asw / abs                 the single specification's extraction restricted to that form (its attention cut and the
                            resident values the hand-written graph assumes)
  unrestricted              the single specification's extraction, free
Gate: min(asw, abs) == min(manual_asw, manual_abs) and unrestricted <= min(asw, abs).  Plans are written next to
solve.json; tests/gpu/test_mla_extraction.py runs them on the GPU (G5).
usage: python -m autokernel.tools.accept_extraction --out DIR [--shape '{"B": 32, "N": 8192}'] [--mesh 8] [--gen none]
"""
import argparse
import json
import os
from pathlib import Path


def restrict_form(p, form):
    """extra_rows for milp.solve: the extraction takes exactly the attention form `form` (asw: one score term over
    the full head dim reading the decompressed key and value as residents; abs: two score terms, the latent value
    shared with the key, and the absorbed projections resident)."""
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
            if reads.get(cache[0]) == {"C", "W_UK", "Kr"} and reads.get(cache[1]) == {"C", "W_UV"}:
                allowed[op] = cache
        if form == "abs" and sorted(widths) == sorted((g.axes["r"].size, g.axes["dr"].size)) and roles["shared_value"]:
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
        for leaves in ({"Wq", "W_UK"}, {"W_UV", "Wo"}):
            names = {name for name, inputs in reads.items() if inputs == leaves}
            projections_from = transfers_from(names)
            if not projections_from:
                raise AssertionError(f"no resident projection for {sorted(leaves)}")
            projection_reads.append(projections_from)

    def rows(_, model, x, y):
        model.update()
        active = {op: quicksum(x[i] for i in p.by_op[op]) for op in attention}
        model.addConstr(quicksum(active[op] for op in allowed) == 1)
        model.addConstr(quicksum(v for op, v in active.items() if op not in allowed) == 0)
        if attention_reads:
            model.addConstr(quicksum(y[i] for i in attention_reads) >= 1)
        for op, cache in allowed.items():
            for name in cache:
                model.addConstr(active[op] <= model.getVarByName(f"mat[{name}]"))
        for reads_from in projection_reads:
            model.addConstr(quicksum(y[i] for i in reads_from) >= 1)

    return rows


def solve_arms(workload, machine_name, out, gen="none", time_limit=None):
    """Solve the five arms; returns the comparison dict (also written to out/solve.json)."""
    from gurobipy import GRB

    from autokernel.mesh.egraph import Extraction
    from autokernel.price.machine import load
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import load_calib
    from autokernel.search.problem import build
    from autokernel.search.space import FULL
    from autokernel.workloads.registry import workload as make
    from tests.helpers.mla_manual import ALTERNATIVES, build as manual_graph

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    machine, tables = load(machine_name)
    calib = load_calib(machine)
    graph, inputs = make({k: v for k, v in workload.items() if k != "variant"})
    if gen != "none":
        raise NotImplementedError("the acceptance compares library-kernel plans (gen none)")
    problem_options = dict(gen=None, space=FULL, calib=calib, **inputs)
    solutions = {}

    def solve(name, problem):
        kw = dict(gap=0.0)
        if time_limit:
            kw["time_limit"] = time_limit
        solution = milp.solve(problem, **kw)
        fields = ("obj", "status", "gap", "secs", "comp", "comm", "mem", "t", "nvars", "ncons")
        solutions[name] = {key: solution[key] for key in fields} if solution is not None else None
        (out / "solve.json").write_text(json.dumps(solutions, indent=1, default=str))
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
        problem.extra_rows = restrict_form(problem, form) if form in ALTERNATIVES else None
        solve(form, problem)

    manual = min(solutions[f"manual_{form}"]["obj"] for form in ALTERNATIVES)
    restricted = min(solutions[form]["obj"] for form in ALTERNATIVES)
    unrestricted = solutions["unrestricted"]["obj"]
    tolerance = 1e-9
    comparison = dict(manual_min_s=manual, restricted_min_s=restricted, unrestricted_s=unrestricted,
                      tolerance_s=tolerance, restricted_matches_manual=abs(restricted - manual) <= tolerance,
                      unrestricted_not_worse=unrestricted <= restricted + tolerance)
    (out / "solve.json").write_text(json.dumps({**solutions, "comparison": comparison}, indent=1, default=str))
    return comparison


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shape", default='{"B": 32, "N": 8192}')
    ap.add_argument("--mesh", default="8")
    ap.add_argument("--time_limit", type=float, default=1800.0)
    args = ap.parse_args()
    machine = os.environ.setdefault("AK_MACHINE", "h100x8")
    mesh = [int(x) for x in args.mesh.split(",")]
    workload = dict(kind="mla", world=8, mesh=mesh, **json.loads(args.shape))
    comparison = solve_arms(workload, machine, args.out, time_limit=args.time_limit)
    print(json.dumps(comparison), flush=True)
    raise SystemExit(0 if comparison["restricted_matches_manual"] and comparison["unrestricted_not_worse"] else 1)


if __name__ == "__main__":
    main()
