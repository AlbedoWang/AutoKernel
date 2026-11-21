"""Search/export/assembly acceptance on the existing DP training graph; numerical checks run on CUDA."""
import json

import pytest

from autokernel.mesh.schedule import memory_profile
from autokernel.runtime.lower import lower
from autokernel.search import export, milp
from autokernel.search.mesh_problem import evaluate
from autokernel.workloads.registry import workload
from tests.unit.test_memory import deferred_gradient_plan


def recompute_plan(selected, provider="lib"):
    wd, g, p, _, _ = deferred_gradient_plan(recompute=True)
    if provider != "lib":
        from copy import copy
        from autokernel.kernel.api import SearchBudget
        from autokernel.price import machine as PM
        from autokernel.search.boundary import Kappa, Window
        from autokernel.search.providers import GenProvider, any_skeleton_executable
        m, _ = PM.load("h100x8")
        gen = GenProvider(m, budget=SearchBudget(depth=0), only_general=provider == "general",
                          executable=any_skeleton_executable)
        for i, old in enumerate(p.cands):
            if old.op != "norm1_0#rc":
                continue
            op = g.op_by_name(old.op)
            w = Window((op.name,), op.phase, op.inputs, (), op.outputs, op.outputs, 0)
            k = Kappa(w, {op.name: old.tiling}, dict(old.ins), dict(old.outs))
            e = gen.price(g, k)
            assert e is not None and e.codegen[0] == provider
            c = copy(old)
            c.time, c.link, c.frag = e.price, e.link_load, e.frag
            c.provider, c.kernel, c.window = "gen", e, w.ops
            p.cands[i] = c

    def rows(p, m, x, y):
        for original, clone in g.optional.items():
            m.addConstr(sum(x[i] for i in p.by_op[clone]) == int(original in selected))
        for i, xf in enumerate(p.xfers):
            if xf.tensor in g.recompute_aliases and g.producer(g.recompute_aliases[xf.tensor]).name in selected:
                if xf.src.tensor != xf.tensor:
                    m.addConstr(y[i] == 0)
    p.extra_rows = rows
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol


@pytest.mark.parametrize("selected,provider", [((), "lib"), (("norm1_0",), "lib"),
                                             (("norm1_0",), "ew"), (("norm1_0",), "general"),
                                             (("norm1_0", "q_0", "k_0", "v_0", "attn_0"), "lib")])
def test_fixed_recompute_search_export_assembly(selected, provider):
    wd, g, p, sol = recompute_plan(selected, provider)
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    original, _ = workload(wd)
    program = lower(original, saved)
    assert program.segments == list(saved.segments)
    assert not saved.recompute
    tasks = {t.args["op"]: t for t in program.tasks if t.kind == "op"}
    tasks.update({op: t for t in program.tasks if t.kind == "kernel" for op in t.args["ops"]})
    for original, clone in g.optional.items():
        assert (clone in tasks) == (original in selected)
    if provider != "lib":
        clone = tasks["norm1_0#rc"]
        assert clone.args["spec"]["kind"] == provider
        assert tasks["norm1_0"].kind == "op"
    alias_reads = [f for f in saved.frags if f.kind == "xfer" and f.ins[0].tensor != f.outs[0].tensor]
    assert alias_reads
    for f in alias_reads:
        consumers = [t for t in program.tasks if f.outs[0].tensor in t.args.get("ins", {}) and t.seg >= f.place.seg]
        assert consumers
        if f.body.impl == "xfer" and dict(f.body.args)["transfer"].identity:
            assert all(program.buffer(t.args["ins"][f.outs[0].tensor]).tensor == f.ins[0].tensor for t in consumers)
    _, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], return_detail=True, strict=True)
    assert detail["comp"] == pytest.approx(sol["comp"])
    assert memory_profile(g, saved) == detail["mem"]
    assert all(actual <= bound + 1 for actual, bound in zip(detail["mem"], sol["mem"]))
    for s in range(len(program.segments)):
        live = sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1])
        assert live <= sol["mem"][s] + 1, (s, program.segments[s], live, sol["mem"][s],
                                          [(b.id, b.nbytes, b.live) for b in program.buffers
                                           if not b.alias and b.live[0] <= s <= b.live[1]])


def test_recompute_fragments_stitch_without_changing_the_selected_graph():
    from autokernel.search.periodic import stitch
    wd, _, p, sol = recompute_plan(("norm1_0",), "general")
    original, _ = workload(wd)
    names = {o.name for o in original.ops} | set(original.tensors) | set(original.params)
    data = json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol))))
    whole, _ = workload(dict(wd, L=2))
    linked = stitch([data, data], 2, names, g=whole)
    asg = export.plan_from_json(json.loads(json.dumps(linked)))
    program = lower(whole, asg)
    assert program.segments == list(asg.segments)
    clones = [t for t in program.tasks if t.kind == "kernel" and any(n.endswith("#rc") for n in t.args["ops"])]
    assert {tuple(t.args["ops"]) for t in clones} == {("norm1_0#rc",), ("norm1_1#rc",)}
    assert all(t.args["spec"]["kind"] == "general" for t in clones)


def test_generated_recompute_is_enumerated_by_the_outer_search():
    from autokernel.kernel.api import SearchBudget
    from autokernel.price import machine as PM
    from autokernel.search.problem import build
    from autokernel.search.providers import GenProvider
    wd, g, basis, _, _ = deferred_gradient_plan(recompute=True)
    fixed = {n: basis.cands[ii[0]].tiling for n, ii in basis.by_op.items()}
    m, tab = PM.load("h100x8")
    gen = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1), only_general=True)
    p = build(g, m, tab, gen=gen, max_ops=2, rho=1e9, allow_recompute=True,
              input_layouts=basis.fixed_inputs, realizations=("lib",), hooks=False,
              tiling_filter=lambda op, t: t == fixed[op.name],
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit))
    clones = [i for i in p.by_op["norm1_0#rc"] if getattr(p.cands[i], "provider", "lib") == "gen"]
    assert clones
    p.extra_rows = lambda p, m, x, y: m.addConstr(sum(x[i] for i in clones) == 1)
    sol = milp.solve(p)
    assert sol is not None
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
    original, _ = workload(wd)
    program = lower(original, saved)
    assert program.segments == list(saved.segments)
    chosen = p.cands[sol["pick"]["norm1_0#rc"]]
    task = next(t for t in program.tasks if "norm1_0#rc" in t.args.get("ops", ()))
    assert task.seg == chosen.seg and task.args["spec"] == dict(chosen.frag.body.args)["spec"]
