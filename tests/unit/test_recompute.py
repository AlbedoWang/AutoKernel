"""Search/export/assembly acceptance on the existing DP training graph; numerical checks run on CUDA."""
import json

import pytest

from autokernel.mesh.schedule import memory_profile
from autokernel.runtime.lower import lower
from autokernel.search import export, milp
from autokernel.search.mesh_problem import evaluate
from autokernel.workloads.registry import workload
from tests.unit.test_memory import deferred_gradient_plan
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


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


@pytest.mark.parametrize("retained", [False, True])
def test_recompute_fragments_stitch_without_changing_the_selected_graph(retained):
    from autokernel.search.periodic import stitch
    wd, _, p, sol = kept_recompute_plan() if retained else recompute_plan(("norm1_0",), "general")
    original, _ = workload(wd)
    names = {o.name for o in original.ops} | set(original.tensors) | set(original.params)
    data = json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol))))
    whole, _ = workload(dict(wd, L=2))
    linked = stitch([data, data], 2, names, g=whole)
    asg = export.plan_from_json(json.loads(json.dumps(linked)))
    program = lower(whole, asg)
    assert program.segments == list(asg.segments)
    clones = [t for t in program.tasks if t.kind == "kernel" and any(n.endswith("#rc") for n in t.args["ops"])]
    if retained:
        assert not clones
        for layer in range(2):
            names = (f"Xn_{layer}", f"Xn_{layer}#rc")
            reads = [[t.args["ins"][n] for t in program.tasks if n in t.args.get("ins", {})] for n in names]
            assert all(reads) and len(set(reads[0] + reads[1])) == 1
    else:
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
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit), space=SPEC)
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


def kept_recompute_plan(required_stat=False):
    """The same training graph: batch-sharded norm followed by replicated projections requires a real gather."""
    from autokernel.mesh.ir import BLOCK, replicated
    from autokernel.price import machine as PM
    from autokernel.search.mesh_problem import build
    wd, g, _, _, _ = deferred_gradient_plan(recompute=True)
    m, tab = PM.load("h100x8")
    p = build(g, m, tab, allow_recompute=True, input_layouts={t: replicated(g, t) for t in g.inputs}, realizations=("lib",),
              output_layouts={"rstd1_0": replicated(g, "rstd1_0")} if required_stat else None,
              tiling_filter=lambda op, t: t.map == ((("u", "b", BLOCK),) if op.name == "norm1_0" else ())
              and not t.accept_partial and not t.mesh_serial,
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit), space=SPEC)

    def rows(p, m, x, y):
        for clone in g.optional.values():
            m.addConstr(sum(x[i] for i in p.by_op[clone]) == 0)
        for i, xf in enumerate(p.xfers):
            if xf.tensor == "Xn_0#rc" and xf.phase == "bwd":
                m.addConstr(y[i] == 0)          # satisfy the active backward read through the existing keep choice
    p.extra_rows = rows
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol


def test_keep_cannot_read_a_terminal_output_before_its_transfer_lands():
    from autokernel.search.mesh_problem import Infeasible
    _, _, p, sol = kept_recompute_plan(required_stat=True)
    key = next(k for k in sol["real"] if k[0] == "rstd1_0#rc" and k[1] == "bwd")
    forward = ("rstd1_0", "fwd", key[2])
    assert p.needs[forward]["forced"] and not p.needs[forward]["consumers"]
    assert (key[0], key[2]) not in sol["keep"]
    assert sol["real"][key] is not None
    bad_real = dict(sol["real"])
    bad_real[key] = None
    with pytest.raises(Infeasible, match="before it lands"):
        evaluate(p, sol["pick"], sol["res"], bad_real, sol["keep"] | {(key[0], key[2])}, strict=True)


def test_kept_forward_materialization_binds_the_backward_alias():
    wd, g, p, sol = kept_recompute_plan()
    assert any(t == "Xn_0#rc" for t, _ in sol["keep"])
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
    original, _ = workload(wd)
    program = lower(original, saved)
    forward = [t.args["ins"]["Xn_0"] for t in program.tasks if "Xn_0" in t.args.get("ins", {})]
    backward = [t.args["ins"]["Xn_0#rc"] for t in program.tasks if "Xn_0#rc" in t.args.get("ins", {})]
    assert forward and backward and len(set(forward + backward)) == 1
    destination = program.buffer(forward[0])
    assert any(t.args.get("frag", {}).get("kind") == "xfer" and t.args["dst"] == destination.id for t in program.tasks)
    _, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], return_detail=True, strict=True)
    assert detail["comp"] == pytest.approx(sol["comp"])
    assert detail["mem"] == pytest.approx(sol["mem"], abs=1)
    assert memory_profile(g, saved) == detail["mem"]
    for s in range(len(program.segments)):
        live = sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1])
        assert live <= sol["mem"][s] + 1, (s, live, sol["mem"][s])


def coupled_recompute_plan():
    """Existing attention: retain its k-sharded output, but use a replicated recompute for the backward statistic."""
    from autokernel.mesh.ir import BLOCK
    from autokernel.price import machine as PM
    from autokernel.search.mesh_problem import build
    wd, g, basis, _, _ = deferred_gradient_plan(recompute=True)
    m, tab = PM.load("h100x8")
    p = build(g, m, tab, allow_recompute=True, input_layouts=basis.fixed_inputs, realizations=("lib",),
              tiling_filter=lambda op, t: t.map == ((("u", "k", BLOCK),) if op.name == "attn_0" else ())
              and not t.accept_partial and not t.mesh_serial,
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit), space=SPEC)

    def rows(p, m, x, y):
        for clone in g.optional.values():
            m.addConstr(sum(x[i] for i in p.by_op[clone]) == int(clone == "attn_0#rc"))
        m.addConstr(sum(y[i] for i, xf in enumerate(p.xfers) if xf.tensor == "O_0#rc" and xf.phase == "bwd") == 1)
        for i, xf in enumerate(p.xfers):
            wanted = {"O_0#rc": "O_0", "L_0#rc": "L_0#rc"}.get(xf.tensor)
            if xf.phase == "bwd" and wanted is not None and xf.src.tensor != wanted:
                m.addConstr(y[i] == 0)
    p.extra_rows = rows
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol


def test_retained_partial_uses_its_original_coupled_statistic():
    wd, g, p, sol = coupled_recompute_plan()
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
    original, _ = workload(wd)
    program = lower(original, saved)
    task = next(t for t in program.tasks if t.args.get("frag", {}).get("kind") == "xfer" and t.args["tensor"] == "O_0#rc")
    stat = program.buffer(task.args["lse_src"])
    assert stat.tensor == "L_0" and stat.live[1] >= task.seg
    readers = [t for t in program.tasks if "L_0#rc" in t.args.get("ins", {})]
    assert readers and all(program.buffer(t.args["ins"]["L_0#rc"]).tensor == "L_0#rc" for t in readers)
    _, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], return_detail=True, strict=True)
    assert detail["mem"] == pytest.approx(sol["mem"], abs=1)
    assert memory_profile(g, saved) == detail["mem"]
    for s in range(len(program.segments)):
        live = sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1])
        assert live <= sol["mem"][s] + 1, (s, live, sol["mem"][s])
