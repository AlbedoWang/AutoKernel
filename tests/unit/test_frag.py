"""Constructed transfer serialization and arena binding on the existing DP Llama regression graph."""
import json

import pytest

from autokernel.mesh.frag import frag_from_json, frag_to_json
from autokernel.mesh.ir import Illegal
from autokernel.mesh.ledger import live_segments
from autokernel.runtime.lower import lower
from autokernel.runtime.plan import Plan
from autokernel.search import export
from tests.unit.test_memory import deferred_gradient_plan


@pytest.fixture(scope="module")
def compiled():
    _, g, p, sol, _ = deferred_gradient_plan()
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    chosen = tuple(p.xfers[i].frag for i in sol["real"].values() if i is not None and p.xfers[i].frag is not None)
    assert tuple(f for f in saved.frags if f.kind == "xfer") == chosen
    assert tuple(f for f in saved.frags if f.kind == "op") == tuple(
        p.cands[i].frag for i in sorted(set(sol["pick"].values())) if p.cands[i].frag is not None)
    plan = lower(g, saved)
    return p, saved, Plan.from_json(json.loads(json.dumps(plan.to_json(), sort_keys=True)))


def test_constructed_fragments_survive_sorted_json(compiled):
    p, asg, plan = compiled
    from dataclasses import replace
    from autokernel.mesh.schedule import memory_profile
    assert memory_profile(p.g, asg) == memory_profile(p.g, replace(asg, frags=()))
    for xf in p.xfers:
        if xf.frag is not None:
            saved = json.loads(json.dumps(frag_to_json(xf.frag), sort_keys=True))
            assert frag_from_json(saved) == xf.frag
    transfers = [t for t in plan.tasks if t.kind == "xfer"]
    assert transfers
    for task in transfers:
        frag = frag_from_json(task.args["frag"])
        assert frag in asg.frags
        assert task.seg == frag.place.seg
        stage, = frag.buffers
        dst = plan.buffer(task.args["dst"])
        assert dst.nbytes == stage.bytes and dst.space == stage.space
        assert set(range(dst.live[0], dst.live[1] + 1)) <= set(live_segments(stage, frag.place, len(plan.segments)))


def test_changed_execution_description_rejects_saved_digest(compiled):
    _, _, plan = compiled
    task = next(t for t in plan.tasks if t.kind == "xfer" and t.stream == "comm")
    saved = json.loads(json.dumps(task.args["frag"]))
    saved["body"]["args"]["stream"] = "sm"
    with pytest.raises(Illegal, match="fragment digest mismatch"):
        frag_from_json(saved)


def test_library_ports_and_body_survive_without_decision_projection(compiled):
    from dataclasses import replace
    p, asg, plan = compiled
    # All ops in this existing DP plan are ordinary library leaves. The stored construction suffices even when
    # the redundant tiling decisions are absent: assembly must not project those decisions a second time.
    assert json.loads(json.dumps(lower(p.g, replace(asg, tilings={})).to_json())) == json.loads(json.dumps(plan.to_json()))
    for task in plan.tasks:
        if task.kind != "op":
            continue
        f = frag_from_json(task.args["frag"])
        assert f in asg.frags
        assert set(task.args["ins"]) == {p.tensor for p in f.ins}
        assert set(task.args["outs"]) == {p.tensor for p in f.outs}
        for name, shape, dtype in dict(f.body.args)["outputs"]:
            b = plan.buffer(task.args["outs"][name])
            assert b.shape == shape and b.dtype == dtype
        for b in f.buffers:
            assert plan.buffer(task.args["outs"][b.name]).nbytes == b.bytes


def test_library_environment_mismatch_is_rejected(compiled, monkeypatch):
    from autokernel.runtime.interp import Interpreter
    p, asg, plan = compiled
    selected = next(f for f in asg.frags if f.kind == "op")
    monkeypatch.setenv("AK_LIB_ONLY", "0" if dict(selected.env)["lib_only"] else "1")
    with pytest.raises(ValueError, match="library execution environment differs"):
        Interpreter(p.g, plan, 0, p.g.mesh.world, {}, asg)


@pytest.mark.parametrize("name", ["push_lib", "push_gen", "stream_lib", "ring"])
def test_absorbed_and_serial_tasks_do_not_claim_an_ordinary_body(name):
    from pathlib import Path
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech" / f"{name}.json").read_text())
    g, _ = workload(data["workload"])
    plan = lower(g, export.plan_from_json(data))
    for task in plan.tasks:
        if "frag" in task.args:
            f = frag_from_json(task.args["frag"])
            if task.kind == "serial":
                assert f.kind == "op" and f.steps is not None
            else:
                assert f.kind == task.kind and f.steps is None


def test_batched_decode_records_the_backend_its_library_path_executes(monkeypatch):
    from pathlib import Path
    from autokernel.mesh import candidates
    from autokernel.mesh.frag import op_frag
    from autokernel.runtime.dispatch import ATTN_BACKEND
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech/rfold.json").read_text())
    g, _ = workload(data["workload"])
    op = g.op_by_name("attn_0")
    tiling = next(t for t in candidates.tilings(g, op) if not t.map)
    monkeypatch.setenv("AK_LIB_ONLY", "0")
    frag = op_frag(g, (op.name,), {op.name: tiling}, {})
    assert frag.body.impl == ATTN_BACKEND


def serial_plan(name="ring", peer_inputs=True, movers=("ce", "nccl")):
    """Search the existing mechanism fixture's exact tiling and dimensions, with explicit step implementations."""
    from dataclasses import replace
    from pathlib import Path
    from autokernel.mesh.ir import replicated
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.space import FULL
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech" / f"{name}.json").read_text())
    g, _ = workload(data["workload"])
    old = export.plan_from_json(data)
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(g, m, tab, realizations=("lib",), output_layouts=old.output_layouts,
                          input_layouts=old.input_layouts if peer_inputs else {t: replicated(g, t) for t in g.inputs},
                          tiling_filter=lambda op, tl: tl == old.tilings[op.name],
                          space=replace(FULL, prune_serial=False, serial_routes=("owner",),
                                        merge_sites=("collective",), step_movers=movers))
    return data, g, p, milp.solve(p)


@pytest.mark.parametrize("name", ["ring", "var_softcap_prefill", "var_sigmoid_prefill", "var_diff_prefill"])
def test_serial_search_preserves_construction_and_shared_scratch(name):
    from dataclasses import replace
    from autokernel.mesh.ledger import serial_scratch
    from autokernel.mesh.schedule import memory_profile
    from autokernel.search import mesh_problem, milp
    _, g, p, sol = serial_plan(name)
    assert sol is not None
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    serial = [f for f in saved.frags if f.steps is not None]
    assert serial
    for f in serial:
        assert f == p.cands[sol["pick"][f.key[0]]].frag
    plan = lower(g, saved)
    assert json.loads(json.dumps(plan.to_json())) == json.loads(json.dumps(
        lower(g, replace(saved, tilings={}, step_real={})).to_json()))
    for task in plan.tasks:
        if task.kind == "serial":
            assert frag_from_json(task.args["frag"]) in serial
    _, replay = mesh_problem.evaluate(p, sol["pick"], sol["res"], sol["real"], sol.get("keep", ()),
                                     sol.get("recompute", ()), return_detail=True, strict=True)
    assert replay["mem"] == pytest.approx(sol["mem"])
    assert memory_profile(g, saved) == pytest.approx(sol["mem"])
    scratch = sum(max(serial_scratch(f)[space] for f in serial) for space in ("local", "symm", "flags"))
    p.mem_cap = max(sol["mem"]) - scratch
    assert milp.solve(p) is None, "the same fixed serial tilings cannot run without their declared scratch"


@pytest.mark.parametrize("movers", [("ce",), ("ce", "nccl")])
def test_serial_ce_cannot_silently_fall_back_for_input_views(movers):
    # Replicated graph inputs serve the existing ring's shards as free views. They are valid NCCL inputs, but
    # cannot supply the selected CE kernel's peer-tile binding; that incompatibility belongs in the problem.
    _, g, p, sol = serial_plan(peer_inputs=False, movers=movers)
    if movers == ("ce",):
        assert sol is None
    else:
        assert sol is not None
        asg = export.from_solution(p, sol)
        task = next(t for t in lower(g, asg).tasks if t.kind == "serial")
        f = frag_from_json(task.args["frag"])
        assert dict(f.body.args)["mover"] == "nccl"


def serial_layers(training):
    """Existing Llama DP correctness dimensions, with sequence shards and the attention ring tiling."""
    from dataclasses import replace
    from autokernel.mesh import candidates
    from autokernel.mesh.ir import BLOCK, Layout, S, Tiling
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.periodic import stitch
    from autokernel.search.space import FULL
    from autokernel.workloads.registry import workload
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512),
              fwd_only=not training, world=8, mesh=[8])
    g, _ = workload(wd)
    chosen = {}
    for op in g.ops:
        if op.phase == "opt":
            continue
        ts = candidates.tilings(g, op)
        chosen[op.name] = next((t for t in ts if t.map == (("u", "s", BLOCK),)), next(t for t in ts if not t.map))
    chosen["attn_0"] = Tiling("mesh", "attn_0", (("u", "s", BLOCK),), (("k", 1, ("u",), BLOCK),))
    lay = lambda t: Layout(t, "mesh", (("u", S("s")),))
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(g, m, tab, input_layouts={t: lay(t) for t in g.inputs},
                          output_layouts={t: lay(t) for t in g.outputs}, periodic=True, realizations=("lib", "async"),
                          tiling_filter=lambda op, tl: tl == chosen[op.name],
                          resident_filter=lambda w, l: all(st.kind == "R" for _, st in l.per_unit),
                          space=replace(FULL, prune_serial=False, serial_routes=("owner",),
                                        merge_sites=("collective",), step_movers=("ce",)))
    sol = milp.solve(p)
    assert sol is not None
    part = export.plan_to_json(export.from_solution(p, sol))
    names = {op.name for op in g.ops} | set(g.tensors)
    wd = dict(wd, L=2)
    g, _ = workload(wd)
    linked = stitch([part, part], 2, names, g=g)
    linked["workload"] = wd
    return g, part, linked


@pytest.mark.parametrize("training", [False, True])
def test_serial_fragments_link_with_contracts_and_shared_lifetimes(training):
    from dataclasses import replace
    from autokernel.mesh.ledger import serial_scratch
    g, part, linked = serial_layers(training)
    asg = export.plan_from_json(json.loads(json.dumps(linked, sort_keys=True)))
    serial = [f for f in asg.frags if f.steps is not None]
    assert {f.key for f in serial} == {("attn_0",), ("attn_1",)}
    original = next(frag_from_json(f) for f in part["frags"] if f["steps"] is not None)
    assert all(serial_scratch(f) == serial_scratch(original) for f in serial)
    plan = lower(g, asg)
    assert json.loads(json.dumps(plan.to_json())) == json.loads(json.dumps(
        lower(g, replace(asg, tilings={}, step_real={})).to_json()))
    for f in serial:
        from autokernel.mesh.frag import serial_frag
        d = dict(f.body.args)
        rebuilt = serial_frag(g, g.op_by_name(d["op"]), d["tiling"], d["step_real"], d["mover"])
        assert frag_to_json(f) == frag_to_json(rebuilt)


@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("site", ["owner_acc", "carry"])
def test_serial_delivery_memory_rows_replay_including_flag_words(chunks, site):
    from dataclasses import replace
    from pathlib import Path
    from autokernel.mesh.ir import BLOCK, Tiling
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.space import FULL
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech/push_lib.json").read_text())
    g, kw = workload(data["workload"])
    tl = Tiling("mesh", "gemm", (("u", "k", BLOCK),), (("m", chunks, ("u",), BLOCK),))
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(g, m, tab, **kw, realizations=("lib",), tiling_filter=lambda op, t: t == tl,
                          space=replace(FULL, prune_serial=False, serial_routes=("owner",),
                                        step_movers=("ce",), merge_sites=(site,)))
    sol = milp.solve(p)
    assert sol is not None
    _, replay = mesh_problem.evaluate(p, sol["pick"], sol["res"], sol["real"], return_detail=True, strict=True)
    # GB-sized solver rows must retain even the few bytes of delivery flags, below a default relative tolerance.
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)), sort_keys=True)))
    assert any(t.kind == "serial" for t in lower(g, saved).tasks)
