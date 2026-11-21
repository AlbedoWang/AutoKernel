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
            assert frag_from_json(task.args["frag"]).kind == task.kind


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
