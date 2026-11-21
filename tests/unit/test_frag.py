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
    plan = lower(g, export.from_solution(p, sol))
    return p, Plan.from_json(json.loads(json.dumps(plan.to_json(), sort_keys=True)))


def test_constructed_fragments_survive_sorted_json(compiled):
    p, plan = compiled
    for xf in p.xfers:
        if xf.frag is not None:
            saved = json.loads(json.dumps(frag_to_json(xf.frag), sort_keys=True))
            assert frag_from_json(saved) == xf.frag
    transfers = [t for t in plan.tasks if t.kind == "xfer"]
    assert transfers
    for task in transfers:
        frag = frag_from_json(task.args["frag"])
        stage, = frag.buffers
        dst = plan.buffer(task.args["dst"])
        assert dst.nbytes == stage.bytes and dst.space == stage.space
        assert set(range(dst.live[0], dst.live[1] + 1)) <= set(live_segments(stage, frag.place, len(plan.segments)))


def test_changed_execution_description_rejects_saved_digest(compiled):
    _, plan = compiled
    task = next(t for t in plan.tasks if t.kind == "xfer" and t.stream == "comm")
    saved = json.loads(json.dumps(task.args["frag"]))
    saved["body"]["args"]["stream"] = "sm"
    with pytest.raises(Illegal, match="fragment digest mismatch"):
        frag_from_json(saved)
