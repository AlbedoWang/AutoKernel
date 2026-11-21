"""The solver's program columns and the lowering of a chosen program -- the W4 decode layer on one GPU,
every window through the general engine (tests/fixtures/plans/w4_B1_N32768_prog.json, solved with --programs
--only_general): the layer is one `kernel` task P:<first anchor> whose args.program lists the member windows' kernel
args in order, its deps are only outside tasks, and the same plan without programs lowers to one task per window."""
import json
import os

import pytest

PLAN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans", "w4_B1_N32768_prog.json")


@pytest.mark.skipif(not os.path.exists(PLAN), reason="fixture plan missing")
def test_program_task():
    from autokernel.workloads.registry import workload
    from autokernel.search import export
    from autokernel.runtime.lower import lower
    d = json.load(open(PLAN))
    g, _ = workload(d["workload"])
    pl = lower(g, export.plan_from_json(d))
    progs = [t for t in pl.tasks if "program" in t.args]
    assert len(progs) == 1
    t = progs[0]
    members = d["programs"][0]
    assert t.id == f"P:{members[0]}" and t.args["members"] == members
    assert [a["ops"][0] for a in t.args["program"]] == members
    assert all(a["spec"]["kind"] == "general" for a in t.args["program"])
    assert not any(x.id.startswith("K:") for x in pl.tasks)
    ids = {x.id for x in pl.tasks}
    assert all(dep in ids and dep != t.id for dep in t.deps)
    # a member reads an earlier member's output from the buffer the earlier member writes
    outs = {}
    for a in t.args["program"]:
        for n, b in a["ins"].items():
            if n in outs:
                assert b == outs[n]
        outs.update(a["outs"])
    d["programs"] = []
    pl2 = lower(g, export.plan_from_json(d))
    assert sorted(x.id for x in pl2.tasks if x.kind == "kernel") == sorted(f"K:{k['anchor']}" for k in d["kernels"])


def test_serial_program_identity_survives_plan_roundtrip():
    """Preserve the selected serial program and its price in the existing ring mechanism plan."""
    from pathlib import Path
    from autokernel.search import export
    d = json.loads((Path(PLAN).parent / "mech" / "ring.json").read_text())
    saved = export.plan_to_json(export.plan_from_json(d))
    assert saved["step_real"] == d["step_real"]
