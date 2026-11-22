"""Search/export/lower placement of the differential-attention window in the existing suite.

This is a static compiler regression. Numerical acceptance runs on CUDA separately.
"""
import copy
import dataclasses
import json

import pytest

from autokernel.kernel.api import SearchBudget
from autokernel.price import machine as PM
from autokernel.runtime.lower import lower
from autokernel.search import export, milp
from autokernel.search.problem import build
from autokernel.search.providers import GenProvider
from autokernel.search.space import BASE
from autokernel.search.windows import window_anchor
from autokernel.workloads.registry import workload
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


@pytest.fixture(scope="module")
def compiled():
    # suite_t1t2b/var_diff_decode_B1_N32768: attn2 is between attn1 and diff.
    g, kw = workload(dict(kind="variant", variant="diff", mode="decode", B=1, N=32768, world=8, mesh=[8]))
    m, tab = PM.load("h100x8")
    provider = GenProvider(m, only_general=True, budget=SearchBudget(depth=0))
    p = build(g, m, tab, gen=provider, space=dataclasses.replace(SPEC, windows="convex"), hooks=False, **kw)
    members = ("attn1", "lam", "diff")
    candidates = [i for i, c in enumerate(p.cands) if getattr(c, "window", ()) == members]
    assert candidates, "the existing differential-attention fusion must remain in the search space"
    ci = min(candidates, key=lambda i: p.cands[i].time)
    for op in members:
        p.by_op[op] = [ci]
    sol = milp.solve(p)
    assert sol is not None
    asg = export.from_solution(p, sol)
    before = copy.deepcopy(export.plan_to_json(asg))
    program = lower(g, asg)
    return g, p, ci, sol, asg, before, program


def test_priced_placement_survives_export_and_lower(compiled):
    g, p, ci, sol, asg, before, program = compiled
    c = p.cands[ci]
    anchor = window_anchor(g, c.window, p.seq)
    assert c.seg == p.pos[anchor]
    kernel = next(k for k in asg.kernels if tuple(k["ops"]) == c.window)
    task = next(t for t in program.tasks if t.id == "K:" + anchor)
    assert kernel["anchor"] == anchor and task.seg == c.seg
    assert export.plan_to_json(asg) == before


def test_transfer_source_is_the_chosen_producer_segment(compiled):
    g, p, _, sol, _, _, _ = compiled
    for key, i in sol["real"].items():
        if i is None:
            continue
        xf = p.xfers[i]
        prod = g.producer(xf.tensor)
        if prod is not None and not xf.via_need:
            producer = p.cands[sol["pick"][prod.name]]
            assert xf.p_seg == producer.seg, key
        consumers = [p.cands[j].seg for j in p.needs[key]["consumers"] if j in sol["pick"].values()]
        assert not consumers or xf.c_first <= min(consumers)


def test_constructed_window_survives_without_decision_projection(compiled, monkeypatch):
    from autokernel.mesh.frag import frag_from_json
    g, _, _, _, _, data, program = compiled
    asg = export.plan_from_json(json.loads(json.dumps(data, sort_keys=True)))
    selected = [f for f in asg.frags if f.kind == "op" and f.body.impl == "gen"]
    assert any(f.key == ("attn1", "lam", "diff") for f in selected)
    for task in program.tasks:
        if task.kind == "kernel":
            assert frag_from_json(task.args["frag"]) in selected
    asg.kernels, asg.tilings, asg.modes = [], {}, {}
    assert lower(g, asg).to_json() == program.to_json()
    pytest.importorskip("triton")              # the executor module (runtime/symm.py kernels)
    from autokernel.runtime.interp import Interpreter
    monkeypatch.setenv("AK_WAIT_RESERVE", str(dict(selected[0].env)["wait_reserve"] + 1))
    with pytest.raises(ValueError, match="generated execution environment"):
        Interpreter(g, program, 0, g.mesh.world, {}, asg)
