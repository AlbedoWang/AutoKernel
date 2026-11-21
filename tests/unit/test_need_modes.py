"""A residual feeds a remote-reading norm and an ordinary add in the real Llama graph.

Uses the Llama dimensions from test_memory.test_periodic_layer_counts_its_persistent_memory_per_layer, and real
candidates/prices/solver/export/lowering. This test checks compiler structure only.
"""
import dataclasses
import json

import pytest

from autokernel.kernel.api import SearchBudget
from autokernel.mesh.ir import BLOCK
from autokernel.price import machine as PM
from autokernel.runtime.lower import lower
from autokernel.search import export, milp
from autokernel.search.problem import build
from autokernel.search.providers import GenProvider
from autokernel.search.space import BASE
from autokernel.workloads.registry import workload


def compile_plan():
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512), fwd_only=True, world=8, mesh=[8])
    g, kw = workload(wd)
    m, tab = PM.load("h100x8")
    gen = GenProvider(m, only_general=True, budget=SearchBudget(depth=0))
    p = build(g, m, tab, gen=gen, space=dataclasses.replace(BASE, max_window_ops=1), max_ops=1,
              realizations=("lib",),
              tiling_filter=lambda op, t: t.map == (("u", "h", BLOCK),) if op.name == "wo_0" else not t.map, **kw)
    restrictions = {
        "add1_0": lambda c: all(st.kind == "P" for _, st in c.outs["X2_0"].per_unit),
        "norm2_0": lambda c: c.modes.get("X2_0") == "rread",
        "add2_0": lambda c: not c.modes and all(st.kind == "R" for _, st in c.ins["X2_0"].per_unit),
    }
    for op, accepts in restrictions.items():
        p.by_op[op] = [i for i in p.by_op[op] if getattr(p.cands[i], "provider", "lib") == "gen" and accepts(p.cands[i])]
        assert p.by_op[op], f"missing existing candidate for {op}"
    sol = milp.solve(p)
    assert sol is not None
    asg = export.from_solution(p, sol)
    return wd, g, p, sol, asg


def test_materialized_and_remote_read_ports_remain_distinct():
    _, g, p, sol, asg = compile_plan()
    selected = [p.xfers[i] for key, i in sol["real"].items() if i is not None and key[0] == "X2_0"]
    assert {x.real.kind for x in selected} >= {"lib", "fused_consumer:remote_read"}
    asg = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    program = lower(g, asg)
    from autokernel.search.mesh_problem import evaluate
    from autokernel.mesh.schedule import memory_profile
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], sol.get("keep", ()),
                         sol.get("recompute", ()), strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert any(t.kind == "lam_ag" for t in program.tasks), "the existing X0 gather must exercise its persistent workspace"
    assert memory_profile(g, asg) == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    from copy import copy
    frozen = copy(asg)
    frozen.kernels, frozen.tilings, frozen.modes = [], {}, {}
    assert lower(g, frozen).to_json() == program.to_json()
    norm = next(t for t in program.tasks if "norm2_0" in t.args.get("ops", ()))
    add = next(t for t in program.tasks if "add2_0" in t.args.get("ops", ()))
    assert "X2_0" in norm.args["rread"]
    assert "X2_0" not in add.args["rread"]
    assert norm.args["ins"]["X2_0"] != add.args["ins"]["X2_0"]
    transfer = next(t for t in program.tasks if t.args.get("dst") == add.args["ins"]["X2_0"])
    peer = next(x.frag for x in selected if x.real.kind == "fused_consumer:remote_read")
    assert peer is not None and peer in asg.frags
    for name, shape, dtype, space in dict(peer.body.args)["allocations"]:
        bid = norm.args["ins"]["X2_0"] if name == "source" else norm.args["rread"]["X2_0"]
        b = program.buffer(bid)
        assert (b.shape, b.dtype, b.space) == (shape, dtype, space)
    chosen = next(x for x in selected if x.real.kind == "lib")
    assert transfer.seg == chosen.c_first
    assert transfer.issue_seg == chosen.place.issue[0]
