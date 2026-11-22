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
from autokernel.search.providers import GenProvider, any_skeleton_executable
from autokernel.search.space import BASE
from autokernel.workloads.registry import workload
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


def compile_plan(general=True, periodic=False):
    """periodic: the layer's output X1 in its input X0's layout (stitched layers, test_periodic)"""
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512), fwd_only=True, world=8, mesh=[8])
    g, kw = workload(wd)
    if periodic:
        from dataclasses import replace
        kw = dict(kw, output_layouts={"X1": replace(kw["input_layouts"]["X0"], tensor="X1")})
    m, tab = PM.load("h100x8")
    gen = GenProvider(m, only_general=general, executable=None if general else any_skeleton_executable,
                      budget=SearchBudget(depth=0))
    p = build(g, m, tab, gen=gen, space=dataclasses.replace(SPEC, max_window_ops=1), max_ops=1,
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


@pytest.mark.parametrize("general", [True, False])
def test_materialized_and_remote_read_ports_remain_distinct(general):
    _, g, p, sol, asg = compile_plan(general)
    selected = [p.xfers[i] for key, i in sol["real"].items() if i is not None and key[0] == "X2_0"]
    assert {x.real.kind for x in selected} >= {"lib", "fused_consumer:remote_read"}
    asg = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    program = lower(g, asg)
    from autokernel.search.mesh_problem import evaluate
    from autokernel.mesh.schedule import memory_profile
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], sol.get("keep", ()),
                         sol.get("recompute", ()), strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert any(t.kind == "steps" and t.args["frag"]["body"]["impl"] == "lam_ag" for t in program.tasks), \
        "the existing X0 gather must exercise its persistent workspace"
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


def shared_workspace_plan():
    """Link two copies of the real layer, retaining the compiled EW body's existing cache identity."""
    from autokernel.search import mesh_problem
    from autokernel.search.periodic import layer_rename, stitch
    wd, g, p, sol, asg = compile_plan(False)
    part = export.plan_to_json(asg)
    names = {o.name for o in g.ops} | set(g.tensors) | set(g.params)
    wd = dict(wd, L=2)
    model, kw = workload(wd)
    linked = export.plan_from_json(stitch([part, part], 2, names, g=model))
    frags = {f.key: f for f in linked.frags if f.kind == "op"}

    def candidates(g, cands, by_op, pos, fixed):
        cands.clear()
        by_op.clear()
        for layer in range(2):
            rename = layer_rename(2, layer)
            mapping = {n: rename(n) for n in names if rename(n) != n}
            for ci in sorted(set(sol["pick"].values())):
                c = export.rename_tensors(p.cands[ci], mapping)
                c.frag = frags[c.frag.key]
                c.seg = c.frag.place.seg
                j = len(cands)
                cands.append(c)
                for n in (c.op, *c.cover_tilings):
                    by_op.setdefault(n, []).append(j)

    m, tab = PM.load("h100x8")
    p2 = mesh_problem.build(model, m, tab, extra_candidates=candidates, realizations=("lib",), **kw, space=SPEC)
    sol2 = milp.solve(p2)
    assert sol2 is not None
    return wd, model, p2, sol2, export.from_solution(p2, sol2)


@pytest.mark.parametrize("general", [False, True])
def test_nonleading_input_copy_is_selected_for_its_consumer(general):
    from autokernel.search.mesh_problem import Infeasible, evaluate
    _, g, p, sol, _ = compile_plan(general)
    if general:
        p.by_op["wo_0"] = [i for i in p.by_op["wo_0"] if p.cands[i].provider == "gen"]
        sol = milp.solve(p)
    assert sol is not None
    key, xi = next((k, i) for k, i in sol["real"].items() if i is not None and k[0] == "O_0")
    xf = p.xfers[xi]
    assert xf.real.kind == ("lib" if general else "ident")
    asg = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
    program = lower(g, asg)
    wo = next(t for t in program.tasks if t.args.get("op") == "wo_0" or t.args.get("ops") == ["wo_0"])
    if general:
        copy = next(t for t in program.tasks if t.args.get("dst") == wo.args["ins"]["O_0"])
        assert copy.id in wo.deps and "O_0" not in wo.args["views"]
        view = next(i for i, x in enumerate(p.xfers) if x.need_key() == key and x.real.kind == "ident"
                    and x.src == xf.src and x.c_first == xf.c_first and not x.via_need)
        bad = dict(sol["real"])
        bad[key] = view
        with pytest.raises(Infeasible, match="input storage requires"):
            evaluate(p, sol["pick"], sol["res"], bad, sol["keep"], strict=True)
    else:
        assert "O_0" in wo.args["views"]


def test_linked_layers_share_declared_workspace_and_accounting():
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.search.mesh_problem import evaluate
    _, g, p, sol, asg = shared_workspace_plan()
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    program = lower(g, saved)
    norms = [t for t in program.tasks if any(n in t.args.get("ops", ()) for n in ("norm2_0", "norm2_1"))]
    assert len(norms) == 2
    assert norms[0].args["workspace"]["workspace:meta"] == norms[1].args["workspace"]["workspace:meta"]
    # the op fragments' workspaces (a transfer's own exchange / source buffers are its xfer rows' allocations)
    ids = {bid for t in program.tasks if t.args.get("frag", {}).get("kind") != "xfer"
           for bid in t.args.get("workspace", {}).values()}
    _, arena, _ = allocate([program.buffer(bid) for bid in ids], len(program.segments))
    from autokernel.mesh.ledger import workspace_groups
    groups = workspace_groups(f for f in saved.frags if f.kind == "op")
    assert any(len(users) > 1 for _, users in groups)
    assert sum(arena.values()) == sum(b.bytes for b, _ in groups)
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, saved) == pytest.approx(replay["mem"], rel=0, abs=1e-3)
