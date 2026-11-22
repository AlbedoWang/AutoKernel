"""The solver's program columns and the lowering of a chosen program -- the W4 decode layer on one GPU,
every window through the general engine (tests/fixtures/plans/w4_B1_N32768_prog.json, solved with --programs
--only_general): the layer is one `kernel` task P:<first anchor> whose args.program lists the member windows' kernel
args in order, its deps are only outside tasks, and the same plan without programs lowers to one task per window."""
import json
import os

import pytest
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401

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
    # The same program's identity transfers are aliases, including inputs of later members. They require
    # their source to exist, not a separate launch at the member's former segment.
    from autokernel.mesh.frag import xfer_frag
    from autokernel.mesh.schedule import derive_transfers, order, split_phases
    d["programs"] = [members]
    asg = export.plan_from_json(d)
    phases = [g.op_by_name(n).phase for n in order(g)]
    trs = split_phases(g, derive_transfers(g, asg), asg)
    assert all(tr.identity for tr in trs)
    asg.frags = tuple(xfer_frag(g, tr.tensor, tr.src, tr.dst, tr.real, tr.p_seg, tr.c_segs, phases, phase=tr.phase)
                      for tr in trs)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    assert saved.programs == [members]
    assert lower(g, saved).to_json() == pl.to_json()


def test_serial_program_identity_survives_plan_roundtrip():
    """Preserve the selected serial program and its price in the existing ring mechanism plan."""
    from pathlib import Path
    from autokernel.search import export
    d = json.loads((Path(PLAN).parent / "mech" / "ring.json").read_text())
    saved = export.plan_to_json(export.plan_from_json(d))
    assert saved["step_real"] == d["step_real"]


def program_problem():
    """Reprice the existing W4 fixture's exact emitted windows through the ordinary coverage model."""
    from autokernel.price import machine as PM
    from autokernel.workloads.registry import workload
    from autokernel.search import export, mesh_problem, milp
    from tests.unit.test_frag import construct_fixture_kernels
    d = json.load(open(PLAN))
    g, kw = workload(d["workload"])
    asg = export.plan_from_json(d)
    construct_fixture_kernels(g, asg)
    records = {tuple(k["ops"]): k for k in asg.kernels}

    def candidates(g, cands, by_op, pos, fixed):
        cands.clear()
        by_op.clear()
        for f in asg.frags:
            args = dict(f.body.args)
            tilings = dict(args["tilings"])
            anchor = args["anchor"]
            c = mesh_problem.Cand(anchor, tilings[anchor], f.place.seg, records[f.key]["pred_us"] * 1e-6,
                                  {v.tensor: v.layout for v in f.ins}, {v.tensor: v.layout for v in f.outs},
                                  {b.name: b.bytes for b in f.buffers if b.name in records[f.key]["outs"]},
                                  cover_tilings={n: t for n, t in tilings.items() if n != anchor}, frag=f)
            c.provider, c.window = "gen", f.key
            idx = len(cands)
            cands.append(c)
            for n in f.key:
                by_op.setdefault(n, []).append(idx)
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(g, m, tab, extra_candidates=candidates, realizations=("lib",), **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    return d["workload"], g, m, p, sol


@pytest.mark.parametrize("case", ["w4", "llama", "llama_layers"])
def test_constructed_program_search_export_and_arena(case):
    from copy import copy
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.runtime.lower import lower
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import evaluate
    from autokernel.search.program import add_program_columns
    factory = {"w4": program_problem, "llama": generated_program_problem, "llama_layers": linked_program_problem}[case]
    _, g, m, p, separate = factory()
    if case != "llama_layers":
        assert add_program_columns(p, separate, m, max_members=len(p.seq)) > 0
    sol = milp.solve(p)
    assert sol is not None
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    assert saved.frags == asg.frags
    program = lower(g, saved)
    tasks = [t for t in program.tasks if "program" in t.args]
    assert tasks and all("frag" in t.args for t in tasks)
    frozen = copy(saved)
    frozen.kernels, frozen.programs, frozen.tilings, frozen.modes = [], [], {}, {}
    assert lower(g, frozen).to_json() == program.to_json()
    total, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], strict=True, return_detail=True)
    assert sol["obj"] == pytest.approx(total, rel=0, abs=1e-12)
    assert sol["t"] == pytest.approx(detail["comp"], rel=0, abs=1e-12)
    assert sol["mem"] == pytest.approx(detail["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, saved) == pytest.approx(detail["mem"], rel=0, abs=1e-3)
    _, arena, peak = allocate(program.buffers, len(program.segments))
    assert sum(peak.values()) <= max(detail["mem"]) + 1e-3
    assert sum(arena.values()) <= max(detail["mem"]) + 1e-3
    for task in tasks:
        f = next(f for f in saved.frags if f.digest == task.args["frag"]["digest"])
        for name, shape, dtype, space in dict(f.body.args)["allocations"]:
            b = program.buffer(task.args["workspace"][name])
            assert (b.shape, b.dtype, b.space) == (shape, dtype, space)
        for member in task.args["program"]:
            for bid in (*member["ins"].values(), *member["outs"].values()):
                assert program.buffer(bid).live[0] <= task.seg


def generated_program_problem():
    """The existing eight-rank Llama case, restricted to its already-enumerated generated candidates."""
    from autokernel.price import machine as PM
    from autokernel.search import milp
    from tests.unit.test_need_modes import compile_plan
    wd, g, p, _, _ = compile_plan(True)
    for op, indices in p.by_op.items():
        p.by_op[op] = [i for i in indices if getattr(p.cands[i], "provider", "lib") == "gen"]
        assert p.by_op[op], op
    sol = milp.solve(p)
    assert sol is not None
    m, _ = PM.load("h100x8")
    return wd, g, m, p, sol


def linked_program_problem():
    from autokernel.price import machine as PM
    from autokernel.workloads.registry import workload
    from autokernel.search import export, mesh_problem, milp
    from autokernel.search.periodic import layer_rename, stitch
    from autokernel.search.program import add_program_columns
    wd, g, m, p, sol = generated_program_problem()
    assert add_program_columns(p, sol, m, max_members=len(p.seq))
    sol = milp.solve(p)
    assert sol and sol["programs"]
    part = export.plan_to_json(export.from_solution(p, sol))
    names = set(g.tensors) | {o.name for o in g.ops}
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
                idx = len(cands)
                cands.append(c)
                for n in (c.op, *c.cover_tilings):
                    by_op.setdefault(n, []).append(idx)
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(model, m, tab, extra_candidates=candidates, realizations=("lib",), **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    return wd, model, m, p, sol
