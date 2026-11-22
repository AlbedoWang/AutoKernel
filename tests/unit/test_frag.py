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
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


def unpriced(body):
    """a fragment's body without the price export froze onto a selected transfer (price/frag.py)"""
    from dataclasses import replace
    return replace(body, args=tuple((k, v) for k, v in body.args if k != "price"))


def pin_solution(p, sol):
    """A memory-cap regression changes only the cap, including when resident layouts tie on time."""
    candidates = set(sol["pick"].values())
    transfers = {i for i in sol["real"].values() if i is not None}
    p.extra_rows = lambda p, m, x, y: m.addConstr(sum(x[i] for i in candidates) + sum(y[i] for i in transfers)
                                                == len(candidates) + len(transfers))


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
    transfers = [t for t in plan.tasks if t.args.get("frag", {}).get("kind") == "xfer"]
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
    task = next(t for t in plan.tasks if t.args.get("frag", {}).get("kind") == "xfer" and t.stream == "comm")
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
            if b.live == ("run",):
                from autokernel.runtime.alloc import _ceil
                assert _ceil(plan.buffer(task.args["workspace"][b.name]).nbytes) == b.bytes
            else:
                assert plan.buffer(task.args["outs"][b.name]).nbytes == b.bytes


def test_library_environment_mismatch_is_rejected(compiled, monkeypatch):
    p, asg, plan = compiled
    selected = next(f for f in asg.frags if f.kind == "op")
    monkeypatch.setenv("AK_LIB_ONLY", "0" if dict(selected.env)["lib_only"] else "1")
    pytest.importorskip("triton")              # the executor module (runtime/symm.py kernels)
    from autokernel.runtime.interp import Interpreter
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
            if task.kind == "steps":         # one StepProgram executor: a serial op, a chunked consumer, an edge
                assert f.steps is not None
            else:
                assert f.kind == "op" and f.steps is None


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


def gather_plan(chunks, provider="lib"):
    """The existing full-size C1 mechanism point, with each existing library chunk count selected."""
    from pathlib import Path
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech/stream_lib.json").read_text())
    g, _ = workload(data["workload"])
    old = export.plan_from_json(data)
    m, tab = PM.load("h100x8")
    mode = "slib" if provider == "lib" else "stream"
    if provider in ("gen", "general"):
        from autokernel.kernel.api import SearchBudget
        from autokernel.search import problem
        from autokernel.search.providers import GenProvider, any_skeleton_executable
        gen = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1), executable=any_skeleton_executable,
                          only_general=provider == "general")
        p = problem.build(g, m, tab, gen=gen, sizes=(1,), mem_cap=m.gpu.hbm_bytes,
                          input_layouts=old.input_layouts, output_layouts=old.output_layouts,
                          tiling_filter=lambda op, tl: tl == old.tilings[op.name], space=SPEC)
        p.by_op["gemm"] = [i for i in p.by_op["gemm"]
                           if p.cands[i].provider == "gen" and p.cands[i].modes == {"X": f"stream:{chunks}"}]
        return data, g, p, milp.solve(p)
    def choose(g, cands, by_op, pos, fixed):
        cands[:] = [c for c in cands if c.modes == {"X": f"{mode}:{chunks}"}]
        by_op["gemm"] = list(range(len(cands)))
    p = mesh_problem.build(g, m, tab, realizations=("lib", "stream_lib", "fused_stream"), output_layouts=old.output_layouts,
                          input_layouts=old.input_layouts, tiling_filter=lambda op, tl: tl == old.tilings[op.name],
                          extra_candidates=choose, space=SPEC)
    return data, g, p, milp.solve(p)


@pytest.mark.parametrize("chunks", [1, 2, 4])
@pytest.mark.parametrize("steps", [False, True])
@pytest.mark.parametrize("provider", ["lib", "template", "gen", "general"])
def test_gather_search_export_assembly_and_memory(chunks, steps, provider, monkeypatch):
    from dataclasses import replace
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.search import mesh_problem, milp
    monkeypatch.setenv("AK_STEP_EXEC", "1" if steps else "0")
    _, g, p, sol = gather_plan(chunks, provider)
    assert sol is not None
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    edge, = [f for f in saved.frags if f.body.impl == "edge"]
    assert unpriced(edge.body) == p.cands[sol["pick"]["gemm"]].edges[0].body
    assert edge.steps.key() == p.cands[sol["pick"]["gemm"]].edges[0].steps.key()
    plan = lower(g, saved)
    # The selected transfer carries its Real; deleting that redundant decision cannot change assembly.
    assert plan.to_json() == lower(g, replace(saved, real={})).to_json()
    # the consumer binds the absorbed edge: a library consumer's StepProgram task ("edge"), a kernel's "input_edges"
    task, = [t for t in plan.tasks if "edge" in t.args or "X" in t.args.get("input_edges", {})]
    assert frag_from_json(task.args["edge"] if "edge" in task.args else task.args["input_edges"]["X"]) == edge
    assert (task.kind == "steps") == (provider == "lib")      # a library consumer runs its one StepProgram executor
    if provider == "template":
        kernel, = [t for t in plan.tasks if t.kind == "tgemm"]
        assert frag_from_json(kernel.args["frag"]) == p.cands[sol["pick"]["gemm"]].frag
        monkeypatch.setenv("AK_MACHINE", "h200x2")
        assert plan.to_json() == lower(g, replace(saved, tilings={}, real={}, modes={})).to_json()
    elif provider in ("gen", "general"):
        from copy import copy
        frozen = copy(saved)
        frozen.kernels, frozen.tilings, frozen.modes, frozen.real = [], {}, {}, {}
        assert plan.to_json() == lower(g, frozen).to_json()
    allocated = [b for b in plan.buffers if not b.alias and b.space in ("symm", "flags")]
    _, arena, _ = allocate(allocated, len(plan.segments))
    assert sum(arena.values()) == sum(b.bytes for b in edge.buffers)
    _, replay = mesh_problem.evaluate(p, sol["pick"], sol["res"], sol["real"], return_detail=True, strict=True)
    assert replay["mem"] == pytest.approx(sol["mem"])
    assert memory_profile(g, saved) == pytest.approx(sol["mem"])
    p.mem_cap = max(sol["mem"]) - sum(b.bytes for b in edge.buffers)
    pin_solution(p, sol)
    assert milp.solve(p) is None


def test_gather_execution_does_not_depend_on_the_executor_switch(monkeypatch):
    """the library consumer always runs its StepProgram executor (one executor): AK_STEP_EXEC selects nothing, and
    the edge's environment records only what execution depends on"""
    monkeypatch.setenv("AK_STEP_EXEC", "0")
    _, g, p, sol = gather_plan(1)
    asg = export.from_solution(p, sol)
    plan = lower(g, asg)
    monkeypatch.setenv("AK_STEP_EXEC", "1")
    assert plan.to_json() == lower(g, asg).to_json()
    edge, = [f for f in asg.frags if f.body.impl == "edge"]
    assert set(dict(edge.env)) == {"mesh", "dtype"}


@pytest.mark.parametrize("chunks", [0, 3])
def test_gather_rejects_invalid_chunks(chunks):
    from autokernel.mesh.frag import KernelContract, edge_program
    from autokernel.mesh.schedule import Realization
    _, g, p, sol = gather_plan(1)
    edge = p.cands[sol["pick"]["gemm"]].edges[0]
    with pytest.raises(Illegal, match="chunk"):
        edge_program(g, "X", edge.ins[0].layout, edge.outs[0].layout,
                     Realization("fused_consumer:stream_lib", chunks=chunks), chunks,
                     KernelContract("lib", g.tensors["X"].axes, "rows"))


def template_measured_plan():
    """C1 at the exact replicated GEMM shape of the shipped H200 template measurement."""
    from autokernel.mesh.ir import replicated
    from autokernel.price import machine as PM
    from autokernel.price.leaf import leaf_key, measured
    from autokernel.search import mesh_problem, milp
    from autokernel.workloads.registry import workload
    key = "tgemm|einsum||False|1024x8192:bf16:m,k|8192x10240:bf16:k,n"
    row = measured("h200").rows[key]
    M, K = row["shapes"]["X"]
    N = row["shapes"]["W"][1]
    # C1's N is the per-rank column count; this replicated candidate must match the measured total N.
    wd = dict(kind="single", case="C1", shape=dict(M=M, K=K, N=N // 8), world=8, mesh=[8])
    g, kw = workload(wd)
    kw["output_layouts"] = {t: replicated(g, t) for t in g.outputs}
    def choose(g, cands, by_op, pos, fixed):
        cands[:] = [c for c in cands if c.modes == {"X": "stream:1"}]
        by_op["gemm"] = list(range(len(cands)))
    m, tab = PM.load("h100x8")
    p = mesh_problem.build(g, m, tab, realizations=("lib", "fused_stream"), extra_candidates=choose,
                          tiling_filter=lambda op, tl: not tl.map, **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    assert "tgemm|" + leaf_key(g, g.op_by_name("gemm"), p.cands[sol["pick"]["gemm"]].tiling) == key
    data = export.plan_to_json(export.from_solution(p, sol))
    data.update(workload=wd, machine=m.name, pred_us=sol["obj"] * 1e6, pred_peak_bytes=max(sol["mem"]))
    return g, data, tuple(row["cfg"])


def test_template_machine_configuration_survives_export(monkeypatch):
    g, data, h200_config = template_measured_plan()
    asg = export.plan_from_json(json.loads(json.dumps(data)))
    plan = lower(g, asg)
    task, = [t for t in plan.tasks if t.kind == "tgemm"]
    assert tuple(task.args["tgemm"]["cfg"]) != h200_config
    selected, = [f for f in asg.frags if f.kind == "op"]
    assert tuple(task.args["tgemm"]["cfg"]) == dict(selected.body.args)["cfg"] != h200_config
    monkeypatch.setenv("AK_MACHINE", "h200x2")
    assert plan.to_json() == lower(g, asg).to_json()


def gather_layers(provider="lib"):
    """Llama's real Q/K/V consumers share a produced residual; V keeps a separate materialized port."""
    from autokernel.mesh import candidates
    from autokernel.mesh.ir import BLOCK, replicated
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.periodic import stitch
    from autokernel.workloads.registry import workload
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512),
              fwd_only=True, world=8, mesh=[8])
    if provider == "template":
        # The existing chunk-legality GQA graph with B=32: Q and K have different N, and share gathered batch rows.
        from tests.unit.test_caps_chunks import SIZES
        wd["sizes"] = dict(SIZES, B=32)
    g, _ = workload(wd)
    chosen = {}
    for op in g.ops:
        axis = "b" if op.name == "norm1_0" else "h" if provider == "lib" and op.name in ("q_0", "k_0", "v_0") else None
        chosen[op.name] = next(t for t in candidates.tilings(g, op)
                               if t.map == ((("u", axis, BLOCK),) if axis else ()))
    def choose(g, cands, by_op, pos, fixed):
        mode = "slib:1" if provider == "lib" else "stream:1"
        cands[:] = [c for c in cands if c.modes == ({"Xn_0": mode} if c.op in ("q_0", "k_0") else {})]
        for n in by_op:
            by_op[n] = [i for i, c in enumerate(cands) if c.op == n]
    m, tab = PM.load("h100x8")
    kw = dict(input_layouts={t: replicated(g, t) for t in g.inputs},
              output_layouts={t: replicated(g, t) for t in g.outputs},
              resident_filter=lambda w, l: all(st.kind == "R" for _, st in l.per_unit),
              tiling_filter=lambda op, tl: tl == chosen[op.name])
    if provider == "general":
        from autokernel.kernel.api import SearchBudget
        from autokernel.search import problem
        from autokernel.search.providers import GenProvider
        gen = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1), only_general=True)
        p = problem.build(g, m, tab, gen=gen, sizes=(1,), mem_cap=m.gpu.hbm_bytes, **kw, space=SPEC)
        for n in p.by_op:
            mode = {"Xn_0": "stream:1"} if n in ("q_0", "k_0") else {}
            impl = "gen" if mode else "lib"
            p.by_op[n] = [i for i in p.by_op[n] if p.cands[i].provider == impl and p.cands[i].modes == mode]
    else:
        p = mesh_problem.build(g, m, tab, realizations=("lib", "stream_lib", "fused_stream"), extra_candidates=choose, **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    part = export.plan_to_json(export.from_solution(p, sol))
    wd = dict(wd, L=2)
    model, _ = workload(wd)
    names = {o.name for o in g.ops} | set(g.tensors) | set(g.params)
    linked = stitch([part, part], 2, names, g=model)
    linked["workload"] = wd
    return model, linked


@pytest.mark.parametrize("steps", [False, True])
@pytest.mark.parametrize("provider", ["lib", "template", "general"])
def test_gather_shared_and_materialized_ports_survive_model_linking(steps, provider, monkeypatch):
    monkeypatch.setenv("AK_STEP_EXEC", "1" if steps else "0")
    g, linked = gather_layers(provider)
    asg = export.plan_from_json(json.loads(json.dumps(linked, sort_keys=True)))
    plan = lower(g, asg)
    edges = [f for f in asg.frags if f.body.impl == "edge"]
    assert len(edges) == 2
    assert {f.ins[0].tensor for f in edges} == {"Xn_0", "Xn_1"}
    for task in plan.tasks:
        if "edge" in task.args:
            assert frag_from_json(task.args["edge"]) in edges
    for layer in (0, 1):
        q = next(t for t in plan.tasks if t.args.get("op") == f"q_{layer}" or f"q_{layer}" in t.args.get("ops", ()))
        k = next(t for t in plan.tasks if t.args.get("op") == f"k_{layer}" or f"k_{layer}" in t.args.get("ops", ()))
        v = next(t for t in plan.tasks if t.args.get("op") == f"v_{layer}")
        tensor = f"Xn_{layer}"
        assert q.args["ins"][tensor] == k.args["ins"][tensor] != v.args["ins"][tensor]


def push_search_plan(provider="lib", chunks=1):
    """Search the full C2 mechanism fixture, preserving its native partial and selected delivered row shard."""
    from pathlib import Path
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech/push_lib.json").read_text())
    g, _ = workload(data["workload"])
    old = export.plan_from_json(data)
    mode = f"plib:{chunks}" if provider == "lib" else "push"
    def choose(g, cands, by_op, pos, fixed):
        cands[:] = [c for c in cands if c.modes == {"out": mode}]
        by_op["gemm"] = list(range(len(cands)))
    m, tab = PM.load("h100x8")
    if provider == "gen":
        from autokernel.kernel.api import SearchBudget
        from autokernel.search import problem
        from autokernel.search.providers import GenProvider, any_skeleton_executable
        gen = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1), executable=any_skeleton_executable,
                          only_general=True)
        p = problem.build(g, m, tab, gen=gen, sizes=(1,), mem_cap=m.gpu.hbm_bytes,
                          input_layouts=old.input_layouts, output_layouts=old.output_layouts,
                          tiling_filter=lambda op, tl: tl == old.tilings[op.name], space=SPEC)
        p.by_op["gemm"] = [i for i in p.by_op["gemm"]
                           if p.cands[i].provider == "gen" and p.cands[i].modes == {"out": "push"}]
        return data, g, p, milp.solve(p)
    p = mesh_problem.build(g, m, tab, realizations=("lib", "push_lib", "fused_push"), extra_candidates=choose,
                          input_layouts=old.input_layouts, output_layouts=old.output_layouts,
                          tiling_filter=lambda op, tl: tl == old.tilings[op.name], space=SPEC)
    return data, g, p, milp.solve(p)


@pytest.mark.parametrize("provider,chunks", [("lib", 1), ("lib", 2), ("lib", 4), ("template", 1), ("gen", 1)])
@pytest.mark.parametrize("steps", [False, True])
def test_push_construction_preserves_delivery_and_allocations(provider, chunks, steps, monkeypatch):
    from copy import copy
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.search import mesh_problem, milp
    monkeypatch.setenv("AK_STEP_EXEC", "1" if steps else "0")
    _, g, p, sol = push_search_plan(provider, chunks)
    assert sol is not None
    asg = export.from_solution(p, sol)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    edge, = [f for f in saved.frags if f.body.impl == "edge"]
    assert unpriced(edge.body) == p.cands[sol["pick"]["gemm"]].edges[0].body
    plan = lower(g, saved)
    without_real = copy(saved)
    without_real.real = {}
    assert plan.to_json() == lower(g, without_real).to_json()
    if provider in ("gen", "template"):
        without_real.kernels, without_real.tilings, without_real.modes = [], {}, {}
        assert plan.to_json() == lower(g, without_real).to_json()
    # the consumer binds the absorbed edge: a library consumer's StepProgram task ("edge"), a kernel's "input_edges"
    task, = [t for t in plan.tasks if "edge" in t.args or "X" in t.args.get("input_edges", {})]
    assert frag_from_json(task.args["edge"] if "edge" in task.args else task.args["input_edges"]["X"]) == edge
    assert (task.kind == "steps") == (provider == "lib")      # a library consumer runs its one StepProgram executor
    if provider == "template":
        selected, = [f for f in saved.frags if f.kind == "op"]
        assert frag_from_json(task.args["frag"]) == selected
        with monkeypatch.context() as changed:
            changed.setenv("AK_MACHINE", "h200x2")
            assert plan.to_json() == lower(g, without_real).to_json()
    buffers = [b for b in plan.buffers if b.tensor == "out"]
    _, arena, _ = allocate(buffers, len(plan.segments))
    assert sum(arena.values()) == sum(b.bytes for b in edge.buffers)
    _, replay = mesh_problem.evaluate(p, sol["pick"], sol["res"], sol["real"], return_detail=True, strict=True)
    assert replay["mem"] == pytest.approx(sol["mem"])
    assert memory_profile(g, saved) == pytest.approx(sol["mem"])
    p.mem_cap = max(sol["mem"]) - sum(b.bytes for b in edge.buffers if b.space != "local")
    pin_solution(p, sol)
    assert milp.solve(p) is None


def push_layers(provider="lib"):
    """The same Llama correctness dimensions; WO delivers batch shards to the residual add in each layer."""
    from autokernel.mesh import candidates
    from autokernel.mesh.ir import BLOCK, Layout, S
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.periodic import stitch
    from autokernel.workloads.registry import workload
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512),
              fwd_only=True, world=8, mesh=[8])
    if provider == "template":
        # Existing chunk-legality batch size: four physical rows per owner, 256 flattened GEMM rows.
        wd["sizes"]["B"] = 32
    g, _ = workload(wd)
    chosen = {}
    for op in g.ops:
        axis = "h" if op.name in ("q_0", "k_0", "v_0", "attn_0", "wo_0") else "b"
        chosen[op.name] = next(t for t in candidates.tilings(g, op) if t.map == (("u", axis, BLOCK),))
    def choose(g, cands, by_op, pos, fixed):
        mode = "push" if provider == "template" else "plib:1"
        cands[:] = [c for c in cands if c.modes == ({"Y_0": mode} if c.op == "wo_0" else {})]
        for n in by_op:
            by_op[n] = [i for i, c in enumerate(cands) if c.op == n]
    m, tab = PM.load("h100x8")
    layout = lambda t: Layout(t, "mesh", (("u", S("b")),))
    p = mesh_problem.build(g, m, tab, realizations=("lib", "push_lib", "fused_push"), extra_candidates=choose,
                          input_layouts={t: layout(t) for t in g.inputs}, output_layouts={t: layout(t) for t in g.outputs},
                          resident_filter=lambda w, l: all(st.kind == "R" for _, st in l.per_unit),
                          tiling_filter=lambda op, tl: tl == chosen[op.name], space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    part = export.plan_to_json(export.from_solution(p, sol))
    wd = dict(wd, L=2)
    model, _ = workload(wd)
    names = {o.name for o in g.ops} | set(g.tensors) | set(g.params)
    linked = stitch([part, part], 2, names, g=model)
    linked["workload"] = wd
    return model, linked


@pytest.mark.parametrize("steps", [False, True])
@pytest.mark.parametrize("provider", ["lib", "template"])
def test_push_rows_and_model_linking(steps, provider, monkeypatch):
    monkeypatch.setenv("AK_STEP_EXEC", "1" if steps else "0")
    g, data = push_layers(provider)
    asg = export.plan_from_json(json.loads(json.dumps(data, sort_keys=True)))
    edges = [f for f in asg.frags if f.body.impl == "edge"]
    assert len(edges) == 2 and {f.outs[0].tensor for f in edges} == {"Y_0", "Y_1"}
    plan = lower(g, asg)
    for task in plan.tasks:
        if "edge" in task.args:
            assert frag_from_json(task.args["edge"]) in edges
    for layer in (0, 1):
        add = next(t for t in plan.tasks if t.args.get("op") == f"add1_{layer}")
        buf = plan.buffer(add.args["ins"][f"Y_{layer}"])
        edge = next(f for f in edges if f.outs[0].tensor == buf.tensor)
        assert buf.layout == str(edge.outs[0].layout)
        assert buf.shape == next(a[1] for a in dict(edge.body.args)["allocations"] if a[0] == "output")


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
                          space=replace(SPEC_FULL, prune_serial=False, serial_routes=("owner",),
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
    serial = [f for f in saved.frags if f.kind == "op" and f.steps is not None]
    assert serial
    for f in serial:
        assert f == p.cands[sol["pick"][f.key[0]]].frag
    plan = lower(g, saved)
    assert json.loads(json.dumps(plan.to_json())) == json.loads(json.dumps(
        lower(g, replace(saved, tilings={}, step_real={})).to_json()))
    for task in plan.tasks:
        if task.kind == "steps" and task.args["frag"]["kind"] == "op":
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
    # Replicated graph inputs serve the existing ring's zigzag shards. Both movers need an explicit
    # materialization for disjoint intervals; CE additionally requires a materialized peer tile.
    _, g, p, sol = serial_plan(peer_inputs=False, movers=movers)
    assert sol is not None
    asg = export.from_solution(p, sol)
    program = lower(g, asg)
    task = next(t for t in program.tasks if t.kind == "steps" and t.args["frag"]["kind"] == "op")
    f = frag_from_json(task.args["frag"])
    if dict(f.body.args)["mover"] == "ce":
        for name in f.steps.plan.arrive:
            copy = next(t for t in program.tasks if t.args.get("dst") == task.args["ins"][name])
            assert copy.args["frag"]["kind"] == "xfer" and not program.buffer(copy.args["dst"]).alias
            assert copy.id in task.deps
    # Removing those choices cannot silently reintroduce an unpriced disjoint-view materialization.
    p.xfers = [x for x in p.xfers if not (x.frag and "views" in dict(x.frag.body.args)
                                        and any(b.name == "dst" for b in x.frag.buffers))]
    from autokernel.search import milp
    sol = milp.solve(p)
    assert sol is None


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
                          space=replace(SPEC_FULL, prune_serial=False, serial_routes=("owner",),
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
    serial = [f for f in asg.frags if f.kind == "op" and f.steps is not None]
    assert {f.key for f in serial} == {("attn_0",), ("attn_1",)}
    original = next(frag_from_json(f) for f in part["frags"] if f["kind"] == "op" and f["steps"] is not None)
    assert all(serial_scratch(f) == serial_scratch(original) for f in serial)
    plan = lower(g, asg)
    assert json.loads(json.dumps(plan.to_json())) == json.loads(json.dumps(
        lower(g, replace(asg, tilings={}, step_real={})).to_json()))
    for f in serial:
        from autokernel.mesh.frag import serial_frag
        d = dict(f.body.args)
        rebuilt = serial_frag(g, g.op_by_name(d["op"]), d["tiling"], d["step_real"], d["mover"])
        assert frag_to_json(replace(f, body=unpriced(f.body))) == frag_to_json(rebuilt)    # + the frozen price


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
                          space=replace(SPEC_FULL, prune_serial=False, serial_routes=("owner",),
                                        step_movers=("ce",), merge_sites=(site,)))
    sol = milp.solve(p)
    assert sol is not None
    _, replay = mesh_problem.evaluate(p, sol["pick"], sol["res"], sol["real"], return_detail=True, strict=True)
    # GB-sized solver rows must retain even the few bytes of delivery flags, below a default relative tolerance.
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)), sort_keys=True)))
    assert any(t.kind == "steps" for t in lower(g, saved).tasks)


def construct_fixture_kernels(g, asg):
    from autokernel.mesh.frag import LibCall, op_frag
    from autokernel.mesh.schedule import effective_tiling
    # Legacy mechanism fixtures have generated windows but no mode-qualified ports. Construct their selected
    # bodies first, exactly as GenProvider does, so the edge uses the window's exported anchor and input ports.
    bodies = []
    from autokernel.price import machine as PM
    m, _ = PM.load("h100x8")
    for k in asg.kernels:
        tilings = {n: effective_tiling(g, asg, g.op_by_name(n)) for n in k["ops"]}
        ports = tuple((side, tuple((t, export.layout_from_json(t, lay)) for t, lay in k[side].items()))
                      for side in ("ins", "outs"))
        f = op_frag(g, tuple(k["ops"]), tilings, k.get("modes", {}),
                    LibCall("gen", ports + (("spec", k["spec"]), ("sms", m.gpu.sms), ("wait_reserve", 0))))
        bodies.append(f)
        for port in f.ins:
            if port.mode == "mat":
                continue
            prod = g.producer(port.tensor)
            producer = prod.name if prod else "input"
            key = (g.op_by_name(dict(f.body.args)["anchor"]).phase, producer, port.tensor, str(port.layout))
            asg.real[key + (port.mode,)] = asg.real[key] if key in asg.real else asg.real[key[1:]]
    asg.frags = tuple(bodies)


@pytest.mark.parametrize("name", ["rread", "mc_oneshot", "mc_twoshot"])
def test_peer_reduction_declarations_preserve_mechanism_programs(name):
    from copy import copy
    from dataclasses import replace
    from pathlib import Path
    from autokernel.mesh.frag import KernelContract, edge_program
    from autokernel.mesh.placement import xfer_place
    from autokernel.mesh.schedule import derive_transfers, order
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech" / f"{name}.json").read_text())
    g, _ = workload(data["workload"])
    asg = export.plan_from_json(data)
    construct_fixture_kernels(g, asg)
    expected = lower(g, asg).to_json()
    phases = [g.op_by_name(n).phase for n in order(g)]
    edges = []
    for tr in derive_transfers(g, asg):
        if tr.real.kind not in ("fused_consumer:remote_read", "fused_consumer:mc"):
            continue
        mc = tr.real.kind == "fused_consumer:mc"
        edge = edge_program(g, tr.tensor, tr.src, tr.dst, tr.real, 1,
                            KernelContract("gen" if mc else "tmpl", g.tensors[tr.tensor].axes,
                                           "mc_reduce" if mc else "peer_sum"))
        first, last = min(tr.c_segs), max(tr.c_segs)
        edges.append(replace(edge, key=(tr.tensor, tr.phase, *edge.key[2:5], tr.p_seg, first, last),
                             place=xfer_place(tr.p_seg, first, last, tr.real, phases)))
    assert edges
    asg.frags += tuple(edges)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    frozen = copy(saved)
    frozen.real = {}
    got = lower(g, frozen).to_json()
    # the kernel task records the declared edge it binds; the program is otherwise the derived one
    recorded = [frag_from_json(e) for t in got["tasks"] for e in t["args"].pop("input_edges", {}).values()]
    assert recorded and all(e in edges for e in recorded)
    assert got == expected


@pytest.mark.parametrize("fixture", ["mech/push_gen.json", "mech/rfold.json", "w4_B1_N32768_prog.json"])
def test_general_workspaces_survive_export_and_program_binding(fixture):
    """Real mechanism and decode plans: both split and unsplit bodies, including composed program members."""
    from pathlib import Path
    from autokernel.runtime.alloc import allocate
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans" / fixture).read_text())
    g, _ = workload(data["workload"])
    asg = export.plan_from_json(data)
    construct_fixture_kernels(g, asg)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    plan = lower(g, saved)
    buffers = []
    for t in plan.tasks:
        members = t.args.get("program")
        for a in (members if isinstance(members, list) else [t.args]):     # (a steps task names its program kind)
            sp = a.get("spec", {})
            if sp.get("kind") != "general":
                continue
            expected = {f"workspace:{name}": ((max(1, count),), dtype, "local")
                        for name, count, dtype in (("ws", sp["ws_floats"], "fp32"), ("cnt", sp["cnt"], "int32"))}
            peers = [i for i, n in enumerate(sp["inputs"]) if sp.get("src_modes", {}).get(n) in ("peer_sum", "peer_axis")]
            expected.update({f"peer:{i}": ((g.mesh.world,), "int64", "local") for i in peers})
            if peers:
                expected.update({"barrier:flags": ((g.mesh.world,), "int32", "flags"),
                                 "barrier:peers": ((g.mesh.world,), "int64", "local"),
                                 "barrier:counter": ((1,), "int32", "local")})
            context = {f"context:{n}" for n in ("err", "one", "check")}    # the executor context, one per run
            if peers:
                context |= {f"context:barrier:{n}" for n in ("flags", "peers", "counter")}
            assert set(a["workspace"]) == set(expected) | context
            for name, (shape, dtype, space) in expected.items():
                b = plan.buffer(a["workspace"][name])
                assert (b.shape, b.dtype, b.space, b.init) == (shape, dtype, space, "zeros")
                assert b.live == (0, len(plan.segments) - 1)
                buffers.append(b)
    assert buffers
    _, arena, _ = allocate(buffers, len(plan.segments))
    declared = sum(b.bytes for f in saved.frags if dict(f.body.args)["spec"]["kind"] == "general"
                   for b in f.buffers if b.live == ("run",) and not b.name.startswith("context:"))
    assert sum(arena.values()) == declared
    covered = {n for f in saved.frags for n in f.key}
    saved.kernels, saved.modes = [], {}
    saved.tilings = {n: tl for n, tl in saved.tilings.items() if n not in covered}
    assert lower(g, saved).to_json() == plan.to_json()


@pytest.mark.parametrize("fixture", ["rfold", "var_softcap_decode", "var_sigmoid_decode", "var_diff_decode", "lamport"])
def test_skeleton_workspaces_survive_export_and_binding(fixture):
    """Existing split/unsplit attention, skinny projection and EW Lamport mechanism plans, at their saved dimensions."""
    import math
    from pathlib import Path
    from autokernel.codegen.skeletons.decode import ws_floats as decode_ws
    from autokernel.codegen.skeletons.skinny import ws_floats as skinny_ws
    from autokernel.runtime.alloc import allocate
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech" / f"{fixture}.json").read_text())
    g, _ = workload(data["workload"])
    asg = export.plan_from_json(data)
    construct_fixture_kernels(g, asg)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    plan = lower(g, saved)
    checked = 0
    for t in plan.tasks:
        sp = t.args.get("spec", {})
        kind = sp.get("kind")
        expected = {}
        if kind in ("skinny", "decode"):
            n = (skinny_ws if kind == "skinny" else decode_ws)(sp)
            if n:
                expected["workspace:ws"] = ((n,), "fp32", "local")
        elif kind == "ew" and sp.get("lamport"):
            n = math.prod(sp["shapes"][sp["lamport"][0]])
            expected = {"lamport:slots": ((3 * g.mesh.world * n,), "bf16", "symm"),
                        "lamport:peers": ((g.mesh.world,), "int64", "local"),
                        "lamport:meta": ((4 + 132 * 8,), "int32", "local")}
            words = len(sp["names"]) + 5 + sum(max(0, len(sp["shapes"][n]) - 1) for n in sp["names"]
                                              if sp["io"][n] == "in" and n not in sp["rread"])
            expected["workspace:args"] = ((words,), "int64", "local")
        else:
            continue
        checked += 1
        frag = frag_from_json(t.args["frag"])
        context = {b.name for b in frag.buffers if b.name.startswith("context:")}  # the executor context, one per run
        assert set(t.args.get("workspace", {})) == set(expected) | context
        buffers = []
        for name, geometry in expected.items():
            b = plan.buffer(t.args["workspace"][name])
            assert (b.shape, b.dtype, b.space) == geometry
            assert b.live == (0, len(plan.segments) - 1) and b.init == "zeros"
            buffers.append(b)
        _, arena, _ = allocate(buffers, len(plan.segments))
        assert sum(arena.values()) == sum(b.bytes for b in frag.buffers if b.live == ("run",) and b.name not in context)
    assert checked
    covered = {n for f in saved.frags for n in f.key}
    saved.kernels, saved.modes = [], {}
    saved.tilings = {n: tl for n, tl in saved.tilings.items() if n not in covered}
    assert lower(g, saved).to_json() == plan.to_json()


@pytest.mark.parametrize("fixture", ["tests/fixtures/plans/mech/rread.json",
                                  "plans/h100x8/eval/abl_general/w3_M16384_fwd.json"])
def test_ew_shared_workspaces_survive_export_and_binding(fixture):
    """The saved remote-read norm and W3 column reduction, with their original shapes and emitted bodies."""
    from pathlib import Path
    from autokernel.runtime.alloc import allocate
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).resolve().parents[2] / fixture).read_text())
    g, _ = workload(data["workload"])
    asg = export.plan_from_json(data)
    construct_fixture_kernels(g, asg)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    assert saved.frags == asg.frags
    plan = lower(g, saved)
    checked = 0
    for task in plan.tasks:
        sp = task.args.get("spec", {})
        if sp.get("kind") != "ew":
            continue
        words = len(sp["names"]) + 5 + sum(max(0, len(sp["shapes"][n]) - 1) for n in sp["names"]
                                          if sp["io"][n] == "in" and n not in sp["rread"])
        expected = {"workspace:args": ((words,), "int64")}
        if sp.get("mode") == "col":
            expected["workspace:ws"] = ((sp["col"]["ws_floats"],), "fp32")
        if task.args.get("rread") or task.args.get("mc"):
            expected["workspace:meta"] = ((2,), "int32")
            expected["workspace:flag_peers"] = ((g.mesh.world,), "int64")
        expected.update({f"peer:{i}": ((g.mesh.world,), "int64") for i, n in enumerate(sp["names"]) if n in sp["rread"]})
        for name, geometry in expected.items():
            b = plan.buffer(task.args["workspace"][name])
            assert (b.shape, b.dtype) == geometry
            assert b.space == "local" and b.live == (0, len(plan.segments) - 1)
            checked += 1
    assert checked
    ids = {bid for t in plan.tasks for bid in t.args.get("workspace", {}).values()}
    _, arena, _ = allocate([plan.buffer(bid) for bid in ids], len(plan.segments))
    from autokernel.mesh.ledger import workspace_groups
    assert sum(arena.values()) == sum(b.bytes for b, _ in workspace_groups(saved.frags))


def split_gemm_plan():
    """An existing C1 suite point; select a split candidate accepted by the actual GEMM generator."""
    from autokernel.kernel.api import SearchBudget, plan_kernels, request_from_ops
    from autokernel.mesh.candidates import tilings
    from autokernel.mesh.frag import LibCall, op_frag
    from autokernel.mesh.ir import BLOCK, alloc_bytes
    from autokernel.price import machine as PM
    from autokernel.search import mesh_problem, milp
    from autokernel.search.boundary import Sources, boundary_specs, windows
    from autokernel.search.providers import codegen_specs
    from autokernel.workloads.registry import workload
    wd = dict(kind="single", case="C1", shape=dict(M=1024, K=8192, N=14336), mesh=[8])
    g, kw = workload(wd)
    m, tab = PM.load("h100x8")
    tl = next(t for t in tilings(g, g.op_by_name("gemm")) if t.map == (("u", "n", BLOCK),))
    w = next(w for w in windows(g) if w.ops == ("gemm",))
    k = next(k for k in boundary_specs(g, m, w, {"gemm": tl}, Sources(g, kw["input_layouts"])) if not k.modes)
    req = request_from_ops(g, w.ops, k.tilings, budget=SearchBudget(depth=0, topk=128))
    plans = plan_kernels(req, g, m, tab, tilings=k.tilings)
    e, kind, sp = next((e, kind, sp) for e in plans.entries if e.plan is not None and e.plan.split > 1
                       for kind, sp in codegen_specs(g, k, e) if kind == "gemm")
    spec = export._codegen_record(e.plan.kg, w.ops, kind, sp)
    f = op_frag(g, w.ops, k.tilings, {}, LibCall("gen", (("ins", tuple(k.ins.items())),
                ("outs", tuple(k.outs.items())), ("spec", spec), ("sms", m.gpu.sms), ("wait_reserve", 0))))
    c = mesh_problem.Cand("gemm", tl, f.place.seg, e.price, k.ins, k.outs,
                          {n: alloc_bytes(g, lay) for n, lay in k.outs.items()}, frag=f)
    c.provider, c.kernel, c.window = "gen", e, w.ops
    e.codegen = (kind, sp)

    def choose(g, cands, by_op, pos, fixed):
        cands[:] = [c]
        by_op.clear()
        by_op["gemm"] = [0]

    p = mesh_problem.build(g, m, tab, extra_candidates=choose, realizations=("lib",), **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol, export.from_solution(p, sol)


def test_split_gemm_workspace_search_export_and_memory():
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.search.mesh_problem import evaluate
    _, g, p, sol, asg = split_gemm_plan()
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    program = lower(g, saved)
    task, = [t for t in program.tasks if t.kind == "kernel"]
    spec = task.args["spec"]
    b = program.buffer(task.args["workspace"]["workspace:ws"])
    assert (b.shape, b.dtype, b.space) == ((spec["split"] * spec["M"] * spec["N"],), "fp32", "local")
    _, arena, _ = allocate([b], len(program.segments))
    f = next(f for f in saved.frags if f.kind == "op")
    assert sum(arena.values()) == sum(b.bytes for b in f.buffers if b.live == ("run",))
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, saved) == pytest.approx(replay["mem"], rel=0, abs=1e-3)


def optimizer_workspace_plan(provider):
    """The existing DP training graph, using its same layouts with library, EW or general Adam bodies."""
    from copy import copy
    from autokernel.kernel.api import SearchBudget
    from autokernel.price import machine as PM
    from autokernel.search import milp
    from autokernel.search.boundary import Kappa, Window
    from autokernel.search.providers import GenProvider, any_skeleton_executable
    wd, g, p, _, _ = deferred_gradient_plan()
    m, _ = PM.load("h100x8")
    gen = GenProvider(m, budget=SearchBudget(depth=0), only_general=provider == "general",
                      executable=any_skeleton_executable)
    if provider != "lib":
        for i, old in enumerate(p.cands):
            op = g.op_by_name(old.op)
            if op.phase != "opt":
                continue
            w = Window((op.name,), "opt", tuple(op.inputs), (), tuple(op.outputs), tuple(op.outputs), 0)
            k = Kappa(w, {op.name: old.tiling}, dict(old.ins), dict(old.outs))
            e = gen.price(g, k)
            assert e is not None
            assert e.codegen[0] == provider
            c = copy(old)
            c.time, c.link, c.frag = e.price, e.link_load, e.frag
            c.provider, c.kernel, c.window = "gen", e, w.ops
            p.cands[i] = c
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol, export.from_solution(p, sol)


@pytest.mark.parametrize("provider", ["lib", "ew", "general"])
def test_optimizer_counters_are_declared_and_bound(provider):
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.alloc import allocate
    from autokernel.search.mesh_problem import evaluate
    _, g, p, sol, asg = optimizer_workspace_plan(provider)
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True)))
    program = lower(g, saved)
    counters = {}
    for task in program.tasks:
        names = task.args.get("ops") or [task.args.get("op")]
        if not names[0] or g.op_by_name(names[0]).phase != "opt":
            continue
        w = g.op_by_name(names[0]).inputs[0]
        b = program.buffer(task.args["workspace"]["workspace:step"])
        assert (b.shape, b.dtype, b.init, b.live) == ((), "fp32", "zeros", (0, len(program.segments) - 1))
        counters[w] = b.id
    assert set(counters) == {o.inputs[0] for o in g.ops if o.phase == "opt"}
    assert len(set(counters.values())) == len(counters)
    ids = {bid for t in program.tasks for bid in t.args.get("workspace", {}).values()}
    _, arena, _ = allocate([program.buffer(bid) for bid in ids], len(program.segments))
    from autokernel.mesh.ledger import workspace_groups
    assert sum(arena.values()) == sum(b.bytes for b, _ in workspace_groups(f for f in saved.frags if f.kind == "op"))
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, saved) == pytest.approx(replay["mem"], rel=0, abs=1e-3)


def lamport_search_plan(general=True):
    """The C3 mechanism's exact graph/dimensions, with its general add or EW add+norm consuming the partial input."""
    from pathlib import Path
    from autokernel.kernel.api import SearchBudget
    from autokernel.price import machine as PM
    from autokernel.search import milp, problem
    from autokernel.search.providers import GenProvider, any_skeleton_executable
    from autokernel.workloads.registry import workload
    data = json.loads((Path(__file__).parents[1] / "fixtures/plans/mech/lamport.json").read_text())
    g, _ = workload(data["workload"])
    old = export.plan_from_json(data)
    m, tab = PM.load("h100x8")
    gen = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1), only_general=general,
                      executable=None if general else any_skeleton_executable)
    p = problem.build(g, m, tab, gen=gen, sizes=(1,) if general else (2,), mem_cap=m.gpu.hbm_bytes, input_layouts=old.input_layouts,
                      output_layouts=old.output_layouts, tiling_filter=lambda op, tl: tl == old.tilings[op.name], space=SPEC)
    for n in p.by_op:
        provider, modes = ("gen", {"P": "lamport"}) if not general or n == "add" else ("lib", {})
        p.by_op[n] = [i for i in p.by_op[n] if p.cands[i].provider == provider and p.cands[i].modes == modes]
        assert p.by_op[n]
    sol = milp.solve(p)
    assert sol is not None
    return data, g, p, sol


@pytest.mark.parametrize("general", [False, True])
def test_generated_lamport_search_export_and_memory(general):
    from autokernel.mesh.schedule import memory_profile
    from autokernel.mesh.shapes import tile_shape
    from autokernel.runtime.alloc import allocate
    from autokernel.search.mesh_problem import evaluate
    import math
    _, g, p, sol = lamport_search_plan(general)
    asg = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
    plan = lower(g, asg)
    task, = [t for t in plan.tasks if t.kind == "kernel"]
    frag = frag_from_json(task.args["frag"])
    sp = task.args["spec"]
    prefix = f"lamport:{sp['inputs'].index('P')}:" if general else "lamport:"
    n = math.prod(tile_shape(g, next(port.layout for port in frag.ins if port.tensor == "P")))
    for key, size, dtype, space in (("slots", 3 * g.mesh.world * n, "bf16", "symm"),
                                    ("peers", g.mesh.world, "int64", "local"),
                                    ("meta", 4 + (sp["grid"] if general else 132 * 8), "int32", "local")):
        b = plan.buffer(task.args["workspace"][prefix + key])
        assert (b.shape, b.dtype, b.space, b.live) == ((size,), dtype, space, (0, len(plan.segments) - 1))
    buffers = [plan.buffer(bid) for bid in task.args["workspace"].values()]
    _, arena, _ = allocate(buffers, len(plan.segments))
    assert sum(arena.values()) == sum(b.bytes for b in frag.buffers if b.live == ("run",))
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, asg) == pytest.approx(replay["mem"], rel=0, abs=1e-3)


@pytest.mark.parametrize("mesh", [(8,), (2, 4), (4, 2)])
def test_embed_view_declares_rank_zeros(mesh):
    """The existing test_xfer_nd O_0 embed contract, including each supported mesh shape."""
    from autokernel.mesh.frag import xfer_frag
    from autokernel.mesh.ir import Layout, P, R
    from autokernel.mesh.schedule import Realization, order
    from autokernel.mesh.shapes import tile_shape
    from autokernel.workloads.transformer_layer import build
    g = build(L=1, M=64, e=32, h=8, d=4, f=64, mesh=tuple(zip(("a", "b"), mesh)))
    source = Layout("O_0", "mesh", tuple((u, R) for u in g.mesh.names))
    dest = Layout("O_0", "mesh", tuple((u, P() if u == g.mesh.names[0] else R) for u in g.mesh.names))
    seq = order(g)
    producer, consumer = seq.index("attn_0"), seq.index("wo_0")
    f = xfer_frag(g, "O_0", source, dest, Realization("ident"), producer, (consumer,), ["fwd"] * len(seq))
    saved = frag_from_json(json.loads(json.dumps(frag_to_json(f))))
    assert saved == f
    args = dict(saved.body.args)
    assert args["allocations"] == (("view:zero", tile_shape(g, dest), "bf16", "local"),)
    assert all(v["region"] is None for v in args["views"])
    assert [v["zero"] for v in args["views"]] == [g.mesh.coord(rank, g.mesh.names[0]) != 0 for rank in range(g.mesh.world)]


@pytest.mark.parametrize("rewrites", [False, True])
def test_owner_reads_of_produced_tensors_declare_their_barrier(rewrites):
    """A generated consumer pulling the owners' tiles of a tensor produced in the same step waits for every owner's
    producer: the pull edge declares that barrier (lower.fused_peer binds it), so a selected pull assembles. Found by
    the pool sweep (MLA B1 N8192: 'owner-read edge did not declare producer synchronization')."""
    import dataclasses
    from autokernel.kernel.api import SearchBudget
    from autokernel.price import machine as PM
    from autokernel.runtime.lower import assemble
    from autokernel.search import milp
    from autokernel.search.problem import build
    from autokernel.search.providers import GenProvider
    from autokernel.workloads.registry import workload
    m, tab = PM.load("h100x8")
    g, kw = workload(dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512), fwd_only=True,
                          world=8, mesh=[8]))
    p = build(g, m, tab, gen=GenProvider(m, only_general=True, budget=SearchBudget(depth=0)),
              space=dataclasses.replace(SPEC, max_window_ops=1, rewrites=rewrites), max_ops=1, **kw)
    pulls = [i for i, x in enumerate(p.xfers) if x.real.kind == "fused_consumer:pull"]
    assert pulls
    for i in pulls:
        x = p.xfers[i]
        declared = {b.name for b in x.frag.buffers if b.name.startswith("barrier:")}
        from autokernel.mesh.egraph import value_sources
        # an edge is built per value and source layout (the transfer then picks a source, possibly a resident): it
        # declares the barrier when any source of the value is produced in the step; lowering binds it for a producer
        produced = any(p.g.producer(v) is not None for v in (x.tensor, *value_sources(p.g, x.tensor)))
        assert bool(declared) == produced, x.tensor
    # (with rewrites the tensor is an extraction class: its producers write its physical sources)
    first = next(p.xfers[i].tensor for i in pulls if p.g.producer(p.xfers[i].src.tensor) is not None)
    chosen = [i for i in pulls if p.xfers[i].tensor == first and p.g.producer(p.xfers[i].src.tensor) is not None]
    p.extra_rows = lambda p_, model, x, y: model.addConstr(sum(y[i] for i in chosen) >= 1)
    sol = milp.solve(p)                     # (solve assembles and replays every solution)
    assert sol is not None
    asg = export.from_solution(p, sol)
    program = assemble(p.g, export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg)))))
    assert any(t.kind == "barrier" and t.id.startswith(f"T:peer:{first}") for t in program.tasks)
