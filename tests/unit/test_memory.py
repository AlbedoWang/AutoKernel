"""Memory accounting (search MILP rows, mesh/schedule.memory_profile) against what the runtime allocates: a routed
(MoE dispatch) tile is allocated at the routing capacity, so its accounted bytes are the capacity's, not the uniform
expectation the transfer prices use."""
import math
import os

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.ir import alloc_bytes, bytes_local, layout_of  # noqa: E402
from autokernel.runtime.shapes import local_shape  # noqa: E402
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


def test_alloc_bytes_is_the_runtime_tile():
    from autokernel.workloads.registry import workload
    g, _ = workload(dict(kind="w3", L=1, M=4096, mesh=[8], fwd_only=True))
    seen = routed = 0
    for op in g.ops:
        for t in C.tilings(g, op):
            for x in list(op.inputs) + list(op.outputs):
                lay = layout_of(g, x, t, "in" if x in op.inputs else "out")
                want = math.prod(local_shape(g, x, lay)) * g.tensors[x].esize
                assert alloc_bytes(g, lay) == want, (op.name, x, str(lay))
                seen += 1
                if any(st.kind == "S" and st.dist.kind == "routed" for _, st in lay.per_unit):
                    routed += 1
                    assert alloc_bytes(g, lay) >= bytes_local(g, lay)
    assert seen and routed


def test_absorbed_transfers_hold_their_staging_for_the_step():
    """a transfer absorbed into a kernel or a chunked library program stages through the peer-accessed (symmetric)
    space, which the runtime never reuses (runtime/alloc.PEER_SPACES): the memory profile holds its staging in every
    segment, as the lowered plan's arena does"""
    import json

    import pytest
    from autokernel.mesh.schedule import derive_transfers, memory_profile, split_phases
    from autokernel.runtime.lower import lower, summary
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans", "mech", "stream_lib.json")
    if not os.path.exists(path):
        pytest.skip("fixture missing (python -m autokernel.tools.mech_plans)")
    d = json.load(open(path))
    g, _ = workload(d["workload"])
    asg = plan_from_json(d)
    fused = [tr for tr in split_phases(g, derive_transfers(g, asg), asg)
             if not tr.identity and str(asg.real.get((tr.phase, tr.producer, tr.tensor, str(tr.dst)), "")).find("fused") >= 0
             or (not tr.identity and tr.real.kind.startswith("fused"))]
    assert fused
    stage = max(max(alloc_bytes(g, tr.src), alloc_bytes(g, tr.dst)) for tr in fused)
    mem = memory_profile(g, asg)
    assert min(mem) >= stage
    s = summary(lower(g, asg))
    assert s["arena_GB"].get("symm", 0) * 1e9 <= max(mem)


def test_periodic_layer_counts_its_persistent_memory_per_layer():
    """a training layer solved as one of L under a cap (--persist_scale L): every segment's memory plus L - 1 more copies
    of what the layer holds for the whole step (parameters with their optimizer state, saved activations) stays under
    the cap -- the model's memory when all L layers hold theirs"""
    from autokernel.mesh.autodiff import backward
    from autokernel.mesh.ir import Layout, S
    from autokernel.price import machine as PM
    from autokernel.search import milp
    from autokernel.search.mesh_problem import build
    from autokernel.workloads.llama import build as llama
    m, tab = PM.load("h100x8")
    g = llama(L=1, mesh=(("u", 8),), B=8, S=64, e=256, h=8, d=32, f=512)
    backward(g)
    inl = {t: Layout(t, "mesh", (("u", S("b")),)) for t in g.inputs}
    free = milp.solve(build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), space=SPEC), time_limit=60)
    L = 4
    cap = max(free["mem"]) + (L - 1) * free["persist"] * 0.8       # the unconstrained plan does not fit L layers
    p = build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), mem_cap=cap, allow_recompute=True, space=SPEC)
    p.persist_scale = L
    sol = milp.solve(p, time_limit=60)
    assert sol is None or max(sol["mem"]) + (L - 1) * sol["persist"] <= cap * (1 + 1e-6)
    assert free["persist"] > 0


def test_graph_inputs_cannot_be_omitted_from_the_memory_cap():
    """The existing C3 M2048 fixture has two persistent graph inputs, even with every op replicated."""
    from autokernel.price import machine as PM
    from autokernel.runtime.lower import lower
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import build
    from autokernel.workloads.registry import workload
    g, kw = workload(dict(kind="single", case="C3", shape=dict(M=2048, H=8192), mesh=[8]))
    m, tab = PM.load("h100x8")
    p = build(g, m, tab, realizations=("lib",), tiling_filter=lambda op, t: not t.map,
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit), **kw, space=SPEC)
    sol = milp.solve(p)
    assert sol is not None
    program = lower(g, export.from_solution(p, sol))
    p.mem_cap = sum(b.nbytes for b in program.buffers if b.role in ("input", "param"))
    assert milp.solve(p) is None, "the input and parameter allocation leaves no space for activations or transfers"


def deferred_gradient_plan(recompute=False):
    """DP on the existing Llama memory-test graph, also used for CUDA acceptance of the exported plan."""
    from dataclasses import replace
    from autokernel.mesh.ir import BLOCK, Layout, S
    from autokernel.price import machine as PM
    from autokernel.search import milp
    from autokernel.search.mesh_problem import build
    from autokernel.workloads.registry import workload
    m, tab = PM.load("h100x8")
    wd = dict(kind="llama", L=1, mesh=[8], world=8, fwd_only=False,
              sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512))
    g, _ = workload(wd)
    chosen = {}
    for op in g.ops:
        if op.phase == "opt":
            continue
        ts = C.tilings(g, op)
        chosen[op.name] = next((t for t in ts if t.map == (("u", "b", BLOCK),)), next(t for t in ts if not t.map))
    p = build(g, m, tab, input_layouts={t: Layout(t, "mesh", (("u", S("b")),)) for t in g.inputs},
              tiling_filter=lambda op, t: t == replace(chosen[op.name.removesuffix("#rc")], op=op.name),
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit),
              realizations=("lib", "async"), allow_recompute=recompute, space=SPEC)
    xf = next(x for x in p.xfers if x.real.deferred and x.c_last > x.p_seg + x.real.depth)
    p.xfers = [x for x in p.xfers if x.need_key() != xf.need_key() or x is xf]
    sol = milp.solve(p)
    assert sol is not None
    chosen = p.xfers[sol["real"][xf.need_key()]]          # (solve freezes each transfer's price onto a copy)
    assert (chosen.need_key(), chosen.real, chosen.place, chosen.frag.key) == (xf.need_key(), xf.real, xf.place, xf.frag.key)
    return wd, p.g, p, sol, chosen


def test_deferred_gradient_remains_allocated_until_optimizer():
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    from autokernel.search.mesh_problem import async_segments
    _, g, p, sol, xf = deferred_gradient_plan()
    program = lower(g, export.from_solution(p, sol))
    task = next(t for t in program.tasks if t.args.get("tensor") == xf.tensor and t.args.get("frag", {}).get("kind") == "xfer")
    dest = program.buffer(task.args["dst"])
    issue, live = async_segments(p, xf)
    assert task.issue_seg == issue[0]
    assert set(range(dest.live[0], dest.live[1] + 1)) <= set(live)
    assert xf.c_last in live, "the optimizer still reads this destination after communication completes"


def test_backward_outputs_count_storage_at_the_producer():
    """The same DP graph's gradients need storage in the producing segment, before their first backward consumer."""
    import pytest
    from autokernel.mesh.schedule import memory_profile
    from autokernel.search import export
    from autokernel.search.mesh_problem import evaluate
    _, g, p, sol, _ = deferred_gradient_plan()
    _, replay = evaluate(p, sol["pick"], sol["res"], sol["real"], strict=True, return_detail=True)
    assert sol["mem"] == pytest.approx(replay["mem"], rel=0, abs=1e-3)
    assert memory_profile(g, export.from_solution(p, sol)) == pytest.approx(replay["mem"], rel=0, abs=1e-3)


def free_view_plan(early=False, chain=False, disjoint=False, generated=False):
    """The existing Llama layer's Q/K/V share Xn: a batch shard is gathered, then viewed as sequence shards."""
    from autokernel.mesh.ir import BLOCK, ZIGZAG, replicated
    from autokernel.price import machine as PM
    from autokernel.search import milp
    from autokernel.search.mesh_problem import build
    from autokernel.workloads.registry import workload
    wd = dict(kind="llama", L=1, mesh=[2, 4] if chain else [8], world=8, fwd_only=True,
              sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512))
    g, _ = workload(wd)
    m, tab = PM.load("h100x8")
    sharded = {"q_0", "v_0"} if early else {"k_0", "v_0"}
    distribution = ZIGZAG if disjoint else BLOCK
    maps = {n: (("u", "s", distribution),) for n in sharded}
    maps["norm1_0"] = (("u", "b", BLOCK),)
    if chain:
        maps = {n: (("a", "s", distribution),) for n in sharded}
        maps["v_0"] = (("a", "s", distribution), ("b", "s", distribution))
        maps["norm1_0"] = (("a", "b", BLOCK), ("b", "b", BLOCK))
    options = {}
    if generated:
        from dataclasses import replace
        from autokernel.kernel.api import SearchBudget
        from autokernel.search.problem import build
        from autokernel.search.providers import GenProvider
        from autokernel.search.space import BASE
        options = dict(gen=GenProvider(m, only_general=True, budget=SearchBudget(depth=0)),
                       space=replace(SPEC, max_window_ops=1), max_ops=1)
    p = build(g, m, tab, input_layouts={t: replicated(g, t) for t in g.inputs}, realizations=("lib",),
              tiling_filter=lambda op, t: t.map == maps.get(op.name, ()) and not t.accept_partial and not t.mesh_serial,
              resident_filter=lambda w, lay: all(st.kind == "R" for _, st in lay.per_unit), **{"space": SPEC, **options})
    if generated:
        for name in p.by_op:
            p.by_op[name] = [i for i in p.by_op[name] if p.cands[i].provider == ("gen" if name == "v_0" else "lib")
                            and not p.cands[i].modes]

    def rows(p, m, x, y):
        views = [(i, xf) for i, xf in enumerate(p.xfers) if xf.tensor == "Xn_0" and xf.via_need]
        m.addConstr(sum(y[i] for i, _ in views) == (2 if chain else 1))
        if chain:
            # V reads K/Q's one-dimension shard, which itself views the common replicated gather.
            for i, xf in views:
                src = sum(st.kind == "S" for _, st in xf.src.per_unit)
                dst = sum(st.kind == "S" for _, st in xf.dst.per_unit)
                if dst != src + 1:
                    m.addConstr(y[i] == 0)
    p.extra_rows = rows
    sol = milp.solve(p)
    assert sol is not None
    return wd, g, p, sol


def test_free_view_retains_the_selected_materialization():
    import itertools
    import json
    import pytest
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    from autokernel.search.mesh_problem import evaluate
    for early, chain, disjoint in itertools.product((False, True), repeat=3):
        _, g, p, sol = free_view_plan(early, chain, disjoint)
        asg = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(export.from_solution(p, sol)))))
        program = lower(g, asg)
        projections = [next(t for t in program.tasks if t.args.get("op") == n) for n in ("q_0", "k_0", "v_0")]
        writers = {t.args["dst"]: t for t in program.tasks if t.args.get("frag", {}).get("kind") == "xfer"}
        roots = set()
        for consumer in projections:
            bid, read = consumer.args["ins"]["Xn_0"], consumer.seg
            while bid in writers:
                storage, writer = program.buffer(bid), writers[bid]
                assert writer.seg <= read <= storage.live[1]
                if writer.args["frag"]["body"]["args"]["transfer"]["pattern"] == "all_gather":
                    roots.add(bid)
                    break
                bid, read = writer.args["src"], writer.seg
        assert len(roots) == 1
        _, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], strict=True, return_detail=True)
        assert detail["mem"] == pytest.approx(sol["mem"], abs=1)
        assert memory_profile(g, asg) == pytest.approx(sol["mem"], abs=1)
        for s in range(len(program.segments)):
            live = sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1])
            assert live <= sol["mem"][s] + 1, (early, chain, s, live, sol["mem"][s])


def test_free_view_rejects_a_source_that_lands_after_its_reader():
    import pytest
    from autokernel.search import export
    from autokernel.search.mesh_problem import Infeasible, evaluate
    _, _, p, sol = free_view_plan(early=True)
    key = next(k for k, i in sol["real"].items() if i is not None and k[0] == "Xn_0"
               and all(st.kind == "R" for _, st in p.xfers[i].dst.per_unit))
    source = p.xfers[sol["real"][key]]
    later = next(i for i, xf in enumerate(p.xfers) if xf.need_key() == key and xf.src == source.src
                 and xf.real == source.real and xf.c_first > p.pos["q_0"])
    bad = dict(sol, real=dict(sol["real"]))
    bad["real"][key] = later
    with pytest.raises(Infeasible, match="before it lands"):
        evaluate(p, bad["pick"], bad["res"], bad["real"], bad["keep"], strict=True)
    with pytest.raises(Infeasible, match="before it lands"):
        export.from_solution(p, bad)


def test_generated_view_hop_materializes_before_its_consumer():
    from autokernel.runtime.lower import lower
    from autokernel.mesh.schedule import memory_profile
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import evaluate, input_storage_conflicts
    for early in (False, True):
        _, g, p, sol = free_view_plan(early=early, chain=True, generated=True)
        asg = export.from_solution(p, sol)
        program = lower(g, asg)
        v = next(t for t in program.tasks if t.args.get("ops") == ["v_0"])
        copy = next(t for t in program.tasks if t.args.get("dst") == v.args["ins"]["Xn_0"])
        assert copy.id in v.deps and "src_view" in copy.args
        assert copy.args["src_view"]["frag"]["body"]["args"]["via_need"]
        assert "Xn_0" not in v.args["views"]
        _, detail = evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"], strict=True, return_detail=True)
        assert detail["mem"] == memory_profile(g, asg)
        assert all(sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1]) <= detail["mem"][s] + 1
                   for s in range(len(program.segments)))
        # Restrict only V's materialized input to its view alternatives: its selected general kernel must be rejected.
        key = next(k for k, i in sol["real"].items() if i is not None and p.xfers[i].frag.digest == copy.args["frag"]["digest"])
        assert any(ci == sol["pick"]["v_0"] and len(guards) > 1 for ci, guards in input_storage_conflicts(p, ()))
        p.xfers = [xf for xf in p.xfers if xf.need_key() != key or xf.real.kind == "ident"]
        assert milp.solve(p) is None


def disjoint_input_plan():
    """The existing W1 disjoint-input GPU case, with its exact shapes and selected general kernel."""
    import json
    from autokernel.mesh.ir import Tiling, ZIGZAG, replicated
    from autokernel.mesh.schedule import Assignment
    from autokernel.search.export import assignment_to_json, layout_to_json, plan_from_json
    from autokernel.codegen.general import general_spec
    from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
    from autokernel.kernel.lower_ops import lower as lower_window, out_axes
    from autokernel.workloads.transformer_layer import build
    # Same BF16 W1 dimensions as test_serial_nd: cuDNN's attention leaf supports head dimension 64.
    sizes = dict(M=512, e=256, h=4, d=64, f=512)
    graph = build(L=1, mesh=(("u", 8),), **sizes)
    tilings = {op.name: Tiling("mesh", op.name, ()) for op in graph.ops}
    tilings['q_0'] = Tiling('mesh', 'q_0', (('u', 's', ZIGZAG),))
    assignment = Assignment(tilings, {t: replicated(graph, t) for t in graph.params},
                            {t: replicated(graph, t) for t in graph.inputs})
    kg = lower_window(graph, ['q_0'], tilings)
    kernel_plan = derive(kg, gpu_tiling(kg.key, grid=(("s", 8), ("h", 1))),
                         cta_tiling(kg.key, consumer_wgs=1), relaxed=True)
    spec = general_spec(kernel_plan, storage={t: out_axes(graph, kg, t) for t in kg.roots})
    op, tiling = graph.op_by_name('q_0'), tilings['q_0']
    kernels = [dict(ops=['q_0'], anchor='q_0', modes={}, spec=spec,
                    ins={t: layout_to_json(layout_of(graph, t, tiling, 'in')) for t in op.inputs},
                    outs={t: layout_to_json(layout_of(graph, t, tiling, 'out')) for t in op.outputs})]
    assignment = plan_from_json(json.loads(json.dumps(dict(assignment_to_json(assignment), kernels=kernels))))
    from autokernel.mesh.frag import xfer_frag
    from autokernel.mesh.schedule import Realization, derive_transfers, order, split_phases
    phases = [graph.op_by_name(n).phase for n in order(graph)]
    assignment.frags = tuple(xfer_frag(graph, tr.tensor, tr.src, tr.dst,
                                      Realization("lib") if tr.rs.pattern == "slice" else tr.real,
                                      tr.p_seg, tr.c_segs, phases, phase=tr.phase)
                             for tr in split_phases(graph, derive_transfers(graph, assignment), assignment))
    return graph, assignment


def test_disjoint_input_uses_declared_arena_storage():
    import json
    from autokernel.mesh.schedule import memory_profile
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    graph, assignment = disjoint_input_plan()
    saved = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(assignment))))
    assert saved.frags == assignment.frags
    program = lower(graph, saved)
    q = next(t for t in program.tasks if t.args.get("ops") == ["q_0"])
    assert "Xn_0" not in q.args["views"]
    copy = next(t for t in program.tasks if t.args.get("dst") == q.args["ins"]["Xn_0"])
    f = next(f for f in saved.frags if f.digest == copy.args["frag"]["digest"])
    desc = dict(f.body.args)
    assert all(any(len(rs) > 1 for rs in v["region"]["runs"]) for v in desc["views"])
    b = program.buffer(copy.args["dst"])
    assert b.shape == tuple(desc["views"][0]["region"]["shape"])
    assert b.live[0] == copy.seg <= q.seg <= b.live[1]
    assert copy.id in q.deps
    assert b.nbytes == next(b.bytes for b in f.buffers if b.name == "dst")
    profile = memory_profile(graph, saved)
    assert all(sum(b.nbytes for b in program.buffers if not b.alias and b.live[0] <= s <= b.live[1]) <= profile[s]
               for s in range(len(program.segments)))
