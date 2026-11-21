"""Memory accounting (search MILP rows, mesh/schedule.memory_profile) against what the runtime allocates: a routed
(MoE dispatch) tile is allocated at the routing capacity, so its accounted bytes are the capacity's, not the uniform
expectation the transfer prices use."""
import math
import os

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.ir import alloc_bytes, bytes_local, layout_of  # noqa: E402
from autokernel.runtime.shapes import local_shape  # noqa: E402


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
    free = milp.solve(build(g, m, tab, input_layouts=inl, realizations=("lib", "async")), time_limit=60)
    L = 4
    cap = max(free["mem"]) + (L - 1) * free["persist"] * 0.8       # the unconstrained plan does not fit L layers
    p = build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), mem_cap=cap, allow_recompute=True)
    p.persist_scale = L
    sol = milp.solve(p, time_limit=60)
    assert sol is None or max(sol["mem"]) + (L - 1) * sol["persist"] <= cap * (1 + 1e-6)
    assert free["persist"] > 0
