"""Whole models by layer (search/periodic.py): candidate boundary layouts of the residual stream, the shortest walk over
the layers, and stitching per-layer plans into one plan of the L-layer graph (names renamed, the stream's interior
requirements dropped) that loads as an assignment of that graph."""
import os
import json

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.search.export import assignment_to_json, plan_from_json  # noqa: E402
from autokernel.mesh.schedule import Assignment  # noqa: E402
from autokernel.search.periodic import _key, boundary_layouts, shortest_walk, stitch  # noqa: E402
from autokernel.workloads.llama import build as llama  # noqa: E402
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401

SIZES = dict(B=8, S=16, e=32, h=8, d=4, f=64)


def constructed_layers(training):
    """The existing Llama ports/DP correctness dimensions, repeated as the model entry point's two layers."""
    from autokernel.mesh.ir import BLOCK, Layout, S
    from autokernel.price import machine as PM
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import build
    from autokernel.search.space import BASE
    from autokernel.workloads.registry import workload
    from tests.unit.test_need_modes import compile_plan
    if not training:
        wd, g1, p, sol, asg = compile_plan(periodic=True)
    else:
        wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512),
                  fwd_only=False, world=8, mesh=[8])
        g1, _ = workload(wd)
        chosen = {}
        for op in g1.ops:
            if op.phase == "opt":
                continue
            ts = C.tilings(g1, op)
            chosen[op.name] = next((t for t in ts if t.map == (("u", "b", BLOCK),)), next(t for t in ts if not t.map))
        lay = lambda t: Layout(t, "mesh", (("u", S("b")),))
        m, tab = PM.load("h100x8")
        p = build(g1, m, tab, input_layouts={t: lay(t) for t in g1.inputs},
                  output_layouts={t: lay(t) for t in ("X1", "dX0_acc")},
                  tiling_filter=lambda op, t: t == chosen[op.name],
                  resident_filter=lambda w, l: any(st.kind == "S" for _, st in l.per_unit),
                  realizations=("lib", "async"), periodic=True, space=SPEC)
        xf = next(x for x in p.xfers if x.tensor == "g1_0" and x.real.kind == "async" and x.c_first - x.real.depth < 0)
        p.xfers = [x for x in p.xfers if x.need_key() != xf.need_key() or x is xf]
        sol = milp.solve(p)
        assert sol is not None
        asg = export.from_solution(p, sol)
    data = json.loads(json.dumps(export.plan_to_json(asg), sort_keys=True))
    names = {o.name for o in g1.ops} | set(g1.tensors) | set(g1.params)
    wd2 = dict(wd, L=2)
    g2, _ = workload(wd2)
    linked = stitch([data, data], 2, names, g=g2)
    linked["workload"] = wd2
    return g2, data, linked, names


@pytest.mark.parametrize("training", [False, True])
def test_constructed_fragments_link_into_the_model(training):
    from autokernel.mesh.frag import frag_from_json, frag_to_json
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    from autokernel.search.periodic import layer_rename
    g, part, linked, names = constructed_layers(training)
    asg = export.plan_from_json(json.loads(json.dumps(linked, sort_keys=True)))
    assert asg.frags
    assert [s["op"] for s in asg.segments] == [o.name for o in sorted(g.ops, key=lambda o: ("fwd", "bwd", "opt").index(o.phase))]
    def body(b):                   # (linking marks a part's input transfer as reading its predecessor's boundary)
        return json.dumps(dict(b, args={k: v for k, v in b["args"].items() if k != "via_need"}), sort_keys=True)
    bodies = {body(frag_to_json(f)["body"]) for f in asg.frags}
    for layer in range(2):
        ren = layer_rename(2, layer)
        mp = {n: ren(n) for n in names if ren(n) != n}
        for payload in part["frags"]:
            original = frag_from_json(payload)
            expected = export.rename_tensors(frag_to_json(original)["body"], mp)
            assert body(expected) in bodies
    program = lower(g, asg)
    assert all(frag_from_json(t.args["frag"]) in asg.frags for t in program.tasks if t.args.get("frag", {}).get("kind") == "xfer")
    if training:
        f = next(f for f in asg.frags if f.key[0] == "g1_1" and f.key[1] == "fwd")
        assert f.place.issue and max(f.place.issue) < f.place.seg
        assert all(program.segments[s]["op"].endswith("_0") for s in f.place.issue)
    else:
        assert asg.modes["norm2_1"] == {"X2_1": "rread"}
        for k in asg.kernels:
            assert program.segments[k["seg"]]["op"] == k["anchor"]
        asg.kernels, asg.tilings, asg.modes = [], {}, {}
        assert lower(g, asg).to_json() == program.to_json()


def test_stitch_peer_fold_statistic_binds_to_its_own_layer():
    from pathlib import Path
    from autokernel.runtime.lower import lower
    from autokernel.workloads.registry import workload
    path = Path(__file__).parents[1] / "fixtures/plans/mech/rfold.json"
    part = json.loads(path.read_text())
    g1, _ = workload(part["workload"])
    g2, _ = workload(dict(part["workload"], L=2))
    names = {o.name for o in g1.ops} | set(g1.tensors) | set(g1.params)
    linked = stitch([part, part], 2, names, g=g2)
    k = next(k for k in linked["kernels"] if "wo_1" in k["ops"])
    assert k["modes"]["O_1"] == "rfold:L_1"
    lower(g2, plan_from_json(linked))


def test_boundary_layouts_are_consumable_and_emittable():
    g = llama(L=1, mesh=(("u", 8),), **SIZES)
    lams = boundary_layouts(g, "X0", "X1")
    assert lams
    strs = {str(l) for l in lams}
    assert "u:R" in strs and any("S(b)" in s for s in strs)
    assert all(st.kind != "P" for lay in lams for _, st in lay.per_unit)


def test_shortest_walk():
    a, b = ("A",), ("B",)
    cost = {(a, a): 3.0, (a, b): 1.0, (b, b): 2.0, (b, a): 5.0}
    tot, walk = shortest_walk(3, cost, first={a})
    assert walk == [a, b, b, b] and tot == 1.0 + 2.0 + 2.0
    tot2, walk2 = shortest_walk(2, cost, first={a}, last={a})
    assert walk2 == [a, a, a] and tot2 == 6.0


def test_stitch_renames_layers_into_one_plan():
    """a one-layer assignment (every op replicated) stitched three times loads as an assignment of the 3-layer graph"""
    g1 = llama(L=1, mesh=(("u", 8),), **SIZES)
    til = {op.name: C.tilings(g1, op)[0] for op in g1.ops}
    res = {w: C.resident_layouts(g1, w)[0] for w in g1.params}
    from autokernel.mesh.ir import replicated
    asg = Assignment(til, res, {"X0": replicated(g1, "X0")})
    asg.output_layouts = {"X1": replicated(g1, "X1")}
    d1 = assignment_to_json(asg)
    # realization keys are 'phase|producer|tensor|layout' (search/export.py): every name field follows its layer
    d1["real"] = {"fwd|add2_0|X1|u:R": dict(kind="async", depth=1, chunks=1, deferred=False),
                  "opt|param:Wq_0|Wq_0|u:R": dict(kind="async", depth=2, chunks=1, deferred=True)}
    names = {o.name for o in g1.ops} | set(g1.tensors) | set(g1.params)
    d = stitch([d1, d1, d1], 3, names)
    g3 = llama(L=3, mesh=(("u", 8),), **SIZES)
    a3 = plan_from_json(d)
    assert set(a3.tilings) == {op.name for op in g3.ops}
    assert set(a3.resident) == set(g3.params)
    assert set(a3.input_layouts) == {"X0"} and set(a3.output_layouts) == {"X3"}
    assert {k[1:3] for k in a3.real if k[0] == "fwd"} == {("add2_0", "X1"), ("add2_1", "X2"), ("add2_2", "X3")}
    assert {k[1:3] for k in a3.real if k[0] == "opt"} == {(f"param:Wq_{l}", f"Wq_{l}") for l in range(3)}
    assert _key(a3.input_layouts["X0"]) == _key(replicated(g3, "X0"))


def test_training_rename_covers_the_stack():
    """one layer's training graph (forward, backward, optimizer) renames into every layer of the L-layer training graph:
    the renamed op names of the layers are exactly the stack's ops, the tensors land on the stack's tensors"""
    from autokernel.mesh.autodiff import backward
    from autokernel.search.periodic import layer_rename
    g1 = llama(L=1, mesh=(("u", 8),), **SIZES)
    backward(g1)
    L = 3
    gL = llama(L=L, mesh=(("u", 8),), **SIZES)
    backward(gL)
    ops = set()
    for l in range(L):
        ren = layer_rename(L, l)
        mapped = {ren(o.name) for o in g1.ops}
        assert mapped <= {o.name for o in gL.ops}, sorted(mapped - {o.name for o in gL.ops})[:5]
        ops |= mapped
        tens = {ren(t) for t in g1.tensors}
        assert tens <= set(gL.tensors), sorted(tens - set(gL.tensors))[:5]
    assert ops == {o.name for o in gL.ops}


def test_layer_types_rename_into_the_dsv2_stack():
    """DeepSeek-V2-Lite decode (workloads/models.py): the dense type's layer 0 and the MoE type's layer renamed to l >= 1
    cover the L-layer graph's ops, tensors and per-layer routing inputs (MLA written once: the specification)"""
    from autokernel.search.periodic import layer_rename
    from autokernel.workloads.models import dsv2lite_decode
    small = dict(B=8, N=64, e=64, H=4, DN=8, DR=64, DV=8, KVR=128, f_dense=64, E=8, topk=2, f_exp=16)
    dense = dsv2lite_decode(L=1, first_dense=True, **small)
    moe = dsv2lite_decode(L=1, first_dense=False, **small)
    L = 3
    gL = dsv2lite_decode(L=L, first_dense=True, **small)
    ops, tens = set(), set()
    for l in range(L):
        g1 = dense if l == 0 else moe
        ren = layer_rename(L, l)
        ops |= {ren(o.name) for o in g1.ops}
        tens |= {ren(t) for t in g1.tensors}
    assert ops == {o.name for o in gL.ops}
    assert tens == set(gL.tensors)
    assert {"idx_1", "wts_1", "idx_2", "wts_2"} <= set(gL.inputs)


def test_stitch_with_head_and_tail_simulates():
    """a model's ends (workloads/head_tail.py) stitched around the layers: the head (embedding) and the tail (final norm,
    lm_head, cross-entropy in a training step) solved on their 0-layer graphs, renamed into the L-layer model -- the
    stitched plan covers the model graph and simulates to its reference, forward and training step"""
    import numpy as np
    from autokernel.mesh.autodiff import backward
    from autokernel.mesh.ir import replicated
    from autokernel.mesh.sim import simulate
    for train in (False, True):
        ends = dict(head=True, tail="loss" if train else "logits", vocab=16)

        def plan(g):
            if train:
                backward(g)
            til = {op.name: next(t for t in C.tilings(g, op) if not t.map) for op in g.ops}
            asg = Assignment(til, {w: replicated(g, w) for w in g.params}, {t: replicated(g, t) for t in g.inputs})
            asg.output_layouts = {t: replicated(g, t) for t in g.outputs}
            return assignment_to_json(asg), {o.name for o in g.ops} | set(g.tensors) | set(g.params)
        layer, nl = plan(llama(L=1, mesh=(("u", 4),), **SIZES))
        head = plan(llama(L=0, mesh=(("u", 4),), ends=dict(head=True, vocab=16), **SIZES))
        tail = plan(llama(L=0, mesh=(("u", 4),), ends=dict(tail=ends["tail"], vocab=16), **SIZES))
        L = 3
        d = stitch([layer] * L, L, nl, head=head, tail=tail)
        gL = llama(L=L, mesh=(("u", 4),), ends=ends, **SIZES)
        if train:
            backward(gL)
        a = plan_from_json(d)
        assert set(a.tilings) == {o.name for o in gL.ops}, sorted({o.name for o in gL.ops} ^ set(a.tilings))[:6]
        assert set(a.input_layouts) == set(gL.inputs)
        rng = np.random.default_rng(0)
        vals = {}
        for t in list(gL.inputs) + list(gL.params):
            shp = tuple(gL.axes[x].size for x in gL.tensors[t].axes)
            vals[t] = np.arange(16) if t == "vid" else (rng.integers(0, 16, shp) if gL.tensors[t].dtype.startswith("int")
                                                        else rng.standard_normal(shp) * 0.3)
        simulate(gL, a, vals, atol=1e-8)


def test_periodic_layer_prefetches_weights_from_the_previous_layer():
    """a periodic layer problem (solve.py --periodic) offers a weight all-gather issued before the layer begins: its time
    and buffer wrap onto the layer's own forward tail (the next layer's prefetch issued there); a stand-alone layer has
    no such transfer"""
    from autokernel.price import machine as PM
    from autokernel.search.mesh_problem import async_segments, build
    m, tab = PM.load("h100x8")
    g = llama(L=1, mesh=(("u", 8),), **SIZES)
    from autokernel.mesh.ir import Layout, S
    inl = {"X0": Layout("X0", "mesh", (("u", S("b")),))}
    early = []
    for per in (False, True):
        p = build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), periodic=per, space=SPEC)
        early.append([x for x in p.xfers if x.real.kind == "async" and not x.real.deferred and x.c_first - x.real.depth < 0])
    assert not early[0] and early[1]
    assert all(x.tensor in g.params for x in early[1])
    p = build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), periodic=True, space=SPEC)
    x = next(x for x in p.xfers if x.real.kind == "async" and not x.real.deferred and x.c_first - x.real.depth < 0)
    issue, live = async_segments(p, x)
    assert len(issue) == x.real.depth and max(issue) == p.nfwd - 1 and min(live) == 0


def test_periodic_layer_defers_gradients_into_the_next_backward():
    """in a periodic training-layer problem a weight gradient's deferred transfer may run past the layer's backward: its
    segments wrap onto the layer's own backward head (the previous layer's gradient transfer running into this layer's
    backward); a stand-alone layer spreads it over its own trailing segments only"""
    from autokernel.mesh.autodiff import backward
    from autokernel.mesh.ir import Layout, S
    from autokernel.price import machine as PM
    from autokernel.search.mesh_problem import async_segments, build
    m, tab = PM.load("h100x8")
    g = llama(L=1, mesh=(("u", 8),), **SIZES)
    backward(g)
    inl = {t: Layout(t, "mesh", (("u", S("b")),)) for t in g.inputs}
    p = build(g, m, tab, input_layouts=inl, realizations=("lib", "async"), periodic=True, space=SPEC)
    nb = sum(1 for ph in p.phase_of_seg if ph != "opt")
    wrapped = [x for x in p.xfers if x.real.kind == "async" and x.real.deferred and x.p_seg + x.real.depth >= nb]
    assert wrapped
    for x in wrapped:
        issue, live = async_segments(p, x)
        assert all(p.nfwd <= s < nb for s in issue)
        assert set(issue) <= set(live) and x.c_last in live
