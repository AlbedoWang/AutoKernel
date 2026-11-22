"""The ends of a whole model (workloads/head_tail.py): the embedding lookup and its scatter-add gradient, the final norm +
lm_head + vocab-parallel cross-entropy and its gradient -- their lowered expressions equal the definitions, a
vocabulary-sharded plan simulates to the reference (the lookup's partial sum, the loss's lse merge), and the library
runner computes the same on a vocab shard."""
import os

import numpy as np
import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.autodiff import backward  # noqa: E402
from autokernel.mesh.sim import reference, simulate  # noqa: E402
from autokernel.workloads.head_tail import VAXIS  # noqa: E402
from autokernel.workloads.llama import build as llama  # noqa: E402

V = 32
SIZES = dict(B=2, S=4, e=16, h=4, d=4, f=32)


def _graph(train=True, mesh=(("u", 4),), L=1):
    g = llama(L=L, mesh=mesh, ends=dict(head=True, tail="loss" if train else "logits", vocab=V), **SIZES)
    if train:
        backward(g, optimizer=None)
    return g


def _values(g, seed=0):
    rng = np.random.default_rng(seed)
    vals = {}
    for t in list(g.inputs) + list(g.params):
        shp = tuple(g.axes[a].size for a in g.tensors[t].axes)
        if t == "vid":
            vals[t] = np.arange(V)
        elif t in ("tok", "labels"):
            vals[t] = rng.integers(0, V, shp)
        elif t.startswith("g"):
            vals[t] = 1.0 + 0.1 * rng.standard_normal(shp)
        else:
            vals[t] = rng.standard_normal(shp) * (0.3 if t in g.params else 1.0)
    return vals


def _grad(g, t):
    """the (accumulated) gradient tensor of t: the acc op's output, else the single contribution d<t>"""
    acc = [o for o in g.ops if o.name == f"acc_{t}"]
    return acc[0].outputs[0] if acc else f"d{t}"


def test_lowered_ends_equal_their_definitions():
    g = _graph()
    vals = _values(g)
    ref = reference(g, vals)
    tok, lab = vals["tok"], vals["labels"]
    assert np.allclose(ref["X0"], vals["Emb"][tok])
    lg = ref["logits"]
    m = lg.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))[..., 0]
    assert np.allclose(ref["loss"], lse - np.take_along_axis(lg, lab[..., None], -1)[..., 0])
    sm = np.exp(lg - lse[..., None])
    onehot = (lab[..., None] == np.arange(V)).astype(float)
    assert np.allclose(ref[_grad(g, "logits")], (sm - onehot) * vals["dloss"][..., None])
    dx0 = ref[_grad(g, "X0")]
    want = np.zeros_like(vals["Emb"])
    np.add.at(want, tok.reshape(-1), dx0.reshape(-1, dx0.shape[-1]))
    assert np.allclose(ref["dEmb"], want)


def _vocab_sharded_assignment(g):
    from autokernel.mesh.ir import replicated, sharded
    from autokernel.mesh.schedule import Assignment
    til = {}
    for op in g.ops:
        tl = C.tilings(g, op)
        vs = [t for t in tl if any(a == VAXIS for _, a, _ in t.map) and len(t.map) == 1]
        til[op.name] = vs[0] if (vs and VAXIS in op.iter_axes) else next(t for t in tl if not t.map)
    res = {w: (sharded(g, w, "u", VAXIS) if VAXIS in g.tensors[w].axes else replicated(g, w)) for w in g.params}
    return Assignment(til, res, {t: replicated(g, t) for t in g.inputs})


@pytest.mark.parametrize("train", [False, True])
def test_vocab_sharded_plan_simulates(train):
    """embedding, lm_head, cross-entropy and their gradients split over the vocabulary on 4 devices: the lookup leaves a
    partial sum, the logsumexp an lse partial, the pick a plain-sum partial; the simulator merges them by their derived
    contracts and every tensor matches the reference"""
    g = _graph(train)
    asg = _vocab_sharded_assignment(g)
    assert any(a == VAXIS for _, a, _ in asg.tilings["embed"].map)
    simulate(g, asg, _values(g), atol=1e-8)


def test_library_runner_on_a_vocab_shard():
    torch = pytest.importorskip("torch")
    from autokernel.runtime.lib import run_op
    g = _graph()
    rng = np.random.default_rng(3)
    W, r = 4, 1                                                   # this unit holds vocabulary ids [8, 16)
    vid = torch.arange(r * V // W, (r + 1) * V // W, dtype=torch.int32)
    emb = torch.tensor(rng.standard_normal((V, SIZES["e"])))
    tok = torch.tensor(rng.integers(0, V, (SIZES["B"], SIZES["S"])), dtype=torch.int32)
    own = (tok >= vid[0]) & (tok <= vid[-1])
    x0 = run_op(g, g.op_by_name("embed"), {"Emb": emb[vid.long()], "tok": tok, "vid": vid})["X0"]
    assert torch.allclose(x0, emb[tok.long()] * own[..., None])  # the shard's partial: its ids' rows, zeros elsewhere
    dx = torch.tensor(rng.standard_normal((SIZES["B"], SIZES["S"], SIZES["e"])))
    op = g.op_by_name("dembed_Emb")
    dw = run_op(g, op, {op.inputs[0]: dx, "tok": tok, "vid": vid})["dEmb"]
    want = torch.zeros(V, SIZES["e"], dtype=dx.dtype).index_add_(0, tok.reshape(-1).long(), dx.reshape(-1, SIZES["e"]))
    assert torch.allclose(dw, want[vid.long()])
    lg = torch.tensor(rng.standard_normal((SIZES["B"], SIZES["S"], V // W)))
    Lse, dL = torch.tensor(rng.standard_normal((SIZES["B"], SIZES["S"]))), torch.tensor(rng.standard_normal((SIZES["B"], SIZES["S"])))
    op = g.op_by_name("dlse_logits")
    got = run_op(g, op, dict(zip(op.inputs, (lg, Lse, dL))))[op.outputs[0]]
    assert torch.allclose(got, torch.exp(lg - Lse[..., None]) * dL[..., None])
    lab = torch.tensor(rng.integers(0, V, (SIZES["B"], SIZES["S"])), dtype=torch.int32)
    op = g.op_by_name("dpick_logits")
    got = run_op(g, op, dict(zip(op.inputs, (vid, lab, dL))))[op.outputs[0]]
    assert torch.allclose(got, (lab[..., None] == vid).double() * dL[..., None])


def test_lookup_is_priced_by_the_rows_it_reads():
    from autokernel.mesh.ir import replicated
    from autokernel.price.leaf import op_bytes
    g = llama(L=0, mesh=(("u", 8),), ends=dict(head=True, vocab=128256), B=8, S=1024, e=4096, h=32, d=128, f=14336)
    op = g.op_by_name("embed")
    t = next(t for t in C.tilings(g, op) if not t.map)
    out = 8 * 1024 * 4096 * 2
    assert op_bytes(g, op, t) < 3 * out < 128256 * 4096 * 2      # not the 1 GB table
    assert replicated(g, "Emb")


def test_resident_bytes_follow_the_optimizer():
    """a parameter costs weight + fp32 master + Adam state per element only in a graph that updates it; an inference
    graph's weights (and KV caches) cost their own storage"""
    from autokernel.mesh.schedule import MEM_MODEL, resident_bytes_per_elt
    g = llama(L=1, mesh=(("u", 4),), **SIZES)
    assert resident_bytes_per_elt(g, "Wq_0") == 2
    backward(g)
    assert resident_bytes_per_elt(g, "Wq_0") == sum(MEM_MODEL.values())


def test_lowering_allocates_optimizer_state_only_for_updated_parameters():
    """an inference step's weights get no fp32 master / Adam buffers (they used to: an 8B decode plan's arena was 7x its
    peak); a training step's updated parameters do"""
    from autokernel.mesh.ir import replicated
    from autokernel.mesh.schedule import Assignment
    from autokernel.runtime.lower import lower
    for train in (False, True):
        g = llama(L=1, mesh=(("u", 4),), **SIZES)
        if train:
            backward(g)
        til = {op.name: next(t for t in C.tilings(g, op) if not t.map) for op in g.ops}
        asg = Assignment(til, {w: replicated(g, w) for w in g.params}, {t: replicated(g, t) for t in g.inputs})
        asg.output_layouts = {t: replicated(g, t) for t in g.outputs}
        states = [b for b in lower(g, asg).buffers if b.role == "state" and b.id.startswith("S:")]   # optimizer state
        assert (len(states) == 3 * len(g.params)) if train else not states
