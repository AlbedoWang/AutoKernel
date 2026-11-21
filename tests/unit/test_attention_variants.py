"""Attention variants (workloads/variants.py, kernel/lower_ops.py): the lowered expression equals the variant's
definition, and their sequence-split plans -- head split and the ring over the keys (a serial loop whose partials
merge by the variant's derived contract: lse for softcap / diff, a plain sum for sigmoid) -- simulate to the fp64
reference."""
import math
import os

import numpy as np
import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.ir import Illegal, layout_of  # noqa: E402
from autokernel.mesh.schedule import Assignment  # noqa: E402
from autokernel.mesh.sim import reference, simulate  # noqa: E402
from autokernel.mesh.steps import StepReal, derive_steps, label_of  # noqa: E402
from autokernel.workloads import variants as V  # noqa: E402


def _vals(g, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for t in list(g.inputs) + list(g.params):
        out[t] = rng.standard_normal(tuple(g.axes[a].size for a in g.tensors[t].axes))
    return out


def _attn_np(q, k, v, causal, cap=None, norm="softmax", bias=0.0):
    """q [S, H, D], k / v [K, H, D] -> o [S, H, D]: the variant's definition, explicit"""
    s = np.einsum("shd,khd->hsk", q, k) / math.sqrt(q.shape[-1])
    if cap:
        s = cap * np.tanh(s / cap)
    if causal:
        S, K = s.shape[-2:]
        s = np.where(np.tril(np.ones((S, K), bool), K - S)[None], s, -np.inf)
    if norm == "sigmoid":
        p = 1.0 / (1.0 + np.exp(-(s + bias)))
    else:
        p = np.exp(s - s.max(-1, keepdims=True))
        p = p / p.sum(-1, keepdims=True)
    return np.einsum("hsk,khd->shd", p, v)


@pytest.mark.parametrize("kind", V.KINDS)
def test_prefill_lowering_equals_definition(kind):
    g, _, _ = V.build(kind, "prefill", S=16, H=2, D=8, mesh=(("u", 1),))
    vals = _vals(g)
    ref = reference(g, vals)
    if kind == "softcap":
        want = _attn_np(vals["Q"], vals["K"], vals["V"], True, cap=V.SOFTCAP)
    elif kind == "sigmoid":
        want = _attn_np(vals["Q"], vals["K"], vals["V"], True, norm="sigmoid", bias=-math.log(16))
    else:
        want = _attn_np(vals["Q"], vals["K"], vals["V"], True) - V.LAMBDA * _attn_np(vals["Q2"], vals["K2"], vals["V"], True)
    assert np.abs(ref["O"] - want).max() <= 1e-9 * max(1.0, np.abs(want).max())


def test_partial_merge_follows_the_variant():
    """split over the keys, a softcap attention's output is an lse partial; a sigmoid attention's a plain sum"""
    for kind, want in (("softcap", "lse"), ("sigmoid", "sum")):
        g, _, _ = V.build(kind, "prefill", S=16, H=2, D=8, mesh=(("u", 4),))
        op = g.op_by_name("attn")
        sers = [t for t in C.tilings(g, op, serial=True) if t.mesh_serial and t.mesh_serial[0] == "k"]
        assert sers, kind
        sp = derive_steps(g, op, sers[0])
        o = op.outputs[0]
        assert label_of(g, op, sp, o) == want or sp.out_rule[o] == "store", (kind, sp.out_rule)


@pytest.mark.parametrize("kind", ["softcap", "sigmoid"])
def test_ring_plans_simulate(kind):
    """the ring over the keys (owner route; merge sites collective / owner_acc / carry where legal) and the head split
    simulate to the reference on a 4-way mesh"""
    g, inl, fixed = V.build(kind, "prefill", S=32, H=4, D=8, mesh=(("u", 4),))
    op = g.op_by_name("attn")
    vals = _vals(g)
    n = 0
    for t in C.tilings(g, op, serial=True):
        if not t.mesh_serial or t.mesh_serial[0] != "k":
            continue
        try:
            sp = derive_steps(g, op, t)
        except Illegal:
            continue
        sites = ["collective", "owner_acc", "carry"] if "partial" in sp.out_rule.values() else ["collective"]
        for site in sites:
            asg = Assignment({op.name: t}, {}, {i: layout_of(g, i, t, "in", step=0) for i in op.inputs},
                             step_real={op.name: StepReal("owner", site)})
            try:
                s = simulate(g, asg, vals, atol=1e-8)
            except (Illegal, NotImplementedError):
                continue
            assert len(s.steps_run) == 1
            n += 1
    assert n >= 1, kind


def test_every_attention_names_its_own_statistic():
    """diff attention's two attentions merge with their own statistics (L1, L2): a coupled lse merge of O2 pairs it with
    L2 (it used to name a non-existent L, and the lowering of a key-split plan failed)"""
    from autokernel.mesh.partial import coupled_stat
    from autokernel.workloads.variants import build as vb
    for mode in ("prefill", "decode"):
        g, _, _ = vb("diff", mode=mode, S=4096, B=8, N=4096, mesh=(("u", 8),))
        for o in ("O1", "O2"):
            assert coupled_stat(g, o) == "L" + o[1:] and coupled_stat(g, o) in g.tensors
