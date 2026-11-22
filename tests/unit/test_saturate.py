"""Graph-level rewrites (PLAN_redesign §4.3-4.6, mesh/saturate.py) on the CPU.

Every node of every class is evaluated in fp64 at small sizes and must equal its class's value; every graph tensor's
class must equal the specification graph's value (each R1-R3 rule and attention operand choice is checked, not
trusted). MLA is written once (workloads/mla.py); its absorbed form -- two score terms over the latent and rope
dims, the latent cache as the shared value, W_UV and Wo combined after the attention -- must be derived."""
import dataclasses
import os

import numpy as np
import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.kernel.expr import Tensor, axes_of, walk  # noqa: E402
from autokernel.kernel.refeval import evaluate  # noqa: E402
from autokernel.mesh.classify import classify  # noqa: E402
from autokernel.mesh.extract import expand  # noqa: E402
from autokernel.mesh.saturate import saturate  # noqa: E402
from autokernel.mesh.semantics import _leaf_axes  # noqa: E402
from autokernel.search.space import BASE, FULL  # noqa: E402
from autokernel.workloads import mla  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

SMALL_MLA = dict(E=32, H=4, DN=8, DR=4, DV=8, KVR=16)


def _mla(monkeypatch, B=2, N=8):
    monkeypatch.setattr(mla, "C", SMALL_MLA)
    return mla.build(B=B, N=N)


def _llama(fwd_only=True):
    g, _ = workload(dict(kind="llama", L=1, mesh=[8], world=8, fwd_only=fwd_only,
                         sizes=dict(B=2, S=8, e=16, h=2, d=8, f=32)))
    return g


def _arr(v, axes, cls_axes, order):
    """an evaluate() result (dims in `order`) as an array over cls_axes"""
    v = np.asarray(v)
    if v.ndim < len(order):
        v = v.reshape(v.shape + (1,) * (len(order) - v.ndim))
    keep = [order.index(a) for a in cls_axes]
    drop = tuple(i for i in range(len(order)) if i not in keep)
    out = np.squeeze(v, axis=drop) if drop else v
    rest = [i for i in range(len(order)) if i in keep]
    return np.transpose(out, [rest.index(order.index(a)) for a in cls_axes]) if cls_axes else out


def _spec_values(g, env, order, sizes):
    """the specification graph's tensors, op by op"""
    values = dict(env)
    for op in g.ops:
        if not op.roots or op.phase == "opt":
            continue
        local = {t: values[t] for t in op.inputs}
        for t, root in op.roots.items():
            reads = {}
            for n in walk(root):
                if isinstance(n, Tensor) and n.name in local:
                    reads[n.name] = local[n.name]
            v = evaluate(root, values, order, sizes=sizes)
            values[t] = _arr(v, None, _leaf_axes(g, t, op), order)
    return values


def _check_classes(g, eg, seed=0):
    rng = np.random.default_rng(seed)
    sizes = dict(eg.sizes)
    order = list(sizes)
    env = {}
    for t, tensor in g.tensors.items():
        if g.producer(t) is None:
            shape = tuple(sizes[a] for a in _leaf_axes(g, t))
            env[t] = rng.standard_normal(shape) if not tensor.dtype.startswith("int") else rng.integers(0, 4, shape)
    spec = _spec_values(g, env, order, sizes)
    producers = {}
    for name, node in eg.nodes.items():
        for out in (node.out, *(c for c, _ in node.stats)):
            producers.setdefault(out, []).append(name)
    values = {}

    def node_values(name):
        node = eg.nodes[name]
        local = {c: values[c] for c in node.inputs}
        out = {}
        for cls, root in ((node.out, node.root), *node.stats):
            out[cls] = _arr(evaluate(root, local, order, sizes=sizes), None, eg.classes[cls].axes, order)
        return out

    def value(cls, stack=()):
        if cls in values:
            return values[cls]
        ref = eg.classes[cls].reference
        if isinstance(ref, Tensor) and ref.name in g.tensors and g.producer(ref.name) is None:
            values[cls] = _arr(evaluate(ref, env, order, sizes=sizes), None, eg.classes[cls].axes, order)
            return values[cls]
        for name in producers.get(cls, ()):
            node = eg.nodes[name]
            if any(c in stack for c in node.inputs):
                continue
            for c in node.inputs:
                value(c, stack + (cls,))
            if all(c in values for c in node.inputs):
                values.update((c, v) for c, v in node_values(name).items() if c not in values)
                return values[cls]
        return None

    checked = 0
    for name, node in eg.nodes.items():
        for c in (node.out, *node.inputs):
            value(c)
        if not all(c in values for c in node.inputs):
            continue
        for cls, got in node_values(name).items():
            want = values[cls]
            assert got.shape == want.shape, (name, cls)
            err = np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-30)
            assert err < 1e-9, (name, eg.classes[cls].axes, err)
            checked += 1
    for t, cls in eg.roots.items():
        if g.producer(t) is None or t not in spec or cls not in values:
            continue
        mapping = eg._tensor_maps[t]
        storage = _leaf_axes(g, t)
        got = np.transpose(values[cls], [eg.classes[cls].axes.index(mapping[a]) for a in storage])
        err = np.linalg.norm(got - spec[t]) / (np.linalg.norm(spec[t]) + 1e-30)
        assert err < 1e-9, (t, err)
    return checked


def test_every_node_equals_its_class_mla(monkeypatch):
    g = _mla(monkeypatch)
    eg = saturate(g, FULL)
    assert _check_classes(g, eg) > len(g.ops)


@pytest.mark.parametrize("fwd_only", [True, False])
def test_every_node_equals_its_class_llama(fwd_only):
    g = _llama(fwd_only)
    eg = saturate(g, FULL)
    assert _check_classes(g, eg) > len([op for op in g.ops if op.roots and op.phase != "opt"])


def test_absorbed_mla_is_derived_from_the_single_specification(monkeypatch):
    """two score terms (latent r, rope dr) with the latent cache C as key and shared value; O = O_lat W_UV; W_UV Wo
    and Wq W_UK static, so resident choices of the extraction"""
    g = _mla(monkeypatch)
    ex = expand(g, FULL)
    absorbed = []
    for op in ex.ops:
        m = classify(ex, op)
        if m is None or not m.roles.get("scores"):
            continue
        if m.roles["shared_value"] and len(m.roles["scores"]) == 2:
            value = m.roles["value"]
            if "C" in ex.extraction.sources.get(value, ()):
                absorbed.append(op.name)
    assert absorbed, "no absorbed attention extracted"
    residents = {c: ex.definitions[t] for c, t in ex.extraction.residents.items()}
    reads = [{n.name for n in walk(d) if isinstance(n, Tensor)} for d in residents.values()]
    assert {"W_UV", "Wo"} in reads, reads
    assert any(r == {"Wq", "W_UK"} for r in reads), reads


def test_declared_cuts_keep_the_specification_names():
    g = _llama()
    ex = expand(g, FULL)
    names = {op.name for op in ex.ops}
    assert {op.name for op in g.ops if op.roots and op.phase != "opt"} <= names


def test_rewrites_off_is_the_specification(monkeypatch):
    g = _mla(monkeypatch)
    assert expand(g, dataclasses.replace(FULL, rewrites=False)) is g


@pytest.mark.parametrize("which,bound", [("llama", 40), ("llama_train", 130), ("mla", 50)])
def test_expansion_is_bounded(monkeypatch, which, bound):
    """regions stop at nonlinear op outputs: the expansion grows with the alternatives, not with the graph depth"""
    g = {"llama": lambda: _llama(), "llama_train": lambda: _llama(False), "mla": lambda: _mla(monkeypatch)}[which]()
    ex = expand(g, BASE)
    assert len(ex.ops) <= bound, len(ex.ops)


def test_lora_reassociation_is_a_graph_choice():
    """Y = (X A) B: R1 gives the class of Y both contraction orders -- X (A B) with A B static (a resident choice) --
    which the kernel-level rule R-ASSOC used to enumerate inside one fused window"""
    from tests.helpers import kernel_graphs as G
    g = G.lora_graph(m=4, k=8, r=2, n=4)
    eg = saturate(g, FULL)
    assert _check_classes(g, eg) > 0
    y = eg.roots["Y"]
    orders = {tuple(sorted(eg.classes[c].axes for c in n.inputs)) for n in eg.nodes.values() if n.out == y}
    assert len(orders) >= 2, orders
    ab = [n for n in eg.nodes.values() if {eg.classes[c].reference.name for c in n.inputs
                                         if isinstance(eg.classes[c].reference, Tensor)} == {"A", "B"}]
    assert ab, "no A.B node"


def test_statistic_only_op_is_kept():
    """an op whose only output is a statistic (the cross-entropy log-sum-exp) is a node producing its class, not a leaf"""
    g, _ = workload(dict(kind="single", case="C6", shape=dict(M=16, E=8, V=32), world=8, mesh=[8]))
    ex = expand(g, FULL)
    lse = next(op for op in ex.ops if op.name == "lse")
    (out,) = lse.outputs
    assert out in lse.stats
    assert ex.producer(out) is lse
    assert _check_classes(g, saturate(g, FULL)) >= len(g.ops)


def test_attention_node_shares_its_scores_with_the_statistic():
    """a node's root and statistics are one DAG: the lse reuses the scores and the normalizer of the output (they
    were rebuilt per statistic, so the extracted attention counted three contractions and was never a window)"""
    from autokernel.kernel.expr import Reduce, struct_key
    ex = expand(_llama(), FULL)
    attn = ex.op_by_name("attn_0")
    reds = [n for n in walk(list(attn.roots.values())) if isinstance(n, Reduce)]
    assert len(reds) == len({struct_key(r) for r in reds})


def _windows(g, space):
    from autokernel.search.windows import convex_windows
    return {w.ops for w in convex_windows(g, max_ops=space.max_window_ops, max_dots=space.max_window_dots)}


@pytest.mark.parametrize("which", ["llama", "mla"])
def test_extraction_windows_contain_the_specification_windows(monkeypatch, which):
    """rewrites on: every window of the specification's cuts is still a window (Q / K / V and up / gate siblings, a
    single attention), so rewrites can only add choices"""
    g = _llama() if which == "llama" else _mla(monkeypatch)
    spec = _windows(expand(g, dataclasses.replace(FULL, rewrites=False)), FULL)
    full = _windows(expand(g, FULL), FULL)
    assert spec <= full, sorted(spec - full)[:5]


def test_extraction_windows_need_no_cycle_and_stay_bounded():
    """a window whose members depend on each other through ops outside it (add1 -> norm2 -> up / gate -> act) cannot
    run as one kernel in any extraction; and rewrite nodes join windows along producer edges only (sibling links
    among the training graph's gradient-sum alternatives gave ~55k windows)"""
    full = _windows(expand(_llama(), FULL), FULL)
    assert not [w for w in full if {"add1_0", "act_0"} <= set(w) and "norm2_0" not in w]
    train = _windows(expand(_llama(False), FULL), FULL)
    assert len(train) <= 8000, len(train)
