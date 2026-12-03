"""Graph-level and kernel-level rewrites on a traced Hugging Face Llama decode layer (CPU).

The layer is the one the solver sees (workloads/llama_torch.py: transformers' LlamaModel, traced) at small sizes, under
numeric semantics v1.  A single layer is allowed here: these are unit tests of the rewrite rules
(AutoKernel/CLAUDE.md hard constraint 2).

T1  every node of every e-graph class (mesh/saturate.py, including the R2 merge rule) evaluates, in fp64 with the
    declared roundings emulated (kernel/refeval.py), to its class's value; every graph tensor's class to the traced
    graph's value
T2  no rewrite adds a rounding point: a narrow-dtype class is a traced tensor's class, an exact data movement, or a
    packed value every member of which restricts it exactly
T3  the merge rule packs the layer's sibling projections (q, k, v; gate, up) and keeps their shared axes outside the
    direct sum, where a mesh tiling can split them
T4  kernel-level rewrite variants (kernel/rewrite.py) of a fused window keep every declared rounding point (Cast):
    the rules rewrite both sides of a Cast, never through it
"""
from collections import Counter

import numpy as np
import pytest

from autokernel.kernel.expr import Cast, Concat, Restrict, Tensor, Unary, axes_of, struct_key, walk
from autokernel.kernel.refeval import evaluate
from autokernel.mesh.saturate import saturate
from autokernel.mesh.semantics import _leaf_axes
from autokernel.workloads.registry import workload

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)


@pytest.fixture(scope="module")
def layer():
    g, _ = workload(dict(kind="torch", model="llama_decode", L=1, batch=2, mesh=[8], config=SMALL))
    return g


@pytest.fixture(scope="module")
def egraph(layer):
    return saturate(layer)


def _arr(v, cls_axes, order):
    """an evaluate() result (dims in `order`) as an array over cls_axes"""
    v = np.asarray(v)
    if v.ndim < len(order):
        v = v.reshape(v.shape + (1,) * (len(order) - v.ndim))
    keep = [order.index(a) for a in cls_axes]
    drop = tuple(i for i in range(len(order)) if i not in keep)
    out = np.squeeze(v, axis=drop) if drop else v
    rest = [i for i in range(len(order)) if i in keep]
    return np.transpose(out, [rest.index(order.index(a)) for a in cls_axes]) if cls_axes else out


def _leaves(g):
    """tensors whose value no expression defines: graph inputs and parameters, and the outputs of ops without an
    expression (a library attention, an in-place store) -- drawn at random"""
    return [t for t in g.tensors if g.producer(t) is None or not g.producer(t).roots]


def _traced_values(g, env, order, sizes):
    values = dict(env)
    for op in g.ops:
        if not op.roots or op.phase == "opt":
            continue
        for t, root in op.roots.items():
            values[t] = _arr(evaluate(root, values, order, sizes=sizes), _leaf_axes(g, t, op), order)
    return values


def test_every_node_equals_its_class(layer, egraph):
    g, eg = layer, egraph
    rng = np.random.default_rng(0)
    sizes = dict(eg.sizes)
    order = list(sizes)
    env = {}
    for t in _leaves(g):
        shape = tuple(sizes[a] for a in _leaf_axes(g, t))
        env[t] = rng.integers(0, 4, shape) if g.tensors[t].dtype.startswith("int") else rng.standard_normal(shape)
    traced = _traced_values(g, env, order, sizes)
    producers = {}
    for name, node in eg.nodes.items():
        for out in (node.out, *(c for c, _ in node.stats)):
            producers.setdefault(out, []).append(name)
    values = {}
    leaf_classes = {eg.roots[t]: t for t in env if t in eg.roots}

    def node_values(name):
        node = eg.nodes[name]
        local = {c: values[c] for c in node.inputs}
        return {cls: _arr(evaluate(root, local, order, sizes=sizes), eg.classes[cls].axes, order)
                for cls, root in ((node.out, node.root), *node.stats)}

    def value(cls, stack=()):
        if cls in values:
            return values[cls]
        if cls in leaf_classes:
            t = leaf_classes[cls]
            mapping = eg._tensor_maps[t]
            storage = _leaf_axes(g, t)
            values[cls] = np.transpose(env[t], [storage.index(next(a for a in storage if mapping[a] == b))
                                                for b in eg.classes[cls].axes])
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

    checked = Counter()
    for name, node in eg.nodes.items():
        for c in (node.out, *node.inputs):
            value(c)
        assert all(c in values for c in node.inputs), name
        for cls, got in node_values(name).items():
            want = values[cls]
            err = np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-30)
            assert err < 1e-9, (name, cls, err)
            checked[isinstance(node.root, Restrict)] += 1
    assert checked[True] >= 5, "the merge rule's restrictions (q, k, v, gate, up) were evaluated"
    for t, cls in eg.roots.items():
        if t not in traced or t in env:
            continue
        mapping = eg._tensor_maps[t]
        storage = _leaf_axes(g, t)
        got = np.transpose(values[cls], [eg.classes[cls].axes.index(mapping[a]) for a in storage])
        err = np.linalg.norm(got - traced[t]) / (np.linalg.norm(traced[t]) + 1e-30)
        assert err < 1e-9, (t, err)


def _exact(root):
    return all(isinstance(n, (Tensor, Concat, Restrict)) or (isinstance(n, Unary) and n.fn == "neg") for n in walk([root]))


def test_no_rewrite_adds_a_rounding_point(layer, egraph):
    g, eg = layer, egraph
    assert g.numerics_version == 1
    declared = set(eg.roots.values())
    restricted_from = {}
    for node in eg.nodes.values():
        if isinstance(node.root, Restrict) and isinstance(node.root.x, Tensor):
            restricted_from.setdefault(node.root.x.name, set()).add(node.out)
    for cls in eg.classes.values():
        if cls.dtype not in ("bf16", "fp16") or cls.name in declared:
            continue
        if all(_exact(eg.nodes[n].root) for n in cls.nodes):
            continue
        # a packed value: each element is one member's element, rounded where that member rounds it
        members = restricted_from.get(cls.name, set())
        assert members and members <= declared, cls.name
        assert all(eg.classes[m].dtype == cls.dtype for m in members), cls.name


def test_sibling_projections_are_packed(layer, egraph):
    g, eg = layer, egraph
    packed = {}
    for cls in eg.classes.values():
        if cls.static and isinstance(cls.reference, Concat):
            parts = tuple(t.name for _, t in cls.reference.parts)
            packed[parts] = cls
    names = {parts: {p.split("_proj_weight")[0].rsplit("_", 1)[-1] for p in parts} for parts in packed}
    assert {"q", "k", "v"} in names.values() and {"gate", "up"} in names.values()
    for parts, cls in packed.items():
        width = cls.reference.axis
        outside = [eg._origin(a) for a in cls.axes if a != width]
        # the leading output axis -- the KV heads of q, k, v, the MLP features of gate, up -- is the one a
        # tensor-parallel tiling splits; it stays outside the sum
        lead = g.axes[g.tensors[parts[0]].axes[0]]
        assert (lead.parts or (lead.name,))[0] in outside, (parts, cls.axes)


def test_kernel_variants_keep_the_roundings(layer):
    from autokernel.kernel.lower_ops import lower
    from autokernel.kernel.rewrite import enumerate_variants
    from autokernel.mesh import candidates as C

    g = layer
    first = next(op for op in g.ops if op.kind == "einsum")
    activation = next(t for t in first.inputs if t not in g.params)
    window, frontier = [], [activation]
    while frontier:
        op = g.producer(frontier.pop())
        if op is None or not op.roots or op.name in window:
            continue
        window.append(op.name)
        frontier.extend(op.inputs)
    window = [op.name for op in g.ops if op.name in window]
    tilings = {n: next(t for t in C.tilings(g, g.op_by_name(n)) if t.describe() == "repl") for n in window}
    kg = lower(g, window, tilings)
    def roundings(roots):
        return Counter((n.src_dtype, n.dst_dtype, frozenset(axes_of(n))) for n in walk(list(roots.values()))
                       if isinstance(n, Cast))
    casts = roundings(kg.roots)
    assert casts, "the RMSNorm window has declared roundings"
    # checked at the kernel graph's own axis sizes (a bound copy _fold_<i> of an axis has its size); the fp64 check
    # rounds at every Cast (kernel/refeval.py), so a rounding applied to another value fails it
    variants = enumerate_variants(kg.roots, depth=2, cap=16, verify=True, sizes=dict(kg.axes), order=list(kg.order))
    inside = [v for v in variants if v.trace and Counter(struct_key(n) for n in walk(list(v.roots.values()))
                                                         if isinstance(n, Cast)) != Counter(
        struct_key(n) for n in walk(list(kg.roots.values())) if isinstance(n, Cast))]
    assert inside, "the rules rewrite the value a Cast rounds (on the Cast's near side)"
    for v in variants:
        assert roundings(v.roots) == casts, v.trace
        assert v.fp64_ok, (v.trace, v.worst64)
