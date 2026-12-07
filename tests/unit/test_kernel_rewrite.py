"""Kernel-level rewrites on a traced Hugging Face Llama decode step (CPU).

The graph is the one the solver sees (workloads/llama_torch.py: transformers' LlamaModel traced whole -- the head, its
decoder layers and the tail) with one layer at small sizes, under numeric semantics v1.  One layer is allowed here:
these are unit tests of the rewrite rules (AutoKernel/CLAUDE.md hard constraint 2).

T4  kernel-level rewrite variants (kernel/rewrite.py) of a fused window keep every declared rounding point (Cast):
    the rules rewrite both sides of a Cast, never through it
"""
from collections import Counter

import pytest

from autokernel.kernel.expr import Cast, axes_of, struct_key, walk
from autokernel.workloads.registry import workload

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)


@pytest.fixture(scope="module")
def layer():
    g, _ = workload(dict(kind="torch", model="llama_decode", L=1, batch=2, mesh=[8], config=SMALL,
                         ends=dict(head=True, tail=True)))
    return g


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
