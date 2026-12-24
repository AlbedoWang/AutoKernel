"""The e-graph of algebraic rewrites (mesh/saturate.py, mesh/network.py, mesh/trees.py, mesh/pack.py) and the graph
extract.expand builds from it, on layers traced from their upstream models (workloads/registry.py, "ends": {}): the HF
Llama-3-8B prefill layer (numerics v1) and the HF DeepSeek-V3 layer 0, prefill and fixed-position decode (numerics v2),
at small configs (the structure at reduced widths) and, where only structure is checked, at full size.  A single layer
is allowed here: these are unit tests of the rewrites (AutoKernel/CLAUDE.md hard constraint 2).
  E1  every operation of the extracted graph -- every declared op and every alternative -- evaluates in fp64 (declared
      Casts rounded, kernel/refeval.py) to its class's value, the value the declared ops give it; every resident's
      definition to its class's value
  E2  DeepSeek-V3: an attention alternative is absorbed (mla_probe/probe_mla.py: its query side depends on kv_b_proj's
      weight, its key side does not), and an absorbed attention's value side applies W_UV after it
  E3  Llama: the alternatives are the packings of the q / k / v and gate / up projections only (no RoPE, norm or SiLU
      alternative), each a library-classified op
  E4  no two classes of one dtype and phase hold the same value (commuted or reassociated spellings are one class)
  E6  per graph the alternatives against the old e-graph's inventory (rewrite_redesign/inventory/summary.log): the v1
      Llama graphs it measured get no more
(E5, determinism under renaming and depth, is tests/unit/test_cluster.py, unchanged.)
CPU."""
import itertools
from collections import Counter

import numpy as np
import pytest

from autokernel.kernel.expr import Concat, Restrict, canon
from autokernel.kernel.refeval import evaluate
from autokernel.mesh.classify import _attention_expression
from autokernel.mesh.extract import expand
from autokernel.mesh.semantics import _leaf_axes
from autokernel.workloads.registry import model_workload, workload

LLAMA = dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8, intermediate_size=512,
             max_position_embeddings=256)
DEEPSEEK = dict(hidden_size=256, num_attention_heads=16, num_key_value_heads=16, q_lora_rank=64, kv_lora_rank=32,
                qk_rope_head_dim=16, qk_nope_head_dim=32, v_head_dim=32, intermediate_size=512,
                max_position_embeddings=64)
SMALL = {"llama_prefill": LLAMA, "deepseek_v3_prefill": DEEPSEEK, "deepseek_v3_decode": DEEPSEEK}
DEEPSEEK_MODELS = ("deepseek_v3_prefill", "deepseek_v3_decode")
_CACHE = {}


def extracted(model, size="small"):
    """(traced layer, its extracted graph)"""
    if (model, size) not in _CACHE:
        config = SMALL[model] if size == "small" else (dict(max_position_embeddings=4096) if model == "llama_prefill"
                                                       else None)
        g, _ = workload(dict(kind="torch", model=model, L=1, batch=1, mesh=[8], ends={}, config=config))
        _CACHE[model, size] = g, expand(g)
    return _CACHE[model, size]


def _arr(v, axes, order):
    """an evaluate() result (dims in `order`) as an array over `axes`"""
    v = np.asarray(v)
    if v.ndim < len(order):
        v = v.reshape(v.shape + (1,) * (len(order) - v.ndim))
    keep = [order.index(a) for a in axes]
    drop = tuple(i for i in range(len(order)) if i not in keep)
    v = np.squeeze(v, axis=drop) if drop else v
    rest = sorted(keep)
    return np.transpose(v, [rest.index(order.index(a)) for a in axes]) if axes else v


def _err(got, want):
    return np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-30)


def class_values(e, seed=0):
    """(class -> fp64 value in its storage's leaf order, evaluator): leaves drawn at random, every other class through
    its producers, declared ops first"""
    ex = e.extraction
    sizes = {a: ax.size for a, ax in e.axes.items()}
    order = [a for a, ax in e.axes.items() if not ax.parts]
    rng = np.random.default_rng(seed)
    values = {}
    for c in ex.leaves:
        shape = tuple(sizes[a] for a in _leaf_axes(e, c))
        values[c] = rng.integers(0, 4, shape) if e.tensors[c].dtype.startswith("int") else rng.standard_normal(shape)

    def root_value(op, t):
        return _arr(evaluate(op.roots[t], values, order, sizes=sizes), _leaf_axes(e, t, op), order)

    def value(c, stack=()):
        if c in values:
            return True
        sources = sorted((t for t in ex.sources.get(c, ()) if e.producer(t) is not None),
                         key=lambda t: e.producer(t).name not in ex.declared)
        for t in sources:
            op = e.producer(t)
            if any(i in stack for i in op.inputs) or not all(value(i, stack + (c,)) for i in op.inputs):
                continue
            values[c] = root_value(op, t)
            return True
        return False
    for c in ex.sources:
        value(c)
    return values, root_value


@pytest.mark.parametrize("model", ["llama_prefill", *DEEPSEEK_MODELS])
def test_every_op_equals_its_class(model):
    """E1"""
    _, e = extracted(model)
    ex = e.extraction
    values, root_value = class_values(e)
    class_of = {t: c for c, ts in ex.sources.items() for t in ts}
    checked = Counter()
    for op in e.ops:
        outputs = [t for t in op.outputs if t in class_of and t in op.roots]
        if not outputs:
            continue
        assert all(i in values for i in op.inputs), op.name
        for t in outputs:
            err = _err(root_value(op, t), values[class_of[t]])
            assert err < 1e-9, (op.name, t, err)
        checked[op.name in ex.declared] += 1
    alternatives = [n for n in ex.outputs if n not in ex.declared]
    assert checked[False] == len(alternatives) > 0
    order = [a for a, ax in e.axes.items() if not ax.parts]
    sizes = {a: ax.size for a, ax in e.axes.items()}
    for c, resident in ex.residents.items():
        got = _arr(evaluate(e.definitions[resident], values, order, sizes=sizes), _leaf_axes(e, resident), order)
        assert _err(got, values[c]) < 1e-9, resident


def _upstream(e, producers, cls, memo):
    """every parameter some producer path of class `cls` reads (mla_probe/probe_mla.upstream_params)"""
    if cls not in memo:
        memo[cls] = {cls} if cls in e.params else set()
        for n in producers.get(cls, ()):
            for i in e.op_by_name(n).inputs:
                memo[cls] |= _upstream(e, producers, i, memo)
    return memo[cls]


@pytest.mark.parametrize("size", ["small", "full"])
@pytest.mark.parametrize("model", DEEPSEEK_MODELS)
def test_absorbed_attention(model, size):
    """E2: the absorbed form (W_UK folded into the query, attention over the latent) is an alternative, and its value
    side applies W_UV after the attention"""
    g, e = extracted(model, size)
    ex = e.extraction
    kv_b, = (p for p in g.params if "kv_b_proj" in p)
    class_of = {t: c for c, ts in ex.sources.items() for t in ts}
    producers, readers = {}, {}
    for op in e.ops:
        for t in op.outputs:
            producers.setdefault(class_of.get(t, t), []).append(op.name)
        for i in op.inputs:
            readers.setdefault(i, []).append(op)
    memo = {}

    def depends(c):
        return kv_b in _upstream(e, producers, c, memo)
    absorbed = []
    for op in e.ops:
        form = _attention_expression(op, dict(zip(op.roots, canon(list(op.roots.values()))))) if op.roots else None
        if form is None:
            continue
        parts, value = form[:2]
        if any(depends(q.name) for q, _, _ in parts) and not any(depends(k.name) for _, k, _ in parts):
            absorbed.append((op, {k.name for _, k, _ in parts}, value.name))
    assert absorbed, "no absorbed attention"
    after = [(op, keys, value) for op, keys, value in absorbed if not depends(value)
             and any(depends(i) for o in op.outputs for r in readers.get(class_of[o], ()) for i in r.inputs)]
    assert after, "no absorbed attention applies W_UV after it"
    assert any(value in keys for _, keys, value in after), "no attention over the latent as its key and value"


def test_score_part_backends():
    """Unavailable score decompositions stay in the e-graph but cannot be priced as fused leaves."""
    from autokernel.mesh.ir import Tiling, Unsupported
    from autokernel.price.leaf import op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import capable_impls, fa3_qv_fits

    _, g = extracted("deepseek_v3_prefill", "full")
    m, tab = load("h100x8")
    available = set()
    for op in g.ops:
        if not op.spec.get("score_parts"):
            continue
        tiling = Tiling("mesh", op.name, ())
        impls = capable_impls(g, op, tiling)
        available.add(bool(impls))
        if fa3_qv_fits(g, op):
            assert impls == ("fa3_qv",)
            assert op_time(g, op, tiling, m, tab) == op_time(g, op, tiling, m, tab, impl="fa3_qv")
        else:
            assert not impls
            with pytest.raises(Unsupported):
                op_time(g, op, tiling, m, tab)
        with pytest.raises(Unsupported):
            op_time(g, op, tiling, m, tab, impl="sdpa_math_parts")
    assert available == {False, True}


def test_batched_projection_chunks():
    """A step over half the rows prices only its local work and retains every head."""
    from autokernel.mesh.ir import Tiling
    from autokernel.price.leaf import gemm_rows_time, op_model
    from autokernel.price.machine import load

    _, g = extracted("deepseek_v3_prefill", "full")
    m, tab = load("h100x8")
    checked = 0
    for op in g.ops:
        if op.kind != "einsum" or len(op.inputs) != 2:
            continue
        left, right, out = (set(_leaf_axes(g, t, op)) for t in (*op.inputs, *op.outputs))
        if not (left & right & out) or "s" not in (left & out) - right:
            continue
        tile = Tiling("mesh", op.name, ())
        rows = g.axes["s"].size // 2
        half = op_model(g, op, tile, m, tab, sizes={"s": rows})
        assert 0 < half < op_model(g, op, tile, m, tab)
        assert half == pytest.approx(gemm_rows_time(g, op, tile, m, tab, rows, "s") + m.launch("graph"))
        checked += 1
    assert checked


@pytest.mark.parametrize("size", ["small", "full"])
def test_llama_alternatives_are_the_packings(size):
    """E3"""
    g, e = extracted("llama_prefill", size)
    ex = e.extraction
    alternatives = [e.op_by_name(n) for n in ex.outputs if n not in ex.declared]
    assert all(op.kind is not None for op in alternatives)
    concat = [op for op in alternatives if isinstance(next(iter(op.roots.values())), Concat)]
    assert all(set(op.inputs) <= set(g.params) for op in concat)
    packed = {op.outputs[0] for op in concat}
    product = [op for op in alternatives if any(packed & set(ex.sources[i]) for i in op.inputs)]
    assert all(op.kind == "einsum" for op in product)
    products = {op.outputs[0] for op in product}
    members = [op for op in alternatives if any(products & set(ex.sources[i]) for i in op.inputs)]
    assert all(isinstance(next(iter(op.roots.values())), Restrict) for op in members)
    assert sorted(Counter(op.inputs[0] for op in members).values()) == [2, 3]
    assert len(alternatives) == len(concat) + len(product) + len(members) == 2 + 2 + 5
    # every class with an alternative is a projection's: no RoPE, norm or SiLU class has one
    for op in members:
        cls, = (c for c in ex.outputs[op.name])
        declared, = (e.producer(t) for t in ex.sources[cls] if e.producer(t) is not None and e.producer(t).name in ex.declared)
        assert declared.kind == "einsum" and set(declared.inputs) & set(g.params), declared.name


@pytest.mark.parametrize("model", ["llama_prefill", *DEEPSEEK_MODELS])
def test_no_two_classes_hold_one_value(model):
    """E4: classes of one dtype and phase with the same value, up to the order of their axes, would be one value
    spelled twice"""
    _, e = extracted(model)
    ex = e.extraction
    values, _ = class_values(e)
    phase = {c: e.producer(t).phase for c, ts in ex.sources.items() for t in ts if e.producer(t) is not None}
    seen = {}
    for c, v in values.items():
        if c not in ex.sources or c in ex.leaves:
            continue
        key = (e.tensors[c].dtype, phase.get(c), tuple(sorted(v.shape)), round(float(np.sum(v * v)), 6))
        for other in seen.get(key, ()):
            w = values[other]
            perms = [p for p in itertools.permutations(range(v.ndim))
                     if tuple(v.shape[i] for i in p) == w.shape]
            assert not any(np.allclose(np.transpose(v, p), w, rtol=1e-9, atol=0) for p in perms), (c, other)
        seen.setdefault(key, []).append(c)


OLD = {"llama_prefill_layer_S32K": 20, "llama_decode_L2_B2": 34}       # inventory/summary.log: total non-declared


def _alternatives(d):
    g, _ = workload(d)
    e = expand(g)
    ex = e.extraction
    alternatives = [e.op_by_name(n) for n in ex.outputs if n not in ex.declared]
    packed = {c for op in alternatives if isinstance(next(iter(op.roots.values())), Concat) for c in ex.outputs[op.name]}
    kinds = Counter()
    for op in alternatives:
        root = next(iter(op.roots.values()))
        static = all(c in ex.residents for c in ex.outputs[op.name])
        kinds["pack: weight" if isinstance(root, Concat) else
              "pack: product" if packed & set(op.inputs) else
              "pack: member" if isinstance(root, Restrict) and not static else
              "attention" if _attention_expression(op, dict(zip(op.roots, canon(list(op.roots.values()))))) else
              "static precompute" if static else "contraction tree"] += 1
    return kinds


def test_size_against_the_old_inventory():
    """E6: the alternatives per choice kind (printed: run with -s); the v1 Llama graphs of the old inventory get no
    more than the old e-graph gave them"""
    graphs = {"llama_prefill_layer_S32K": dict(kind="torch", model="llama_prefill", L=1, batch=1, mesh=[8], ends={},
                                               config=dict(max_position_embeddings=32768)),
              "llama_decode_L2_B2": dict(model_workload("llama_decode", 8, 2), L=2),
              "deepseek_v3_prefill_S4K": dict(kind="torch", model="deepseek_v3_prefill", L=1, batch=1, mesh=[8], ends={},
                                              config=dict(max_position_embeddings=4096)),
              "deepseek_v3_decode": dict(kind="torch", model="deepseek_v3_decode", L=1, batch=1, mesh=[8], ends={})}
    table = {name: _alternatives(d) for name, d in graphs.items()}
    for name, kinds in table.items():
        print(f"E6 {name}: {sum(kinds.values())} alternatives {dict(sorted(kinds.items()))}"
              + (f" (old e-graph: {OLD[name]})" if name in OLD else ""))
    for name, old in OLD.items():
        assert sum(table[name].values()) <= old, name
