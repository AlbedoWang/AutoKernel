"""Every rule is exact in fp64 on all its instances in the seed graphs; the unstable softmax
form is detected by the fp32 stress test; the golden variants appear; canon is idempotent; the cache round-trips."""
import os
import tempfile

import numpy as np

from tests.helpers import kernel_graphs as G  # noqa: E402
from autokernel.kernel.expr import Reduce, Unary, canon, mul_factors, walk  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.refeval import equivalent, input_tensors  # noqa: E402
from autokernel.kernel.rewrite import RULES, Ctx, Variant, VariantStore, enumerate_variants, roots_key  # noqa: E402
from autokernel.kernel.expr import replace  # noqa: E402


def _kg(g):
    return lower(g, [o.name for o in g.ops], G.no_tiling(g))


SEEDS = {
    "attention": G.attention_graph(s=8, k=8, h=2, d=4),
    "causal": G.attention_graph(s=8, k=8, h=2, d=4, causal=True),
    "c7": G.norm_gemm_graph(m=8, e=8, n=4),
    "mlp": G.gated_mlp_graph(m=8, e=8, f=4),
    "lora": G.lora_graph(m=4, k=8, r=4, n=4),
    "dist": G.two_gemm_sum_graph(m=4, k=8, n=4),
    "wo": G.out_proj_graph(s=4, h=2, d=4, e=4),
}


def naive_softmax_attention():
    """attention written without max subtraction (the form R-SHIFT must stabilise); roots + sizes + order"""
    from autokernel.kernel.expr import Tensor, exp, inv, log, rsum
    Q, K, V = Tensor("Q", ("s", "h", "d")), Tensor("K", ("k", "h", "d")), Tensor("V", ("k", "h", "d"))
    s = rsum("d", Q * K) * 0.5
    p = exp(s)
    l = rsum("k", p)
    return {"O": rsum("k", p * V) * inv(l), "L": log(l)}, dict(s=8, k=8, h=2, d=4), ["s", "h", "d", "k"]


def _sizes(kg):
    return dict(kg.axes)


def test_every_rule_exact_on_its_instances():
    """apply each rule at every applicable node of every seed graph: the result must equal the original in fp64"""
    hits = {r.name: 0 for r in RULES}
    seeds = [(n, _kg(g).roots, _sizes(_kg(g)), _kg(g).order) for n, g in SEEDS.items()]
    roots, sizes, order = naive_softmax_attention()
    seeds.append(("naive", roots, sizes, order))
    for name, roots0, sizes, order in seeds:
        base = dict(zip(roots0.keys(), canon(list(roots0.values()))))
        inputs = input_tensors(base)
        for rule in RULES:
            ctx = Ctx()
            for node in walk(list(base.values())):
                for new in rule.apply(node, ctx):
                    roots = dict(zip(base.keys(), canon(replace(list(base.values()), {node.id: new}))))
                    ok64, ok32, worst = equivalent(base, roots, inputs, sizes, order)
                    assert ok64, f"{rule.name} on {name} at {node}: fp64 rel err {worst:.2e}"
                    hits[rule.name] += 1
    for r in RULES:
        assert hits[r.name] >= 1, f"rule {r.name} never applied on the seed graphs"


def test_unstable_softmax_form_is_detected():
    kg = _kg(SEEDS["attention"])
    vs = enumerate_variants(kg.roots, depth=2, allow_unstable=True, sizes=_sizes(kg), order=kg.order)
    inv = [v for v in vs if "R-SHIFT-inv" in v.trace]
    assert inv, "the no-max-subtraction form was not enumerated"
    assert all(not v.stable_rules for v in inv)
    assert all(v.fp64_ok for v in inv)
    assert any(v.fp32_stress_ok is False for v in inv), "fp32 stress inputs should break the unstable form"
    # the stable form (original lowering) passes the stress test
    orig = [v for v in vs if v.trace == ()][0]
    assert orig.fp32_stress_ok


def test_unstable_rules_off_by_default():
    kg = _kg(SEEDS["attention"])
    vs = enumerate_variants(kg.roots, depth=2, sizes=_sizes(kg), order=kg.order)
    assert all("R-SHIFT-inv" not in v.trace for v in vs)
    assert any("R-EXP2" in v.trace for v in vs), "exp2 variant expected"


def test_golden_variants():
    # C7: the deferred-scale form  rsqrt(...) * sum_e (x g W)
    kg = _kg(SEEDS["c7"])
    vs = enumerate_variants(kg.roots, depth=2, sizes=_sizes(kg), order=kg.order)
    assert any("R-DEFER-out" in v.trace for v in vs)
    deferred = [v for v in vs if "R-DEFER-out" in v.trace]
    y = deferred[0].roots["Y"]
    # the reduce over e now has no rsqrt factor inside it
    reds = [n for n in walk(y) if isinstance(n, Reduce) and n.axis == "e" and n.op == "sum"]
    assert any(all(not (isinstance(f, Unary) and f.fn == "rsqrt") for f in mul_factors(r.x)) for r in reds)
    # LoRA re-association and distributivity are graph-level choices (mesh/saturate.py: R1 / R3 between ops); the
    # kernel default omits them, an explicit rule list still enumerates them
    from autokernel.kernel.rewrite import RULES
    kg = _kg(SEEDS["lora"])
    assert all("R-ASSOC" not in v.trace for v in enumerate_variants(kg.roots, depth=2, sizes=_sizes(kg), order=kg.order))
    vs = enumerate_variants(kg.roots, rules=RULES, depth=2, sizes=_sizes(kg), order=kg.order)
    assert len(vs) >= 2 and any("R-ASSOC" in v.trace for v in vs)
    kg = _kg(SEEDS["dist"])
    vs = enumerate_variants(kg.roots, rules=RULES, depth=1, sizes=_sizes(kg), order=kg.order)
    assert any("R-DIST" in v.trace for v in vs)
    # causal attention keeps its mask under every rewrite
    kg = _kg(SEEDS["causal"])
    vs = enumerate_variants(kg.roots, depth=2, sizes=_sizes(kg), order=kg.order, tie={"k": "s"})
    assert all(v.fp64_ok for v in vs) and len(vs) >= 2


def test_canon_idempotent_and_shared():
    for g in SEEDS.values():
        kg = _kg(g)
        c1 = canon(list(kg.roots.values()))
        c2 = canon(c1)
        assert roots_key(dict(zip(kg.roots, c1))) == roots_key(dict(zip(kg.roots, c2)))


def test_variant_store_roundtrip():
    kg = _kg(SEEDS["attention"])
    vs = enumerate_variants(kg.roots, depth=1, sizes=_sizes(kg), order=kg.order)
    with tempfile.TemporaryDirectory() as d:
        st = VariantStore(os.path.join(d, "v.jsonl"))
        assert st.get(kg.roots) is None
        st.put(kg.roots, vs)
        st2 = VariantStore(os.path.join(d, "v.jsonl"))
        back = st2.get(kg.roots)
        assert back is not None and len(back) == len(vs)
        assert {v.key for v in back} == {v.key for v in vs}
        for v in back:
            assert roots_key(dict(zip(v.roots.keys(), canon(list(v.roots.values()))))) == v.key
