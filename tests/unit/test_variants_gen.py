"""Generative variant enumeration (kernel/variants_gen.py) on attention's
definition -- every value class equal to softmax attention up to the node budget; with the stability check on, only
the max-shifted (online-softmax) family remains."""
import os
import tempfile

from autokernel.kernel.expr import Const, Tensor, exp, inv, rmax, rsum
from autokernel.kernel.variants_gen import family, generate, generate_variants


def _attention():
    Q, K, V = Tensor("Q", ("s", "d")), Tensor("K", ("k", "d")), Tensor("V", ("k", "e"))
    S = rsum("d", Q * K)
    P = exp(S + Const(-1.0) * rmax("k", S))
    return rsum("k", P * V) * inv(rsum("k", P))


SIZES = {"s": 3, "k": 4, "d": 2, "e": 2}
ORDER = ["s", "k", "d", "e"]
INS = {"Q": ("s", "d"), "K": ("k", "d"), "V": ("k", "e")}


def test_only_max_shifted_forms_are_stable():
    found, stats = generate(_attention(), INS, SIZES, ORDER, budget=7)
    assert len(found) > 10
    fam = [(family(e), st) for e, _, st in found]
    assert any(f == "plain-exp" for f, _ in fam)                 # Mirage's unshifted forms are in the closure ...
    stable = [f for f, st in fam if st]
    assert stable and all(f == "max-shifted" for f in stable)    # ... but only the online-softmax family is stable


def test_store_keeps_stable_variants():
    from autokernel.kernel.rewrite import VariantStore
    with tempfile.TemporaryDirectory() as d:
        store = VariantStore(os.path.join(d, "v.jsonl"))
        roots = {"O": _attention()}
        out, found, _ = generate_variants(roots, SIZES, ORDER, budget=7, store=store)
        assert out and all(v.fp32_stress_ok for v in out) and len(out) < len(found)
        assert store.get(roots) is not None and len(store.get(roots)) == len(out)
