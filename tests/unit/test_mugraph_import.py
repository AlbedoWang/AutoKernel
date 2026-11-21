"""Mirage µGraphs imported (kernel/mugraph.py) compute their benchmark's function --
every saved checkpoint µGraph of GQA / RMSNorm / LoRA / GatedMLP / nTrans and the QK-norm reference µGraph match the
benchmark in fp64 through the imported kernels; the QK-norm checkpoint µGraphs do not (Mirage's saved candidates for
that benchmark are not equivalent: the import verifies, it does not trust).  Needs a Mirage checkout: $AK_MIRAGE_DIR
(default ~/baselines/mirage); skipped otherwise."""
import os

import numpy as np
import pytest

from autokernel.kernel.mugraph import import_mugraph, load, record_python, run_numpy

ROOT = os.environ.get("AK_MIRAGE_DIR", os.path.expanduser("~/baselines/mirage"))
SAVED = os.path.join(ROOT, "benchmark", "saved_mugraphs")
pytestmark = pytest.mark.skipif(not os.path.isdir(SAVED), reason="no Mirage checkout")


def rmsn(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True))


def attn(q, k, v):
    e = np.exp(q @ k)
    return (e / e.sum(-1, keepdims=True)) @ v


TARGET = {"gated_mlp": lambda X, W1, W2: (X @ W1) / (1 + np.exp(-(X @ W1))) * (X @ W2), "gqa": attn,
          "lora": lambda X, W, A, B: X @ W + (X @ A) @ B, "ntrans": lambda H, X, al: rmsn(X + al * (rmsn(H) + X)),
          "rmsnorm": lambda X, W: rmsn(X) @ W, "qknorm_gqa": lambda Q, K, V: attn(rmsn(Q), K, rmsn(V))}


def _rel(imp, key, seed):
    rng = np.random.default_rng(seed)
    ins = {g: rng.standard_normal(d) * (0.3 if "gqa" in key else 1.0) for g, d in imp.inputs}
    out = run_numpy(imp, ins)[imp.outputs[0]]
    ref = TARGET[key](*[ins[g] for g, _ in imp.inputs])
    return float(np.abs(out - ref).max() / np.abs(ref).max()) if np.isfinite(out).all() else float("inf")


@pytest.mark.parametrize("name", ["gqa_bs1", "rmsnorm_bs1", "lora", "gated_mlp", "ntrans_bs1"])
def test_checkpoint_mugraphs_match(name):
    key = name.replace("_bs1", "")
    for i, mu in enumerate(load(os.path.join(SAVED, f"{name}.json"))[:8]):
        imp = import_mugraph(mu, f"{name}_{i}")
        assert _rel(imp, key, i) < 1e-9, (name, i, imp.describe())


def test_qknorm_reference_matches_and_checkpoints_do_not():
    p = os.path.join(ROOT, "demo", "reference_mugraphs", "chameleon.py")
    if os.path.exists(p):
        assert _rel(import_mugraph(record_python(p), "cham"), "qknorm_gqa", 0) < 1e-9
    mus = load(os.path.join(SAVED, "qknorm_gqa_bs1.json"))[:6]
    assert all(_rel(import_mugraph(mu, f"q{i}"), "qknorm_gqa", i) > 1e-3 for i, mu in enumerate(mus))


def test_single_kernel_mugraph_as_variant():
    """an RMSNorm µGraph (one graph-defined kernel) as a variant of the window's own expression (the deferred row scale
    form), mapped onto the window's axes, verified like a rule rewrite and stored; its tiling over the window's axes"""
    import tempfile

    from autokernel.kernel.expr import Const, Tensor, rsqrt, rsum
    from autokernel.kernel.mugraph import as_variant
    from autokernel.kernel.rewrite import VariantStore
    X, W = Tensor("X", ("m", "e")), Tensor("W", ("e", "n"))
    Xn = X * rsqrt(rsum("e", X * X) * Const(1.0 / 4096))
    roots = {"O": rsum("e", Xn * W)}
    with tempfile.TemporaryDirectory() as d:
        store = VariantStore(os.path.join(d, "v.jsonl"))
        got = 0
        for i, mu in enumerate(load(os.path.join(SAVED, "rmsnorm_bs1.json"))[:6]):
            r = as_variant(import_mugraph(mu, f"r{i}"), roots, ["X", "W"], store=store)
            if r is not None:
                v, (grid, serial) = r
                assert v.fp64_ok and v.trace == ("mirage",) and {a for a, _ in grid + serial} <= {"m", "e", "n"}
                got += 1
        assert got >= 1 and store.get(roots)
