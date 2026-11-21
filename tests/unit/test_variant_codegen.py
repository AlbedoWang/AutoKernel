"""Attention variants reach the generators (CPU): a soft-capped and a sigmoid decode attention under a head split are
priced by the kernel solver and emitted by the split-KV decode generator, whose roles, scale, cap and bias are read
from the kernel expression and verified against it in fp64 (codegen/skeletons/attn._semantic_check)."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["softcap", "sigmoid"])
def test_variant_decode_kernels_are_generated(kind):
    from autokernel.codegen.skeletons.decode import decode_source
    from autokernel.mesh import candidates as C
    from autokernel.mesh.ir import layout_of
    from autokernel.price import machine as PM
    from autokernel.search.boundary import Kappa, Window
    from autokernel.search.providers import GenProvider, any_skeleton_executable, codegen_spec
    from autokernel.workloads import variants as V
    from autokernel.workloads.registry import workload
    m, _ = PM.load("h100x8")
    g, _ = workload(dict(kind="variant", variant=kind, mode="decode", B=8, N=32768, mesh=[8]))
    op = g.op_by_name("attn")
    t = next(t for t in C.tilings(g, op) if any(a == "g" for _, a, _ in t.map))
    w = Window((op.name,), "fwd", tuple(op.inputs), (), tuple(op.outputs), tuple(op.outputs), 2)
    k = Kappa(w, {op.name: t}, {i: layout_of(g, i, t, "in") for i in op.inputs}, {o: layout_of(g, o, t, "out") for o in op.outputs})
    e = GenProvider(m, executable=any_skeleton_executable).price(g, k)
    assert e is not None
    kind_, sp = codegen_spec(g, k, e)
    assert kind_ == "decode"
    if kind == "softcap":
        assert abs(sp["softcap"] - V.SOFTCAP) < 1e-9 and "CAPPED = 1" in decode_source(sp, "k")
    else:
        assert sp["norm"] == "sigmoid" and "SIGMOID = 1" in decode_source(sp, "k")
