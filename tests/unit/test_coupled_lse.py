"""An attention output left lse-partial over a mesh dim (k sharded) merges with its statistic's parts
(runtime/xfer.py coupled merge) -- the statistic is exported by the kernel window and by the boundary (Kappa.outs), and
the lowering hands the transfer the statistic's partial source."""
from autokernel.kernel.lower_ops import lower as klower
from autokernel.mesh.ir import BLOCK, Tiling
from autokernel.mesh.partial import coupled_stat, stat_dims
from autokernel.workloads.single_op import build


def _g():
    return build("C4", dict(B=1, N=4096, Hq=8, Hkv=2, D=64), mesh=(("a", 2), ("b", 4)))[0]


def test_coupled_stat():
    g = _g()
    assert coupled_stat(g, "O") == "L"
    assert coupled_stat(g, "L") is None
    assert stat_dims(g, "O", "L") == list(range(len(g.tensors["L"].axes)))


def test_stat_exported_with_lse_partial():
    g = _g()
    op = next(o for o in g.ops if o.kind == "attention")
    kax = op.spec.get("key_axis", "k")                # the attention's key axis (contract_axes lists every Reduce)
    rep = klower(g, [op.name], {op.name: Tiling("mesh", op.name, ())}, stats=False)
    part = klower(g, [op.name], {op.name: Tiling("mesh", op.name, (("b", kax, BLOCK),))}, stats=False)
    assert "L" not in rep.stats                    # unused statistic: not written when O is complete
    assert "L" in part.stats                       # O partial over b (lse): L written with it
