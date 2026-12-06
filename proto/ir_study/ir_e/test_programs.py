"""IR-E programs on the small instance: every catalog family of C2 / C3 / C4 x the three meshes written as an IR-E
program, lowered, passing check and classified as its family; the knobs keep the family; the Mercury hybrid
reproduces the catalog's control plan's signature and is no family; the compositions outside the catalog pass check
and are no family."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_e import programs as P
from proto.ir_study.ir_e.tile import lower

GRID = [(c, m) for c in ("C2", "C3", "C4") for m in MESHES]
KNOBS = [("C2", "ring", dict(zigzag=True)), ("C2", "ring", dict(carried=True)), ("C2", "passq", dict(zigzag=True)),
         ("C2", "agkv", dict(zigzag=True)), ("C2", "fsdp+ring", dict(zigzag=True)), ("C2", "asynctp", dict(chunks=4)),
         ("C2", "domino", dict(chunks=4)), ("C3", "asynctp", dict(chunks=4)), ("C3", "domino", dict(chunks=4)),
         ("C4", "ring|tpsp", dict(zigzag=True)), ("C4", "asynctp|asynctp", dict(chunks=4)),
         ("C4", "domino-layer", dict(chunks=4))]


def _run(cs, term):
    plan = lower(term)
    return plan, check(cs, plan), C.family(cs, plan)


@pytest.mark.parametrize("cn,mesh", GRID)
def test_catalog_families_as_programs(cn, mesh):
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            _, r, f = _run(cs, P.family_term(cs, mesh, name, **v))
            if not r.ok or f != name:
                bad.append((name, v, f, r.error, {k: x[:2] for k, x in r.violations.items()}))
    assert not bad


@pytest.mark.parametrize("cn,name,knobs", KNOBS)
@pytest.mark.parametrize("mesh", MESHES)
def test_knobs_keep_the_family(cn, name, knobs, mesh):
    cs = case(cn)
    plan, r, f = _run(cs, P.family_term(cs, mesh, name, **knobs))
    assert r.ok and f == name
    sig = signature(cs, plan)
    if knobs.get("zigzag"):
        assert sig.perms
    if knobs.get("carried"):
        assert any(contraction and multi for _, contraction, _, multi in sig.kernels)


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid_is_the_control_and_no_family(cn, mesh):
    cs = case(cn)
    plan, r, f = _run(cs, P.family_term(cs, mesh, C.MERCURY_HYBRID))
    assert r.ok and f is None
    assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID)).key


NEW = [("C3", P.collective_matmul_term, m) for m in MESHES] + [("C2", P.usp_passq_term, m) for m in MESHES] + \
      [("C2", P.flat_usp_term, MESHES[0])]


@pytest.mark.parametrize("cn,make,mesh", NEW, ids=[f"{c}-{f.__name__}-{len(m)}d{m[0][1]}" for c, f, m in NEW])
def test_compositions_outside_the_catalog(cn, make, mesh):
    cs = case(cn)
    _, r, f = _run(cs, make(cs, mesh))
    assert r.ok and f is None


@pytest.mark.parametrize("mesh", MESHES)
def test_rewrite_is_a_family_plus_g_prime(mesh):
    """Ulysses over another member of the algebraic e-graph: no family (op names differ), same move kinds"""
    cs = case("C2")
    plan, r, f = _run(cs, P.rewritten_ulysses_term(cs, mesh))
    assert r.ok and f is None and plan.choice
    kinds = {k for _, k, _ in signature(cs, plan).moves}
    assert kinds == {k for _, k, _ in signature(cs, C.generate(cs, mesh, "ulysses")).moves}


@pytest.mark.parametrize("mesh", MESHES[1:])
def test_allgather_ring_hybrid_reads_as_ring(mesh):
    """keys all-gathered over the inner dim and rotated over the outer one: the signature cannot tell it from a ring"""
    cs = case("C2")
    _, r, f = _run(cs, P.agkv_ring_term(cs, mesh))
    assert r.ok and f == "ring"
