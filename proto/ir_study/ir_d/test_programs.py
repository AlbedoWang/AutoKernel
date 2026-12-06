"""IR-D programs on the small instance (README section 4 item 3): every catalog family of C2 / C3 / C4 x the three meshes
written as an IR-D program, lowered, passing common.check and classified as its family by common.catalog.family; the
catalog's knobs; the Mercury hybrid; three compositions outside the catalog; the fence; patterns the typing rules
forbid."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_d.catalog_programs import program
from proto.ir_study.ir_d.ir import Factor, Loop, Split
from proto.ir_study.ir_d.lower import LoweringError, lower

GRID = [(c, m) for c in ("C2", "C3", "C4") for m in MESHES]
KNOBS = [("C2", "ring", dict(zigzag=True)), ("C2", "ring", dict(carried=True)), ("C2", "passq", dict(zigzag=True)),
         ("C2", "agkv", dict(zigzag=True)), ("C2", "fsdp+ring", dict(zigzag=True)), ("C2", "asynctp", dict(chunks=4)),
         ("C2", "domino", dict(chunks=4)), ("C3", "asynctp", dict(chunks=4)), ("C3", "domino", dict(chunks=4)),
         ("C4", "ring|tpsp", dict(zigzag=True)), ("C4", "asynctp|asynctp", dict(chunks=4)),
         ("C4", "domino-layer", dict(chunks=4))]


def _failures(cs, mesh, name, family, **knobs):
    plan = lower(cs, program(cs, mesh, name, **knobs))
    r = check(cs, plan)
    f = C.family(cs, plan)
    return [] if r.ok and f == family else [(name, knobs, f, r.error, {k: v[:2] for k, v in r.violations.items()})]


@pytest.mark.parametrize("cn,mesh", GRID)
def test_catalog_families(cn, mesh):
    cs = case(cn)
    bad = [x for name, variants in C.families(cs, mesh).items() for v in variants
           for x in _failures(cs, mesh, name, name, **v)]
    assert not bad


@pytest.mark.parametrize("cn,name,knobs", KNOBS)
@pytest.mark.parametrize("mesh", MESHES)
def test_knobs(cn, name, knobs, mesh):
    cs = case(cn)
    assert not _failures(cs, mesh, name, name, **knobs)
    sig = signature(cs, lower(cs, program(cs, mesh, name, **knobs)))
    if knobs.get("zigzag"):
        assert sig.perms
    if knobs.get("carried"):                # the ring's state carried across its steps in one kernel
        assert any(contraction and multi for _, contraction, _, multi in sig.kernels)


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid(cn, mesh):
    """the positive control: representable (two phase levels on 2x4, the key factor a part of a mesh dim), checked,
    no family; on C2 its signature is the one of the catalog's own Mercury plan"""
    cs = case(cn)
    plan = lower(cs, program(cs, mesh, C.MERCURY_HYBRID))
    assert check(cs, plan).ok and C.family(cs, plan) is None
    if cn == "C2":
        assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID)).key


COMPOSED = [(c, m, x) for c in ("C2", "C4") for m in MESHES[:1] for x in ("flat-usp",)] + \
           [(c, m, x) for c in ("C3", "C4") for m in MESHES for x in ("tp-mlp-loop", "fsdp-stream-mlp")]


@pytest.mark.parametrize("cn,mesh,name", COMPOSED)
def test_compositions_outside_the_catalog(cn, mesh, name):
    cs = case(cn)
    plan = lower(cs, program(cs, mesh, name))
    assert check(cs, plan).ok and C.family(cs, plan) is None
    sig = signature(cs, plan)
    loops = [s for s in sig.shared if sum(m.startswith("op:") for m in s) > 1 or any(m.startswith("mv:") for m in s)]
    assert loops                            # each composes a loop shared with its transfers or across ops


@pytest.mark.parametrize("mesh", MESHES)
def test_fence(mesh):
    """the products of the catalog fence the MLP block; without the fence the MLP's loop starts while the attention's
    still runs: ring|domino becomes a new pattern, domino|domino the one-loop domino-layer"""
    cs = case("C4")
    for name, without in (("ring|domino", None), ("domino|domino", "domino-layer")):
        prog = program(cs, mesh, name)
        assert prog.fences
        prog.fences = frozenset()
        plan = lower(cs, prog)
        assert check(cs, plan).ok and C.family(cs, plan) == without


# ----------------------------------------------------------------------------------------------- what D forbids
def _attention_program(cs, mesh, typ, loops=()):
    R = C.roles(cs)
    prog = program(cs, mesh, "agkv")
    prog.types[R.attention] = typ
    prog.loops = tuple(loops)
    return prog, R


def test_forbidden_diagonal():
    """T2: one mesh factor binding two axes of an op (device r computes block (r, r) only) -- a quasi-affine map B
    expresses, which D writes as a phase skew instead (the ring)"""
    cs, mesh = case("C2"), MESHES[0]
    R = C.roles(cs)
    prog, _ = _attention_program(cs, mesh, {R.seq: Split((Factor(8, "u"),)), R.key: Split((Factor(8, "u"),))})
    with pytest.raises(LoweringError, match="T2"):
        lower(cs, prog)


def test_forbidden_sum_skew():
    """T5: a skew is the composite coordinate of a set of factors, never a sum of two coordinates (Cannon's
    (i + j + t) mod n): on a 2x4 mesh the closest attempt -- one size-2 phase skewed by a and b -- has 8 coordinates"""
    cs, mesh = case("C2"), MESHES[1]
    R = C.roles(cs)
    prog, _ = _attention_program(cs, mesh, {R.seq: Split((Factor(2, "a"), Factor(4, "b"))),
                                            R.heads[0]: Split((Factor(2, "t", ("a", "b")),))}, [Loop((("t", 2),),
                                                                                                    (R.attention,))])
    with pytest.raises(LoweringError, match="T5"):
        lower(cs, prog)


def test_forbidden_member_without_phase_and_non_convex_loop():
    """T4: a loop member must iterate the loop's phase; L1: a loop's members are convex (no op outside leaves and
    re-enters it)"""
    cs, mesh = case("C3"), MESHES[0]
    prog = program(cs, mesh, "asynctp")
    lp = prog.loops[0]
    prog.loops = (Loop(lp.phases, lp.members + (prog.loops[1].members[0],)),) + prog.loops[2:]
    with pytest.raises(LoweringError, match="T4|L1"):
        lower(cs, prog)
