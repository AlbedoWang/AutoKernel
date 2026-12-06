"""IR-B on the small instance (README section 4 item 3): every catalog family of C2 / C3 / C4 x the three meshes written
as an IR-B program whose every op map lies in the generated space, lowered, passing check, classified as its family;
the Mercury hybrid (same signature as the catalog's own Mercury plan) and the uncatalogued compositions; the space
formula against the enumeration; the signature entry a frame fixes against the lowered plan's signature; the rules
that reject programs."""
import random

import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_b import space as S
from proto.ir_study.ir_b.ir import MESH, TIME, AxisMap, Digit, OpMap
from proto.ir_study.ir_b.lower import Illegal, lower
from proto.ir_study.ir_b.witness import program, uncatalogued

GRID = [(c, m) for c in ("C2", "C3", "C4") for m in MESHES]
KNOBS = [("C2", "ring", dict(zigzag=True)), ("C2", "ring", dict(carried=True)), ("C2", "passq", dict(zigzag=True)),
         ("C2", "agkv", dict(zigzag=True)), ("C2", "fsdp+ring", dict(zigzag=True)), ("C2", "asynctp", dict(chunks=4)),
         ("C2", "domino", dict(chunks=4)), ("C3", "asynctp", dict(chunks=4)), ("C3", "domino", dict(chunks=4)),
         ("C4", "ring|tpsp", dict(zigzag=True)), ("C4", "asynctp|asynctp", dict(chunks=4)),
         ("C4", "domino-layer", dict(chunks=4))]


def _run(cs, mesh, name, **knobs):
    """-> (plan, problems): lowered, checked, op maps in the generated space"""
    prog = program(cs, mesh, name, **knobs)
    plan = lower(cs, prog)
    r = check(cs, plan)
    out = [] if r.ok else [(name, knobs, r.error, {k: v[:2] for k, v in r.violations.items()})]
    out += [(name, op, "not in the space") for op, m in prog.ops.items() if not S.admissible(cs.g, op, mesh, m)]
    return plan, out


@pytest.mark.parametrize("cn,mesh", GRID)
def test_catalog_families(cn, mesh):
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            plan, problems = _run(cs, mesh, name, **v)
            bad += problems + ([(name, v, C.family(cs, plan))] if C.family(cs, plan) != name else [])
    assert not bad


@pytest.mark.parametrize("cn,name,knobs", KNOBS)
@pytest.mark.parametrize("mesh", MESHES)
def test_knobs_keep_the_family(cn, name, knobs, mesh):
    cs = case(cn)
    plan, problems = _run(cs, mesh, name, **knobs)
    assert not problems and C.family(cs, plan) == name
    sig = signature(cs, plan)
    if knobs.get("carried"):                    # one launch carries the ring state across its steps
        assert any(contraction and multi for _, contraction, _, multi in sig.kernels)


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid(cn, mesh):
    cs = case(cn)
    plan, problems = _run(cs, mesh, C.MERCURY_HYBRID)
    assert not problems and C.family(cs, plan) is None
    assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID)).key


@pytest.mark.parametrize("cn,mesh", GRID)
def test_uncatalogued_compositions(cn, mesh):
    cs = case(cn)
    bad = []
    for name in uncatalogued(cs, mesh):
        plan, problems = _run(cs, mesh, name)
        bad += problems + ([(name, C.family(cs, plan))] if C.family(cs, plan) is not None else [])
    assert not bad


@pytest.mark.parametrize("mesh", MESHES)
def test_completion_count_is_the_enumeration(mesh):
    g = case("C3").g
    for op in ("elementwise29", "rowwise31", "elementwise43"):         # ops with at most two splittable axes
        for fr in S.frames(g, op, mesh):
            assert S.completion_count(g, op, mesh, fr) == sum(1 for _ in S.completions(g, op, mesh, fr))


@pytest.mark.parametrize("mesh", MESHES)
def test_frame_projection_is_the_signature_entry(mesh):
    """random frames of three ops of C2 (others as in agkv): the lowered plan passes check; the op's signature entry
    is the frame's projection -- exactly for the non-causal ops; for the causal attention the signature's mask
    normalization may bind more axes and change shifts (NOTES.md section 4), so there: the same loop axes and the
    projected bindings contained"""
    cs = case("C2")
    rng = random.Random(0)
    bad = []
    for op in ("attention26", "einsum27", "elementwise0"):
        causal = bool(cs.g.op_by_name(op).spec.get("causal"))
        for fr in rng.sample(list(S.frames(cs.g, op, mesh)), 12):
            prog = program(cs, mesh, "agkv")
            prog.ops[op] = next(S.completions(cs.g, op, mesh, fr))
            plan = lower(cs, prog)
            r = check(cs, plan)
            entry = {o: (b, lp) for o, b, lp in signature(cs, plan).ops}[op]
            proj = S.projection(cs.g, op, mesh, fr)
            same = entry == proj if not causal else (
                {a for a, _ in entry[1]} == {a for a, _ in proj[1]}
                and all(x <= y for (_, x), (_, y) in zip(proj[0], entry[0])))
            if not r.ok or not same:
                bad.append((op, fr, r.violations, entry))
    assert not bad


def _illegal_programs():
    cs = case("C2")
    mesh = MESHES[1]
    R = C.roles(cs)
    out = []
    p = program(cs, mesh, "tpsp")                       # a mesh digit taken by two axes
    a = p.ops[R.attention]
    p.ops[R.attention] = OpMap(a.axes + (("s", a.axes[0][1]),), a.mesh_digits)
    out.append(("mesh digit placed twice", p))
    p = program(cs, mesh, "tpsp")                       # contributions of a split contraction computed twice
    o = next(op for op in R.attn if C._gemm_kind(R, cs.g, op, cs.params) == "row")
    p.ops[o] = OpMap(((R.heads[0], AxisMap((Digit(2, (MESH, "a", 0)),))),), p.ops[o].mesh_digits)
    out.append(("split contraction replicated", p))
    p = program(cs, mesh, "domino")                     # a shared loop over the keys: queries read before made
    p.ops[R.attention] = OpMap(tuple(sorted((a, am) for a, am in p.ops[R.attention].axes if a != R.seq))
                               + ((R.key, AxisMap((Digit(2, (TIME, 1)),))),), p.ops[R.attention].mesh_digits)
    out.append(("dependence against the schedule", p))
    p = program(cs, mesh, "tpsp")                       # carry over contributions made at one time on 8 devices
    p.ops[o] = OpMap(p.ops[o].axes, p.ops[o].mesh_digits, merge="carry")
    out.append(("carry without a time order", p))
    return cs, out


def test_rules_reject_programs():
    cs, progs = _illegal_programs()
    for why, p in progs:
        with pytest.raises(Illegal):
            lower(cs, p)
