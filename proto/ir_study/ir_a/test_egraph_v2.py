"""IR A on the new e-graph's forms (NOTES.md section 10), small instance: the MLA catalog (C5-C7 x three meshes, naive
and absorbed) as IR-A programs; the four execution forms -- (a) the absorbed attention, (b) a packed projection split
component by component (extension `sumsplit`), (c) derived residents placed by IR A, (d) key-axis partials of a
multi-part score attention; the Mercury analogue on the absorbed form; a resident-choice G' (the phase-1 lowering
defect).  Every plan lowered by ir.lower, executed by common.check, classified by common.catalog.family."""
import pytest

from autokernel.mesh.ir import Mesh
from proto.ir_study.common import catalog as C
from proto.ir_study.common.builders import merge_ivs
from proto.ir_study.common.cases import MESHES, WORLD, case
from proto.ir_study.common.check import check
from proto.ir_study.common.plan import Compute, Move
from proto.ir_study.common.signature import signature
from proto.ir_study.common.test_mla import _packed, _partials
from proto.ir_study.ir_a import programs as P
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import Illegal, Sched, computed, lower, validate
from proto.ir_study.ir_a.test_programs import _problems

MLA = [(c, m) for c in ("C5", "C6", "C7") for m in MESHES]
FLAT = Mesh(MESHES[0])


def _ok(cs, plan):
    r = check(cs, plan)
    assert r.ok, (plan.name, r.error, {k: v[:2] for k, v in r.violations.items()})
    return r


@pytest.mark.parametrize("cn,mesh", MLA)
def test_mla_catalog_families(cn, mesh):
    """every MLA family of common.catalog (naive and [absorb]) as an IR-A program: check ok, its own family, every
    schedule in the phase-1 bounded space with the plan signature's per-op entry"""
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            bad += _problems(cs, P.family_program(cs, mesh, name, **v), name)
    assert not bad


@pytest.mark.parametrize("cn", ["C5", "C7"])
def test_absorbed_attention_latent_never_split(cn):
    """(a) the absorbed attention (two score parts, k = v = the latent, K / V without a head axis) keeps the latent
    axis whole: it is an INNER axis of the attention and IR A's `split` rule refuses it"""
    cs = case(cn)
    g, R, att = cs.g, C.roles(cs), C.absorbed(cs)
    o = g.op_by_name(att)
    kv = [t for t in dict.fromkeys(o.inputs) if R.key in C._view(g, o, t)]
    shared, = [t for t in kv if o.inputs.count(t) > 1]                     # k = v
    assert o.spec["score_parts"] and not any(set(R.heads) & set(C._view(g, o, t)) for t in kv)
    latent = [a for a in C._view(g, o, shared) if a in o.contract_axes and a != R.key]
    assert latent and all(g.axes[a].has("inner") for a in latent)
    for a in latent:
        with pytest.raises(Illegal, match="^split"):
            validate(g, FLAT, att, Sched.of({a: (2,)}))


@pytest.mark.parametrize("cn", ["C5", "C6"])
@pytest.mark.parametrize("mesh", MESHES)
def test_packed_projection_split_by_component(cn, mesh):
    """(b) the packed q_a (+) kv_a projection column-parallel component by component (block d = every component's
    block d), the weight resident or computed: check ok; the schedule needs the extension (outside the phase-1 space);
    the restrict ops that address the sum by offset refuse the split"""
    cs = case(cn)
    g = cs.g
    op, axis, _ = P.packed_projection(cs)
    out = cs.class_of[g.op_by_name(op).outputs[0]]
    sizes = [g.axes[c].size for c in g.axes[axis].sum_of]
    offs = [sum(sizes[:i]) for i in range(len(sizes))]
    for resident in (True, False):
        prog = P.packed(cs, mesh, resident)
        plan = lower(prog)
        _ok(cs, plan)
        s = prog.sched[op]
        assert S.in_space(g, mesh, op, s, sums=True) and not S.in_space(g, mesh, op, s)
        for t in plan.tasks:
            if isinstance(t, Compute) and t.op == op:
                assert t.region.get(axis) == merge_ivs((o + t.dev * n // WORLD, o + (t.dev + 1) * n // WORLD)
                                                       for o, n in zip(offs, sizes))
        assert (out, "all-to-all", frozenset(u for u, _ in mesh)) in signature(cs, plan).moves
    readers = [n for n in computed(cs, {**cs.choice, **prog.choice}) if out in g.op_by_name(n).inputs]
    assert readers
    for n in readers:
        with pytest.raises(Illegal, match="^split"):
            validate(g, FLAT, n, Sched.of({axis: (2,)}))


@pytest.mark.parametrize("cn,name", [("C5", "tpsp"), ("C6", "tpsp|sp"), ("C7", "tp|tp")])
@pytest.mark.parametrize("mesh", MESHES)
def test_derived_residents(cn, name, mesh):
    """(c) the absorbed family with the precomputed weight products (W_UQ W_UK, W_UV W_O) taken as resident parameters:
    IR A places them where read, or (shard) block-sharded over the devices and gathered for the readers; no op
    computes them; check ok; a family plus a rewrite (family None)"""
    cs = case(cn)
    res, prods = cs.g.extraction.residents, P.products(cs)
    for shard in (False, True):
        prog = P.derived(cs, mesh, name, shard)
        placed = {c for c in prods if prog.choice.get(c) == res[c]}
        assert placed
        plan = lower(prog)
        _ok(cs, plan)
        assert C.family(cs, plan) is None
        assert all(res[c] in plan.inputs for c in placed)
        assert not {cs.class_of[x] for t in plan.tasks if isinstance(t, Compute)
                    for x in cs.g.op_by_name(t.op).outputs} & placed
        moved = {t.tensor for t in plan.tasks if isinstance(t, Move)}
        for c in placed:
            assert (len({b for _, b in plan.inputs[res[c]]}) == WORLD and c in moved) if shard else c not in moved


@pytest.mark.parametrize("mesh", MESHES)
def test_key_partials_multipart_score(mesh):
    """(d) key-axis partials of the absorbed (two score parts) attention: C5 ring (folded every step) and pass-Q
    (moved to the query owner, folded there); C7 split-KV over the written latent cache across all devices, or keys
    over one dim x heads over the other (2-D), or keys as a time loop on every device (folded locally)"""
    cs = case("C5")
    att = C.absorbed(cs)
    for name, moved in (("ring[absorb]", False), ("passq[absorb]", True)):
        plan = lower(P.family_program(cs, mesh, name))
        _ok(cs, plan)
        assert _partials(cs, plan, att) == (True, moved), name
    cs = case("C7")
    att = C.absorbed(cs)
    progs = [(P.splitkv(cs, mesh), True), (P.splitkv(cs, mesh, loop=True), False)]
    progs += [(P.splitkv(cs, mesh, head_dim=u), True) for u, _ in mesh if len(mesh) == 2]
    for prog, moved in progs:
        plan = lower(prog)
        _ok(cs, plan)
        assert _partials(cs, plan, att) == (True, moved), prog.name


@pytest.mark.parametrize("cn", ["C5", "C6", "C7"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_analogue_absorbed(cn, mesh):
    """the head x context hybrid on the absorbed form (G' via catalog.through): heads over the head level (the
    latent K / V not split by it), key halves with partial passing, a shifted loop over the token axis (C7: the
    decode batch).  check ok, no family, schedules in the phase-1 space; C5 / C6: the signature of common.catalog's
    reading of it"""
    cs = case(cn)
    choice = C.through(cs, C.absorbed(cs))
    prog = P.family_program(cs, mesh, C.MERCURY_HYBRID, choice=choice)
    assert not _problems(cs, prog, None)
    sig = signature(cs, lower(prog))
    assert "partial-rotation" in {k for _, k, _ in sig.moves}
    R = C.roles(cs, choice)
    assert any(op == R.attention and any(a == R.seq and sh for a, sh in loops) for op, _, loops in sig.ops)
    if cn != "C7":
        assert sig.key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID, choice=choice)).key


@pytest.mark.parametrize("mesh", MESHES)
def test_resident_choice_lowering(mesh):
    """the phase-1 defect (computed() called op_by_name on a resident): C3 sp / tpsp under G' through the packed
    gate / up projection with its packed weight taken as the resident parameter -- IR A places it where read,
    no op computes it, check ok"""
    cs = case("C3")
    op, cls = _packed(cs)
    w = cs.g.extraction.residents[cls]
    for name in ("sp", "tpsp"):
        plan = lower(P.family_program(cs, mesh, name, choice={**C.through(cs, op), cls: w}))
        _ok(cs, plan)
        made = {cs.class_of[x] for t in plan.tasks if isinstance(t, Compute) for x in cs.g.op_by_name(t.op).outputs}
        assert w in plan.inputs and cls not in made and any(isinstance(t, Compute) and t.op == op for t in plan.tasks)


def test_sumsplit_count_matches_enumeration():
    """the extension in the space generator: for the C5 op with the fewest splittable axes among those with a
    splittable direct sum, the closed-form count (every component divisible) equals the enumeration, the signature
    classes equal the projections, and every schedule is legal"""
    cs, mesh = case("C5"), MESHES[0]
    g = cs.g
    ops = [n for n in computed(cs, cs.choice) if len(S.split_axes(g, n, True)) > len(S.split_axes(g, n))]
    op = min(ops, key=lambda n: len(S.split_axes(g, n, True)))
    n, proj = 0, set()
    for s in S.schedules(g, mesh, op, sums=True):
        validate(g, FLAT, op, s)
        n += 1
        proj.add(S.op_signature(mesh, s))
    assert n == S.count(g, mesh, op, sums=True) > S.count(g, mesh, op)
    assert proj == set(S.signature_classes(g, mesh, op, sums=True))
