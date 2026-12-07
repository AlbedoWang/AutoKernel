"""IR E against the new e-graph (phase 3, NOTES.md section 11), on the small instance: the MLA families of C5 / C6 / C7
(naive and absorbed, products included) as IR-E programs, lowered, passing check and classified as their family; the
Mercury hybrid on the absorbed form equal to the catalog's control; the four execution forms the new rewrites need --
(a) the absorbed attention, (b) a packed projection split component by component (rule S), (c) derived residents,
(d) key-axis partials of a multi-part score attention -- lowered and checked; every op node the programs use in the
generated space (the packed split only with rule S); rule S's count equal to its enumeration; resident-choice G'
lowered (the task-0 fix)."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.builders import block, merge_ivs
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.common.test_mla import _packed, _partials
from proto.ir_study.ir_e import programs as P
from proto.ir_study.ir_e import rules as RU
from proto.ir_study.ir_e.test_rules import NBITS, outside_the_space
from proto.ir_study.ir_e.tile import lower

MLA = [(c, m) for c in ("C5", "C6", "C7") for m in MESHES]
BASE = {"C5": "tpsp" + C.ABSORB, "C6": "tpsp" + C.ABSORB + "|tpsp", "C7": "tp" + C.ABSORB + "|tp"}


def _run(cs, term):
    plan = lower(term)
    return plan, check(cs, plan), C.family(cs, plan)


def _absorbed(cs):
    return C.through(cs, C.absorbed(cs))


@pytest.mark.parametrize("cn,mesh", MLA)
def test_mla_families_as_programs(cn, mesh):
    """every MLA family (naive, absorbed, C6 / C7 products) as an IR-E program: check ok, its own family"""
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            _, r, f = _run(cs, P.family_term(cs, mesh, name, **v))
            if not r.ok or f != name:
                bad.append((name, f, r.error, {k: x[:2] for k, x in r.violations.items()}))
    assert not bad


@pytest.mark.parametrize("cn,mesh", [(c, m) for c in ("C5", "C6") for m in MESHES])
def test_mercury_on_the_absorbed_form(cn, mesh):
    """the head x context hybrid (Mercury) on the absorbed attention (G' = catalog.through) and on the naive one: check
    ok, no family, the signature of the catalog's control plan under the same G'"""
    cs = case(cn)
    for choice in (_absorbed(cs), None):
        plan, r, f = _run(cs, P.family_term(cs, mesh, C.MERCURY_HYBRID, choice=choice))
        assert r.ok and f is None
        assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID, choice=choice)).key


@pytest.mark.parametrize("cn", ["C5", "C7"])
def test_form_a_latent_never_split_inside_the_attention(cn):
    """(a): the absorbed attention reads its keys and values from one class without a head axis; the axes its K / V
    inputs carry besides the key and token axes (the latent, the rope part) are inner, so no op node of the space
    splits them"""
    cs = case(cn)
    g, R = cs.g, C.roles(cs, _absorbed(cs))
    att = g.op_by_name(R.attention)
    kv = [x for x in dict.fromkeys(att.inputs) if R.key in C._view(g, att, x)]
    assert any(att.inputs.count(x) > 1 for x in kv)                     # k = v: one class read at two slots
    carried = {a for x in kv for a in C._view(g, att, x)} - {R.key, R.seq}
    assert carried and not any(set(R.heads) & set(C._view(g, att, x)) for x in kv)
    assert not carried & set(RU.candidates(g, att))


@pytest.mark.parametrize("cn,mesh", [(c, m) for c in ("C5", "C7") for m in MESHES])
def test_form_b_packed_projection_split_by_component(cn, mesh):
    """(b): the packed q_a (+) kv_a (+) k_pe projection split over its direct-sum axis on all atoms, every device
    holding 1/8 of each component of the packed resident weight (proportional blocks); check ok; the packed op node is
    outside the generated space and inside it with rule S"""
    cs = case(cn)
    g = cs.g
    term = P.packed_term(cs, mesh, BASE[cn])
    plan, r, f = _run(cs, term)
    assert r.ok and f is None
    op, axis = P.packed_einsum(cs)
    w = g.extraction.residents[next(x for x in g.op_by_name(op).inputs if x in g.extraction.residents)]
    comps = g.axes[axis].sum_of
    for d, box in plan.inputs[w]:
        offs = [sum(g.axes[c].size for c in comps[:i]) for i in range(len(comps))]
        want = merge_ivs((o + lo, o + hi) for o, c in zip(offs, comps) for lo, hi in block(d, 8, g.axes[c].size))
        assert box.get(axis) == want
    assert outside_the_space(cs, [term]) == [(term.name, op, n.arg[1]) for n in term.nodes()
                                              if n.kind == "op" and n.arg[0] == op]
    assert not outside_the_space(cs, [term], rule_s=True)


@pytest.mark.parametrize("cn,mesh", [(c, m) for c in ("C5", "C7") for m in MESHES])
def test_form_c_derived_residents(cn, mesh):
    """(c): every weight product of the e-graph (W_UQ W_UK, W_UV W_O) taken as its resident parameter, placed where its
    reader's op node uses it (head blocks under TP); check ok; no Compute makes a product"""
    cs = case(cn)
    plan, r, f = _run(cs, P.resident_product_term(cs, mesh, BASE[cn]))
    assert r.ok and f is None
    made = {cs.class_of[y] for t in plan.tasks if hasattr(t, "op") for y in cs.g.op_by_name(t.op).outputs}
    prods = P.products(cs)
    assert len(prods) == 2 and all(cs.g.extraction.residents[p] in plan.inputs for p in prods) and not made & set(prods)


FORM_D = [("C5", "ring" + C.ABSORB, False), ("C5", "passq", True), ("C5", C.MERCURY_HYBRID, True),
          ("C7", "splitkv", True), ("C7", C.MERCURY_HYBRID, True)]


@pytest.mark.parametrize("cn,name,moved", FORM_D)
@pytest.mark.parametrize("mesh", MESHES)
def test_form_d_key_partials_of_the_multipart_attention(cn, name, moved, mesh):
    """(d): the absorbed attention (two score parts) split over its key axis -- ring over the latent (partials folded
    on the device), pass-Q (moved to the query block's owner), Mercury (passed to the partner), split-KV on the decode
    step and Mercury's batch-chunk analogue there -- its partials folded by the online-softmax contract; check ok"""
    cs = case(cn)
    th = _absorbed(cs)
    if name == "splitkv":
        term = P.splitkv_term(cs, mesh, BASE[cn])
    elif C.ABSORB in name:
        term = P.family_term(cs, mesh, name)
    else:
        term = P.family_term(cs, mesh, name, choice=th)
    plan, r, _ = _run(cs, term)
    att = C.absorbed(cs)
    assert cs.g.op_by_name(att).spec["score_parts"] and r.ok and _partials(cs, plan, att) == (True, moved)


@pytest.mark.parametrize("cn,mesh", MLA)
def test_mla_programs_are_in_the_space(cn, mesh):
    """every op node, collect node and weight placement of the MLA family programs and of the (c) / (d) programs is
    generated by the rules"""
    cs = case(cn)
    th = _absorbed(cs)
    terms = [P.family_term(cs, mesh, name, **v) for name, vs in C.families(cs, mesh).items() for v in vs]
    terms += [P.family_term(cs, mesh, C.MERCURY_HYBRID, choice=th), P.resident_product_term(cs, mesh, BASE[cn])]
    passq = "passq|sp" if cn == "C6" else "passq"
    terms += [P.splitkv_term(cs, mesh, BASE[cn])] if cn == "C7" else [P.family_term(cs, mesh, passq, choice=th)]
    assert not outside_the_space(cs, terms)


def test_rule_s_count_equals_enumeration():
    """rule S on the packed projection of C5 (one level, no local part): the semi-closed count equals the explicit
    enumeration, every tiling canonical and in the grammar with rule S; the counted space strictly grows"""
    cs = case("C5")
    g = cs.g
    op = g.op_by_name(P.packed_einsum(cs)[0])
    kw = dict(levels=1, locals_=())
    listed = list(RU.tilings(g, op, NBITS, **kw, rule_s=True))
    assert len(listed) == len(set(listed)) == RU.count_tilings(g, op, NBITS, **kw, rule_s=True)
    assert all(RU.canonical(T) == T and RU.in_space(g, op, T, NBITS, rule_s=True) for T in listed)
    assert RU.count_tilings(g, op, NBITS, **kw, rule_s=True) > RU.count_tilings(g, op, NBITS, **kw)


@pytest.mark.parametrize("cn,name", [("C3", "sp"), ("C3", "tpsp"), ("C7", "tp|tp"), ("C7", "dpattn|dp")])
@pytest.mark.parametrize("mesh", MESHES)
def test_resident_choice_is_lowered(cn, name, mesh):
    """task 0, the cases of common/test_mla.py's resident tests: G' through test_mla._packed's einsum (one the
    specification does not compute, reading a class with a resident parameter) with that class taken as its resident
    parameter: the term holds the resident as a leaf of its class, the lowering places the parameter (Plan.inputs
    names it), no op computes the class; check ok"""
    cs = case(cn)
    op, cls = _packed(cs)
    w = cs.g.extraction.residents[cls]
    plan, r, _ = _run(cs, P.family_term(cs, mesh, name, choice={**C.through(cs, op), cls: w}))
    computes = [t.op for t in plan.tasks if hasattr(t, "op")]
    assert r.ok and w in plan.inputs and cls not in plan.inputs and op in computes
    assert not any(cs.class_of[x] == cls for n in computes for x in cs.g.op_by_name(n).outputs)
