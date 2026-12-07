"""IR D and the e-graph v2 rewrites (NOTES.md section 11), on the small instance: the MLA catalog families of C5-C7
(naive and absorbed) written as IR-D programs, the four execution forms the new rewrites need -- (a) the absorbed
attention, (b) packed projections, (c) derived residents, (d) key-axis partials of a multi-part score attention -- the
Mercury analogue on the absorbed form, and random programs of the generated space on the MLA cases under the absorbed
G'.  Every plan is lowered and checked by common.check; "family + rewrite" plans are compared with the catalog
generator's plan under the same G'."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.plan import Merge, Move
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_d.catalog_programs import DECODE_COMPOSITIONS, program
from proto.ir_study.ir_d.ir import Factor, Split, mesh_factors
from proto.ir_study.ir_d.lower import LoweringError, lower
from proto.ir_study.ir_d.test_space import _random_program

GRID = [(c, m) for c in ("C5", "C6", "C7") for m in MESHES]


def _run(cs, mesh, name, choice=None):
    plan = lower(cs, program(cs, mesh, name, choice=choice))
    return plan, check(cs, plan)


def _not_their_family(cs, mesh, names):
    out = []
    for name in names:
        plan, r = _run(cs, mesh, name)
        f = C.family(cs, plan)
        if not (r.ok and f == name):
            out.append((name, f, r.error, {k: v[:2] for k, v in r.violations.items()}))
    return out


def _same_as_catalog(cs, mesh, name, choice, plan):
    """the plan's signature is the one of the catalog generator's plan of `name` under the same G'"""
    return signature(cs, plan).key == signature(cs, C.generate(cs, mesh, name, choice=choice)).key


def _all(mesh):
    return Split(tuple(Factor(2, f) for f in mesh_factors(mesh)))


@pytest.mark.parametrize("cn,mesh", GRID)
def test_mla_naive_families(cn, mesh):
    cs = case(cn)
    assert not _not_their_family(cs, mesh, [n for n in C.families(cs, mesh) if C.ABSORB not in n])


@pytest.mark.parametrize("cn,mesh", GRID)
def test_form_a_absorbed_families(cn, mesh):
    """(a) the absorbed attention (two score parts, k = v = the latent, K / V without a head axis): a head split of the
    attention leaves K / V replicated along its factors (typing rule), the latent is an inner axis of the attention (T1:
    never split) -- tpsp / agkv / ring[absorb] on the prefill, tp / dpattn[absorb] on the decode step"""
    cs = case(cn)
    names = [n for n in C.families(cs, mesh) if C.ABSORB in n]
    assert names and not _not_their_family(cs, mesh, names)


def _packed_product(cs):
    """(sibling-packed einsum, its packed weight class, its direct-sum output axis): the einsum whose output carries a
    direct sum and which reads a class that has a resident parameter"""
    g, res = cs.g, cs.g.extraction.residents
    (op, w, axis), = [(n, t, a) for n in cs.ops for o in [g.op_by_name(n)] if o.kind == "einsum"
                      for a in o.iter_axes if g.axes[a].sum_of and a not in o.contract_axes
                      for t in o.inputs if t in res]
    return op, w, axis


@pytest.mark.parametrize("mesh", MESHES)
def test_form_b_packed_projection(mesh):
    """(b) as is: G' through the packed projection, its packed weight taken as its resident.  C5 (MLA's q_a (+) kv_a,
    no axis shared outside the sum): the packed einsum sequence-sharded; C3 (Llama's gate (+) up, the inner axis shared
    outside the sum): tensor parallel over the shared axis.  Each is the catalog generator's plan under that G'"""
    for cn, name in (("C5", "agkv"), ("C3", "tpsp")):
        cs = case(cn)
        op, w, _ = _packed_product(cs)
        choice = {**C.through(cs, op), w: cs.g.extraction.residents[w]}
        plan, r = _run(cs, mesh, name, choice)
        computes = {t.op for t in plan.tasks if hasattr(t, "op")}
        assert r.ok and op in computes and cs.g.extraction.residents[w] in plan.inputs
        assert _same_as_catalog(cs, mesh, name, choice, plan)


def test_form_b_column_split_is_forbidden():
    """(b) not as is: a split of the packed (direct-sum) output axis -- q_a (+) kv_a column-parallel -- is rejected by
    T1: the axis is inner (storage concatenates the components, members address it by offset)"""
    cs, mesh = case("C5"), MESHES[0]
    op, w, axis = _packed_product(cs)
    prog = program(cs, mesh, "agkv", choice={**C.through(cs, op), w: cs.g.extraction.residents[w]})
    prog.types[op] = {axis: _all(mesh)}
    with pytest.raises(LoweringError, match=f"T1 {axis} is inner"):
        lower(cs, prog)


def _with_products(cs):
    """(G', product classes): G' through the absorbed attention with every precomputed weight product (a resident class
    all of whose producers contract: W_UQ W_UK, W_UV W_O) taken as its resident and read by the alternative of a class
    that G' computes"""
    g = cs.g
    choice = C.through(cs, C.absorbed(cs))
    made = {cs.class_of[t] for n in C._computed(cs, choice) for t in g.op_by_name(n).outputs}
    products = set()
    for p, w in g.extraction.residents.items():
        if p in cs.alternatives and all(g.op_by_name(n).contract_axes for n in cs.alternatives[p]):
            for n in cs.ops:
                c = cs.class_of[g.op_by_name(n).outputs[0]]
                if p in g.op_by_name(n).inputs and c in made:
                    choice.update({p: w, c: n})
                    products.add(p)
    return choice, products


@pytest.mark.parametrize("mesh", MESHES)
def test_form_c_derived_residents(mesh):
    """(c) the precomputed weight products as residents.  Placed where read: C5 tpsp and C7 tp|tp (the products split
    over heads), each the catalog generator's plan under that G'.  Placed by an IR-D resident type: C5 agkv with every
    product block-sharded over its head axis on all factors, all-gathered for the attention block's head-whole ops"""
    for cn, name in (("C5", "tpsp"), ("C7", "tp|tp")):
        cs = case(cn)
        choice, products = _with_products(cs)
        plan, r = _run(cs, mesh, name, choice)
        computes = {cs.class_of[o] for t in plan.tasks if hasattr(t, "op") for o in cs.g.op_by_name(t.op).outputs}
        assert len(products) == 2 and not products & computes
        assert r.ok and {cs.g.extraction.residents[p] for p in products} <= set(plan.inputs)
        assert _same_as_catalog(cs, mesh, name, choice, plan)
    cs = case("C5")
    choice, products = _with_products(cs)
    heads, = C.roles(cs, choice).heads
    prog = program(cs, mesh, "agkv", choice=choice)
    prog.resident.update({cs.g.extraction.residents[p]: {heads: _all(mesh)} for p in products})
    plan = lower(cs, prog)
    assert check(cs, plan).ok
    assert products <= {t.tensor for t in plan.tasks if isinstance(t, Move)}


def _partials(cs, plan, att):
    """(merged, moved): the plan folds partials of att's outputs in a Merge / moves such partials between devices"""
    made = {cs.class_of[t] for t in cs.g.op_by_name(att).outputs}
    return (any(isinstance(t, Merge) and t.tensor in made for t in plan.tasks),
            any(isinstance(t, Move) and t.coverage is not None and t.tensor in made for t in plan.tasks))


@pytest.mark.parametrize("mesh", MESHES)
def test_form_d_key_partials(mesh):
    """(d) key-axis partials of the absorbed attention (two score parts, folded by the online-softmax contract); ring
    over the latent: ring[absorb] in (a).  C5 pass-Q: Q rotates, each partial drained to its query block's owner and
    folded there, the catalog's pass-Q plan under that G'.  C7 split-KV over all factors, and its hybrid with heads on
    the two major factors and keys on the minor one: partials moved to and folded by their readers; no family"""
    cs = case("C5")
    choice = C.through(cs, C.absorbed(cs))
    plan, r = _run(cs, mesh, "passq", choice)
    assert r.ok and _partials(cs, plan, C.absorbed(cs)) == (True, True)
    assert _same_as_catalog(cs, mesh, "passq", choice, plan)
    cs = case("C7")
    for name in DECODE_COMPOSITIONS:
        a, m = name.split("|")
        plan, r = _run(cs, mesh, f"{a}{C.ABSORB}|{m}")
        assert r.ok and C.family(cs, plan) is None and _partials(cs, plan, C.absorbed(cs)) == (True, True)


@pytest.mark.parametrize("cn", ["C5", "C6"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_analogue_on_the_absorbed_form(cn, mesh):
    """the Mercury hybrid with G' through the absorbed attention (NOTES_catalog.md 8.3): head blocks over the queries,
    K / V (the latent, no head axis) replicated in a head group, the key halves on the pair factor with shifted query
    chunks and partial passing; checked, no family, the catalog generator's plan under that G'"""
    cs = case(cn)
    choice = C.through(cs, C.absorbed(cs))
    plan, r = _run(cs, mesh, C.MERCURY_HYBRID, choice)
    assert r.ok and C.family(cs, plan) is None
    assert _same_as_catalog(cs, mesh, C.MERCURY_HYBRID, choice, plan)


@pytest.mark.parametrize("cn", ["C5", "C7"])
@pytest.mark.parametrize("mesh", MESHES)
def test_random_programs_under_the_absorbed_choice(cn, mesh):
    """programs drawn from the generated space (every op G' computes a random type, one level) under G' through the
    absorbed attention lower and check"""
    cs = case(cn)
    choice = C.through(cs, C.absorbed(cs))
    bad = []
    for seed in range(3):
        r = check(cs, lower(cs, _random_program(cs, mesh, seed, 1, choice)))
        if not r.ok:
            bad.append((seed, r.error, {k: v[:2] for k, v in r.violations.items()}))
    assert not bad
