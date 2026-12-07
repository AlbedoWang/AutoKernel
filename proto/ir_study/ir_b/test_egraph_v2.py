"""IR-B against the e-graph v2 rewrites (BRIEF_phase3.md; NOTES.md section 10), small instance.  The four execution
forms the rewrites need, each written as IR-B programs, lowered and checked: (a) the absorbed MLA attention, (b) packed
projections, (c) derived residents, (d) key-axis partials of a multi-part score attention; the MLA catalog on C5-C7 x
the three meshes (absorbed families included) and the Mercury analogue on the absorbed form (catalog.through)."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case, leaves
from proto.ir_study.common.check import check
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_b import space as S
from proto.ir_study.ir_b.ir import MESH, AxisMap, Digit, OpMap
from proto.ir_study.ir_b.lower import Illegal, lower
from proto.ir_study.ir_b.test_ir_b import _run
from proto.ir_study.ir_b.witness import packed, precomputed, program

MLA = ("C5", "C6", "C7")
GRID = [(c, m) for c in MLA for m in MESHES]


def _absorbed_g(cs):
    return C.through(cs, C.absorbed(cs))


def _split_all(mesh, axis):
    """an OpMap splitting `axis` over every mesh dim in rank order"""
    return OpMap(((axis, AxisMap(tuple(Digit(n, (MESH, u, 0)) for u, n in mesh))),), tuple((n,) for _, n in mesh))


@pytest.mark.parametrize("cn,mesh", GRID)
def test_mla_catalog_families(cn, mesh):
    """every MLA family (naive and [absorb]) written as an IR-B program in the generated space, lowered, passing check,
    classified as its family"""
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            plan, problems = _run(cs, mesh, name, **v)
            bad += problems + ([(name, v, C.family(cs, plan))] if C.family(cs, plan) != name else [])
    assert not bad


@pytest.mark.parametrize("cn", ["C5", "C6"])
@pytest.mark.parametrize("name", [C.MERCURY_HYBRID, C.MERCURY_HYBRID + C.ABSORB])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_on_mla(cn, name, mesh):
    """the head x context hybrid on the naive form and with G' through the absorbed attention: same signature as the
    catalog generator's Mercury plan under that G', no family"""
    cs = case(cn)
    plan, problems = _run(cs, mesh, name)
    ref = C.generate(cs, mesh, C.MERCURY_HYBRID, choice=_absorbed_g(cs) if C.ABSORB in name else None)
    assert not problems and C.family(cs, plan) is None
    assert signature(cs, plan).key == signature(cs, ref).key


ABSORBED = [("C5", "tpsp[absorb]"), ("C5", "agkv[absorb]"), ("C5", "ring[absorb]"), ("C5", "mercury[absorb]"),
            ("C7", "tp[absorb]|tp"), ("C7", "dpattn[absorb]|tp"), ("C7", "splitkv[absorb]")]


@pytest.mark.parametrize("mesh", MESHES)
def test_absorbed_attention_keeps_the_latent_whole(mesh):
    """(a) the absorbed attention (two score parts, k = v = the latent, K / V without a head axis): in every plan
    above, each of its Computes splits only its splittable axes (queries, keys, heads), never the latent; a program
    splitting the latent inside the attention is rejected (the e-graph names it INNER: ir.mesh_problems)"""
    bad = []
    for cn, name in ABSORBED:
        cs = case(cn)
        att = C.absorbed(cs)
        o = cs.g.op_by_name(att)
        R = C.roles(cs, _absorbed_g(cs))
        kv = [t for t in dict.fromkeys(o.inputs) if R.key in C._view(cs.g, o, t)]
        assert o.spec.get("score_parts") and any(o.inputs.count(t) == 2 for t in kv)      # k = v: read twice
        assert not any(set(R.heads) & set(C._view(cs.g, o, t)) for t in kv)
        plan, problems = _run(cs, mesh, name)
        cut = {a for t in plan.tasks if isinstance(t, Compute) and t.op == att for a, _ in t.region.ranges}
        bad += problems + ([(cn, name, cut)] if not cut or not cut <= set(S.eligible(cs.g, att)) else [])
    assert not bad
    cs = case("C5")
    att = C.absorbed(cs)
    o = cs.g.op_by_name(att)
    kv, = [t for t in dict.fromkeys(o.inputs) if o.inputs.count(t) == 2]
    latent, = [a for a in C._view(cs.g, o, kv) if cs.g.axes[a].has("inner")]
    prog = program(cs, mesh, "tpsp" + C.ABSORB)
    prog.ops[att] = _split_all(mesh, latent)
    with pytest.raises(Illegal, match="not a splittable axis"):
        lower(cs, prog)


@pytest.mark.parametrize("mesh", MESHES)
def test_packed_projections(mesh):
    """(b) Llama's packed QKV ([kv, g (+) 1 (+) 1, d]): tensor parallel over the axis the components share, outside
    the direct sum, so every device holds whole components of its heads (tpsp-merged-qkv).  MLA's q_a (+) kv_a has no
    shared axis: its packed G' lowers with the product sequence-sharded, but a column split of the direct-sum axis is
    rejected (a direct sum is INNER in the graph IR: ir.mesh_problems)"""
    cs = case("C2")
    op, axis, members = packed(cs)
    plan, problems = _run(cs, mesh, "tpsp-merged-qkv")
    bind = {o: b for o, b, _ in signature(cs, plan).ops}[op]
    assert not problems and len(members) == 3 and all(b and axis not in b for _, b in bind)
    cs = case("C5")
    op, axis, members = packed(cs)
    assert len(cs.g.axes[axis].sum_of) == 3
    plan, problems = _run(cs, mesh, "tpsp", choice=members)
    assert not problems and op in {t.op for t in plan.tasks if isinstance(t, Compute)}
    prog = program(cs, mesh, "tpsp", choice=members)
    prog.ops[op] = _split_all(mesh, axis)
    with pytest.raises(Illegal, match="not a splittable axis"):
        lower(cs, prog)


@pytest.mark.parametrize("cn,name", [("C5", "tpsp"), ("C7", "tp|tp")])
@pytest.mark.parametrize("mesh", MESHES)
def test_derived_residents(cn, name, mesh):
    """(c) G' through the absorbed attention with the precomputed weight products (W_UQ W_UK, W_UV W_O) taken as
    resident parameters; IR-B places them where their readers need them, or block-sharded along an axis (Program.params)
    and gathered: no op computes them, Plan.inputs names the parameters"""
    cs = case(cn)
    g = cs.g
    choice = precomputed(cs, _absorbed_g(cs))
    res = {c: w for c, w in choice.items() if w in cs.params}
    assert len(res) == 2
    for sharded in (False, True):
        prog = program(cs, mesh, name, choice=choice)
        if sharded:
            prog.params.update((w, [a for a in leaves(g, c) if not g.axes[a].has("inner")
                                    and g.axes[a].size % 8 == 0][-1]) for c, w in res.items())
        plan = lower(cs, prog)
        r = check(cs, plan)
        made = {cs.class_of[o] for t in plan.tasks if isinstance(t, Compute) for o in g.op_by_name(t.op).outputs}
        moved = {t.tensor for t in plan.tasks if isinstance(t, Move)}
        assert r.ok, r
        assert all(w in plan.inputs for w in res.values()) and not made & set(res)
        assert set(res) <= moved if sharded else not set(res) & moved


@pytest.mark.parametrize("mesh", MESHES)
def test_key_partials_of_the_multipart_attention(mesh):
    """(d) the absorbed attention's partials over the key axis, folded by the online-softmax contract of its two score
    parts: the ring over the latent (C5 ring[absorb]: merged on the device as the latent rotates) and split-KV over the
    latent cache (C7 splitkv[absorb], uncatalogued: the key axis over every device, partials moved to the readers)"""
    for cn, name, moved in (("C5", "ring[absorb]", False), ("C7", "splitkv[absorb]", True)):
        cs = case(cn)
        made = {cs.class_of[t] for t in cs.g.op_by_name(C.absorbed(cs)).outputs}
        plan, problems = _run(cs, mesh, name)
        merges = any(isinstance(t, Merge) and t.tensor in made for t in plan.tasks)
        partial_moves = any(isinstance(t, Move) and t.coverage is not None and t.tensor in made for t in plan.tasks)
        assert not problems and merges and partial_moves == moved
        assert C.family(cs, plan) == (None if moved else name)
