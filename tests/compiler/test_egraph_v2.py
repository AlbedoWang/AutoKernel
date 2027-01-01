"""IR C under the e-graph v2 (BRIEF_phase3.md, NOTES.md section 11), small instance: the MLA catalog (prefill attention, prefill and decode x three
meshes, naive and absorbed) written as IR C programs; the Mercury hybrid on MLA; the four execution forms the new
rewrites need -- (a) the absorbed attention, (b) packed projections, (c) derived residents, (d) key-axis partials of a
multi-part score attention -- each lowered and checked, or the rule that forbids it."""
from dataclasses import replace

import pytest

from autokernel.mesh.ir import Illegal, Mesh
from tests.compiler import catalog as C
from autokernel.compiler.ir.geometry import make_box
from workloads.cases import MESHES, case
from autokernel.compiler.check import check
from autokernel.compiler.ir.tasks import Compute, Merge, Move
from autokernel.compiler.ir.signature import signature
from tests.compiler import programs as P
from autokernel.compiler.ir.block import OpMapping, blocks, check_family, values
from autokernel.compiler.lower import lower
from tests.compiler.test_block_ir import _in_space, _verdict

MLA = ("deepseek_v3_prefill_attention", "deepseek_v3_prefill", "deepseek_v3_decode")
GRID = [(c, m) for c in MLA for m in MESHES]


def _absorbed(cs):
    return C.through(cs, C.absorbed(cs))


def _allreduce_only(cs, mesh, plan, name):
    """the plan differs from the catalog generator's only in the all-reduce implementation: same ops and shared loops,
    and every extra move is an all-gather of a tensor both plans all-reduce over the same dims"""
    a, b = signature(cs, plan), signature(cs, C.generate(cs, mesh, name))
    extra = a.moves - b.moves
    return (a.ops, a.shared) == (b.ops, b.shared) and b.moves <= a.moves and bool(extra) and \
        all(k == "all-gather" and (t, "all-reduce", d) in b.moves for t, k, d in extra)


def _partials(cs, plan, op):
    """(merged, moved): the plan folds partials of op's outputs in a Merge / moves such partials between devices"""
    made = {cs.class_of[t] for t in cs.g.op_by_name(op).outputs}
    return (any(isinstance(t, Merge) and t.tensor in made for t in plan.tasks),
            any(isinstance(t, Move) and t.coverage is not None and t.tensor in made for t in plan.tasks))


def _ok(cs, mesh, prog, name):
    """lowered, check OK, inside the generated space; -> the plan"""
    plan = lower(cs, mesh, prog, name)
    rep = check(cs, plan)
    assert rep.ok, (name, rep.error, {k: v[:2] for k, v in rep.violations.items()})
    assert not _in_space(cs, mesh, prog), name
    return plan


# ----------------------------------------------------------------------------------------------- MLA catalog
@pytest.mark.parametrize("cn,mesh", GRID)
def test_mla_catalog_families(cn, mesh):
    """every MLA family (naive and absorbed, with the products) as an IR C program: inside the generated space,
    lowered, check OK, op entries == space.op_entry, and classified as its family -- except the deepseek_v3_decode families with a
    TP part, whose row projections' partials IR C's consumer merge folds once at the first reader (the others gather
    the values) where the generator reduces into every reader: the only signature difference is that all-gather"""
    cs = case(cn)
    bad, reduced = {}, set()
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            b, plan = _verdict(cs, mesh, P.program(cs, mesh, name, **v), name, name)
            if set(b) == {"family"} and _allreduce_only(cs, mesh, plan, name):
                reduced.add(name)
            elif b:
                bad[name] = b
    assert not bad
    assert reduced == {n for n in C.families(cs, mesh) if "tp" in n.replace(C.ABSORB, "").split("|")
                       and cs.model == "deepseek_v3_decode"}


@pytest.mark.parametrize("cn,absorb", [("deepseek_v3_prefill_attention", False), ("deepseek_v3_prefill_attention", True), ("deepseek_v3_prefill", False), ("deepseek_v3_prefill", True)])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid_mla(cn, absorb, mesh):
    """the Mercury hybrid on the naive and (catalog.through) the absorbed MLA attention: inside the space, check OK,
    no family, the reference generator's signature"""
    cs = case(cn)
    choice = _absorbed(cs) if absorb else None
    bad, plan = _verdict(cs, mesh, P.program(cs, mesh, C.MERCURY_HYBRID, choice=choice), C.MERCURY_HYBRID, None)
    assert not bad
    assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID, choice=choice)).key


# ----------------------------------------------------------------------------------------------- (a) absorbed attention
@pytest.mark.parametrize("cn,name", [("deepseek_v3_prefill_attention", "tpsp[absorb]"), ("deepseek_v3_decode", "tp[absorb]|tp")])
@pytest.mark.parametrize("mesh", MESHES)
def test_absorbed_attention(cn, name, mesh):
    """(a) the absorbed attention (two score parts, k = v = the latent read at both slots, K / V without a head
    axis) over heads: every task reads the whole latent and its keys' rope part -- its contract axes other than the
    key are INNER, so a digit on them is illegal (C1)"""
    cs = case(cn)
    att = C.absorbed(cs)
    o = cs.g.op_by_name(att)
    R = C.roles(cs, _absorbed(cs))
    kv = [t for t in o.inputs if R.key in C._view(cs.g, o, t)]
    assert o.spec.get("score_parts") and len(set(kv)) < len(kv)
    assert not any(set(R.heads) & set(C._view(cs.g, o, t)) for t in kv)
    plan = _ok(cs, mesh, P.program(cs, mesh, name), name)
    inner = [a for a in o.contract_axes if a != R.key]
    assert inner and all(cs.g.axes[a].has("inner") for a in inner)
    assert all(t.region.get(a) is None for t in plan.tasks if isinstance(t, Compute) and t.op == att for a in inner)
    with pytest.raises(Illegal, match="^C1 "):
        check_family(cs.g, dict(mesh), OpMapping(att, P.over(mesh, inner[0])))


# ----------------------------------------------------------------------------------------------- (b) packed projections
def _packed(cs):
    """(the packed product: an einsum alternative reading a resident class over a direct-sum axis, that class)"""
    g, res = cs.g, cs.g.extraction.residents
    for n in cs.ops:
        o = g.op_by_name(n)
        hit = [t for t in o.inputs if t in res]
        if o.kind == "einsum" and hit and any(g.axes[a].sum_of for a in o.iter_axes):
            return n, hit[0]
    raise AssertionError("no packed product")


@pytest.mark.parametrize("cn", ["llama_prefill_attention", "llama_prefill_mlp"])
@pytest.mark.parametrize("mesh", MESHES)
def test_packed_projection_split_on_its_shared_axis(cn, mesh):
    """(b) Llama's packed QKV / gate-up product (the KV-head / inner axis shared by the members stays outside the
    direct sum) under TP+SP, the packed weight as its resident started where read: check OK, and the moves and shared
    loops are TP+SP's (the family plus a rewrite)"""
    cs = case(cn)
    op, cls = _packed(cs)
    choice = {**C.through(cs, op), cls: cs.g.extraction.residents[cls]}
    plan = _ok(cs, mesh, P.program(cs, mesh, "tpsp", choice=choice), "tpsp packed")
    assert cs.g.extraction.residents[cls] in plan.inputs and op in {t.op for t in plan.tasks if isinstance(t, Compute)}
    a, b = signature(cs, plan), signature(cs, C.generate(cs, mesh, "tpsp"))
    assert (a.moves, a.shared) == (b.moves, b.shared)


@pytest.mark.parametrize("mesh", MESHES)
def test_packed_direct_sum_split_is_illegal(mesh):
    """(b) MLA's packed q_a (+) kv_a product has no axis outside the direct sum: a column split needs a digit on the
    direct-sum axis, which the e-graph flags INNER, so C1 forbids it.  The unpacked G' splits each projection
    column-wise in its own blocks (column_split): check OK"""
    cs = case("deepseek_v3_prefill_attention")
    op, _ = _packed(cs)
    o = cs.g.op_by_name(op)
    total, = [a for a in o.iter_axes if cs.g.axes[a].sum_of]
    assert [a for a in o.iter_axes if a not in o.contract_axes and not cs.g.axes[a].has("inner")] == [C.roles(cs).seq]
    with pytest.raises(Illegal, match="^C1 "):
        check_family(cs.g, dict(mesh), OpMapping(op, P.over(mesh, total)))
    _ok(cs, mesh, P.column_split(cs, mesh), "column split")


# ----------------------------------------------------------------------------------------------- (c) derived residents
@pytest.mark.parametrize("cn,name", [("deepseek_v3_prefill_attention", "tpsp[absorb]"), ("deepseek_v3_prefill_attention", "agkv[absorb]"), ("deepseek_v3_decode", "tp[absorb]|tp"),
                                     ("deepseek_v3_decode", "dpattn[absorb]|tp")])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("mesh", MESHES)
def test_derived_residents(cn, name, sharded, mesh):
    """(c) G' through the absorbed attention with the precomputed products (W_UQ W_UK, W_UV W_O) taken as residents
    (programs.precomputed): started where read, or placed by the program block-sharded over heads (then gathered by
    the readers that need more): check OK, Plan.inputs holds each resident as placed, no op computes a product"""
    cs = case(cn)
    g = cs.g
    choice = P.precomputed(cs, _absorbed(cs))
    products = {c: n for c, n in choice.items() if n in cs.params and c in g.extraction.residents}
    assert len(products) == 2
    prog = P.program(cs, mesh, name, choice=choice)
    heads = P.over(mesh, C.roles(cs, choice).heads[0])
    if sharded:
        prog = replace(prog, parameter_placement=tuple((n, heads) for n in sorted(products.values())))
    plan = _ok(cs, mesh, prog, name + " precomputed")
    m = Mesh(tuple(mesh))
    for n in products.values():
        want = {(d, make_box(g, blocks(g, heads, values(m, heads, d)))) for d in range(m.world)} if sharded else None
        assert n in plan.inputs and (want is None or set(plan.inputs[n]) == want)
    assert not any(cs.class_of[x] in products for t in plan.tasks if isinstance(t, Compute)
                   for x in g.op_by_name(t.op).outputs)


# ----------------------------------------------------------------------------------------------- (d) key-axis partials
@pytest.mark.parametrize("mesh", MESHES)
def test_key_partials_prefill(mesh):
    """(d) deepseek_v3_prefill_attention: the absorbed attention's partials over its keys -- ring[absorb] (the latent and k_pe relayed, partials
    folded on the device: chain) and pass-Q[absorb] (Q relayed, partials moved to the query block's owner: not a
    cataloged MLA family)"""
    cs = case("deepseek_v3_prefill_attention")
    att = C.absorbed(cs)
    for name, moved, fam in (("ring[absorb]", False, "ring[absorb]"), ("passq[absorb]", True, None)):
        plan = _ok(cs, mesh, P.program(cs, mesh, name), name)
        assert _partials(cs, plan, att) == (True, moved) and C.family(cs, plan) == fam


@pytest.mark.parametrize("absorb", [False, True])
@pytest.mark.parametrize("mesh", MESHES)
def test_key_partials_decode(absorb, mesh):
    """(d) deepseek_v3_decode: split-KV across devices (programs.split_kv) over each multi-part score attention G' can take -- the
    absorbed one (k = v = the written latent cache) and the naive split-score one -- partials moved to the readers'
    head blocks and folded there; and the Mercury schedule on the absorbed decode attention (heads x key halves, the
    batch rows walked in shifted order, partials passed to the partner: chain): check OK, no family"""
    cs = case("deepseek_v3_decode")
    choice = _absorbed(cs) if absorb else C.through(cs, next(n for n in cs.ops
                                                             if cs.g.op_by_name(n).spec.get("score_parts")))
    att = C.roles(cs, choice).attention
    assert cs.g.op_by_name(att).spec.get("score_parts")
    plan = _ok(cs, mesh, P.split_kv(cs, mesh, choice), "split-KV")
    assert _partials(cs, plan, att) == (True, True) and C.family(cs, plan) is None
    if absorb:
        plan = _ok(cs, mesh, P.program(cs, mesh, C.MERCURY_HYBRID, choice=choice), "mercury decode")
        assert _partials(cs, plan, att) == (True, True) and C.family(cs, plan) is None
