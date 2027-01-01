"""The DeepSeek-V3 (MLA) cases prefill attention, prefill and decode on the small instance (the structure test also builds the full one): cases.py,
check.py under numerics v2 (tolerance 1e-9 against the fp64 reference), the decode step's cache write, the key-axis
partials of the attentions with several score parts (the absorbed one included), resident-choice lowering through
builders.Builder, and the MLA families of catalog.py, naive and absorbed (every generator's plan passes check and is
its own family; the definitions of NOTES_catalog.md read off the signatures)."""
import pytest

from tests.compiler import catalog as C
from autokernel.compiler.ir.geometry import Builder, block, make_box
from workloads.cases import MESHES, case, leaves
from autokernel.compiler.check import TOL, check
from autokernel.compiler.ir.tasks import Merge, Move
from autokernel.compiler.ir.signature import signature
from tests.compiler.test_check import _form, _one_device

MLA = ("deepseek_v3_prefill_attention", "deepseek_v3_prefill", "deepseek_v3_decode")
GRID = [(c, m) for c in MLA for m in MESHES]
NO_ABSORB = "the e-graph has no absorbed attention alternative (k = v without a head axis)"


def _read_params(cs, ops):
    return list(dict.fromkeys(t for op in ops for t in cs.g.op_by_name(op).inputs if t in cs.params))


def _ok(cs, plan, name):
    r = check(cs, plan)
    f = C.family(cs, plan)
    return [] if r.ok and f == name else [(name, f, r.error, {k: v[:2] for k, v in r.violations.items()})]


@pytest.mark.parametrize("name", MLA)
def test_small_stands_for_full(name):
    assert _form(case(name)) == _form(case(name, "full"))


@pytest.mark.parametrize("name", MLA)
def test_one_device_under_numerics_v2(name):
    cs = case(name)
    rep = check(cs, _one_device(cs))
    assert cs.traced.numerics_version == 2 and rep.tol == TOL[2]
    assert rep.ok, rep


def test_decode_contract_is_replicated():
    """deepseek_v3_decode: the registry's decode contract -- hidden state and caches replicated in and out"""
    cs = case("deepseek_v3_decode")
    ins, outs = cs.io(MESHES[0])
    assert cs.sharded is None and set(outs) == {"X1", "Kc_0", "Vc_0"}
    assert all(not b.ranges for ps in (*ins.values(), *outs.values()) for _, b in ps)


def test_decode_cache_write_split_over_keys():
    """deepseek_v3_decode on the flat mesh: every op replicated except the cache writes (point index_copy at the cache's last slot),
    each device writing its block of the key axis (only the last block holds the slot); the written caches are
    gathered where the rest of the layer and the contract need them"""
    cs = case("deepseek_v3_decode")
    g, mesh = cs.g, MESHES[0]
    R = C.roles(cs)
    b = Builder(cs, mesh, "cache write over keys", R.choice)
    writes = [op for op in R.attn + R.mlp if g.op_by_name(op).kind == "scatter"]
    assert len(writes) == 2
    for w in _read_params(cs, R.attn + R.mlp):
        for d in b.devices:
            b.place(w, d, make_box(g, {}))
    for op in R.attn + R.mlp:
        for d in b.devices:
            b.compute(d, op, {R.key: block(d, 8, g.axes[R.key].size)} if op in writes else {})
    for t, places in cs.io(mesh)[1].items():
        b.fetch(t, dict(places))
    rep = check(cs, b.plan)
    assert rep.ok, rep


def _multipart(cs):
    """the case's attention ops with several score parts (spec score_parts): the e-graph's direct-sum split of the MLA
    score into nope and rope parts, naive or absorbed.  Llama has none: a score is split only where a component is a
    network, and RoPE's q / k are leaves."""
    ops = [n for n in cs.ops if cs.g.op_by_name(n).spec.get("score_parts")]
    assert C.absorbed(cs) in ops
    return ops


def _partials(cs, plan, att):
    """(merged, moved): the plan folds partials of att's outputs in a Merge / moves such partials between devices"""
    made = {cs.class_of[t] for t in cs.g.op_by_name(att).outputs}
    return (any(isinstance(t, Merge) and t.tensor in made for t in plan.tasks),
            any(isinstance(t, Move) and t.coverage is not None and t.tensor in made for t in plan.tasks))


@pytest.mark.parametrize("name", ["ring", "passq"])
def test_multipart_attention_key_partials_prefill(name):
    """deepseek_v3_prefill_attention, G' through each attention with several score parts: its partials over the key axis folded by the
    online-softmax contract -- ring: merged on the device; pass-Q: moved to the query block's owner and merged there"""
    cs = case("deepseek_v3_prefill_attention")
    bad = []
    for att in _multipart(cs):
        plan = C.generate(cs, MESHES[0], name, choice=C.through(cs, att))
        merged, moved = _partials(cs, plan, att)
        rep = check(cs, plan)
        if not (rep.ok and merged and (moved or name == "ring")):
            bad.append((att, merged, moved, rep))
    assert not bad


def test_multipart_attention_key_partials_decode():
    """deepseek_v3_decode, G' through each attention with several score parts: every op replicated but the attention, split over the
    cache's key axis on 8 devices; its partials reduced into its replicated readers (moved, folded by the contract)"""
    cs = case("deepseek_v3_decode")
    g, mesh, bad = cs.g, MESHES[0], []
    for att in _multipart(cs):
        R = C.roles(cs, C.through(cs, att))
        assert R.attention == att
        b = Builder(cs, mesh, f"{att} over keys", R.choice)
        for w in _read_params(cs, R.attn + R.mlp):
            for d in b.devices:
                b.place(w, d, make_box(g, {}))
        for op in R.attn + R.mlp:
            for d in b.devices:
                b.compute(d, op, {R.key: block(d, 8, g.axes[R.key].size)} if op == att else {})
        for t, places in cs.io(mesh)[1].items():
            b.fetch(t, dict(places))
        merged, moved = _partials(cs, b.plan, att)
        rep = check(cs, b.plan)
        if not (rep.ok and merged and moved):
            bad.append((att, merged, moved, rep))
    assert not bad


def _packed(cs):
    """(an einsum the specification does not compute reading a class that has a resident parameter, that class)"""
    g, res, R = cs.g, cs.g.extraction.residents, C.roles(cs)
    for n in cs.ops:
        o = g.op_by_name(n)
        hit = [t for t in o.inputs if t in res]
        if o.kind == "einsum" and hit and n not in R.attn + R.mlp:
            return n, hit[0]
    raise AssertionError("no einsum alternative reads a resident class")


@pytest.mark.parametrize("cn,name", [("llama_prefill_mlp", "sp"), ("llama_prefill_mlp", "tpsp"), ("deepseek_v3_decode", "tp|tp"), ("deepseek_v3_decode", "dpattn|dp")])
@pytest.mark.parametrize("mesh", MESHES)
def test_resident_choice_starts_where_read(cn, name, mesh):
    """G' through the packed gate / up projection with its packed weight taken as the resident parameter: the generator
    places nothing for it, the Builder places the resident where it is read (Plan.inputs names the parameter); no op
    computes the packed weight"""
    cs = case(cn)
    op, cls = _packed(cs)
    w = cs.g.extraction.residents[cls]
    plan = C.generate(cs, mesh, name, choice={**C.through(cs, op), cls: w})
    computes = [t.op for t in plan.tasks if hasattr(t, "op")]
    assert w in plan.inputs and cls not in plan.inputs and op in computes
    assert not any(cs.class_of[x] == cls for n in computes for x in cs.g.op_by_name(n).outputs)
    rep = check(cs, plan)
    assert rep.ok, rep


@pytest.mark.parametrize("mesh", MESHES)
def test_resident_placed_by_name_is_gathered(mesh):
    """llama_prefill_mlp, every op sequence-sharded under the packed G'; the packed weight placed by its parameter's name, block-sharded
    over the devices along the hidden axis: the Builder holds it as its class and all-gathers it for its reader"""
    cs = case("llama_prefill_mlp")
    g = cs.g
    op, cls = _packed(cs)
    w = g.extraction.residents[cls]
    choice = {**C.through(cs, op), cls: w}
    R = C.roles(cs, choice)
    b = Builder(cs, mesh, "packed fsdp", R.choice)
    n = g.axes[R.hidden].size
    for d in b.devices:
        b.place(w, d, make_box(g, {R.hidden: block(d, 8, n)}))
    for t in _read_params(cs, R.mlp):
        for d in b.devices:
            b.place(t, d, make_box(g, {}))
    for x in R.mlp:
        for d in b.devices:
            b.compute(d, x, {R.seq: block(d, 8, g.axes[R.seq].size)} if R.seq in g.op_by_name(x).iter_axes else {})
    rep = check(cs, b.plan)
    assert rep.ok, rep
    moved = {t.tensor for t in b.plan.tasks if hasattr(t, "src")}
    assert cls in moved and set(b.plan.inputs[w]) == {(d, make_box(g, {R.hidden: block(d, 8, n)})) for d in b.devices}


@pytest.mark.parametrize("cn,mesh", GRID)
def test_generators_pass_and_are_their_family(cn, mesh):
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            bad += _ok(cs, C.generate(cs, mesh, name, **v), name)
    assert not bad


@pytest.mark.parametrize("cn,mesh", GRID)
def test_families_have_distinct_signatures(cn, mesh):
    owner = {}
    for name, keys in C.catalog(case(cn), mesh).items():
        for k in keys:
            assert owner.setdefault(k, name) == name, (name, owner[k])


@pytest.mark.parametrize("cn,mesh", GRID)
def test_absorbed_families(cn, mesh):
    """the absorbed families (G' through the absorbed attention) pass check and are their family"""
    cs = case(cn)
    if C.absorbed(cs) is None:
        pytest.skip(NO_ABSORB)
    names = [n for n in C.families(cs, mesh) if C.ABSORB in n]
    assert names
    bad = []
    for name in names:
        bad += _ok(cs, C.generate(cs, mesh, name), name)
    assert not bad


def test_roles_are_structural():
    """deepseek_v3_prefill_attention / deepseek_v3_decode: the token axis is the stream axis no op contracts (the sequence, the batch); one head axis, which tensor
    parallelism splits; not the latent rank r (a norm reduces it) nor the key, token or hidden axes"""
    for cn, seq, key in (("deepseek_v3_prefill_attention", "s", "s_k"), ("deepseek_v3_decode", "b", "k")):
        R = C.roles(case(cn))
        assert (R.seq, R.key, R.hidden) == (seq, key, "e")
        assert len(R.heads) == 1 and set(R.heads) <= R.model
        assert not R.model & {seq, key, "e", "r"}


# ----------------------------------------------------------------------------------------------- definitions
def _parts(cs, mesh, name):
    sig = signature(cs, C.generate(cs, mesh, name))
    ops = {op: (dict(bind), dict(loops)) for op, bind, loops in sig.ops}
    moves = {(t, k): d for t, k, d in sig.moves}
    return ops, moves, sig.shared


def _roles(cs):
    R = C.roles(cs)
    o = cs.g.op_by_name(R.attention)
    kv = [t for t in dict.fromkeys(o.inputs) if R.key in C._view(cs.g, o, t)]
    q = [t for t in dict.fromkeys(o.inputs) if t not in kv]
    return R, q, kv, cs.class_of[o.outputs[0]]


def _gemms(cs, R, ops, kind):
    return [op for op in ops if C._gemm_kind(R, cs.g, op, cs.params) == kind]


@pytest.mark.parametrize("mesh", MESHES)
def test_mla_prefill_definitions(mesh):
    """deepseek_v3_prefill_attention: tpsp (heads, the column projections' inputs -- the query latent and the KV latent -- all-gathered, the
    output projection's partial reduce-scattered), ulysses, agkv, ring as for Llama; aglatent: the attention over its
    query block, K / V never moved, only tensors without a head axis moved (all-gathered over all dims), and every op
    with a head axis that reads a gathered tensor unbound (K / V recomputed replicated from the latent)"""
    cs = case("deepseek_v3_prefill_attention")
    g = cs.g
    R, q, kv, out = _roles(cs)
    dims = frozenset(u for u, _ in mesh)
    att, heads, seq = R.attention, set(R.heads), R.seq
    row = {cs.class_of[g.op_by_name(op).outputs[0]] for op in _gemms(cs, R, R.attn, "row")}
    col_in = {t for op in _gemms(cs, R, R.attn, "column") for t in g.op_by_name(op).inputs if t not in cs.params}

    ops, moves, _ = _parts(cs, mesh, "tpsp")
    assert set().union(*ops[att][0].values()) <= heads and not ops[att][1]
    assert col_in and all(moves[(t, "all-gather")] == dims for t in col_in)
    assert all(moves[(t, "reduce-scatter")] == dims for t in row)

    ops, moves, _ = _parts(cs, mesh, "ulysses")
    assert all(moves[(t, "all-to-all")] == dims for t in (*q, *kv, out))

    ops, moves, _ = _parts(cs, mesh, "agkv")
    assert set(ops[att][0].values()) == {frozenset({seq})} and all(moves[(t, "all-gather")] == dims for t in kv)

    ops, moves, shared = _parts(cs, mesh, "ring")
    assert ops[att][1] == {R.key: dims} and all(moves[(t, "rotation")] == dims for t in kv)

    ops, moves, _ = _parts(cs, mesh, "aglatent")
    assert set(ops[att][0].values()) == {frozenset({seq})} and not ops[att][1]
    gathered = {t for t, k in moves}
    assert gathered and not gathered & set(kv) and all(k == "all-gather" and d == dims for (_, k), d in moves.items())
    assert not any(heads & set(leaves(g, t)) for t in gathered)
    readers = [op for op in R.attn if heads & set(g.op_by_name(op).iter_axes) and gathered & set(g.op_by_name(op).inputs)]
    assert readers and all(not any(ops[op][0].values()) for op in readers)


@pytest.mark.parametrize("mesh", MESHES)
def test_mla_decode_definitions(mesh):
    """deepseek_v3_decode: tp|tp -- the attention over heads, the cache writes unbound (replicated), the caches never moved, the row
    projections' partials all-reduced; dpattn|tp -- the attention over the batch, the cache writes unbound with their
    sources all-gathered, the caches never moved, the attention block's output all-gathered for the MLP"""
    cs = case("deepseek_v3_decode")
    g = cs.g
    R, q, kv, out = _roles(cs)
    dims = frozenset(u for u, _ in mesh)
    att, heads = R.attention, set(R.heads)
    writes = [op for op in R.attn if g.op_by_name(op).kind == "scatter"]
    caches = {t for op in writes for t in (g.op_by_name(op).inputs[0], *g.op_by_name(op).outputs)}
    row = {cs.class_of[g.op_by_name(op).outputs[0]] for op in _gemms(cs, R, R.attn + R.mlp, "row")}
    residual, = {t for op in R.mlp for t in g.op_by_name(op).inputs} & {cs.class_of[t] for op in R.attn
                                                                          for t in g.op_by_name(op).outputs}

    ops, moves, _ = _parts(cs, mesh, "tp|tp")
    assert set().union(*ops[att][0].values()) <= heads and all(not any(ops[w][0].values()) for w in writes)
    assert not {t for t, _ in moves} & caches and len(row) == 2
    assert all(moves[(t, "all-reduce")] == dims for t in row)

    ops, moves, _ = _parts(cs, mesh, "dpattn|tp")
    assert set(ops[att][0].values()) == {frozenset({R.seq})} and all(not any(ops[w][0].values()) for w in writes)
    assert not {t for t, _ in moves} & caches
    assert all(moves[(t, "all-gather")] == dims for w in writes for t in g.op_by_name(w).inputs[2:])
    assert moves[(residual, "all-gather")] == dims


@pytest.mark.parametrize("mesh", MESHES)
def test_absorbed_definitions(mesh):
    """the absorbed families: K / V of the absorbed attention are the latent and k_pe (no head axis).  deepseek_v3_prefill_attention tpsp[absorb]
    -- the attention over heads, K / V all-gathered (the latent replicated), the output projection's partial
    reduce-scattered; agkv[absorb] -- the attention over its query block, K / V all-gathered; ring[absorb] -- K / V
    rotate.  deepseek_v3_decode tp[absorb]|tp -- the attention over heads, the caches never moved; dpattn[absorb]|tp -- over the batch"""
    dims = frozenset(u for u, _ in mesh)
    cs = case("deepseek_v3_prefill_attention")
    R = C.roles(cs, C.through(cs, C.absorbed(cs)))
    o = cs.g.op_by_name(R.attention)
    kv = [t for t in dict.fromkeys(o.inputs) if R.key in C._view(cs.g, o, t)]
    assert kv and not any(set(R.heads) & set(leaves(cs.g, t)) for t in kv)
    row = {cs.class_of[cs.g.op_by_name(op).outputs[0]] for op in _gemms(cs, R, R.attn, "row")}
    ops, moves, _ = _parts(cs, mesh, "tpsp" + C.ABSORB)
    bound = set().union(*ops[R.attention][0].values())
    assert bound and bound <= set(R.heads) and not ops[R.attention][1]
    assert all(moves[(t, "all-gather")] == dims for t in kv) and row
    assert all(moves[(t, "reduce-scatter")] == dims for t in row)
    ops, moves, _ = _parts(cs, mesh, "agkv" + C.ABSORB)
    assert set(ops[R.attention][0].values()) == {frozenset({R.seq})} and not ops[R.attention][1]
    assert all(moves[(t, "all-gather")] == dims for t in kv)
    ops, moves, _ = _parts(cs, mesh, "ring" + C.ABSORB)
    assert ops[R.attention][1] == {R.key: dims} and all(moves[(t, "rotation")] == dims for t in kv)

    cs = case("deepseek_v3_decode")
    R = C.roles(cs, C.through(cs, C.absorbed(cs)))
    g = cs.g
    caches = {t for op in R.attn if g.op_by_name(op).kind == "scatter"
              for t in (g.op_by_name(op).inputs[0], *g.op_by_name(op).outputs)}
    ops, moves, _ = _parts(cs, mesh, f"tp{C.ABSORB}|tp")
    bound = set().union(*ops[R.attention][0].values())
    assert bound and bound <= set(R.heads) and not {t for t, _ in moves} & caches
    ops, moves, _ = _parts(cs, mesh, f"dpattn{C.ABSORB}|tp")
    assert set(ops[R.attention][0].values()) == {frozenset({R.seq})} and not {t for t, _ in moves} & caches
