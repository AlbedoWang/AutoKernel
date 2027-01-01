"""catalog.py / signature.py / builders.py on the small instance: every family's plan passes check and is classified as
its own family; the families' signatures differ; knobs keep the family; the Mercury hybrid passes and is no family; the
catalog signatures show the features the definitions in NOTES_catalog.md section 2 state (checked from the signature,
independently of the generators)."""
import pytest

from tests.compiler import catalog as C
from workloads.cases import MESHES, case
from autokernel.compiler.check import check
from autokernel.compiler.ir.signature import signature

GRID = [(c, m) for c in ("llama_prefill_attention", "llama_prefill_mlp", "llama_prefill") for m in MESHES]
KNOBS = [
    ("llama_prefill_attention", "ring", dict(zigzag=True)),
    ("llama_prefill_attention", "ring", dict(carried=True)),
    ("llama_prefill_attention", "passq", dict(zigzag=True)),
    ("llama_prefill_attention", "agkv", dict(zigzag=True)),
    ("llama_prefill_attention", "fsdp+ring", dict(zigzag=True)),
    ("llama_prefill_attention", "asynctp", dict(chunks=4)),
    ("llama_prefill_attention", "domino", dict(chunks=4)),
    ("llama_prefill_mlp", "asynctp", dict(chunks=4)),
    ("llama_prefill_mlp", "domino", dict(chunks=4)),
    ("llama_prefill", "ring|tpsp", dict(zigzag=True)),
    ("llama_prefill", "asynctp|asynctp", dict(chunks=4)),
    ("llama_prefill", "domino-layer", dict(chunks=4)),
]


def _ok(cs, plan, name):
    r = check(cs, plan)
    f = C.family(cs, plan)
    return [] if r.ok and f == name else [(name, f, r.error, {k: v[:2] for k, v in r.violations.items()})]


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


@pytest.mark.parametrize("cn,name,knobs", KNOBS)
@pytest.mark.parametrize("mesh", MESHES)
def test_knobs_keep_the_family(cn, name, knobs, mesh):
    cs = case(cn)
    plan = C.generate(cs, mesh, name, **knobs)
    assert not _ok(cs, plan, name)
    sig = signature(cs, plan)
    if knobs.get("zigzag"):                     # block -> zigzag re-orders the sequence: permutations, not moves
        assert sig.perms
    if knobs.get("carried"):                    # the ring's state carried across its steps in one kernel
        assert any(contraction and multi for _, contraction, _, multi in sig.kernels)


@pytest.mark.parametrize("cn", ["llama_prefill_attention", "llama_prefill"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid_passes_and_is_no_family(cn, mesh):
    cs = case(cn)
    plan = C.generate(cs, mesh, C.MERCURY_HYBRID)
    assert check(cs, plan).ok
    assert C.family(cs, plan) is None


# ----------------------------------------------------------------------------------------------- definitions
def _parts(cs, mesh, name, **knobs):
    sig = signature(cs, C.generate(cs, mesh, name, **knobs))
    ops = {op: (dict(bind), dict(loops)) for op, bind, loops in sig.ops}
    moves = {(t, k): d for t, k, d in sig.moves}
    return ops, moves, sig.shared


def _attention_roles(cs):
    R = C.roles(cs)
    o = cs.g.op_by_name(R.attention)
    kv = [t for t in dict.fromkeys(o.inputs) if R.key in o.spec["rename"].get(t, {}).values()]
    q = [t for t in dict.fromkeys(o.inputs) if t not in kv]
    out = cs.class_of[o.outputs[0]]
    return R, q, kv, out


def _weights(cs, ops):
    return {t for op in ops for t in cs.g.op_by_name(op).inputs if t in cs.params}


@pytest.mark.parametrize("mesh", MESHES)
def test_attention_family_definitions(mesh):
    cs = case("llama_prefill_attention")
    R, (q,), kv, out = _attention_roles(cs)
    dims = frozenset(u for u, _ in mesh)
    att, heads, seq, key = R.attention, set(R.heads), R.seq, R.key
    others = [op for op in R.attn if op != att]

    ops, moves, shared = _parts(cs, mesh, "ulysses")
    bound = set().union(*ops[att][0].values())          # a head split binds the head axes whose block changes
    assert bound and bound <= heads and not ops[att][1]
    assert all(moves[(t, "all-to-all")] == dims for t in (q, *kv, out))
    assert all(set(ops[op][0].values()) == {frozenset({seq})} for op in others)

    ops, moves, shared = _parts(cs, mesh, "ring")
    assert set(ops[att][0].values()) == {frozenset({seq})} and ops[att][1] == {key: dims}
    assert all(moves[(t, "rotation")] == dims for t in kv)
    assert any({f"op:{att}", *(f"mv:{t}:rotation" for t in kv)} <= s for s in shared)

    ops, moves, shared = _parts(cs, mesh, "agkv")
    assert set(ops[att][0].values()) == {frozenset({seq})} and not ops[att][1]
    assert all(moves[(t, "all-gather")] == dims for t in kv)

    ops, moves, shared = _parts(cs, mesh, "passq")
    assert set(ops[att][0].values()) == {frozenset({key})} and ops[att][1] == {seq: dims}
    assert moves[(q, "rotation")] == dims and moves[(out, "partial-rotation")] == dims

    ops, moves, _ = _parts(cs, mesh, "fsdp+agkv")
    assert all(moves[(w, "all-gather")] == dims for w in _weights(cs, R.attn))

    if len(mesh) == 2:
        for h, _ in mesh:
            r, = dims - {h}
            ops, moves, shared = _parts(cs, mesh, "usp", head_dim=h)
            assert ops[att][0][h] <= heads and ops[att][0][r] == {seq} and ops[att][1] == {key: {r}}
            assert all(moves[(t, "all-to-all")] == {h} and moves[(t, "rotation")] == {r} for t in kv)


@pytest.mark.parametrize("cn", ["llama_prefill_attention", "llama_prefill_mlp"])
@pytest.mark.parametrize("mesh", MESHES)
def test_tensor_parallel_family_definitions(cn, mesh):
    cs = case(cn)
    R = C.roles(cs)
    block = R.attn or R.mlp
    dims = frozenset(u for u, _ in mesh)
    model = {op: set(C._model_axes(R, cs.g, op)) for op in block}
    col = [op for op in block if C._gemm_kind(R, cs.g, op, cs.params) == "column"]
    row = [op for op in block if C._gemm_kind(R, cs.g, op, cs.params) == "row"]
    row_out = {cs.class_of[cs.g.op_by_name(op).outputs[0]] for op in row}
    col_in = {t for op in col for t in cs.g.op_by_name(op).inputs if t not in cs.params}

    ops, moves, shared = _parts(cs, mesh, "tpsp")
    for op in block:
        bound = set().union(*ops[op][0].values())
        assert (bound and bound <= model[op] if model[op] else bound == {R.seq}) and not ops[op][1], op
    assert all(moves[(t, "all-gather")] == dims for t in col_in)
    assert all(moves[(t, "reduce-scatter")] == dims for t in row_out)

    ops, moves, shared = _parts(cs, mesh, "asynctp")
    assert all(ops[op][1] == {R.seq: frozenset()} for op in col + row)
    assert any({f"mv:{t}:all-gather", *(f"op:{op}" for op in col if t in cs.g.op_by_name(op).inputs)} <= s
               for t in col_in for s in shared)
    assert all(any({f"mv:{t}:reduce-scatter", f"op:{op}"} <= s for s in shared) for op, t in zip(row, row_out))

    ops, moves, shared = _parts(cs, mesh, "domino")
    assert not any(R.seq in a for op in block for a in ops[op][0].values())
    assert all(moves[(t, "all-reduce")] == dims for t in row_out)
    assert any({f"op:{op}" for op in block} <= s for s in shared)

    if cn == "llama_prefill_mlp":
        ops, moves, _ = _parts(cs, mesh, "sp")
        assert all(set(ops[op][0].values()) == {frozenset({R.seq})} for op in block) and not moves
        ops, moves, _ = _parts(cs, mesh, "fsdp")
        assert set(moves) == {(w, "all-gather") for w in _weights(cs, block)}
