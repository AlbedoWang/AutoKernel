"""IR C on the small instance (README section 4 item 3, NOTES.md section 3): every catalog family written as an IR C
program, inside the generated space, lowered, passing common.check and classified as its family; the knob variants;
the Mercury hybrid (passes, no family, the reference generator's signature, inside the space); compositions outside
the catalog; the rules that forbid; the space counts against their closed forms and the explicit enumeration; random
programs drawn from the generated space lowered and checked."""
import math
import random

import pytest

from autokernel.mesh.ir import Illegal
from tests.compiler import catalog as C
from workloads.cases import MESHES, case
from autokernel.compiler.check import check
from autokernel.compiler.ir.signature import signature
from tests.compiler import programs as P
from autokernel.compiler.search import space as S
from autokernel.compiler.ir.block import LOCAL, AxisSplit, OpMapping, check_family
from autokernel.compiler.lower import computed, lower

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
OUTSIDE = [("llama_prefill_attention", m, P.heads_x_agkv) for m in MESHES[1:]] + [("llama_prefill", m, P.heads_x_agkv) for m in MESHES[1:]] + \
          [("llama_prefill_mlp", m, P.tp_x_sp) for m in MESHES[1:]] + [("llama_prefill", m, P.tp_x_sp) for m in MESHES[1:]] + \
          [("llama_prefill_attention", m, P.head_chunked_ulysses) for m in MESHES] + [("llama_prefill_mlp", m, P.cm_asynctp) for m in MESHES]


def _in_space(cs, mesh, prog):
    """families outside the generated space, weights placed outside space.param_options, more than one fence"""
    bad = [f.op for f in prog.mappings if not S.contains(cs, mesh, f)]
    bad += [w for w, d in prog.parameter_placement if d not in S.param_options(cs.g, w, mesh)]
    return bad + (["fences"] if len(prog.fences) > 1 else [])


def _entries(cs, mesh, prog, plan):
    """ops whose signature entry differs from the space's (space.op_entry)"""
    sig = {op: (bind, loops) for op, bind, loops in signature(cs, plan).ops}
    return [f.op for f in prog.mappings if sig.get(f.op) != S.op_entry(cs.g, mesh, f)]


def _verdict(cs, mesh, prog, name, want):
    plan = lower(cs, mesh, prog, name)
    r = check(cs, plan)
    f = C.family(cs, plan)
    bad = {}
    if not r.ok or max(r.error.values()) > 1e-9:
        bad["check"] = (r.error, {k: v[:2] for k, v in r.violations.items()})
    if f != want:
        bad["family"] = f
    for k, v in (("space", _in_space(cs, mesh, prog)), ("entries", _entries(cs, mesh, prog, plan))):
        if v:
            bad[k] = v
    return bad, plan


@pytest.mark.parametrize("cn,mesh", GRID)
def test_catalog_families(cn, mesh):
    cs = case(cn)
    bad = {}
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            b, _ = _verdict(cs, mesh, P.program(cs, mesh, name, **v), name, name)
            if b:
                bad[(name, tuple(v.items()))] = b
    assert not bad


@pytest.mark.parametrize("cn,name,knobs", KNOBS)
@pytest.mark.parametrize("mesh", MESHES)
def test_knobs(cn, name, knobs, mesh):
    cs = case(cn)
    bad, _ = _verdict(cs, mesh, P.program(cs, mesh, name, **knobs), name, name)
    assert not bad


@pytest.mark.parametrize("cn", ["llama_prefill_attention", "llama_prefill"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid(cn, mesh):
    """representable (passes, no family, the reference plan's signature) and reachable (inside the generated space)"""
    cs = case(cn)
    bad, plan = _verdict(cs, mesh, P.program(cs, mesh, C.MERCURY_HYBRID), C.MERCURY_HYBRID, None)
    assert not bad
    assert signature(cs, plan).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID)).key


@pytest.mark.parametrize("cn,mesh,write", OUTSIDE, ids=lambda x: getattr(x, "__name__", None))
def test_outside_the_catalog(cn, mesh, write):
    cs = case(cn)
    bad, _ = _verdict(cs, mesh, write(cs, mesh), write.__name__, None)
    assert not bad


@pytest.mark.parametrize("mesh", MESHES)
def test_rewrite_only_is_the_family_plus_a_rewrite(mesh):
    """the ring with G' = the merged QKV projection: no family (op names enter the signature), but every op both plans
    compute has the same entry and the moves and shared loops are the ring's: the family plus a rewrite"""
    cs = case("llama_prefill_attention")
    bad, plan = _verdict(cs, mesh, P.ring_merged_qkv(cs, mesh), "ring_merged_qkv", None)
    assert not bad
    ring = signature(cs, C.generate(cs, mesh, "ring"))
    mine = signature(cs, plan)
    a, b = ({op: e for op, *e in s.ops} for s in (ring, mine))
    assert all(a[op] == b[op] for op in set(a) & set(b)) and set(a) != set(b)
    assert (mine.moves, mine.shared) == (ring.moves, ring.shared)


def _att(cs):
    R = C.roles(cs)
    return R, cs.g.op_by_name(R.attention)


RULES = [  # (rule, what the rule forbids, digits of the attention family on the flat mesh)
    ("C1", "splitting the head dim (an inner axis)", lambda R, o: (AxisSplit(next(a for a in o.contract_axes
                                                                                if a != R.key), 2, "u"),)),
    ("C2", "a KV-head loop inside an 8-way KV-head split (8 KV heads)",
     lambda R, o: (AxisSplit(R.heads[0], 8, "u"), AxisSplit(R.heads[0], 2, "t0"))),
    ("C2", "zigzag on a non-causal axis", lambda R, o: (AxisSplit(R.heads[0], 8, "u", zigzag=True),)),
    ("C3", "a dim split into fewer blocks than its size", lambda R, o: (AxisSplit(R.seq, 4, "u"),)),
    ("C4", "an inner time level without an outer one", lambda R, o: (AxisSplit(R.seq, 8, "u"), AxisSplit(R.key, 2, "t1"))),
    ("C5", "a ring whose step count differs from its ring size",
     lambda R, o: (AxisSplit(R.seq, 8, "u"), AxisSplit(R.key, 4, "t0", shift=(0,)))),
    ("C5", "a rotation shifted by its own axis", lambda R, o: (AxisSplit(R.seq, 8, "u"), AxisSplit(R.seq, 8, "t0", shift=(0,)))),
    ("C6", "a local digit inside the task's block (innermost)",
     lambda R, o: (AxisSplit(R.seq, 8, "u"), AxisSplit(R.seq, 2, LOCAL))),
]


@pytest.mark.parametrize("rule,what,digits", RULES, ids=[f"{r}-{w}" for r, w, _ in RULES])
def test_rules_forbid(rule, what, digits):
    cs = case("llama_prefill_attention")
    R, o = _att(cs)
    with pytest.raises(Illegal, match=f"^{rule} "):
        check_family(cs.g, {"u": 8}, OpMapping(o.name, digits(R, o)))


def test_route_and_kernel_rules_forbid():
    """C7: relaying an input no shifted time digit walks (K / V of a ring shifted by the key axis itself), a carried
    kernel without time"""
    cs = case("llama_prefill_attention")
    R, o = _att(cs)
    kv = [t for t in o.inputs if R.key in set(o.spec["rename"].get(t, {}).values())]
    relay = OpMapping(o.name, (AxisSplit(R.key, 8, "u"), AxisSplit(R.seq, 8, "t0", shift=(0,))), routing=((kv[0], "relay"),))
    carry = OpMapping(o.name, (AxisSplit(R.seq, 8, "u"),), kernel="carry")
    for fam in (relay, carry):
        with pytest.raises(Illegal, match="^C7 "):
            check_family(cs.g, {"u": 8}, fam)


# ----------------------------------------------------------------------------------------------- the space
@pytest.mark.parametrize("mesh", MESHES)
def test_counts_match_closed_forms(mesh):
    """for every op whose axes divisibility does not bind (every splittable axis divisible by 2^7, the largest product
    one axis can take: 3 spatial bits + two time digits; all ops but those over the 8 KV / 4 query-per-KV head axes),
    the enumerated skeletons and signature entries equal the closed forms"""
    cs = case("llama_prefill")
    g = cs.g
    checked = 0
    for op in cs.ops:
        o = g.op_by_name(op)
        X = S.splittable(g, o)
        if any(S.two_adic(g.axes[a].size) < 2 ** 7 for a in X):
            continue
        sks = list(S.skeletons(g, o, mesh))
        assert len(sks) == S.skeletons_closed(len(X), mesh), op
        assert len({S.op_signature(mesh, d) for d in sks}) == S.signatures_closed(len(X), mesh), op
        checked += 1
    assert checked >= 20
    if len(mesh) == 1:
        assert all(S.skeletons_flat(x) == S.skeletons_closed(x, mesh) for x in range(1, 6))


@pytest.mark.parametrize("mesh", MESHES[:2])
def test_multiplicity_matches_explicit_enumeration(mesh):
    """space.multiplicity (knobs counted analytically) equals the explicit families (every one checked by
    ir.check_family) for an op without and one with a partial output"""
    cs = case("llama_prefill_mlp")
    g = cs.g
    for op in ("elementwise33", "rowwise31"):
        o = g.op_by_name(op)
        counted = sum(math.prod(S.multiplicity(cs, o, d)) for d in S.skeletons(g, o, mesh))
        explicit = sum(1 for d in S.cores(g, o, mesh) for _ in S.family_options(cs, o, d))
        assert counted == explicit, op


@pytest.mark.parametrize("cn,mesh", GRID)
def test_random_programs_of_the_space(cn, mesh):
    """programs drawn from the generated space (every family a random legal skeleton with random knobs) lower to plans
    that pass check, whose op entries are the symbolic ones"""
    cs = case(cn)
    rng = random.Random(f"{cn}{mesh}")
    order = computed(cs, cs.choice)
    bad = {}
    for k in range(3):
        prog = S.sample_program(cs, mesh, rng, order)
        plan = lower(cs, mesh, prog, f"random{k}")
        r = check(cs, plan)
        if not r.ok or _entries(cs, mesh, prog, plan) or _in_space(cs, mesh, prog):
            bad[k] = (r.error, {x: v[:2] for x, v in r.violations.items()}, _entries(cs, mesh, prog, plan))
    assert not bad
