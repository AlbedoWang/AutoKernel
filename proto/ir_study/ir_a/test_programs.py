"""IR-A programs on the small instance: every catalog family of C2 / C3 / C4 x the three meshes, the Mercury hybrid and
compositions outside the catalog, lowered to common.plan.Plan, executed by common.check and classified by
common.catalog.family; every op schedule is one the space generator emits (space.in_space) and its structural
projection (space.op_signature) is the op's entry of the plan's signature; the rules that reject programs."""
import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, SEQ, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_a import programs as P
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import Illegal, Sched, computed, lower

GRID = [(c, m) for c in ("C2", "C3", "C4") for m in MESHES]
TWO_D = [m for m in MESHES if len(m) == 2]


def _problems(cs, prog, want):
    """[] when the program lowers, passes check, is classified `want`, and its schedules are in the space with the
    plan signature's per-op entries"""
    plan = lower(prog)
    r = check(cs, plan)
    f = C.family(cs, plan)
    out = [] if r.ok and f == want else [(prog.name, f, r.error, {k: v[:2] for k, v in r.violations.items()})]
    sig = {op: (bind, loops) for op, bind, loops in signature(cs, plan).ops}
    for op, s in prog.sched.items():
        if op in sig and (not S.in_space(cs.g, prog.mesh, op, s) or S.op_signature(prog.mesh, s) != sig[op]):
            out.append((prog.name, op, s, S.op_signature(prog.mesh, s), sig[op]))
    return out


@pytest.mark.parametrize("cn,mesh", GRID)
def test_catalog_families(cn, mesh):
    cs = case(cn)
    bad = []
    for name, variants in C.families(cs, mesh).items():
        for v in variants:
            bad += _problems(cs, P.family_program(cs, mesh, name, **v), name)
    assert not bad


def test_carried_ring_knob():
    """the ring with its key loop and state inside one kernel per device (kernel = nest): still `ring`, and the plan
    reports a multi-step kernel with a contraction"""
    cs, mesh = case("C2"), MESHES[0]
    prog = P.family_program(cs, mesh, "ring", carried=True)
    assert not _problems(cs, prog, "ring")
    assert any(contraction and multi for _, contraction, _, multi in signature(cs, lower(prog)).kernels)


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", MESHES)
def test_mercury_hybrid(cn, mesh):
    """representable, no family, and the same structural signature as common/catalog.py's reading of it"""
    cs = case(cn)
    prog = P.family_program(cs, mesh, C.MERCURY_HYBRID)
    assert not _problems(cs, prog, None)
    assert signature(cs, lower(prog)).key == signature(cs, C.generate(cs, mesh, C.MERCURY_HYBRID)).key


def _parts(cs, prog):
    sig = signature(cs, lower(prog))
    return {op: (dict(b), dict(lp)) for op, b, lp in sig.ops}, {(t, k): d for t, k, d in sig.moves}, sig.shared


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", TWO_D)
def test_tp_cp(cn, mesh):
    """Megatron TP x CP: heads over one dim, a key ring over the other, the projections' input all-gathered and
    output reduce-scattered over the head dim"""
    cs = case(cn)
    R = C.roles(cs)
    for h, _ in mesh:
        r, = [u for u, _ in mesh if u != h]
        prog = P.tpcp(cs, mesh, h)
        assert not _problems(cs, prog, None)
        ops, moves, _ = _parts(cs, prog)
        bind, loops = ops[R.attention]
        assert bind[r] == {R.seq} and bind[h] <= set(R.heads) and loops == {R.key: {r}}
        assert {k for (t, k), d in moves.items() if d == {r}} == {"rotation"}
        assert {"all-gather", "reduce-scatter"} <= {k for (t, k), d in moves.items() if d == {h}}


@pytest.mark.parametrize("cn", ["C2", "C4"])
@pytest.mark.parametrize("mesh", MESHES)
def test_headpipe(cn, mesh):
    """Ulysses with the attention, the output projection and their all-to-alls in one loop over query-head chunks"""
    cs = case(cn)
    R = C.roles(cs)
    prog = P.headpipe(cs, mesh)
    assert not _problems(cs, prog, None)
    ops, moves, shared = _parts(cs, prog)
    proj = next(op for op, a in prog.at.items() if a == R.attention)
    assert any({f"op:{R.attention}", f"op:{proj}"} <= s and any(m.endswith(":all-to-all") for m in s) for s in shared)


@pytest.mark.parametrize("mesh", MESHES)
def test_mlp_compositions(mesh):
    """C3: collective-matmul TP (rotating input, rotating partial sums), FSDP with the weight chunks gathered inside
    the MLP's inner-axis loop, and `sp` with G' = the e-graph's alternative cut (a rewrite, not a new pattern)"""
    cs = case("C3")
    prog = P.collmm(cs, mesh)
    assert not _problems(cs, prog, None)
    _, moves, _ = _parts(cs, prog)
    assert {"rotation", "partial-rotation"} <= {k for _, k in moves}

    prog = P.fsdp_stream(cs, mesh)
    assert not _problems(cs, prog, None)
    _, _, shared = _parts(cs, prog)
    assert any(any(m.startswith("mv:") and m.endswith(":all-gather") for m in s) and
               any(m.startswith("op:") for m in s) for s in shared)

    prog = P.rewritten_sp(cs, mesh)
    assert prog.choice and not _problems(cs, prog, None)
    ops, moves, shared = _parts(cs, prog)
    assert not moves and not shared
    assert all(set(b.values()) == {frozenset({SEQ} & set(cs.g.op_by_name(op).iter_axes))} for op, (b, _) in ops.items())


# ----------------------------------------------------------------------------------------------- rules
def _sp(cs, mesh):
    return P.family_program(cs, mesh, "sp")


def _first_two(cs):
    """the first two ops of C3 in topological order whose second reads the first"""
    ops = computed(cs, cs.choice)
    a = ops[0]
    b = next(o for o in ops if cs.class_of[cs.g.op_by_name(a).outputs[0]] in cs.g.op_by_name(o).inputs)
    return a, b


def test_rules_reject():
    """each rule of ir.validate / the lowering on a C3 program (and the inner-axis rule on C2's attention)"""
    cs = case("C3")
    mesh = MESHES[0]
    (u, n), = mesh
    s = SEQ
    a, b = _first_two(cs)
    t = cs.class_of[cs.g.op_by_name(a).outputs[0]]
    chunked = Sched.of({s: (n, 2)}, {u: [(s, 0)]}, [(s, 1)])
    cases = {
        "distribute": dict(sched={a: Sched.of({s: (4,)}, {u: [(s, 0)]})}),
        "time": dict(sched={a: Sched.of({s: (2, 2, 2)}, {}, [(s, 0), (s, 1), (s, 2)])}),
        "bind": dict(sched={a: Sched.of({s: (n,)}, {u: [(s, 1)]})}),
        "compute_at": dict(sched={a: chunked, b: Sched.of({s: (n, 4)}, {u: [(s, 0)]}, [(s, 1)])}, at={b: a}),
        "communicate": dict(sched={a: chunked, b: chunked}, at={b: a}, read={(b, t): 0}),
        "dependence": dict(sched={a: chunked, b: Sched.of({s: (n, 2)}, {u: [(s, 0)]}, [(s, 1)],
                                                         {(s, 1): (s, 0)})}, at={b: a}),
    }
    for rule, kw in cases.items():
        p = _sp(cs, mesh)
        p.sched.update(kw["sched"])
        p.at.update(kw.get("at", {}))
        p.read.update(kw.get("read", {}))
        with pytest.raises(Illegal, match=f"^{rule}"):
            lower(p)
    c2 = case("C2")
    att = C.roles(c2).attention
    inner = next(x for x in c2.g.op_by_name(att).iter_axes if c2.g.axes[x].has("inner"))
    p = P.family_program(c2, mesh, "agkv")
    p.sched[att] = Sched.of({inner: (2,)})
    with pytest.raises(Illegal, match="^split"):
        lower(p)


def test_program_needs_every_op():
    cs = case("C3")
    p = _sp(cs, MESHES[0])
    p.sched.pop(next(iter(p.sched)))
    with pytest.raises(Illegal, match="^program"):
        lower(p)


def test_sequential_nests_are_not_shared():
    """the same two chunked ops: one nest (compute_at) shares the loop, two nests do not"""
    cs = case("C3")
    mesh = MESHES[0]
    (u, n), = mesh
    a, b = _first_two(cs)
    chunked = Sched.of({SEQ: (n, 2)}, {u: [(SEQ, 0)]}, [(SEQ, 1)])
    for at, want in (({b: a}, True), ({}, False)):
        p = _sp(cs, mesh)
        p.sched.update({a: chunked, b: chunked})
        p.at.update(at)
        plan = lower(p)
        assert check(cs, plan).ok
        assert any({f"op:{a}", f"op:{b}"} <= x for x in signature(cs, plan).shared) == want
