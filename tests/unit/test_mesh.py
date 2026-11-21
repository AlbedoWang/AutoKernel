"""2-D mesh, regions, block-level transfers, mesh-level serial loops, simulator.
Every point is simulated forward and backward against an fp64 reference.  Meshes have at most two dims (user decision
2026-11-13: 3-D and more are out of scope); the main mesh is 2 x 4 (dim a size 2 high, dim b size 4 low)."""
import itertools

import numpy as np
import pytest

from autokernel.mesh import candidates as C
from autokernel.mesh.autodiff import backward
from autokernel.mesh.ir import (BLOCK, ZIGZAG, Dist, Illegal, Layout, Mesh, P, R, S, Tiling, check_mesh, check_tiling,
                        factor_mesh, layout_of, mesh_shapes, replicated)
from autokernel.mesh.reshard import prim_bytes, prim_1d, reshard, reshard_bytes
from autokernel.mesh.regions import elems, intersect, owned
from autokernel.mesh.schedule import Assignment
from autokernel.mesh.sim import simulate
from autokernel.mesh.steps import StepReal, derive_steps
from autokernel.mesh.transfer import check_coverage, derive_transfer, reversed_moves, transpose
from autokernel.workloads.transformer_layer import build

D2 = ("a", "b")
MESH2 = (("a", 2), ("b", 4))


# ------------------------------------------------------------------------------------------------ helpers
def fam(name):
    """forward op family of an op name (fwd, its backward ops, gradient accumulations)"""
    if name.startswith("acc_"):
        return "acc"
    if name.startswith("opt_"):
        return "opt"
    n = name[1:] if name.startswith("d") and not name.startswith("down") else name
    if name.startswith("ddown"):
        n = "down"
    return n.split("_")[0]


def bwd_role(op):
    """for the backward ops of an einsum: which input's gradient it produces (dX = activation grad, dW = weight grad)"""
    if op.phase != "bwd":
        return "fwd"
    out = op.outputs[0]
    return "dW" if out.startswith("dW") or out.startswith("dg") else "dX"


def mp(*pairs, dist=BLOCK):
    """((dims, axis), ...) -> Tiling.map"""
    out = []
    for dims, a in pairs:
        for u in dims:
            out.append((u, a, dist))
    return tuple(sorted(out))


def small(mesh=MESH2, M=32, h=8, f=32, bwd=True):
    g = build(L=1, M=M, e=16, h=h, d=4, f=f, mesh=mesh)
    if bwd:
        backward(g)
    return g


def values_for(g, seed=0):
    rng = np.random.default_rng(seed)
    vals = {}
    for t in list(g.inputs) + list(g.params):
        shp = tuple(g.axes[a].size for a in g.tensors[t].axes)
        vals[t] = rng.standard_normal(shp) * (0.3 if t in g.params else 1.0)
        if t.startswith("g"):
            vals[t] = 1.0 + 0.1 * rng.standard_normal(shp)
    return vals


def assignment(g, rule, step_real=None, resident=None, inputs=None):
    """rule(op) -> Tiling for every non-optimizer op; residents replicated unless given; inputs sharded on s"""
    til = {o.name: rule(o) for o in g.ops if o.phase != "opt"}
    res = {w: (resident(w) if resident else replicated(g, w)) for w in g.params}
    inl = {t: (inputs(t) if inputs else Layout(t, "mesh", tuple((u, S("s")) for u in g.mesh.names))) for t in g.inputs}
    return Assignment(til, res, inl, step_real=step_real or {})


def run(g, asg, atol=1e-8):
    for o in g.ops:
        if o.phase != "opt":
            check_tiling(g, asg.tilings[o.name])
    return simulate(g, asg, values_for(g), atol=atol)


# ------------------------------------------------------------------------------------------------ mesh & regions
def test_mesh_coords_groups():
    m = Mesh(MESH2)
    for r in range(m.world):
        assert m.rank(m.coords(r)) == r
        for k in range(1, 3):
            for D in itertools.combinations(D2, k):
                grp = m.group(r, D)
                assert len(grp) == m.gsize(D) and r in grp
                assert [m.index_in(q, D) for q in grp] == list(range(len(grp)))
    assert m.group(5, ("b",)) == (4, 5, 6, 7) and m.group(5, ("a",)) == (1, 5)
    assert mesh_shapes(8) == [(8,), (2, 4), (4, 2)]
    assert factor_mesh([(2, "eth"), (4, "nvsw")]).link_of(("b",)) == "nvsw"
    assert factor_mesh([(2, "eth"), (4, "nvsw")]).link_of(("a", "b")) == "eth"
    with pytest.raises(ValueError):
        check_mesh(Mesh((("a", 2), ("b", 2), ("c", 2))))               # 3-D: out of scope


@pytest.mark.parametrize("dist", [BLOCK, ZIGZAG])
def test_owned_partitions(dist):
    g = small(bwd=False)
    for dims in (("a",), ("b",), D2):
        per = {u: (S("s", dist) if u in dims else R) for u in D2}
        lay = Layout("X0", "mesh", tuple(per.items()))
        regs = [owned(g, lay, r) for r in g.mesh.groups(dims)[0]]
        assert sum(elems(x) for x in regs) == g.numel("X0")
        for x, y in itertools.combinations(regs, 2):
            assert intersect(x, y) is None
        # a rotation is a cyclic relabelling of the same blocks
        rot = Layout("X0", "mesh", tuple((u, (S("s", dist.rotated(1)) if u in dims else R)) for u in D2))
        grp = g.mesh.groups(dims)[0]
        for i, r in enumerate(grp):
            assert owned(g, rot, r) == owned(g, lay, grp[(i + 1) % len(grp)])


# ------------------------------------------------------------------------------------------------ transfers
def L2(t, **st):
    return Layout(t, "mesh", tuple((u, st.get(u, R)) for u in D2))


TRANSFER_CASES = [
    ("all_gather", L2("O_0", a=S("s"), b=S("s")), L2("O_0"), "all_gather", D2),
    ("reduce_scatter", L2("O_0", a=P(), b=P()), L2("O_0", a=S("s"), b=S("s")), "reduce_scatter", D2),
    ("all_to_all", L2("O_0", a=S("h"), b=S("h")), L2("O_0", a=S("s"), b=S("s")), "all_to_all", D2),
    ("all_reduce", L2("O_0", b=P()), L2("O_0"), "all_reduce", ("b",)),
    ("cross_dim", L2("O_0", a=S("s")), L2("O_0", b=S("s")), "general", ("a",)),   # 2-way shard on a -> 4-way on b: moves along a only
    ("shift", L2("O_0", a=S("s"), b=S("s")),
     L2("O_0", **{u: S("s", Dist("block", rot=3)) for u in D2}), "shift", D2),
    ("subgroup_ag", L2("O_0", a=S("s"), b=S("h")), L2("O_0", a=S("s")), "all_gather", ("b",)),
    ("slice", L2("O_0"), L2("O_0", b=S("h")), "slice", ("b",)),
    ("lse_rs", L2("O_0", b=P("lse")), L2("O_0", b=S("s")), "reduce_scatter", ("b",)),
    ("permute_zz", L2("O_0", a=S("s"), b=S("s")), L2("O_0", a=S("s", ZIGZAG), b=S("s", ZIGZAG)), "permute", D2),
    ("seq_into_tp_group", L2("O_0", a=S("s"), b=S("s")), L2("O_0", a=S("s"), b=S("h")), "all_to_all", ("b",)),
]


@pytest.mark.parametrize("name,src,dst,pattern,group", TRANSFER_CASES, ids=[c[0] for c in TRANSFER_CASES])
def test_transfer_cases(name, src, dst, pattern, group):
    g = small(bwd=False)
    tr = derive_transfer(g, "O_0", src, dst)
    assert tr.pattern == pattern and tr.group == group, (tr.pattern, tr.group)
    check_coverage(g, tr)
    N = g.nbytes("O_0")
    if name == "all_to_all":
        assert tr.max_bytes_in(g) == N * 7 // 64                 # one 8-way all-to-all: (f-1)/f^2 N
    if name == "cross_dim":
        assert tr.max_bytes_in(g) <= N // 4                       # each rank receives at most its quarter, directly
    if name == "shift":
        assert len(tr.moves) == 8 and tr.max_bytes_in(g) == N // 8


def test_one_dim_bytes_match_per_dim_reshard():
    """on a 1-D mesh the block-level volumes equal the per-dim reshard's (mesh/reshard.py) per-primitive bytes"""
    g = small(mesh=(("u", 4),), bwd=False)

    def L(st):
        return Layout("O_0", "mesh", (("u", st),))
    pairs = [(S("s"), R), (P(), S("s")), (S("h"), S("s")), (P(), R), (R, S("s")), (S("s"), S("s", ZIGZAG)), (P("lse"), R)]
    for a, b in pairs:
        tr = derive_transfer(g, "O_0", L(a), L(b))
        rs = reshard(g, L(a), L(b))
        legacy = reshard_bytes(g, rs)
        if (a, b) == (S("s"), S("s", ZIGZAG)):
            assert tr.pattern == "permute"
            continue                                             # the per-dim reshard prices a permute on average
        assert abs(tr.algo_bytes(g) - legacy) < 1e-6, (a, b, tr.algo_bytes(g), legacy)


def test_transposition():
    """the gradient's derived transfer is the forward transfer with every move reversed"""
    g = small(bwd=False)
    for name, src, dst, pattern, group in TRANSFER_CASES:
        # a replicated source dim (slice, cross-dim move) has no layout-level adjoint: the per-dim reshard transposes
        # a slice to an all-gather; an lse partial is not linear
        changed = [u for u in D2 if src.state(u) != dst.state(u)]
        if any(src.state(u).kind == "R" for u in changed) or any(s.merge == "lse" for _, s in src.per_unit):
            continue
        tr = derive_transfer(g, "O_0", src, dst)
        tt = transpose(g, tr, "dO_0")
        assert reversed_moves(tr) == {(m.src, m.dst, m.region) for m in tt.moves}, name


# ------------------------------------------------------------------------------------------------ steps
def test_step_rules():
    g = small()
    attn = g.op_by_name("attn_0")
    sp = derive_steps(g, attn, Tiling("mesh", "attn_0", mp((D2, "s")), ((("k", 1, D2, BLOCK)),)))
    assert sp.arrive == ("K_0", "V_0") and sp.out_rule == {"O_0": "accumulate", "L_0": "accumulate"}
    assert sorted(a.kind for a in sp.contract["O_0"].accs) == ["max", "sum", "sum"]
    up = g.op_by_name("up_0")
    sp = derive_steps(g, up, Tiling("mesh", "up_0", mp((D2, "f")), (("s", 2, D2, BLOCK),)))
    assert sp.arrive == ("X2n_0",) and sp.out_rule == {"H_0": "store"} and sp.T == 16
    down = g.op_by_name("down_0")
    sp = derive_steps(g, down, Tiling("mesh", "down_0", mp((D2, "f")), (("s", 1, D2, BLOCK),)))
    assert sp.arrive == () and sp.out_rule == {"Z_0": "partial"} and sp.partial_axis == {"Z_0": "f"}
    # causal ring with block shards: half the (rank, step) pairs see only future keys
    sp = derive_steps(g, attn, Tiling("mesh", "attn_0", mp((D2, "s")), (("k", 1, D2, BLOCK),)))
    assert len(sp.skip) == 28                                    # 8 ranks x 8 steps, 8 * 7 / 2 strictly-future blocks


def test_serial_legality():
    g = small()
    bad = [
        Tiling("mesh", "attn_0", mp((D2, "s")), (("k", 1, ("b", "a"), BLOCK),)),    # dims not in mesh order
        Tiling("mesh", "attn_0", mp((("a",), "k")), (("k", 1, ("b",), BLOCK),)),    # serial axis also mapped
        Tiling("mesh", "q_0", mp((D2, "s")), (("h", 1, D2, BLOCK),)),               # no tensor changes per step? (Wq visits)
        Tiling("mesh", "up_0", mp((D2, "f")), (("e", 1, D2, ZIGZAG),)),             # zigzag on a non-causal axis
        Tiling("mesh", "attn_0", mp((D2, "s")), (("k", 3, D2, BLOCK),)),            # 32 keys not 8 x 3 steps
    ]
    n_bad = 0
    for t in bad:
        try:
            check_tiling(g, t)
            derive_steps(g, g.op_by_name(t.op), t)
        except Illegal:
            n_bad += 1
    assert n_bad == 4, n_bad                                      # q over h with Wq visiting is legal (weights streamed by head)


# ------------------------------------------------------------------------------------------------ simulated points
def rule_all_s(dist=BLOCK, attn_serial=None, dattn_serial=None):
    def rule(o):
        f = fam(o.name)
        if f == "attn" and o.kind == "attention" and attn_serial:
            return Tiling("mesh", o.name, mp((D2, "s"), dist=dist), (attn_serial,))
        if o.kind == "attention_bwd" and dattn_serial:
            return Tiling("mesh", o.name, mp((D2, "s"), dist=dist), (dattn_serial,))
        if bwd_role(o) == "dW" and o.kind == "einsum":
            return Tiling("mesh", o.name, mp((D2, "s"), dist=dist))          # weight grads: partial over s
        return Tiling("mesh", o.name, mp((D2, "s"), dist=dist))
    return rule


@pytest.mark.parametrize("site", ["collective", "owner_acc", "carry"])
def test_ring_attention(site):
    g = small()
    rule = rule_all_s(attn_serial=("k", 1, D2, BLOCK), dattn_serial=("k", 1, D2, BLOCK))
    asg = assignment(g, rule, step_real={"dattn_0": StepReal("owner", site)})
    s = run(g, asg)
    assert {n for n, _ in s.steps_run} == {"attn_0", "dattn_0"}


@pytest.mark.parametrize("route", ["owner", "neighbor"])
def test_ring_attention_route(route):
    g = small()
    rule = rule_all_s(attn_serial=("k", 1, D2, BLOCK), dattn_serial=("k", 1, D2, BLOCK))
    run(g, assignment(g, rule, step_real={"attn_0": StepReal(route), "dattn_0": StepReal(route, "carry")}))


def test_ring_attention_zigzag_chunked():
    g = small()
    rule = rule_all_s(dist=ZIGZAG, attn_serial=("k", 2, D2, ZIGZAG), dattn_serial=("k", 2, D2, ZIGZAG))
    s = run(g, assignment(g, rule, step_real={"dattn_0": StepReal("owner", "owner_acc")},
                          inputs=lambda t: Layout(t, "mesh", tuple((u, S("s", ZIGZAG)) for u in D2))))
    sp = dict(s.steps_run)["attn_0"]
    assert sp.T == 16 and len(sp.skip) > 0


def test_q_visiting_attention():
    """keys stay, queries travel with their (m, l, acc) state (rule 3, carry)"""
    g = small()

    def rule(o):
        if o.kind in ("attention", "attention_bwd"):
            return Tiling("mesh", o.name, mp((D2, "k")), (("s", 1, D2, BLOCK),))
        return Tiling("mesh", o.name, mp((D2, "s")))
    s = run(g, assignment(g, rule, step_real={"attn_0": StepReal("owner", "carry"), "dattn_0": StepReal("owner", "carry")}))
    sp = dict(s.steps_run)["attn_0"]
    assert sp.out_rule == {"O_0": "partial", "L_0": "partial"}
    assert any(tr.pattern == "shift" for t, tr in s.transfers if t == "O_0")     # carried results come home by a shift


@pytest.mark.parametrize("c", [1, 2, 4])
def test_streamed_tp(c):
    """Megatron TP with every gather streamed into its GEMM (AsyncTP / FLUX shape) and every reduce-scatter pushed
    block by block from the producing GEMM, forward and backward"""
    g = small()
    tp = {"q": "h", "k": "h", "v": "h", "attn": "h", "wo": "h", "up": "f", "gate": "f", "act": "f", "down": "f"}

    def rule(o):
        f = fam(o.name)
        a = tp.get(f)
        if a is None:
            return Tiling("mesh", o.name, mp((D2, "s")))
        if o.kind == "einsum" and f in ("q", "k", "v", "up", "gate") and o.phase == "fwd":
            return Tiling("mesh", o.name, mp((D2, a)), (("s", c, D2, BLOCK),))         # streamed AG + GEMM
        if o.kind == "einsum" and f in ("wo", "down") and o.phase == "fwd":
            return Tiling("mesh", o.name, mp((D2, a)), (("s", c, D2, BLOCK),))         # GEMM + pushed RS
        if o.kind == "einsum" and o.phase == "bwd" and bwd_role(o) == "dX" and f in ("q", "k", "v", "up", "gate"):
            return Tiling("mesh", o.name, mp((D2, a)), (("s", c, D2, BLOCK),))         # dX: GEMM + pushed RS
        if o.kind == "einsum" and o.phase == "bwd" and bwd_role(o) == "dW":
            return Tiling("mesh", o.name, mp((D2, a)), (("s", c, D2, BLOCK),))         # dW: activations streamed in
        return Tiling("mesh", o.name, mp((D2, a)))
    real = {o.name: StepReal("owner", "owner_acc") for o in g.ops}

    def resident(w):
        if w.startswith(("Wq", "Wk", "Wv", "Wo")):
            return Layout(w, "mesh", tuple((u, S("h")) for u in D2))
        if w.startswith(("Wup", "Wgate", "Wdown")):
            return Layout(w, "mesh", tuple((u, S("f")) for u in D2))
        return replicated(g, w)
    s = run(g, assignment(g, rule, step_real=real, resident=resident))
    rules = {n: sp.out_rule for n, sp in s.steps_run}
    assert rules["up_0"] == {"H_0": "store"} and rules["down_0"] == {"Z_0": "partial"}
    assert rules["dup_0_Wup_0"] == {"dWup_0": "accumulate"}


def test_head_groups_x_ring():
    """2-D: heads over a, ring attention inside each head group over b"""
    g = small()
    BC = ("b",)

    def rule(o):
        f = fam(o.name)
        if o.kind in ("attention", "attention_bwd"):
            return Tiling("mesh", o.name, mp((("a",), "h"), (BC, "s")), (("k", 1, BC, BLOCK),))
        if f in ("q", "k", "v") and o.phase == "fwd":
            return Tiling("mesh", o.name, mp((("a",), "h"), (BC, "s")))
        return Tiling("mesh", o.name, mp((D2, "s")))
    s = run(g, assignment(g, rule, step_real={"dattn_0": StepReal("owner", "carry")}))
    sp = dict(s.steps_run)["attn_0"]
    assert sp.T == 4 and sp.along == BC


def test_tp4_sp2_layer():
    """2-D without serial loops: TP4 over b, sequence parallel 2 over a; attention gathers K/V over a (CP)"""
    g = small()
    BC = ("b",)
    tp = {"q": "h", "k": "h", "v": "h", "attn": "h", "wo": "h", "up": "f", "gate": "f", "act": "f", "down": "f"}

    def rule(o):
        a = tp.get(fam(o.name))
        if a is None:
            return Tiling("mesh", o.name, mp((D2, "s")))
        return Tiling("mesh", o.name, mp((("a",), "s"), (BC, a)))

    def resident(w):
        if w.startswith(("Wq", "Wk", "Wv", "Wo")):
            return Layout(w, "mesh", (("a", R), ("b", S("h"))))
        if w.startswith(("Wup", "Wgate", "Wdown")):
            return Layout(w, "mesh", (("a", R), ("b", S("f"))))
        return replicated(g, w)
    s = run(g, assignment(g, rule, resident=resident))
    groups = {(t, tr.pattern, tr.group) for t, tr in s.transfers}
    assert ("K_0", "all_gather", ("a",)) in groups                      # context parallel over a
    assert any(p == "reduce_scatter" and grp == BC for _, p, grp in groups)


def test_cp_allgather_one_dim():
    g = small(mesh=(("u", 8),))

    def rule(o):
        return Tiling("mesh", o.name, (("u", "s", BLOCK),))
    s = run(g, assignment(g, rule))
    assert any(t == "K_0" and tr.pattern == "all_gather" for t, tr in s.transfers)


# ------------------------------------------------------------------------------------------------ enumeration
def test_enumerates_2d_points_and_serial():
    g = small()
    for name in ("attn_0", "up_0", "down_0", "q_0"):
        op = g.op_by_name(name)
        ts = C.tilings(g, op, serial=True)
        descs = {t.describe() for t in ts}
        if name == "attn_0":
            assert Tiling("mesh", name, mp((D2, "s")), (("k", 1, D2, BLOCK),)) in ts
            assert Tiling("mesh", name, mp((("a",), "h"), (("b",), "s")), (("k", 1, ("b",), BLOCK),)) in ts
            assert Tiling("mesh", name, mp((D2, "k")), (("s", 1, D2, BLOCK),)) in ts
        if name == "up_0":
            assert Tiling("mesh", name, mp((D2, "f")), (("s", 4, D2, BLOCK),)) in ts
        assert len(descs) == len(ts)
    W = list(C.resident_layouts(g, "Wq_0"))
    assert Layout("Wq_0", "mesh", (("a", R), ("b", S("h")))) in W
    assert Layout("Wq_0", "mesh", (("a", S("e")), ("b", S("h")))) in W
    assert Layout("Wq_0", "mesh", (("a", S("h")), ("b", S("h")))) in W
