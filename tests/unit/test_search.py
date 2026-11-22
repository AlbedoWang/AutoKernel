"""Edge realizations, block-transfer and serial pricing, problem build and MILP."""
import itertools
import os

import numpy as np
import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.autodiff import backward  # noqa: E402
from autokernel.mesh.ir import BLOCK, ZIGZAG, Dist, Layout, P, R, S, Tiling  # noqa: E402
from autokernel.mesh.reshard import reshard  # noqa: E402
from autokernel.mesh.steps import StepReal, derive_steps  # noqa: E402
from autokernel.mesh.transfer import derive_transfer  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.price.leaf import reshard_time  # noqa: E402
from autokernel.price.serial import serial_time, visible_pairs  # noqa: E402
from autokernel.price.transfer import transfer_time  # noqa: E402
from autokernel.search.real import REALIZATION_KINDS, Real, from_realization, legal_reals, LIB, GEN, Side  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402

D2 = ("a", "b")


@pytest.fixture(scope="module")
def mt():
    return PM.load("h100x8")


def test_realization_kinds_are_points_of_the_product():
    """every named realization kind (REALIZATION_KINDS) is a legal Real for the producer / consumer kinds it is used
    with"""
    cases = {
        "lib": ("all_gather", "", LIB, LIB, False), "async": ("all_gather", "", LIB, LIB, False),
        "copy_ce": ("all_gather", "", LIB, LIB, False), "copy_sm": ("all_gather", "", LIB, LIB, False),
        "fused_consumer:stream_lib": ("all_gather", "", LIB, Side(True, True), False),
        "fused_consumer:stream": ("all_gather", "", LIB, GEN, False),
        "fused_producer:push_lib": ("reduce_scatter", "sum", Side(True, True), LIB, False),
        "fused_producer:push": ("reduce_scatter", "sum", GEN, LIB, False),
        "fused_consumer:remote_read": ("all_reduce", "sum", LIB, GEN, False),
        "lamport": ("all_reduce", "sum", LIB, GEN, False),
        "lamport_ag": ("all_gather", "", LIB, LIB, False),
    }
    for kind, (pat, merge, prod, cons, ser) in cases.items():
        r = REALIZATION_KINDS[kind]
        legal = legal_reals(pat, merge, prod, cons, ser)
        assert any((x.mover, x.gran, x.merge_site) == (r.mover, r.gran, r.merge_site) for x in legal), (kind, r)
    assert from_realization("async", depth=2) == Real("nccl", "tensor", depth=2)
    assert from_realization("fused_consumer:remote_read", mode="lamport").handshake == "lamport"
    # what is not legal: a library consumer pulling, a per-tile wait in a library kernel, NCCL over a general move
    assert not any(x.mover == "pull" for x in legal_reals("all_reduce", "sum", LIB, LIB))
    assert not any(x.gran == "tile" for x in legal_reals("all_gather", "", LIB, LIB))
    assert not any(x.mover == "nccl" for x in legal_reals("general", "", LIB, LIB))
    assert all(x.gran != "tensor" for x in legal_reals("shift", "", LIB, LIB, serial=True))


def test_one_dim_library_prices_equal_per_dim_reshard(mt):
    m, _ = mt
    g = build(L=1, M=4096, e=1024, h=16, d=64, f=4096, mesh=(("u", 8),))
    backward(g)

    def L(t, st):
        return Layout(t, "mesh", (("u", st),))
    n = 0
    for t in ("Xn_0", "O_0", "Y_0", "Wo_0", "H_0"):
        ax = [g.leaf_axes(a)[0] for a in g.tensors[t].axes]
        states = [R, P()] + [S(a) for a in ax] + ([S(a, ZIGZAG) for a in ax if g.axes[a].has("causal")])
        if t == "O_0":
            states.append(P("lse"))
        for a, b in itertools.product(states, states):
            try:
                rs = reshard(g, L(t, a), L(t, b))
            except Exception:
                continue
            tr = derive_transfer(g, t, L(t, a), L(t, b))
            assert abs(transfer_time(g, tr, m) - reshard_time(g, rs, m)) < 1e-12, (t, str(a), str(b))
            n += 1
    assert n > 60


def test_subgroup_scaling(mt):
    """a collective over a 4-rank subgroup is priced from the measured subgroup table (tools/profile_subgroups.py) when
    the machine has one; a large all-gather over 4 ranks is cheaper than over 8 (at a few MB both are latency-bound)"""
    from autokernel.price.machine import hw
    from autokernel.price.transfer import held_bytes, subgroup_table
    m, _ = mt
    g = build(L=1, M=65536, e=4096, h=16, d=64, f=4096, mesh=(("a", 2), ("b", 4)))
    full = Layout("Xn_0", "mesh", tuple((u, S("s")) for u in D2))
    tr8 = derive_transfer(g, "Xn_0", full, Layout("Xn_0", "mesh", tuple((u, R) for u in D2)))
    tr4 = derive_transfer(g, "Xn_0", full, Layout("Xn_0", "mesh", (("a", S("s")), ("b", R))))
    assert tr8.pattern == tr4.pattern == "all_gather" and tr4.group == ("b",)
    assert 0 < transfer_time(g, tr4, m) < transfer_time(g, tr8, m)
    tab = subgroup_table(m, "nccl_all_gather", 4)
    if tab:
        assert abs(transfer_time(g, tr4, m) - hw._loglog(tab, held_bytes(g, tr4))) < 1e-9


def test_visible_pairs():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = sorted(rng.integers(0, 40, 2))
        c, d = sorted(rng.integers(0, 40, 2))
        rows, cols = ((int(a), int(b) + 1),), ((int(c), int(d) + 1),)
        brute = sum(1 for q in range(a, b + 1) for k in range(c, d + 1) if q >= k)
        assert visible_pairs(rows, cols) == brute


def test_serial_price_ring_vs_gather(mt):
    """ring attention: per-step kernels sum to about the gathered attention's work; the fetch hides behind compute
    at long sequence; block-causal ring is imbalanced (the last rank does f steps of work), zigzag balances it"""
    m, tab = mt
    g = build(L=1, M=131072, e=4096, h=32, d=128, f=14336, mesh=(("u", 8),))
    op = g.op_by_name("attn_0")
    t_block = Tiling("mesh", "attn_0", (("u", "s", BLOCK),), (("k", 1, ("u",), BLOCK),))
    t_zz = Tiling("mesh", "attn_0", (("u", "s", ZIGZAG),), (("k", 2, ("u",), ZIGZAG),))
    tb, lb, _ = serial_time(g, op, t_block, derive_steps(g, op, t_block), Real("ce", "step"), m, tab)
    tz, lz, _ = serial_time(g, op, t_zz, derive_steps(g, op, t_zz), Real("ce", "step"), m, tab)
    assert tz < tb, (tz, tb)
    assert lz < tz                                  # the fetches fit under the compute


# ------------------------------------------------------------------------------------------------ problem + MILP
def tiny2d():
    """X[s,e] -> A = X W1[e,f] -> B = A W2[f,e] -> Y = X + B on a 2 x 2 mesh (forward only)"""
    from autokernel.mesh.ir import Graph, Mesh
    g = Graph("tiny2d", Mesh((("a", 2), ("b", 2))))
    g.axis("s", 4096)
    g.axis("e", 2048)
    g.axis("f", 8192)
    g.tensor("X", ("s", "e"), role="input")
    g.param("W1", ("e", "f"))
    g.param("W2", ("f", "e"))
    g.tensor("A", ("s", "f"))
    g.tensor("B", ("s", "e"))
    g.tensor("Y", ("s", "e"))
    g.op("mm1", "einsum", ("X", "W1"), ("A",), contract=("e",))
    g.op("mm2", "einsum", ("A", "W2"), ("B",), contract=("f",))
    g.op("add", "elementwise", ("X", "B"), ("Y",), spec=dict(fn="add"))
    g.outputs = ["Y"]
    return g


def brute(p, evaluate):
    best = (float("inf"), None)
    ops = list(p.seq)
    ws = list(p.resident)
    by_need = {}
    for i, xf in enumerate(p.xfers):
        by_need.setdefault(xf.need_key(), []).append(i)
    for picks in itertools.product(*[p.by_op[op] for op in ops]):
        pick = dict(zip(ops, picks))
        for rs in itertools.product(*[range(len(p.resident[w])) for w in ws]):
            res = dict(zip(ws, rs))
            active = [k for k, d in p.needs.items() if any(pick[p.cands[ci].op] == ci for ci in d["consumers"])]
            opts = [by_need.get(k, []) for k in active]
            if any(not o for o in opts):
                continue
            for choice in itertools.product(*opts):
                t = evaluate(p, pick, res, dict(zip(active, choice)))
                if t is not None and t < best[0]:
                    best = (t, (pick, res))
    return best


def test_tiny_2d_brute_equals_milp(mt):
    """with serial candidates (streamed AG+GEMM, pushed RS) on a 2-D mesh, the MILP optimum equals the exhaustive
    optimum of the reference evaluator, and the serial candidates are priced and selectable"""
    from autokernel.search import mesh_problem as P
    from autokernel.search import milp
    from autokernel.search.space import Space
    m, tab = mt
    g = tiny2d()
    AB = ("a", "b")
    keep = {
        "mm1": {Tiling("mesh", "mm1", (("a", "f", BLOCK), ("b", "f", BLOCK))),
                Tiling("mesh", "mm1", (("a", "f", BLOCK), ("b", "f", BLOCK)), (("s", 1, AB, BLOCK),))},
        "mm2": {Tiling("mesh", "mm2", (("a", "f", BLOCK), ("b", "f", BLOCK))),
                Tiling("mesh", "mm2", (("a", "f", BLOCK), ("b", "f", BLOCK)), (("s", 1, AB, BLOCK),))},
        "add": {Tiling("mesh", "add", (("a", "s", BLOCK), ("b", "s", BLOCK)))},
    }
    space = Space(serial=True, serial_chunks=(1,), step_movers=("ce",), merge_sites=("collective", "owner_acc"),
                  prune_serial=False, rewrites=False)        # the specification's ops (brute force over them)
    inl = {"X": Layout("X", "mesh", (("a", S("s")), ("b", S("s"))))}
    p = P.build(g, m, tab, d_max=1, input_layouts=inl, tiling_filter=lambda op, t: t in keep[op.name], space=space)
    kept = ("a:R/b:R", "a:S(f)/b:S(f)")              # keep the brute force small: weights replicated or f-sharded on both dims
    for w in list(p.resident):
        p.resident[w] = [lay for lay in p.resident[w] if str(lay) in kept]
    p.xfers = [x for x in p.xfers if x.tensor not in p.resident or x.via_need or str(x.src) in kept]
    n_serial = sum(1 for c in p.cands if getattr(c, "steps", None) is not None)
    assert n_serial >= 3, n_serial
    bf = brute(p, P.evaluate)
    sol = milp.solve(p)
    assert abs(bf[0] - sol["obj"]) <= 1e-9 + 1e-3 * bf[0], (bf[0], sol["obj"])
    t = P.evaluate(p, sol["pick"], sol["res"], sol["real"], sol["keep"])
    assert t is not None and abs(t - sol["obj"]) <= 1e-9 + 1e-3 * t


# ------------------------------------------------------------------------------------------------ solved plans simulate
PLANS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans")


def _small_values(g, seed=0):
    rng = np.random.default_rng(seed)
    vals = {}
    for t in list(g.inputs) + list(g.params):
        shp = tuple(g.axes[a].size for a in g.tensors[t].axes)
        vals[t] = rng.standard_normal(shp) * (0.3 if t in g.params else 1.0)
        if t.startswith("g"):
            vals[t] = 1.0 + 0.1 * rng.standard_normal(shp)
    return vals


@pytest.mark.parametrize("name", ["w1fwd_8_full", "w2fwd_8_full", "w1fwd_2x4_full", "w1fwd_4x2_full",
                                  "w2fwd_2x4_full", "w2fwd_4x2_full", "l70_S1024_8_full_1n", "l70_S1024_2x4_full_1n",
                                  "l70_S1024_4x2_full_1n", "l70_S4096_2x4_full_1n", "l70_S4096_4x2_full_1n"])
def test_solved_plan_simulates(name):
    """the solver's own plan (tilings incl. serial loops, residents, input layouts, step realizations) run by the numpy
    simulator on a small layer of the same structure matches the fp64 reference"""
    import json
    from types import SimpleNamespace
    from autokernel.mesh.schedule import Assignment
    from autokernel.mesh.sim import simulate
    from autokernel.search.export import layout_from_json, tiling_from_json
    path = os.path.join(PLANS, f"{name}.json")
    if not os.path.exists(path):
        pytest.skip("fixture plan missing")
    d = json.load(open(path))
    mesh = (("a", 2), ("b", 4)) if "_2x4_" in name else ((("a", 4), ("b", 2)) if "_4x2_" in name else (("u", 8),))
    if name.startswith("l70"):
        from autokernel.workloads.llama import build as llama
        g = llama(B=8, S=16, e=32, h=8, d=4, f=64, mesh=mesh)
    else:
        g = build(L=1, M=64, e=32, h=8, d=4, f=64, mesh=mesh)
    til = {op: tiling_from_json(t) for op, t in d["tilings"].items()}
    res = {w: layout_from_json(w, lay) for w, lay in d["resident"].items()}
    inl = {t: layout_from_json(t, lay) for t, lay in d["input_layouts"].items()}
    sr = {op: StepReal(r["route"], r["merge_site"]) for op, r in d.get("step_real", {}).items()}
    s = simulate(g, Assignment(til, res, inl, step_real=sr), _small_values(g), atol=1e-8)
    assert len(s.steps_run) == sum(1 for t in til.values() if t.mesh_serial)
