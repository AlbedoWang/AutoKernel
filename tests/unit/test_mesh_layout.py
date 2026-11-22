"""CPU tests: projection, rule table, transposition theorem, both example points in the
enumerated space, numpy simulation of points A / B / ring / split-k attention / deferred merge, memory
identities, legality rejections, enumeration counts, schedule windows.
usage: python -m pytest tests/unit/test_mesh_layout.py   (or python -m tests.unit.test_mesh_layout)"""
import itertools

import numpy as np


from autokernel.mesh import candidates as E  # noqa: E402
from autokernel.mesh.autodiff import backward  # noqa: E402
from autokernel.mesh.ir import BLOCK, ZIGZAG, Illegal, P, R, S, State, Tiling, bytes_local, check_tiling, layout_of, replicated, sharded  # noqa: E402
from autokernel.mesh.reshard import Prim, Reshard, prim_1d, reshard, reshard_bytes, transpose, transpose_prim  # noqa: E402
from autokernel.mesh.schedule import Assignment, Realization, derive_transfers, memory_profile, order, split_phases, volume_cost  # noqa: E402
from tests.helpers.reshard_sim import simulate  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402

U = "u"


def T(op, a=None, d=BLOCK, ap=()):
    return Tiling("mesh", op, (((U, a, d),) if a else ()), accept_partial=ap)


def fwd_kind(name):
    """forward op family of an op name (fwd or its derived bwd/acc op)"""
    if name.startswith("acc_"):
        return "acc"
    if name.startswith("opt_"):
        return "opt"
    n = name[1:] if name.startswith("d") and not name.startswith("down") else name
    if name.startswith("ddown"):
        n = "down"
    return n.split("_")[0]


def point(g, kind, zig=False):
    """reference assignments: A = AutoParallel A2A path, B = Megatron TP+SP, C = plain TP (deferred merge),
    K = attention contracted over keys (split-KV / flash-decoding)"""
    A = {"norm1": "s", "q": "h", "k": "h", "v": "h", "attn": "h", "wo": "s", "add1": "s", "norm2": "s", "up": "s",
         "gate": "s", "act": "s", "down": "s", "add2": "s", "acc": "s"}
    B = dict(A, wo="h", up="f", gate="f", act="f", down="f")
    C = dict(B, norm1=None, add1=None, norm2=None, add2=None, acc=None)
    K = dict(A, attn="k")
    tab = dict(A=A, B=B, C=C, K=K)[kind]
    til, res = {}, {}
    for o in g.ops:
        if o.phase == "opt":
            continue
        fk = fwd_kind(o.name)
        a = tab[fk]
        ap = ()
        if kind == "C" and fk in ("add1", "add2"):
            ap = ((U, o.inputs[1]),)                   # Y / Z arrive partial; the add defers the merge
        d = ZIGZAG if (zig and a == "s" and fk in ("attn",)) else BLOCK
        til[o.name] = T(o.name, a, d, ap)
    for w in g.params:
        ax = g.tensors[w].axes
        if kind in ("A", "K"):
            res[w] = sharded(g, w, U, "h") if w.startswith(("Wq", "Wk", "Wv")) else \
                (sharded(g, w, U, ax[0]) if w.startswith("W") else replicated(g, w))
        else:
            res[w] = sharded(g, w, U, "h") if w.startswith(("Wq", "Wk", "Wv", "Wo")) else \
                (sharded(g, w, U, "f") if w.startswith(("Wup", "Wgate", "Wdown")) else replicated(g, w))
    inl = {t: (sharded(g, t, U, "s") if kind != "C" else replicated(g, t)) for t in g.inputs}
    return Assignment(til, res, inl)


def small():
    g = build(L=1, M=16, e=16, h=4, d=4, f=32)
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


# ------------------------------------------------------------------------------------------------ tests
def test_rule_table():
    states = [R, S("a"), S("a", ZIGZAG), S("b"), P("sum"), P("lse")]
    n_ok = 0
    for s1, s2 in itertools.product(states, states):
        try:
            p = prim_1d(U, s1, s2)
        except Illegal:
            assert (s1.kind in ("R", "S") and s2 == P("lse")) or (s1.kind == "S" and s2 == P("sum")) or \
                (s1 == P("lse") and s2.kind == "P") or (s1 == P("sum") and s2 == P("lse")), (s1, s2)
            continue
        n_ok += 1
        if s1 == s2:
            assert p.kind == "identity"
        # transpose is an involution except on the free slice (R->S), whose adjoint is an all-gather
        if p.kind not in ("slice", "embed"):          # free views: slice -> AG -> RS, embed -> id/slice
            assert transpose_prim(transpose_prim(p)) == p, p
    assert prim_1d(U, S("a"), S("b")).kind == "all_to_all"
    assert prim_1d(U, S("a"), S("a", ZIGZAG)).kind == "permute"
    assert prim_1d(U, P("sum"), S("a")).kind == "reduce_scatter"
    assert prim_1d(U, P("sum"), R).kind == "all_reduce"
    assert prim_1d(U, S("a"), R).kind == "all_gather"
    assert prim_1d(U, R, S("a")).kind == "slice"
    assert prim_1d(U, P("lse"), R).kind == "local_merge"
    assert transpose_prim(prim_1d(U, S("a"), R)).kind == "reduce_scatter"
    assert transpose_prim(prim_1d(U, S("a"), S("b"))) == Prim("all_to_all", U, "b", "a", dist="block", dist2="block")
    print(f"rule table: {n_ok} legal pairs")


def test_bytes():
    g = small()
    N = g.nbytes("O_0")
    lo = sharded(g, "O_0", U, "h")
    ls = sharded(g, "O_0", U, "s")
    assert abs(reshard_bytes(g, reshard(g, lo, ls)) - N / 4) < 1e-9          # A2A: (f-1)/f^2
    assert abs(reshard_bytes(g, reshard(g, lo, replicated(g, "O_0"))) - N / 2) < 1e-9   # AG
    lp = replicated(g, "O_0").with_state(U, P("sum"))
    assert abs(reshard_bytes(g, reshard(g, lp, ls)) - N / 2) < 1e-9          # RS
    assert abs(reshard_bytes(g, reshard(g, lp, replicated(g, "O_0"))) - N) < 1e-9  # AR = 2(f-1)/f
    # memory identities: shards sum to the global, replicas hold f x
    assert bytes_local(g, lo) * 2 == N and bytes_local(g, replicated(g, "O_0")) == N
    print("bytes: ok")


def test_both_points_enumerated():
    g = small()
    for o in g.ops:
        if o.phase == "opt":
            continue
        cands = E.tilings(g, o)
        for kind in "ABCK":
            t = point(g, kind).tilings[o.name]
            assert t in cands, (kind, o.name, t.describe(), [c.describe() for c in cands])
    fwd = [o for o in g.ops if o.phase == "fwd"]
    counts = {o.name: len(E.tilings(g, o, deferred=False)) for o in fwd}
    # expected counts, zigzag included for every op on a causal axis (W2, 2026-11-09): norm 4 (repl, s, s zz, e),
    # einsum q/k/v 5, attn 5+ (repl, s, s zz, k, h) [+ k zz], wo 5, add 4 ...
    assert counts["q_0"] == 5 and counts["wo_0"] == 5 and counts["add1_0"] == 4 and counts["norm1_0"] == 3, counts   # norm on e: illegal since 2026-11-11 (row reduction without a merge)
    assert counts["attn_0"] >= 5, counts
    print("enumeration:", counts)


def _transposed(layout):
    """the gradient's layout of a value held in `layout`: a replicated value's gradient is a partial sum, a partial
    sum's gradient replicated, a shard stays the same shard"""
    out = []
    for u, st in layout.per_unit:
        out.append((u, P("sum") if st.kind == "R" else R if st.kind == "P" else st))
    return tuple(out)


def test_transposition():
    """every backward transfer is the transpose of a forward transfer (tied tilings), for points A and B: block
    transfers (mesh/transfer.py) from the transposed destination to the transposed source"""
    g = small()
    for kind in "AB":
        asg = point(g, kind)
        trs = derive_transfers(g, asg)
        by_prod = {}
        for tr in trs:
            by_prod.setdefault((tr.producer, tr.tensor), []).append(tr)
        checked = 0
        for c in [o for o in g.ops if o.phase == "fwd"]:
            for t in c.inputs:
                prod = g.producer(t)
                pk = prod.name if prod else (f"param:{t}" if t in g.params else "input")
                fwd_tr = [tr for tr in by_prod.get((pk, t), []) if c.name in tr.consumers]
                if not fwd_tr or fwd_tr[0].identity:
                    continue
                # the backward op of consumer c w.r.t. input t and the gradient tensor it emits
                bop = next((o for o in g.ops if o.phase == "bwd" and o.name == f"d{c.name}_{t}"), None)
                if bop is None and c.kind == "attention":
                    bop = g.op_by_name(f"d{c.name}")
                if bop is None:
                    continue                                   # elementwise alias (no op) or multi-output bwd
                gt = bop.outputs[c.inputs.index(t)] if c.kind == "attention" else bop.outputs[0]
                btr = by_prod.get((bop.name, gt), [])
                assert btr, (kind, c.name, t, gt)
                fwd, bwd = fwd_tr[0].rs, btr[0].rs
                assert (bwd.src.per_unit, bwd.dst.per_unit) == (_transposed(fwd.dst), _transposed(fwd.src)), \
                    (kind, c.name, t, fwd.describe(), bwd.describe())
                checked += 1
        assert checked >= 3, checked
        desc = {tr.tensor: tr.rs.pattern for tr in trs if not tr.identity}
        if kind == "A":
            assert desc["O_0"] == desc["dO_0"] == "all_to_all", desc
            assert desc["Wo_0"] == "all_gather" and desc["dWo_0"] == "reduce_scatter", desc
        else:
            assert desc["Y_0"] == desc["Z_0"] == "reduce_scatter" and desc["Xn_0"] == "all_gather", desc
        print(f"transposition {kind}: {checked} grad transfers match")


def test_simulation():
    g = small()
    vals = values_for(g)
    for kind, zig in (("A", False), ("B", False), ("C", False), ("K", False), ("A", True)):
        asg = point(g, kind, zig)
        ref, n = simulate(g, asg, vals, atol=1e-8)
        print(f"simulate {kind}{' zigzag' if zig else ''}: {n} reshards, all tensors match")


def test_legality():
    g = small()
    bad = [
        lambda: check_tiling(g, T("norm1_0", "s", ap=((U, "X0"),))),           # partial into a nonlinear op
        lambda: check_tiling(g, T("q_0", "d")),                                  # inner axis
        lambda: check_tiling(g, T("q_0", "e", ZIGZAG)),                           # zigzag on non-causal axis
        lambda: prim_1d(U, R, P("lse")),                                          # cannot embed into an lse partial
        lambda: prim_1d(U, P("lse"), P("lse")),                                   # lse must merge immediately
    ]
    for f in bad:
        try:
            f()
        except Illegal:
            continue
        raise AssertionError("accepted an illegal configuration")
    print("legality: ok")


def test_memory_and_windows():
    g = small()
    asg = point(g, "A")
    trs = split_phases(g, derive_transfers(g, asg), asg)
    seq = order(g)
    mem0 = memory_profile(g, asg, trs)
    # prefetch depth 2 on the Wo gather: its buffer appears two segments earlier
    key = next(tr.key for tr in trs if tr.tensor == "Wo_0" and "wo_0" in tr.consumers)
    asg2 = Assignment(asg.tilings, asg.resident, asg.input_layouts, {key: Realization("async", depth=2)})
    trs2 = split_phases(g, derive_transfers(g, asg2), asg2)
    mem2 = memory_profile(g, asg2, trs2)
    c = seq.index("wo_0")
    assert mem2[c - 2] > mem0[c - 2] and mem2[c - 1] > mem0[c - 1] and abs(mem2[c] - mem0[c]) < 1e-9
    # recompute removes a saved activation's bytes from the forward->backward span
    asg3 = Assignment(asg.tilings, asg.resident, asg.input_layouts, recompute={"Ha_0"})
    mem3 = memory_profile(g, asg3)
    assert max(mem3) <= max(mem0) and sum(mem3) < sum(mem0)
    # one all-gather of Xn feeds q, k, v
    xn = [tr for tr in trs if tr.tensor == "Xn_0" and str(tr.dst) == "u:R"]
    assert len(xn) == 2 and set(xn[0].consumers) == {"q_0", "k_0", "v_0"}, [(t.consumers, t.kind) for t in xn]
    print(f"memory: peak A {max(mem0) / 1e3:.1f} KB, prefetch window ok, recompute ok, shared transfer ok")


def test_volume_points():
    g = build(L=1)
    backward(g)
    v = {}
    for kind in "ABC":
        asg = point(g, kind)
        trs = split_phases(g, derive_transfers(g, asg), asg)
        v[kind] = volume_cost(g, trs) / 1e6
    print("volume MB (fwd+bwd, incl. weight gathers): " + ", ".join(f"{k} {x:.0f}" for k, x in v.items()))


if __name__ == "__main__":
    test_rule_table()
    test_bytes()
    test_both_points_enumerated()
    test_transposition()
    test_legality()
    test_simulation()
    test_memory_and_windows()
    test_volume_points()
    print("ALL OK")
