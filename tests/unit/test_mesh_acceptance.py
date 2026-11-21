"""Acceptance of the mesh-level IR:
  1. the motivation experiment's 10 plans (t8 / t4 / t2 / t1 and the per-sublayer hybrids aXmY) are enumerated
     points of a 2-D mesh (2 x 4 or 4 x 2: the one whose low dim is the plan's TP group, so groups are contiguous ranks
     as in the harness), derive the transfers the hand-written harness issues, and simulate correctly;
  2. Mercury's mesh-level attention choices (parallelize B / H / S_q / S_kv onto mesh dims, ring shift of S_kv,
     ring_divide) are points of the candidate set on 1-D and 2-D meshes;
  3. with the serial loop off and a 1-D mesh, candidates and residents equal the frozen reference of the original
     single-mesh-dimension implementation (tests/fixtures/reference_1d_candidates.json), and every per-dim reshard of the
     reference points derives the same collective as the block-level transfer."""
import itertools
import os

import numpy as np
import pytest

from autokernel.mesh import candidates as C
from autokernel.mesh.ir import BLOCK, Graph, Layout, Mesh, R, S, Tiling, check_tiling, layout_of, replicated
from autokernel.mesh.schedule import Assignment
from autokernel.mesh.sim import simulate
from autokernel.mesh.transfer import derive_transfer
from autokernel.workloads.llama import build as llama

D2 = ("a", "b")
MESHES = {"2x4": (("a", 2), ("b", 4)), "4x2": (("a", 4), ("b", 2))}
GROUPS = {"2x4": {8: D2, 4: ("b",), 2: ("a",), 1: ()}, "4x2": {8: D2, 4: ("a",), 2: ("b",), 1: ()}}
SHAPE_OF = {"t8": "2x4", "t4": "2x4", "t2": "4x2", "t1": "2x4", "a4m8": "2x4", "a2m8": "4x2", "a2m4": "2x4",
            "a1m8": "2x4", "a1m4": "2x4", "a1m2": "4x2"}
PLANS = ("t8", "t4", "t2", "t1", "a4m8", "a2m8", "a2m4", "a1m8", "a1m4", "a1m2")
ATTN_OPS = ("q", "k", "v", "attn", "wo")
MLP_OPS = ("up", "gate", "act", "down")


def parse(plan):
    if plan.startswith("t"):
        t = int(plan[1:])
        return t, t
    return int(plan[1]), int(plan[3])


def motivation_assignment(g, plan):
    ta, tm = parse(plan)
    GROUP = GROUPS[SHAPE_OF[plan]]
    D3 = D2
    til = {}
    for o in g.ops:
        fam = o.name.split("_")[0]
        if fam in ATTN_OPS or fam in MLP_OPS:
            t = ta if fam in ATTN_OPS else tm
            G = GROUP[t]
            data = tuple(u for u in D3 if u not in G)
            a = "h" if fam in ATTN_OPS else "f"
            mp = [(u, "b", BLOCK) for u in data] + [(u, a, BLOCK) for u in G]
            til[o.name] = Tiling("mesh", o.name, tuple(sorted(mp)))
        else:
            til[o.name] = Tiling("mesh", o.name, tuple((u, "b", BLOCK) for u in D3))       # rank r owns sequence r
    res = {}
    for w in g.params:
        # 1/N parameter memory: the TP axis over the TP group, the model axis over the data dims (the weight gather
        # across groups is then an all-gather of e-shards).  NB a single axis sharded over all dims (S(h) on a, b, c)
        # nests the dims in mesh order, so gathering over the high dim a only would not be a library all-gather.
        if w.startswith(("Wq", "Wk", "Wv", "Wo", "Wup", "Wgate", "Wdown")):
            fam_t = ta if w.startswith(("Wq", "Wk", "Wv", "Wo")) else tm
            a = "h" if w.startswith(("Wq", "Wk", "Wv", "Wo")) else "f"
            G = GROUP[fam_t]
            res[w] = Layout(w, "mesh", tuple((u, S(a) if u in G else S("e")) for u in D2))
        else:
            res[w] = replicated(g, w)
    inl = {t: Layout(t, "mesh", tuple((u, S("b")) for u in D2)) for t in g.inputs}
    return Assignment(til, res, inl)


def values_for(g, seed=0):
    rng = np.random.default_rng(seed)
    vals = {}
    for t in list(g.inputs) + list(g.params):
        shp = tuple(g.axes[a].size for a in g.tensors[t].axes)
        vals[t] = rng.standard_normal(shp) * (0.3 if t in g.params else 1.0)
        if t.startswith("g"):
            vals[t] = 1.0 + 0.1 * rng.standard_normal(shp)
    return vals


@pytest.mark.parametrize("plan", PLANS)
def test_motivation_plans(plan):
    g = llama(B=8, S=8, e=16, h=8, d=4, f=32, mesh=MESHES[SHAPE_OF[plan]])
    GROUP = GROUPS[SHAPE_OF[plan]]
    asg = motivation_assignment(g, plan)
    for o in g.ops:
        assert asg.tilings[o.name] in C.tilings(g, o), (plan, o.name, asg.tilings[o.name].describe())
    for w, lay in asg.resident.items():
        assert lay in C.resident_layouts(g, w), (plan, w, str(lay))
    s = simulate(g, asg, values_for(g), atol=1e-8)
    ta, tm = parse(plan)
    seen = {(t, tr.pattern, tr.group) for t, tr in s.transfers if not tr.identity}
    for t_, ops, inp, out, a in ((ta, ATTN_OPS, "Xn_0", "Y_0", "h"), (tm, MLP_OPS, "X2n_0", "Z_0", "f")):
        G = GROUP[t_]
        data = tuple(u for u in D2 if u not in G)
        if G:
            # sequence-parallel activations: all-gather in, reduce-scatter out, over the TP group only.  A TP group on
            # the high dim of the mesh (a2m4's attention on 2 x 4) is not a contiguous block of the residual's sequence
            # order: its activations move point to point (general) instead of by a library collective
            ok_ag = "general" if (len(G) == 1 and G[0] == "a" and t_ != 8 and plan == "a2m4") else "all_gather"
            ok_rs = "general" if ok_ag == "general" else "reduce_scatter"
            assert any(t == inp and p in (ok_ag,) and set(grp) <= set(D2) for t, p, grp in seen), (plan, inp, sorted(seen))
            assert any(t == out and p in (ok_rs,) for t, p, grp in seen), (plan, out, sorted(seen))
            if ok_ag == "all_gather":
                assert (inp, "all_gather", G) in seen and (out, "reduce_scatter", G) in seen, (plan, sorted(seen))
        else:
            assert not any(t == inp for t, _, _ in seen) and not any(t == out for t, _, _ in seen), (plan, sorted(seen))
        weights = [w for w in g.params if w.startswith(("Wq", "Wk", "Wv", "Wo") if a == "h" else ("Wup", "Wgate", "Wdown"))]
        for w in weights:
            if data:
                assert (w, "all_gather", data) in seen, (plan, w, sorted(seen))    # weight gather across the groups
            else:
                assert not any(t == w for t, _, _ in seen), (plan, w)


# ------------------------------------------------------------------------------------------------ Mercury
def attention_only(mesh):
    g = Graph("attn", Mesh(tuple(mesh)))
    g.axis("b", 4)
    g.axis("s", 16, flags=("causal",))
    g.axis("k", 16, flags=("causal",))
    g.axis("h", 4)
    g.axis("d", 8, flags=("inner",))
    for t in ("Q", "K", "V"):
        g.tensor(t, ("b", "s", "h", "d"), role="input")
    g.tensor("O", ("b", "s", "h", "d"))
    g.tensor("L", ("b", "s", "h"), dtype="fp32")
    g.op("attn", "attention", ("Q", "K", "V"), ("O", "L"), contract=("k",),
         spec=dict(causal=True, merge={"k": "lse"}, rename={"K": {"s": "k"}, "V": {"s": "k"}}, stats=("L",)))
    g.outputs = ["O"]
    return g


def mercury_programs(mesh_dims):
    """Mercury's mesh-level choices for attention: each of B, H, S_q, S_kv parallelized over a (possibly empty,
    disjoint) set of mesh dims; S_kv, if not parallelized, may instead be ring-shifted along the dims of S_q, with
    ring_divide c"""
    names = [n for n, _ in mesh_dims]
    out = []
    for assign in itertools.product(["-", "b", "h", "s", "k"], repeat=len(names)):
        mp = tuple((u, a, BLOCK) for u, a in zip(names, assign) if a != "-")
        out.append(("parallel", mp, ()))
        sdims = tuple(u for u, a in zip(names, assign) if a == "s")
        if sdims and "k" not in assign:
            for c in (1, 2, 4):
                out.append(("ring", mp, (("k", c, sdims, BLOCK),)))
    return out


@pytest.mark.parametrize("mesh", [(("u", 2),), (("a", 2), ("b", 2))])
def test_mercury_points(mesh):
    g = attention_only(mesh)
    op = g.op_by_name("attn")
    cands = set(C.tilings(g, op, serial=True))
    progs = mercury_programs(mesh)
    for kind, mp, ser in progs:
        t = Tiling("mesh", "attn", mp, ser)
        assert t in cands, (kind, t.describe())
    print(f"mesh {mesh}: {len(progs)} Mercury mesh-level programs, all in the {len(cands)}-tiling candidate set")


# ------------------------------------------------------------------------------------------- 1-D regression (frozen)
REFERENCE_1D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures",
                            "reference_1d_candidates.json")


def test_regression_1d_candidates():
    import json
    from autokernel.mesh.autodiff import backward
    from autokernel.workloads.transformer_layer import build
    ref = json.load(open(REFERENCE_1D))
    g = build(L=1, M=16, e=16, h=4, d=4, f=32)
    backward(g)
    assert [o.name for o in g.ops] == [o["name"] for o in ref["ops"]]
    for o, r in zip(g.ops, ref["ops"]):
        if o.phase == "opt":
            continue
        b = sorted(t.describe() for t in C.tilings(g, o))
        assert r["tilings"] == b, (o.name, r["tilings"], b)
    assert sorted(g.params) == sorted(ref["resident"])
    for w in g.params:
        b = sorted(str(x) for x in C.resident_layouts(g, w))
        assert ref["resident"][w] == b, (w, ref["resident"][w], b)


PRIM_TO_PATTERN = {"all_gather": "all_gather", "reduce_scatter": "reduce_scatter", "all_reduce": "all_reduce",
                   "all_to_all": "all_to_all", "permute": "permute", "slice": "slice"}


def test_regression_1d_transfers():
    from autokernel.mesh.schedule import derive_transfers
    from tests.unit.test_mesh_layout import point, small
    g = small()
    for kind in "ABCK":
        asg = point(g, kind)
        for tr in derive_transfers(g, asg):
            steps = [p for p in tr.rs.steps if p.kind not in ("identity", "embed")]
            if not steps:
                continue
            (p,) = steps
            new = derive_transfer(g, tr.tensor, tr.src, tr.dst)
            if p.kind == "local_merge":
                assert new.merge == "lse" and new.pattern in ("all_reduce", "reduce_scatter"), (kind, tr.tensor, new.describe())
            else:
                assert new.pattern == PRIM_TO_PATTERN[p.kind], (kind, tr.tensor, p.kind, new.describe())
