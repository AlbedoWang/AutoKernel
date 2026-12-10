"""The two-stage search's M1 parts on C4's small instance (the full-layer plan): coarsening (coarsen.py), the
symmetric-dims dedupe of the skeletons (space.py), the spatial space (spatial.py).
  coarsening: every op in one MacroOp, contracting ops alone, every multi-op MacroOp convex in the op graph, no class
    it makes and reads leaking out, one splittable axis set, its reducing members' reduction axes forbidden, every
    internal class single-producer and computed under the same G' as its readers;
  lossless unpack: every expert program of experts.py maps to a macro program whose unpacked program has the expert's
    families (kernels aside), lowered and checked (T4);
  macro_compute_price: S1's compute nodes of a MacroOp's members, per device, equal its net compute and saving;
  symmetric dedupe: the tuples of an op without an axis cut by several dims are the same with and without it; every
    dropped tuple's canonical form is kept, with the same op signature entry when the tuple is spatial only or the op
    is not causal.  NOT asserted, because they do not hold (fullayer/m1 report): a causal op's dropped tuples with time
    digits can have an op entry no kept tuple has (the order of an axis's digits across dims changes which device's
    blocks the mask removes; m1_lost.py), and inside a program a dropped order on one op is a different lowered
    program from its canonical form (its neighbours keep theirs: a relayout between them; m1_mixed.py);
  spatial space: every MacroOp with a causal axis has plain and zigzag options, every option's member families are
    legal, programs drawn from the options lower and check, every interface pair is priced;
  Stage 1 (spatial_milp.py): the MILP with a skeleton's program fixed bounds its S1 from below; the static SPMD
    baseline's objective is the additive sum recomputed from the SpatialSpace.
"""
import random
from collections import defaultdict
from dataclasses import replace

import pytest

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks, _Run, price
from proto.ir_study.common.signature import CONTRACTING
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as S
from proto.ir_study.ir_c.coarsen import _branches, coarsen, macro_compute_price, macro_program, member_family, unpack
from proto.ir_study.ir_c.ir import TIME, Family, Program, check_family
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import US
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, additive_value, solve_pareto_skeletons, static_spmd

CASE = "C4"


@pytest.fixture(scope="module")
def cs():
    return case(CASE)


@pytest.fixture(scope="module")
def cg(cs):
    return coarsen(cs)


def test_coarsening_rules(cs, cg):
    g = cs.g
    readers, made = defaultdict(set), {}
    for op in cs.ops:
        for t in g.op_by_name(op).inputs:
            readers[t].add(op)
        made[op] = {cs.class_of[t] for t in g.op_by_name(op).outputs}
    succ = {op: {c for t in made[op] for c in readers[t]} for op in cs.ops}
    assert sorted(x for m in cg.macros for x in m.ops) == sorted(cs.ops)
    branch = _branches(cs)
    for m in cg.macros:
        assert all(cg.op_to_macro[x] == m.name for x in m.ops)
        if any(g.op_by_name(x).kind in CONTRACTING for x in m.ops):
            assert len(m.ops) == 1 and m.is_contracting
        if len(m.ops) == 1:
            continue
        M = set(m.ops)
        for x in M:                                                         # (d) convex
            todo, seen = [y for y in succ[x] if y not in M], set()
            while todo:
                y = todo.pop()
                assert y not in M, (m.name, x, y)
                if y not in seen:
                    seen.add(y)
                    todo.extend(succ[y])
        inner = {t for x in M for t in made[x] if readers[t] & M}
        for t in inner:                                                     # (a), (b)
            p, = cs.alternatives[t]
            assert t not in g.extraction.residents and t not in cs.inputs and t not in cs.outputs
            assert readers[t] <= M and all(branch[c] == branch[p] for c in readers[t])
        F = set(m.forbidden_spatial_axes)                                   # (e), (c)
        assert all(set(g.op_by_name(x).contract_axes) <= F for x in M)
        assert len({frozenset(S.splittable(g, g.op_by_name(x))) - F for x in M}) == 1
        assert set(m.axes) == set(S.splittable(g, g.op_by_name(m.rep_op))) - F


@pytest.mark.parametrize("mesh", MESHES)
def test_lossless_unpack(cs, cg, mesh):
    """every expert maps to a macro program; unpacked: the expert's families (kernels aside), T4 (common.check)"""
    for label, knobs, make in E.programs(cs, mesh):
        try:
            prog = make()
            lower(cs, mesh, prog)
        except ValueError:                      # not applicable (2-D only, GQA only): experts.py's rows
            continue
        U = unpack(cg, macro_program(cg, prog))
        assert ({f.op: (f.digits, f.merge, dict(f.routes)) for f in U.families} ==
                {f.op: (f.digits, f.merge, dict(f.routes)) for f in prog.families}), (label, knobs)
        assert set(U.fences) == set(prog.fences)
        r = check(cs, lower(cs, mesh, U))
        assert r.ok and max(r.error.values()) <= 1e-9, (label, knobs, r.error, r.violations)


@pytest.mark.parametrize("label", ["ulysses|sp", "tpsp|tpsp", "domino-layer"])
def test_macro_compute_price_is_s1(cs, cg, label):
    mesh = MESHES[1]
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    mp = macro_program(cg, next(mk for lb, _, mk in E.programs(cs, mesh) if lb == label)())
    plan = lower(cs, mesh, unpack(cg, mp))
    run = _Run(cs, plan, blocks, {})
    fam = {f.op: f for f in mp.families}
    checked = 0
    for mc in cg.macros:
        if len(mc.ops) == 1 or mc.name not in fam:
            continue
        net, saving = macro_compute_price(cg, mc, fam[mc.name], blocks, mesh)
        got_n, got_s = defaultdict(float), defaultdict(float)
        for nd in run.nodes:
            if nd.kind == "compute" and any(plan.tasks[i].op in mc.ops for i in nd.tasks):
                got_n[nd.res[0][1]] += nd.dur
                got_s[nd.res[0][1]] += nd.saved
        assert all(saving[d] > 0 for d in range(len(net)))
        assert list(net) == pytest.approx([got_n[d] for d in range(len(net))], rel=1e-12, abs=1e-15), mc.name
        assert list(saving) == pytest.approx([got_s[d] for d in range(len(net))], rel=1e-12, abs=1e-15), mc.name
        checked += 1
    assert checked >= 4


def _canonical(digits):
    spatial = [d for d in digits if d.role not in TIME]
    canon = next(S.orders(tuple(spatial), True))
    where = {i: canon.index(d) for i, d in enumerate(spatial)}
    return canon + tuple(replace(d, shift=tuple(sorted(where[j] for j in d.shift))) for d in digits[len(spatial):])


@pytest.mark.parametrize("mesh", MESHES[1:])
def test_symmetric_dedupe(cs, mesh):
    g = cs.g
    dropped = 0
    for op in cs.ops:
        o = g.op_by_name(op)
        kept = list(S.skeletons(g, o, mesh))
        full = list(S.skeletons(g, o, mesh, symmetric_dims=False))
        keep = set(kept)
        assert keep <= set(full) and len(keep) == len(kept)
        def twice(x):                   # some axis cut by several mesh dims
            return len({d.axis for d in x if d.role not in TIME}) < sum(d.role not in TIME for d in x)
        assert [x for x in full if not twice(x)] == [x for x in kept if not twice(x)]
        for x in full:
            if x in keep:
                continue
            c = _canonical(x)
            assert c in keep, (op, x)
            if not any(d.role in TIME for d in x) or not o.spec.get("causal"):
                assert S.op_entry(g, mesh, Family(op, x)) == S.op_entry(g, mesh, Family(op, c)), (op, x)
            dropped += 1
    assert dropped > 0


@pytest.fixture(scope="module")
def flat(cs, cg):
    """the SpatialSpace of C4 small on the flat mesh, shared by the spatial and Stage 1 tests"""
    m, tab = load("h100x8")
    return SpatialSpace(cg, MESHES[0], m, tab, procs=16)


def test_spatial_options_lower_and_price(cs, cg, flat):
    g, mesh, sp = cs.g, MESHES[0], flat
    dims = dict(mesh)
    for mc in cg.macros:
        opts = sp.options[mc.name]
        assert opts and all(not any(d.role in TIME or d.role == "-" for d in o.digits) for o in opts)
        for o in opts:
            for f in member_family(cg, mc, o.fam).values():
                check_family(g, dims, f)
        causal = [a for a in mc.axes if g.axes[a].has("causal")]
        if causal:
            assert any(o.digits and any(d.zigzag for d in o.digits) for o in opts)
            assert any(o.digits and not any(d.zigzag for d in o.digits) for o in opts)
    for t, prods in sp.prod.items():
        for i in prods:
            for j in sp.need[t]:
                assert (t, i, j) in sp.pairs
    rng = random.Random(0)
    order = set(computed(cs, cs.choice))
    for _ in range(8):
        fams = [rng.choice(sp.options[mc.name]).fam for mc in cg.macros if set(mc.ops) <= order]
        r = check(cs, lower(cs, mesh, unpack(cg, Program(tuple(fams)))))
        assert r.ok and max(r.error.values()) <= 1e-9, (r.error, r.violations)


# ----------------------------------------------------------------------------------------------- Stage 1 (M2)
def test_stage1_bounds_s1(cs, cg, flat):
    """every skeleton of a short Pareto sweep, its program fixed (options, G', weight starts), bounds S1 of its
    unpacked program from below: the Stage 1 MILP's max(T, CE_max) (Gurobi's bound when not proven optimal) <= S1"""
    mesh, sp = MESHES[0], flat
    skeletons, _, _ = solve_pareto_skeletons(sp, lambdas=(0.0, 1.0), k_per_lambda=2, time_limit_per_solve=20.0,
                                             log=lambda *_: None)
    assert skeletons
    view = MacroView(sp, prune=True)                # solve_pareto_skeletons' view: its option indices
    for sk in skeletons:
        milp = SpatialMILP(view)
        milp.fix(sk.sel, sk.mat, sk.z)
        obj, bound, status = milp.bound(60.0)
        params = tuple((w, sp.placements[w][k]) for w, k in sk.z.items())
        s1 = price(cs, lower(cs, mesh, replace(sk.program, params=params)), sp.m, sp.tab, sp.blocks).makespan * US
        assert (obj if status == 2 else bound) <= s1 * (1 + 1e-9), (sk.sel, obj, bound, s1)


@pytest.mark.parametrize("prune", [False, True])
def test_static_spmd_objective_is_additive(flat, prune):
    """the static SPMD baseline's objective (default and free G') equals the additive sum recomputed from the
    SpatialSpace: per MacroOp its option's largest per-device compute, per needed transfer its pair's largest busy
    (engine, device), at the smaller of CE / NCCL; the same optimum with and without Stage 1's dominance pruning"""
    view = MacroView(flat, prune=prune)
    base = static_spmd(view, log=lambda *_: None)
    for name, rec in base.items():
        comp, comm = additive_value(view, rec["sel"], rec["mat"], rec["z"])
        assert comp + comm == pytest.approx(rec["objective"], rel=1e-9, abs=1e-6), name
        assert not any(d.zigzag for f in rec["macro_program"].families for d in f.digits)
    dflt = set(computed(flat.case, flat.case.choice))
    assert {f.op for f in base["default"]["program"].families} == dflt
