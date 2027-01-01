"""The two-stage search's M1 parts on llama_prefill's small instance (the full-layer plan): coarsening (coarsen.py), the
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

Stage 2 (merged from test_twostage_stage2.py, the plan naming one file): Stage 2 of the two-stage search (lns.py:
Moves, search_stage2) on llama_prefill's small instance, mesh 2x4, with non-expert seeds (lns.random_macro_program:
SpatialSpace's spatial options; Stage 1's skeletons replace them after M2):
  seeds: no seed's signature (lns.own_signature) is an expert's (lns.expert_signatures);
  moves: every program an operator returns has legal member families (ir.check_family) and differs from its input;
    M1_TimeRoute writes time digits on a contracting MacroOp, M2_Propagate carries them to a neighbour, M3_Zigzag
    flips a whole chain; the programs the moves return lower and pass common.check;
  M5_Fence / M6_BlockReshard (fullayer/m3b): every program they return differs from its input, has legal member
    families and at most one fence, lowers and passes common.check; one rng seed gives the same moves twice; an M6
    move changes at most max(REGION_SIZES) MacroOps;
  search: every returned candidate lowers and passes common.check (error <= 1e-9) and T4 on #1 is ok; two runs with
    one seed return the same candidates and the same per-round trace (stopped by the stall rule, budget not
    reached; for time the module's NEIGHBOURS / STALL_ROUNDS lowered and the periodic M4 off: M4 runs at init and on
    the final top only).
The small instance's prices test the mechanics only (no measured attention rows): no S1 value is asserted.
"""
import random
from collections import defaultdict
from dataclasses import replace

import pytest

from autokernel.price.machine import load
from workloads.cases import MESHES, case
from autokernel.compiler.check import check
from autokernel.compiler.cost import Blocks, ScheduledGraph as _Run, price
from autokernel.compiler.ir.signature import CONTRACTING
from tests.compiler import experts as E
from tests.compiler import search_helpers as lns
from autokernel.compiler.search import space as S
from autokernel.compiler.search.coarsen import _branches, coarsen, macro_compute_price, macro_program, member_family, unpack
from autokernel.compiler.ir.block import TIME, OpMapping, BlockProgram, check_family, timed
from autokernel.compiler.lower import computed, lower
from autokernel.compiler.search.milp import US
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.compiler.search.spatial_milp import MacroView, SpatialMILP, additive_value, solve_pareto_skeletons, static_spmd

CASE = "llama_prefill"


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
        assert ({f.op: (f.splits, f.reduction, dict(f.routing)) for f in U.mappings} ==
                {f.op: (f.splits, f.reduction, dict(f.routing)) for f in prog.mappings}), (label, knobs)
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
    fam = {f.op: f for f in mp.mappings}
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
                assert S.op_entry(g, mesh, OpMapping(op, x)) == S.op_entry(g, mesh, OpMapping(op, c)), (op, x)
            dropped += 1
    assert dropped > 0


@pytest.fixture(scope="module")
def flat(cs, cg):
    """the SpatialSpace of llama_prefill small on the flat mesh, shared by the spatial and Stage 1 tests"""
    m, tab = load("h100x8")
    return SpatialSpace(cg, MESHES[0], m, tab, procs=16)


def test_spatial_options_lower_and_price(cs, cg, flat):
    g, mesh, sp = cs.g, MESHES[0], flat
    dims = dict(mesh)
    for mc in cg.macros:
        opts = sp.options[mc.name]
        assert opts and all(not any(d.role in TIME or d.role == "-" for d in o.splits) for o in opts)
        for o in opts:
            for f in member_family(cg, mc, o.fam).values():
                check_family(g, dims, f)
        causal = [a for a in mc.axes if g.axes[a].has("causal")]
        if causal:
            assert any(o.splits and any(d.zigzag for d in o.splits) for o in opts)
            assert any(o.splits and not any(d.zigzag for d in o.splits) for o in opts)
    for t, prods in sp.prod.items():
        for i in prods:
            for j in sp.need[t]:
                assert (t, i, j) in sp.pairs
    rng = random.Random(0)
    order = set(computed(cs, cs.choice))
    for _ in range(8):
        fams = [rng.choice(sp.options[mc.name]).fam for mc in cg.macros if set(mc.ops) <= order]
        r = check(cs, lower(cs, mesh, unpack(cg, BlockProgram(tuple(fams)))))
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
        s1 = price(cs, lower(cs, mesh, replace(sk.program, parameter_placement=params)), sp.m, sp.tab, sp.blocks).makespan * US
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
        assert not any(d.zigzag for f in rec["macro_program"].mappings for d in f.splits)
    dflt = set(computed(flat.case, flat.case.choice))
    assert {f.op for f in base["default"]["program"].mappings} == dflt


# ----------------------------------------------------------------------------------------------- Stage 2 (M3)
MESH = MESHES[1]
PROCS = 8
TOL = 1e-9


@pytest.fixture(scope="module")
def env():
    cs = case("llama_prefill", "small")
    m, tab = load("h100x8")
    return cs, coarsen(cs), m, tab, Blocks(cs, m, tab)


@pytest.fixture(scope="module")
def seeds(env):
    cs, cg, m, tab, blocks = env
    experts = lns.expert_signatures(cs, MESH, PROCS)
    rng, mv, out = random.Random(1), lns.Moves(cg, MESH), []
    while len(out) < 3:
        mp = lns.random_macro_program(cg, MESH, rng, mv)
        if lns.own_signature(cs, MESH, unpack(cg, mp), m, tab, blocks) not in experts:
            out.append(mp)
    return out, experts


def _checked(cs, prog):
    r = check(cs, lower(cs, MESH, prog))
    return r.ok and max(r.error.values()) <= TOL


def test_seeds_are_not_experts(env, seeds):
    cs, cg, m, tab, blocks = env
    progs, experts = seeds
    assert experts
    assert all(lns.own_signature(cs, MESH, unpack(cg, mp), m, tab, blocks) not in experts for mp in progs)


def test_moves(env, seeds):
    cs, cg, m, tab, blocks = env
    mv, rng = lns.Moves(cg, MESH), random.Random(0)
    base = seeds[0][0]
    fams = {f.op: f for f in base.mappings}
    contracting = [n for n in sorted(fams) if mv.macro(n).is_contracting]
    timed_progs, applied = [], {op: 0 for op in lns.OPERATORS}
    for _ in range(400):
        new, op, status = mv.mutate(base, set(), rng)
        if status != "ok":
            continue
        applied[op] += 1
        assert new != base and all(mv.legal(f) for f in new.mappings), op
        if any(timed(f.splits) for f in new.mappings if f.op in contracting):
            timed_progs.append(new)
    assert all(applied[op] for op in lns.OPERATORS if op != "M2_Propagate"), applied     # M2 needs time digits
    assert timed_progs
    carried = []
    for prog in timed_progs:                    # M2 on the MacroOp M1 gave time digits
        tf = {f.op: f for f in prog.mappings}
        src = next(n for n in contracting if timed(tf[n].splits))
        for _ in range(10):
            out = mv.propagate(tf, src, rng)
            if out:
                assert all(mv.legal(f) and timed(f.splits) for f in out.values())
                carried.append((prog, out))
    assert carried
    prog, out = carried[0]
    for p in (base, prog, replace(prog, mappings=tuple(out.get(f.op, f) for f in prog.mappings))):
        assert _checked(cs, unpack(cg, p))


def _draws(mv, prog, op, seed, n):
    """the programs of n draws of operator `op` on prog (its targets uniform), rng seeded"""
    rng, fams, out = random.Random(seed), {f.op: f for f in prog.mappings}, []
    names = [x for x in sorted(fams) if mv.eligible(op, fams, x)]
    for _ in range(n):
        name = rng.choice(names)
        if op == "M5_Fence":
            out.append(replace(prog, fences=mv.fence(prog, name)))
            continue
        new = mv.reshard(fams, name, rng)
        out.append(new and replace(prog, mappings=tuple(new.get(f.op, f) for f in prog.mappings)))
    return out


@pytest.mark.parametrize("op", ["M5_Fence", "M6_BlockReshard"])
def test_m5_m6(env, seeds, op):
    cs, cg, m, tab, blocks = env
    mv, base = lns.Moves(cg, MESH), seeds[0][0]
    progs = _draws(mv, base, op, 3, 40)
    assert progs == _draws(mv, base, op, 3, 40)
    got = [p for p in progs if p is not None]
    assert got
    for p in got:
        assert p != base and len(p.fences) <= 1 and all(mv.legal(f) for f in p.mappings)
        if op == "M6_BlockReshard":
            changed = [f for f, g in zip(p.mappings, base.mappings) if f != g]
            assert 0 < len(changed) <= max(lns.REGION_SIZES)
    for p in {lns.canonical(p): p for p in got[:4]}.values():
        assert _checked(cs, unpack(cg, p))


def test_search_small(env, seeds, monkeypatch):
    cs, cg, m, tab, blocks = env
    monkeypatch.setattr(lns, "NEIGHBOURS", 8)
    monkeypatch.setattr(lns, "STALL_ROUNDS", 1)
    monkeypatch.setattr(lns, "M4_EVERY", 10 ** 9)
    runs = [lns.search_stage2(cg, MESH, m, tab, seeds[0], beam_width=2, budget_seconds=3600.0, procs=PROCS, seed=7)
            for _ in range(2)]
    (cands, trace), (cands2, trace2) = runs
    assert cands and trace["final"]["stop"] == "stall"
    assert [(c.sig_hash, c.s1_ms) for c in cands] == [(c.sig_hash, c.s1_ms) for c in cands2]
    keep = ("best_s1_ms", "evaluations", "illegal_family", "illegal_priced", "seen", "by_operator")
    assert [{k: r[k] for k in keep} for r in trace["rounds"]] == [{k: r[k] for k in keep} for r in trace2["rounds"]]
    assert all(_checked(cs, c.unpacked) for c in cands)
    assert trace["t4"]["applicable"] and trace["t4"]["ok"]
