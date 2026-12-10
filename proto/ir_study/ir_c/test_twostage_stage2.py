"""Stage 2 of the two-stage search (lns.py: Moves, search_stage2) on C4's small instance, mesh 2x4, with non-expert
seeds (lns.random_macro_program: SpatialSpace's spatial options; Stage 1's skeletons replace them after M2):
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
The small instance's prices test the mechanics only (no measured attention rows): no S1 value is asserted."""
import random
from dataclasses import replace

import pytest

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen, unpack
from proto.ir_study.ir_c.ir import timed
from proto.ir_study.ir_c.lower import lower

MESH = MESHES[1]
PROCS = 8
TOL = 1e-9


@pytest.fixture(scope="module")
def env():
    cs = case("C4", "small")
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
    fams = {f.op: f for f in base.families}
    contracting = [n for n in sorted(fams) if mv.macro(n).is_contracting]
    timed_progs, applied = [], {op: 0 for op in lns.OPERATORS}
    for _ in range(400):
        new, op, status = mv.mutate(base, set(), rng)
        if status != "ok":
            continue
        applied[op] += 1
        assert new != base and all(mv.legal(f) for f in new.families), op
        if any(timed(f.digits) for f in new.families if f.op in contracting):
            timed_progs.append(new)
    assert all(applied[op] for op in lns.OPERATORS if op != "M2_Propagate"), applied     # M2 needs time digits
    assert timed_progs
    carried = []
    for prog in timed_progs:                    # M2 on the MacroOp M1 gave time digits
        tf = {f.op: f for f in prog.families}
        src = next(n for n in contracting if timed(tf[n].digits))
        for _ in range(10):
            out = mv.propagate(tf, src, rng)
            if out:
                assert all(mv.legal(f) and timed(f.digits) for f in out.values())
                carried.append((prog, out))
    assert carried
    prog, out = carried[0]
    for p in (base, prog, replace(prog, families=tuple(out.get(f.op, f) for f in prog.families))):
        assert _checked(cs, unpack(cg, p))


def _draws(mv, prog, op, seed, n):
    """the programs of n draws of operator `op` on prog (its targets uniform), rng seeded"""
    rng, fams, out = random.Random(seed), {f.op: f for f in prog.families}, []
    names = [x for x in sorted(fams) if mv.eligible(op, fams, x)]
    for _ in range(n):
        name = rng.choice(names)
        if op == "M5_Fence":
            out.append(replace(prog, fences=mv.fence(prog, name)))
            continue
        new = mv.reshard(fams, name, rng)
        out.append(new and replace(prog, families=tuple(new.get(f.op, f) for f in prog.families)))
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
        assert p != base and len(p.fences) <= 1 and all(mv.legal(f) for f in p.families)
        if op == "M6_BlockReshard":
            changed = [f for f, g in zip(p.families, base.families) if f != g]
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
