"""T3 of the IR C search plan (S3): the MILP encoding (price.py, milp.py) on the traced llama_prefill_attention at full size on the flat mesh
of 8, with x fixed to a program (the space holds only its options), against S1 (common/cost.py) on the program's
lowered plan:
  - every op's compute seconds per device, the fusion savings per device, every class's transfer and fold seconds per
    (engine, device), and every device's compute-stream and copy-engine sums equal S1's;
  - the MILP objective is <= S1's makespan (the relaxation's lower bound);
  - every interleaved edge (its chosen pair not blocking) satisfies F_c >= F_p + the reader's last task in the
    solution;
  - a fused program lowers to a kernel graph S1 can schedule (S1 raises on a cycle).
Programs: every evaluation program of experts.py that lowers on llama_prefill_attention flat (catalog families with their knobs, Mercury,
the programs outside the catalog; kernel own, carry is off); four of them again with the fusion a search-mode MILP over
the program's own options chooses (contraction-free groups: the RMSNorm and RoPE chains); random programs of the
generated space (space.sample_program, kernel own).
Exactness, per class, holds for the evaluation programs when the readers a class has share one need class and S1 groups
no box moved for two readers at one step; such classes are listed, their terms and the engine sums of the devices they
touch not compared: the pairwise model differs from the lowering there (a later reader reuses what an earlier one
fetched: Builder.fetch; relays forward per reader and S1 prices same-step moves of one class as one group).  Random
programs: the compute, savings, bound and interleave asserts only; their transfer terms are reported, not compared (S1
groups a class's moves by plan step, and a relay forwards at its reader's dataflow step on each device, which the other
edges of the full plan shift: e.g. random seed=0, E_000032, one device a step early splits a rotation in two).
"""
import random
from collections import defaultdict
from dataclasses import replace

import gurobipy as gp
import pytest

from autokernel.price.machine import load
from workloads.cases import MESHES, case
from autokernel.compiler.cost import price
from autokernel.compiler.ir.tasks import Compute
from tests.compiler import experts as E
from autokernel.compiler.search import space as SP
from autokernel.compiler.lower import computed, lower
from autokernel.compiler.search.milp import MILP, US, candidates
from autokernel.compiler.search.price import Space

MESH = MESHES[0]
FUSED = ("ulysses", "agkv", "tpsp", "ring")
RANDOM = (0, 1, 2)
REL = 1e-7


@pytest.fixture(scope="module")
def env():
    return case("llama_prefill_attention", "full"), load("h100x8")


def _programs():
    cs = case("llama_prefill_attention", "full")
    out = []
    for label, knobs, make in E.programs(cs, MESH):
        try:
            prog = make()
            lower(cs, MESH, prog)
        except (ValueError, IndexError):
            continue
        out.append((f"{label} {knobs}", prog, False))
        if label in FUSED and knobs == ({} if label in ("ulysses", "tpsp") else {"zigzag": True}):
            out.append((f"{label} {knobs} fused", prog, True))
    order = computed(cs, cs.choice)
    for seed in RANDOM:
        rng = random.Random(seed)
        prog = SP.sample_program(cs, MESH, rng, order)
        while any(f.kernel != "own" for f in prog.mappings):
            prog = SP.sample_program(cs, MESH, rng, order)
        out.append((f"random seed={seed}", prog, False))
    return out


PROGRAMS = _programs()


def solve(cs, m, tab, prog, choose_fusion):
    """(space, fixed MILP solved, the program as fused, its plan, S1's report)"""
    sp = Space(cs, MESH, {f.op: [replace(f, kernel="own")] for f in prog.mappings},
               {w: [dict(prog.parameter_placement).get(w)] for w in cs.params}, m, tab)
    if choose_fusion:
        free = MILP(sp, threads=4)
        free.m.Params.OutputFlag = 0
        free.solve(300)
        prog = free.program()
    kernel = {f.op: f.kernel for f in prog.mappings}
    fused = {e for e in candidates(sp) if kernel.get(e[1]) == kernel.get(e[2]) != "own"}
    mi = MILP(sp, fused=fused, threads=4)
    mi.m.Params.OutputFlag = 0
    mi.solve(300)
    plan = lower(cs, MESH, prog)
    return sp, mi, prog, plan, price(cs, plan, m, tab, sp.blocks)


def s1_terms(plan, rep, blocks):
    compute, saved, xfer = defaultdict(float), defaultdict(float), defaultdict(float)
    for t in plan.tasks:
        if isinstance(t, Compute):
            compute[t.op, t.dev] += blocks.compute(t.op, t.region)
    for nd in rep.nodes:
        if nd.kind == "compute":
            saved[nd.res[0][1]] += nd.saved
        else:
            for res in nd.res:
                xfer[(plan.tasks[nd.tasks[0]].tensor,) + res] += nd.dur
    return compute, saved, xfer


def milp_terms(sp, mi):
    compute, saved, xfer = defaultdict(float), defaultdict(float), defaultdict(float)
    for op, opts in sp.options.items():
        for r, o in enumerate(opts):
            for d in range(mi.world):
                compute[op, d] += mi.x[op, r].X * o.dur(d)
    for (op, d), e in mi.sav.items():
        saved[d] += e.getValue() / US
    for (t, i, j) in sp.pairs:
        for weight, pr in mi.variants(t, i, j):         # the pair's CE / NCCL realization (milp.py yr)
            for res, s in pr.busy.items():
                xfer[(t,) + res] += s * gp.LinExpr(weight).getValue()
    for (t, i), own in sp.own.items():
        for res, s in own.items():
            xfer[(t,) + res] += s * mi.sel(t, i).getValue()
    return compute, saved, xfer


def inexact(sp, mi, plan, rep):
    """classes outside the pairwise model's exact cases (module docstring)"""
    out = set()
    for t in sp.prod:
        if len({j for (t_, c, j), X in mi.X.items() if t_ == t and c != t and _val(X) > 0.5}) > 1:
            out.add(t)
    for grp in rep.groups:
        moves = [plan.tasks[i] for i in grp.moves]
        if len({(mv.src, mv.dst, mv.box) for mv in moves}) < len(moves):
            out.add(grp.tensor)
    return out


def _val(e):
    return e if isinstance(e, (int, float)) else e.getValue()


@pytest.mark.parametrize("label,prog,choose_fusion", PROGRAMS, ids=[p[0] for p in PROGRAMS])
def test_fixed_program_terms_equal_s1(env, label, prog, choose_fusion):
    compare(env, label, prog, choose_fusion, strict=not label.startswith("random"))


def compare(env, label, prog, choose_fusion, strict):
    cs, (m, tab) = env
    sp, mi, prog, plan, rep = solve(cs, m, tab, prog, choose_fusion)
    assert mi.m.Status == 2, f"{label}: Gurobi status {mi.m.Status}"
    c1, s1, x1 = s1_terms(plan, rep, sp.blocks)
    c2, s2, x2 = milp_terms(sp, mi)
    for k in set(c1) | set(c2):
        assert c2[k] == pytest.approx(c1[k], rel=REL), f"compute {k}"
    for d in range(mi.world):
        assert s2[d] == pytest.approx(s1[d], rel=REL, abs=1e-12), f"fusion savings on {d}"
    skip = inexact(sp, mi, plan, rep) if strict else set(sp.prod)
    touched = {k[2] for k in set(x1) | set(x2) if k[0] in skip}
    diffs = {}
    for k in set(x1) | set(x2):
        if k[0] in skip:
            if abs(x2[k] - x1[k]) > 1e-12:
                diffs.setdefault(k[0], []).append(x2[k] - x1[k])
        else:
            assert x2[k] == pytest.approx(x1[k], rel=REL, abs=1e-12), f"transfer {k}"
    for (eng, d), e in mi.engine.items():
        if d not in touched:
            assert e.getValue() / US == pytest.approx(rep.busy[d][eng], rel=REL), f"engine {eng} on {d}"
    T = mi.T.X / US
    assert T <= rep.makespan * (1 + REL), f"{label}: MILP {T} > S1 {rep.makespan}"
    tails = [(p, c, last) for (t, p, c), (overlap, last) in mi.overlaps.items() if overlap.getValue() > 0.5]
    for p, c, last in tails:
        assert mi.Fv[c].X >= (mi.Fv[p].X + last.getValue()) * (1 - REL), f"interleaved {p} -> {c}"
    fused = sum(f.X > 0.5 for f in mi.f.values())
    print(f"\nT3 {label}: MILP {T * 1e3:.3f} ms, S1 {rep.makespan * 1e3:.3f} ms, ratio {T / rep.makespan:.3f}, fused "
          f"edges {fused}, interleaved edges {len(tails)}, classes whose transfer "
          f"terms are {'reported' if strict else 'all reported (random program)'}, MILP - S1 per (engine, device) "
          f"where they differ: "
          + ("; ".join(f"{t} max {max(v) * 1e6:+.1f} us, min {min(v) * 1e6:+.1f} us" for t, v in sorted(diffs.items()))
             or "none"))
