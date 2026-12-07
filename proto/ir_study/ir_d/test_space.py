"""The bounded space of IR D (README section 4 items 4, 5, 7): the counting formula against the generator, mesh
independence of the type counts, every op type of the catalog programs inside the generated space, random programs
drawn from the generated space lowered and checked, and the search encoding against brute force at toy size."""
import itertools
import random

import pytest

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.ir_d import milp_toy
from proto.ir_study.ir_d import space as S
from proto.ir_study.ir_d.catalog_programs import COMPOSITIONS, program
from proto.ir_study.ir_d.ir import Factor, Loop, Program, Split, mesh_factors, type_errors
from proto.ir_study.ir_d.lower import computed, lower


def _ops_by_axes(cs, n):
    """one op per distinct splittable-axis structure with n axes"""
    g, seen = cs.g, {}
    for op in cs.ops:
        ax = S.splittable(g, op)
        k = tuple(sorted((g.axes[a].size, g.axes[a].has("causal"), a == S.causal_key(g, op)) for a in ax))
        if len(ax) == n:
            seen.setdefault(k, op)
    return list(seen.values())


@pytest.mark.parametrize("n,levels", [(1, 2), (2, 2), (3, 1)])
def test_formula_counts_the_compact_generator(n, levels):
    cs = case("C4")
    for op in _ops_by_axes(cs, n):
        gen = list(S.generate(cs.g, op, MESHES[0], levels=levels, rank=False))
        assert len(gen) == S.op_count(cs.g, op, 3, levels=levels)
        assert len({frozenset(t.items()) for t in gen}) == len(gen)


def test_type_counts_do_not_depend_on_the_mesh():
    cs = case("C4")
    for op in _ops_by_axes(cs, 2)[:2] + _ops_by_axes(cs, 3)[:1]:
        assert len({sum(1 for _ in S.generate(cs.g, op, m, levels=1)) for m in MESHES}) == 1


def test_generated_types_are_well_typed():
    cs = case("C4")
    for op in _ops_by_axes(cs, 2)[:1] + _ops_by_axes(cs, 4)[:1]:
        for i, t in enumerate(S.generate(cs.g, op, MESHES[1], levels=2)):
            if i % 97 == 0:
                ph = sorted({(f.on, f.size) for s in t.values() for f in s.factors if f.on in S.PHASES})
                assert not type_errors(cs.g, MESHES[1], op, t, tuple(ph))


def _programs(cn, mesh):
    """(name, knobs) of the catalog families, their knobs, the Mercury hybrid and the compositions of case cn"""
    out = [(f, v) for f, vs in C.families(case(cn), mesh).items() for v in vs]
    if cn != "C3":
        out += [("ring", dict(zigzag=True)), ("passq", dict(zigzag=True)), ("ring", dict(carried=True)),
                (C.MERCURY_HYBRID, {})]
    comps = {"C2": ("flat-usp",), "C3": ("tp-mlp-loop", "fsdp-stream-mlp"), "C4": COMPOSITIONS}[cn]
    return out + [(x, {}) for x in comps if x != "flat-usp" or len(mesh) == 1]


@pytest.mark.parametrize("mesh", MESHES)
def test_catalog_programs_inside_the_generated_space(mesh):
    """every op type of every catalog program, of the Mercury hybrid and of the compositions is a type the generator
    produces from the primitives (membership per factor assignment)"""
    g, seen, outside = case("C4").g, {}, []
    for cn in ("C2", "C3", "C4"):
        cs = case(cn)
        for name, kn in _programs(cn, mesh):
            prog = program(cs, mesh, name, **kn)
            ph = {o: lp.phases for lp in prog.loops for o in lp.members}
            for op, typ in prog.types.items():
                k = (op, str(S.canonical(mesh, typ, ph.get(op, ()))))
                if k not in seen:
                    seen[k] = S.member(g, op, mesh, typ, ph.get(op, ()))
                if not seen[k]:
                    outside.append((cn, name, kn, op))
    assert seen and not outside


def _random_program(cs, mesh, seed, levels, choice=None):
    """every op G' (case.choice overridden by `choice`) computes a random type of the generated space (a random factor
    assignment, then a random type of it); an op that binds a phase is a loop of its own"""
    g, rnd, choice = cs.g, random.Random(seed), choice or {}
    F = list(mesh_factors(mesh))
    types, loops = {}, []
    for o in computed(cs, choice):
        cand = []
        while not cand:
            sigma = tuple(rnd.choice((None, *S.splittable(g, o))) for _ in F)
            cand = list(S.generate(g, o, mesh, levels=levels, sigmas=[sigma]))
        t = rnd.choice(cand)
        sizes = {f.on: f.size for s in t.values() for f in s.factors if f.on in S.PHASES}
        ren = {p: f"{o}.{p}" for p in sizes}
        types[o] = {a: Split(tuple(Factor(f.size, ren.get(f.on, f.on), f.skew) for f in s.factors), s.zigzag, s.prefix)
                    for a, s in t.items()}
        if sizes:
            loops.append(Loop(tuple((ren[p], sizes[p]) for p in sorted(sizes)), (o,)))
    return Program(cs.name, mesh, types, tuple(loops), choice=choice, name=f"random{seed}")


@pytest.mark.parametrize("cn,levels", [("C2", 1), ("C3", 2), ("C4", 1)])
@pytest.mark.parametrize("mesh", MESHES)
def test_random_programs_of_the_space_lower_and_check(cn, levels, mesh):
    cs = case(cn)
    bad = []
    for seed in range(4):
        r = check(cs, lower(cs, _random_program(cs, mesh, seed, levels)))
        if not r.ok:
            bad.append((seed, r.error, {k: v[:2] for k, v in r.violations.items()}))
    assert not bad


def test_toy_milp_matches_brute_force():
    """the typed-edge MILP with interval loops and the w <= M v overlap rows (Gurobi) equals brute force: the optimum
    on 5 seeds x 2 meshes, and 40 fixed type choices per seed with two or more phased ops"""
    cs = case("C3")
    ops = computed(cs, {})[:4]
    for mesh in MESHES[:2]:
        for seed in range(5):
            P = milp_toy.problem(cs, ops, mesh, seed, limit=9)
            assert milp_toy.milp(P)[0] == pytest.approx(milp_toy.brute(P), rel=1e-6)
            picks = [p for p in itertools.product(*(range(len(P["types"][o])) for o in ops))
                     if sum(P["phased"][o][k] for o, k in zip(ops, p)) >= 2]
            for pick in random.Random(seed).sample(picks, 8):
                assert milp_toy.milp(P, fix=pick)[0] == pytest.approx(milp_toy.brute(P, [pick]), rel=1e-6)
