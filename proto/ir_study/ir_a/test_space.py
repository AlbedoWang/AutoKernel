"""space.py on the small instance's graph: the closed-form count equals the enumeration of the generator, the
signature classes equal the projections of the enumerated schedules, every enumerated schedule is in the space and
legal, and distinct schedules have distinct index maps (no double counting)."""
import pytest

from autokernel.mesh.ir import Mesh
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import computed, extents, region, validate


def _ops_by_axes(cs, k):
    """the first op of C3 (topological order) with k splittable axes"""
    return next(op for op in computed(cs, cs.choice) if len(S.split_axes(cs.g, op)) == k)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("mesh", MESHES)
def test_count_and_classes_match_enumeration(k, mesh):
    cs = case("C3")
    g, op = cs.g, _ops_by_axes(cs, k)
    n, projections = 0, set()
    for s in S.schedules(g, mesh, op):
        n += 1
        projections.add(S.op_signature(mesh, s))
        assert S.in_space(g, mesh, op, s)
    assert n == S.count(g, mesh, op)
    assert projections == set(S.signature_classes(g, mesh, op))
    for key, rep in S.signature_classes(g, mesh, op).items():
        assert S.op_signature(mesh, rep) == key and S.in_space(g, mesh, op, rep)


@pytest.mark.parametrize("mesh", [MESHES[0], MESHES[2]])
def test_schedules_are_legal_and_distinct(mesh):
    """every schedule of a 1-axis op passes the IR's rules and has its own index map (device, iteration -> region)"""
    cs = case("C3")
    g, op = cs.g, _ops_by_axes(cs, 1)
    m = Mesh(mesh)
    maps = set()
    count = 0
    for s in S.schedules(g, mesh, op):
        validate(g, m, op, s)
        trips = [extents(g, s, a)[j] for a, j in s.time]
        its = [()]
        for t in trips:
            its = [i + (x,) for i in its for x in range(t)]
        maps.add(tuple(region(g, m, op, s, d, it, clip=False) for d in range(m.world) for it in its) + (tuple(trips),))
        count += 1
    assert len(maps) == count
