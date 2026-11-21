"""Single-op workloads (workloads/single_op.py): the boundary layouts split over every mesh dim, so a 2-D mesh solves
the same problem as the 1-D mesh of the same world size."""
import math

import pytest

from autokernel.mesh.ir import sharded
from autokernel.workloads import single_op as SO

MESHES = [(("u", 8),), (("a", 2), ("b", 4)), (("a", 4), ("b", 2))]


def _parts(g, lay):
    """(number of shards of each sharded axis, number of partial addends)"""
    shards, partial = {}, 1
    for u, st in lay.per_unit:
        if st.kind == "S":
            shards[st.axis] = shards.get(st.axis, 1) * g.mesh.size(u)
        elif st.kind == "P":
            partial *= g.mesh.size(u)
    return shards, partial


@pytest.mark.parametrize("case", sorted(SO.CASES))
@pytest.mark.parametrize("mesh", MESHES, ids=["8", "2x4", "4x2"])
def test_boundary_split_over_every_dim(case, mesh):
    shape = SO.shapes(case)[0]
    g, inl, fixed = SO.build(case, shape, mesh=mesh)
    world = math.prod(n for _, n in mesh)
    for t, lay in list(inl.items()) + list(fixed.items()):
        shards, partial = _parts(g, lay)
        assert all(n == world for n in shards.values()), (case, t, str(lay))
        assert partial in (1, world), (case, t, str(lay))
        if len(mesh) == 2:
            assert not shards and partial == 1 or all(st.kind != "R" for _, st in lay.per_unit), (case, t, str(lay))


@pytest.mark.parametrize("case", sorted(SO.CASES))
def test_one_dim_layouts_unchanged(case):
    """on a 1-D mesh shard_all is the old single-dim shard"""
    g, inl, fixed = SO.build(case, SO.shapes(case)[0], mesh=(("u", 8),))
    for t, lay in list(inl.items()) + list(fixed.items()):
        for u, st in lay.per_unit:
            if st.kind == "S":
                assert str(lay) == str(sharded(g, t, "u", st.axis, st.dist)), (case, t)
