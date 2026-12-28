"""CPU regression on the actual C8 sequence shards and C7 decode boundaries."""
import math

import pytest

from autokernel.price.machine import load
from autokernel.price.transfer import mover_time
from proto.ir_study.common.builders import Builder
from proto.ir_study.common.cases import SEARCH_MESHES, case
from proto.ir_study.common.cost import nbytes, price
from proto.ir_study.common.plan import Box
from proto.ir_study.common.topology import collective_time


@pytest.mark.parametrize("name", ("C7", "C8"))
@pytest.mark.parametrize("mesh", SEARCH_MESHES.values())
def test_full_layer_mesh(name, mesh):
    cs = case(name, "full", mesh)
    assert cs.traced.mesh.dims == cs.g.mesh.dims == mesh
    world = math.prod(n for _, n in mesh)
    inputs, outputs = cs.io(mesh)
    for t, places in {**inputs, **outputs}.items():
        if name == "C7":
            assert places == [(r, Box()) for r in range(world)]
        elif t in ("X0", "dX1", "X1", "dX0"):
            assert places == [(r, Box.of(s=[(r * 16384 // world, (r + 1) * 16384 // world)])) for r in range(world)]
    if name == "C8":
        assert set(cs.paired.values()) == set(cs.params)


def test_real_shard_exchange():
    mesh = SEARCH_MESHES["2x8"]
    cs = case("C8", "full", mesh)
    m, tab = load("h100x8")
    shards = dict(cs.io(mesh)[0]["X0"])
    size = 2 * nbytes(cs.g, "X0", shards[0])
    for peer in (1, 8):
        b = Builder(cs, mesh, "exchange", {})
        b.move("X0", shards[0], 0, peer, 0)
        if peer == 8:
            single, = price(cs, b.plan, m, tab).groups
            assert single.chosen == "nccl:p2p"
            assert single.seconds == pytest.approx(446.4853210449219e-6)
        b.move("X0", shards[peer], peer, 0, 0)
        group, = price(cs, b.plan, m, tab).groups
        if peer == 1:
            assert "ce" in group.options
            assert group.options["nccl:all-gather"] == mover_time(m, "nccl_all_gather", size, 2)
        else:
            assert "ce" not in group.options and group.chosen.startswith("nccl:")
            with pytest.raises(ValueError, match="realization ce"):
                price(cs, b.plan, m, tab, realized={tuple(group.moves): "ce"})
            # Measured EFA value exchange and 2x1 all-gather in subgroups/efa.jsonl.
            assert size == 32 << 20
            assert collective_time(m, "all_gather", size, group.members) == pytest.approx(717.5359497070312e-6)
