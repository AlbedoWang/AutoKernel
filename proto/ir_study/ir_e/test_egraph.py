"""IR-E toy e-graph (no time level, no local part) of C3 on the small instance: its op nodes are the rules' count, its
classes and nodes stay within count.py's bounds, and the Gurobi extraction ILP returns a term that lowers to a plan
passing check (an encoding check only: the cost is an additive proxy and nothing is timed)."""
import pytest

from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.ir_e import count as K
from proto.ir_study.ir_e import egraph as E
from proto.ir_study.ir_e import rules as RU
from proto.ir_study.ir_e.tile import lower

pytest.importorskip("gurobipy")


@pytest.mark.parametrize("mesh", MESHES[:2])
def test_toy_extraction_lowers_to_a_valid_plan(mesh):
    cs = case("C3")
    g = cs.g
    eg = E.build(cs, mesh)
    s = eg.sizes()
    evaluable = [o for o in cs.ops if E.evaluable(g, o)]
    assert s["op_nodes"] == sum(RU.count_tilings(g, g.op_by_name(o), 3, 0, ()) for o in evaluable)
    bound = K.totals(cs, K.per_op(cs, 3), K.per_tensor(cs, 3), mesh, "L0-noloc")
    assert s["classes"] <= bound["classes_ub"] and s["nodes"] <= bound["nodes_ub"]
    term, stats = E.extract(eg, threads=6)
    assert stats["vars"] == s["nodes"]
    assert check(cs, lower(term)).ok
