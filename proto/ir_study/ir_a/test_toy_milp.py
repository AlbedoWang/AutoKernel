"""toy_milp.py: the graph-level encoding's feasible set (Gurobi solution pool) equals the brute-force count of the legal
class-level programs of three consecutive C3 ops on the flat mesh (an encoding check, not a timing result)."""
from proto.ir_study.ir_a import toy_milp as T


def test_encoding_feasible_set_is_the_legal_programs():
    cs, run, edges, F, classes, trip, lay = T.instance()
    want = T.brute(run, edges, F, classes, trip)
    got, _, _ = T.milp(run, edges, F, classes, trip, lay)
    assert want > 1 and got == want
