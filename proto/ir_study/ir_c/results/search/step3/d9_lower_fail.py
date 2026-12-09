"""Step 3 D, part 9 (diagnosis of the no-start run's crash; nothing changed): d4_solve.py's no-start solve again (the
same model, parameters and machine; Gurobi is deterministic for them), then every pool solution's program lowered as
d4_solve.py does, catching every exception: per solution its pool index, MILP T, and for a failure the exception and
the program's G' choice, the ops it computes (lower.computed) and, per computed op, the input classes no computed op,
case input or weight provides.
usage: python -P d9_lower_fail.py PICKLE OUT.json  (README section 5 environment)"""
import json
import sys
import traceback

from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import US

MESH = MESHES[0]


def main(path, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.MIPFocus = 1
    M.Params.PoolSearchMode = 0
    M.Params.PoolSolutions = 200
    M.Params.TimeLimit = 600
    M.Params.MIPGap = 0.01
    M.Params.Threads = 8
    M.optimize()
    g = cs.g
    rows = []
    for k in range(M.SolCount):
        M.Params.SolutionNumber = k
        T = mi.T.Xn / US
        prog = mi.program(k)
        rec = dict(pool=k, milp_ms=T * 1e3)
        try:
            lower(cs, MESH, prog)
            rec["lowered"] = True
        except Exception as e:                      # noqa: BLE001 -- what d4_solve.py does not catch
            choice = {**cs.choice, **dict(prog.choice)}
            ops = computed(cs, choice)
            made = {cs.class_of.get(o, o) for op in ops for o in g.op_by_name(op).outputs}
            given = set(cs.inputs) | set(cs.params) | set(choice.values())
            missing = {op: sorted(t for t in g.op_by_name(op).inputs if t not in made and t not in given)
                       for op in ops}
            rec.update(lowered=False, error=f"{type(e).__name__}: {e}"[:300], choice=sorted(map(list, prog.choice)),
                       computed=list(ops), missing={op: t for op, t in missing.items() if t},
                       use={op: v.Xn for op, v in mi.use.items() if not isinstance(v, int)},
                       trace=traceback.format_exc()[-600:])
        rows.append(rec)
        print(json.dumps({x: rec[x] for x in rec if x not in ("trace", "computed")})[:900], flush=True)
    json.dump(dict(status=M.Status, objective=M.ObjVal / US if M.SolCount else None, rows=rows), open(out, "w"),
              indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
