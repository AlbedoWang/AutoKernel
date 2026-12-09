"""Step 3 D, part 12 (checks 1-2): the optional ops of CASE before (D11's rule, copied below as `old_optional`: an op
outside the default choice's computed set, or one with an output class of two or more producers) and after
(price.optional_ops: every op but the least fixed point of the ops that must be computed), the newly optional ops and
any op that became required.  With BUILD 1 the search-mode factored MILP of PICKLE (as d4_solve.py builds it) is built
twice, with `optional` set to the old and to the new set, and its size compared: variables, binaries, rows,
nonzeros, and the names of the binary variables.
usage: python -P d12_optional.py OUT.json PICKLE CASE BUILD  (README section 5 environment)"""
import json
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import computed
from proto.ir_study.ir_c.price import optional_ops


def old_optional(cs):
    """D11's rule (factored.py:659 / price.py:192 of ddb3da1)"""
    base = set(computed(cs, cs.choice))
    return {op for op in cs.ops if op not in base or any(
        len(cs.alternatives.get(cs.class_of[t], ())) > 1 for t in cs.g.op_by_name(op).outputs)}


def size(fs, optional):
    fs.optional = optional
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    return dict(variables=M.NumVars, binaries=M.NumBinVars, rows=M.NumConstrs, nonzeros=M.NumNZs,
                build_seconds=time.time() - t0), sorted(v.VarName for v in M.getVars() if v.VType == "B")


def main(out, path, case_name, build):
    cs = case(case_name, "full")
    old, new = old_optional(cs), optional_ops(cs)
    added, removed = sorted(new - old, key=cs.ops.index), sorted(old - new, key=cs.ops.index)
    desc = {op: dict(kind=cs.g.op_by_name(op).kind, fn=cs.g.op_by_name(op).spec.get("fn", ""),
                     inputs=list(cs.g.op_by_name(op).inputs), outputs=list(cs.g.op_by_name(op).outputs))
            for op in added + removed}
    res = dict(case=case_name, ops=len(cs.ops), optional_before=sorted(old, key=cs.ops.index),
               optional_after=sorted(new, key=cs.ops.index), newly_optional=added, newly_required=removed,
               ops_desc=desc)
    print(f"{case_name}: {len(cs.ops)} ops; optional before {len(old)}, after {len(new)}; unchanged: {old == new}")
    print(f"  newly optional ({len(added)}): {added}")
    print(f"  newly required ({len(removed)}): {removed}")
    for op in added + removed:
        print(f"    {op}: {desc[op]['kind']} {desc[op]['fn']} {desc[op]['inputs']} -> {desc[op]['outputs']}")
    if build:
        m, tab = load("h100x8")
        fs = FSpace.load(path, cs, m, tab)
        a, ba = size(fs, old)
        b, bb = size(fs, new)
        res.update(model_before=a, model_after=b, binary_names_identical=ba == bb)
        print(f"  model with the old set: {a}\n  model with the new set: {b}\n  binary variable names identical: "
              f"{ba == bb}; sizes identical: "
              f"{all(a[k] == b[k] for k in ('variables', 'binaries', 'rows', 'nonzeros'))}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
