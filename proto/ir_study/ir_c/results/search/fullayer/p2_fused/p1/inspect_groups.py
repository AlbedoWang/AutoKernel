"""P1 survey: the fused groups of the P2 plans -- the S1 compute nodes of more than one task in the fused plan JSONs
twostage/export_plans.py wrote (milp.fuse's groups; lowering names a group's tasks by one kernel id per device) --
per plan the distinct member sequences (ops in task order, per member kind / fn / the expression node types of its
roots), and over all plans the member (kind, fn) pairs and expression node types a fused callable must handle.
usage (README section 5 environment): python -P inspect_groups.py PLANS_DIR"""
import glob
import json
import os
import sys
from collections import Counter

from autokernel.kernel.expr import walk
from proto.ir_study.common.cases import case


def main(d):
    kinds, nodes, cases = Counter(), Counter(), {}
    for path in sorted(glob.glob(os.path.join(d, "*_fused.json"))):
        rec = json.load(open(path))
        cs = cases.setdefault(rec["case"], case(rec["case"], "full"))
        tasks = rec["plan"]["tasks"]
        groups = [nd for nd in rec["s1"]["nodes"] if nd["kind"] == "compute" and len(nd["tasks"]) > 1]
        distinct = Counter(tuple(tasks[i]["op"] for i in nd["tasks"]) for nd in groups)
        print(f"{os.path.basename(path)}: {len(groups)} fused launches, {len(distinct)} distinct member sequences")
        for ops, n in distinct.items():
            desc = []
            for op in ops:
                o = cs.g.op_by_name(op)
                types = sorted({type(x).__name__ for x in walk(list(o.roots.values()))}) if o.roots else ["NO ROOTS"]
                kinds[(o.kind, o.spec.get("fn"))] += 1
                nodes.update(types)
                desc.append(f"{op}({o.kind}/{o.spec.get('fn')}: {'+'.join(types)})")
            print(f"    x{n}: " + ", ".join(desc))
    print(f"\nmember (kind, fn): {dict(kinds)}\nexpression node types: {dict(nodes)}")


if __name__ == "__main__":
    main(sys.argv[1])
