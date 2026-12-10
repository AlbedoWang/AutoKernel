"""M3 early diagnosis, single steps toward the expert: per run_twostage.py output (OUT.json), with the #1's macro
program as found and with the expert best's fences added: the S1 (lns.m4: unpack -> milp.fuse ->
weights.weight_coord_descent -> S1) after setting ONE MacroOp whose family differs from the expert best's to the
expert's family (each such MacroOp alone), and after setting all of them.  Whether the remaining family differences
are downhill one MacroOp at a time (a single move of the current operators changes one MacroOp's family, apart from
M2_Propagate / M3_Zigzag).  A diagnostic pricing only (no search, nothing fed back).
usage (README section 5 environment): python -P step_probe.py OUT.json [PROCS]"""
import json
import os
import sys
from dataclasses import replace

from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fence_probe import macro  # noqa: E402


def main(path, procs):
    rec = json.load(open(path))
    cs = case(rec["case"], rec["size"])
    mesh = MESH_NAMES[rec["mesh"]]
    cg = coarsen(cs)
    P = rec["programs"]
    top, exp = macro(P["search_1"]["macro_program"]), macro(P["expert_best"]["macro_program"])
    fe = {f.op: f for f in exp.families}
    diff = [f.op for f in top.families if f.op in fe and f != fe[f.op]]

    def setting(prog, ops):
        return replace(prog, families=tuple(fe[f.op] if f.op in ops else f for f in prog.families))
    variants = []
    for base_name, base in (("#1", top), ("#1 + fence", replace(top, fences=exp.fences))):
        variants.append((base_name, base))
        variants += [(f"{base_name}, {op} -> expert's", setting(base, {op})) for op in diff]
        variants.append((f"{base_name}, all {len(diff)} -> expert's", setting(base, set(diff))))
    pool = lns.S1Pool(cs.name, mesh, procs, size=cs.size)
    try:
        got = {lns.canonical(c.macro_prog): c for c in lns.m4(pool, cg, [v for _, v in variants])[0]}
    finally:
        pool.close()
    print(f"{rec['case']} {rec['mesh']}: MacroOps whose family differs from the expert best's: {diff}")
    rows = []
    for name, v in variants:
        c = got.get(lns.canonical(v))
        rows.append(dict(variant=name, s1_ms=c and c.s1_ms))
        print(f"  {name}: " + (f"S1 {c.s1_ms:.3f} ms" if c else "not priced (M4 failed)"))
    json.dump(dict(differing=diff, rows=rows), open(path.replace(".json", "_step_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else lns.PROCESSES)
