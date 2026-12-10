"""M3 early diagnosis, the fence: per run_twostage.py output (OUT.json), through the pipeline of every row (lns.m4:
unpack -> milp.fuse -> weights.weight_coord_descent -> S1, a fresh S1Pool), the S1 of
  the #1 as found (no fence: no move writes one), the #1 with the expert best's fences (its macro program's `fences`,
  MacroOp names: the barrier before the MLP block), the expert best as M0c ranks it (fenced) and without its fences.
A diagnostic pricing only (no search, nothing fed back).
usage (README section 5 environment): python -P fence_probe.py OUT.json [PROCS]"""
import json
import os
import sys
from dataclasses import replace

from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.ir import Program

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diagnose import fam_of  # noqa: E402


def macro(pj):
    return Program(tuple(fam_of(f) for f in pj["families"]), (), tuple(tuple(c) for c in pj["choice"]),
                   tuple(pj["fences"]))


def main(path, procs):
    rec = json.load(open(path))
    cs = case(rec["case"], rec["size"])
    mesh = MESH_NAMES[rec["mesh"]]
    cg = coarsen(cs)
    P = rec["programs"]
    top, exp = macro(P["search_1"]["macro_program"]), macro(P["expert_best"]["macro_program"])
    variants = [("#1 as found", top),
                (f"#1 + the expert's fences {list(exp.fences)}", replace(top, fences=exp.fences)),
                ("expert best (fenced, M0c strict)", exp), ("expert best without its fences", replace(exp, fences=()))]
    pool = lns.S1Pool(cs.name, mesh, procs, size=cs.size)
    try:
        got = {lns.canonical(c.macro_prog): c for c in lns.m4(pool, cg, [v for _, v in variants])[0]}
    finally:
        pool.close()
    print(f"{rec['case']} {rec['mesh']}: the run's #1 {rec['programs']['search_1']['s1_ms']:.3f} ms, expert best "
          f"{rec['programs']['expert_best']['s1_ms']:.3f} ms")
    rows = []
    for name, v in variants:
        c = got.get(lns.canonical(v))
        b = c.report.breakdown if c else None
        rows.append(dict(variant=name, s1_ms=c and c.s1_ms, signature=c and c.sig_hash,
                         breakdown={k: b[k] * 1e3 for k in ("compute", "merge", "nccl", "ce", "wait_comm",
                                                           "wait_devices")} if b else None))
        print(f"  {name}: " + (f"S1 {c.s1_ms:.3f} ms ({c.sig_hash}); " + ", ".join(
            f"{k} {x:.3f}" for k, x in rows[-1]["breakdown"].items()) if c else "not priced (M4 failed)"))
    json.dump(rows, open(path.replace(".json", "_fence_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else lns.PROCESSES)
