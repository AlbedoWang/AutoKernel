"""M0 (full-layer experts): every evaluation program of ir_c/experts.py (experts.programs) on one case and mesh, built
and lowered (ir_c/lower.py, unfused, no pricing): lowerable, or the exception it raises with the line raising it
(path:line of the innermost frame) and the program's own line (the innermost frame in ir_c/programs.py or
ir_c/experts.py).  One JSON per run; a markdown table on stdout.
usage: python -P m0_lowerable.py OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import os
import traceback

from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower


def frames(ex):
    tb = traceback.extract_tb(ex.__traceback__)
    raised = f"{os.path.relpath(tb[-1].filename)}:{tb[-1].lineno}"
    own = [f for f in tb if f.filename.endswith(("ir_c/programs.py", "ir_c/experts.py"))]
    return raised, (f"{os.path.relpath(own[-1].filename)}:{own[-1].lineno}" if own else None)


def main(out, case_name, mesh):
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(mesh)}", flush=True)
    rows = []
    for label, knobs, make in E.programs(cs, mesh):
        try:
            prog = make()
            plan = lower(cs, mesh, prog)
            rows.append(dict(program=label, knobs=knobs, lowerable=True, families=len(prog.families),
                             fences=list(prog.fences), tasks=len(plan.tasks)))
        except Exception as ex:                 # noqa: BLE001 -- every failure is a row
            raised, own = frames(ex)
            rows.append(dict(program=label, knobs=knobs, lowerable=False, error=f"{type(ex).__name__}: {ex}"[:400],
                             raised_at=raised, program_line=own))
    ok = sum(r["lowerable"] for r in rows)
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), ops=len(cs.ops), lowerable=ok, programs=len(rows),
                   rows=rows), open(out, "w"), indent=1)
    print(f"{ok} / {len(rows)} lowerable\n\n| program | knobs | lowerable | tasks or error | raised at | program line "
          f"|\n|---|---|---|---|---|---|")
    for r in rows:
        knobs = " ".join(f"{k}={v}" for k, v in r["knobs"].items()) or "-"
        if r["lowerable"]:
            print(f"| {r['program']} | {knobs} | yes | {r['tasks']} tasks, fences {r['fences']} | | |")
        else:
            print(f"| {r['program']} | {knobs} | no | {r['error'][:200]} | {r['raised_at']} | {r['program_line']} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, *target(args))
