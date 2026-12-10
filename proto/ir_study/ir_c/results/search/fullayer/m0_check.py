"""M0 (full-layer experts): the programs ir_c/programs.py now writes over every block of a full layer (cm_asynctp,
column_split, head_chunked_ulysses, the precomputed tpsp[absorb] / agkv[absorb] experts: experts.programs labels and
knobs), on the SMALL instance of a full-layer case and a mesh, lowered and executed by common/check.py (every task's
values against the traced layer's reference, the contract's IO): ok and the largest relative error, as
test_ir_c._verdict's check part; the catalog family its signature matches (catalog.family, None: outside).
usage: python -P m0_check.py OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.check import check
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower

CHANGED = ("cm_asynctp", "column_split", "head_chunked_ulysses")


def main(out, case_name, mesh):
    cs = case(case_name)
    print(f"case {case_name} small ({len(cs.ops)} ops), mesh {mesh_name(mesh)}", flush=True)
    rows = []
    for label, knobs, make in E.programs(cs, mesh):
        if label not in CHANGED and "precomputed" not in knobs:
            continue
        try:
            plan = lower(cs, mesh, make(), label)
        except ValueError as ex:
            rows.append(dict(program=label, knobs=knobs, applicable=False, error=str(ex)))
            print(f"{label} {knobs}: not applicable: {ex}", flush=True)
            continue
        r = check(cs, plan)
        err = max(r.error.values()) if r.error else None
        rows.append(dict(program=label, knobs=knobs, applicable=True, ok=r.ok, max_error=err, tasks=len(plan.tasks),
                         violations={k: [str(x) for x in v[:2]] for k, v in r.violations.items()},
                         family=C.family(cs, plan)))
        print(f"{label} {knobs}: check ok {r.ok}, max relative error {err}, {len(plan.tasks)} tasks, family "
              f"{rows[-1]['family']}, violations {sorted(r.violations)}", flush=True)
    json.dump(dict(case=case_name, size="small", mesh=mesh_name(mesh), rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, *target(args))
