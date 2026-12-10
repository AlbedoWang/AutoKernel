"""M1 module 2a, the lowered-signature check of symmetric_dims inside a program: BASE (an expert of experts.py) on a
case and mesh; per op of it and every spatial-only tuple symmetric_dims drops (space.skeletons with
symmetric_dims=False, not kept), the program with that op's family replaced by the dropped tuple, lowered
(lower.py), its signature (common/signature.py) against (i) the same program with the tuple's canonical form
(m1_counts.canonical), (ii) the program with each kept spatial-only tuple of that op: equal to (i), equal to some
kept one's, or to none (a program the dedupe loses).
usage: python -P m1_mixed.py OUT.json BASE --case CASE --mesh {8,2x4,4x2} [--size small|full]  (README section 5
       environment)"""
import argparse
import json
import os
import sys
from dataclasses import replace

from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as S
from proto.ir_study.ir_c.ir import TIME, Family
from proto.ir_study.ir_c.lower import lower

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1_counts import canonical  # noqa: E402


def main(out, base_name, size, name, mesh):
    cs = case(name, size)
    g = cs.g
    base = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == base_name and not kn)()

    def key(op, digits):
        fams = tuple(Family(op, digits) if f.op == op else f for f in base.families)
        return signature(cs, lower(cs, mesh, replace(base, families=fams))).key
    rows = []
    for op in (f.op for f in base.families):
        o = g.op_by_name(op)
        keep = [x for x in S.skeletons(g, o, mesh) if not any(d.role in TIME for d in x)]
        drop = [x for x in S.skeletons(g, o, mesh, symmetric_dims=False)
                if not any(d.role in TIME for d in x) and x not in set(keep)]
        if not drop:
            continue
        kept = {key(op, y) for y in keep}
        for x in drop:
            k = key(op, x)
            rows.append(dict(op=op, digits=[(d.axis, d.n, d.role) for d in x], canonical=k == key(op, canonical(x)),
                             some_kept=k in kept))
        print(f"{op}: {len(drop)} dropped spatial tuples, lowered signature == the canonical form's "
              f"{sum(r['canonical'] for r in rows if r['op'] == op)}, == some kept tuple's "
              f"{sum(r['some_kept'] for r in rows if r['op'] == op)}", flush=True)
    print(f"{name} {size} {mesh_name(mesh)} in {base_name}: {len(rows)} dropped spatial tuples; equal to the canonical "
          f"form's {sum(r['canonical'] for r in rows)}; to some kept tuple's {sum(r['some_kept'] for r in rows)}; lost "
          f"{sum(not r['some_kept'] for r in rows)}")
    json.dump(dict(case=name, size=size, mesh=mesh_name(mesh), base=base_name, rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("base")
    ap.add_argument("--size", default="small", choices=("small", "full"))
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.base, args.size, *target(args))
