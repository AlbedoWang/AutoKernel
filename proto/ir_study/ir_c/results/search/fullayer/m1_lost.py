"""M1 module 2a, the "no distinct program lost" check of symmetric_dims per op: every tuple symmetric_dims drops
(space.skeletons with symmetric_dims=False, not in the default's) against its canonical form (m1_counts.canonical) by
the op signature entry (space.op_entry: the closed rule for a non-causal op, signature.py's routine on the
instantiated tasks for a causal one); per op with a mismatch: how many, how many have an entry no kept tuple of the op
has (lost), how many of those are spatial only (no time digit), examples.
usage: python -P m1_lost.py OUT.json --case CASE --mesh {8,2x4,4x2} [--size small|full]  (README section 5
       environment)"""
import argparse
import json
import os
import sys

from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c import space as S
from proto.ir_study.ir_c.ir import TIME, Family

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m1_counts import canonical  # noqa: E402


def main(out, size, name, mesh):
    cs = case(name, size)
    g = cs.g
    rows = []
    for op in cs.ops:
        o = g.op_by_name(op)
        keep = set(S.skeletons(g, o, mesh))
        full = list(S.skeletons(g, o, mesh, symmetric_dims=False))
        dropped = [x for x in full if x not in keep]
        bad = [x for x in dropped
               if S.op_entry(g, mesh, Family(op, x)) != S.op_entry(g, mesh, Family(op, canonical(x)))]
        if not bad:
            continue
        entries = {S.op_entry(g, mesh, Family(op, y)) for y in keep}
        lost = [x for x in bad if S.op_entry(g, mesh, Family(op, x)) not in entries]
        rows.append(dict(op=op, kind=o.kind, causal=bool(o.spec.get("causal")), dropped=len(dropped), mismatch=len(bad),
                         lost=len(lost), lost_spatial=sum(not any(d.role in TIME for d in x) for x in lost),
                         examples=[[(d.axis, d.n, d.role, list(d.shift)) for d in x] for x in lost[:5]]))
        print(f"{op} ({o.kind}{', causal' if o.spec.get('causal') else ''}): dropped {len(dropped)}, entry differs "
              f"from the canonical form's {len(bad)}, in no kept tuple {len(lost)} (spatial only "
              f"{rows[-1]['lost_spatial']}); e.g. {rows[-1]['examples'][:2]}", flush=True)
    print(f"{name} {size} {mesh_name(mesh)}: ops with a mismatch {len(rows)}; lost {sum(r['lost'] for r in rows)}, "
          f"spatial only {sum(r['lost_spatial'] for r in rows)}")
    json.dump(dict(case=name, size=size, mesh=mesh_name(mesh), rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size", default="small", choices=("small", "full"))
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.size, *target(args))
