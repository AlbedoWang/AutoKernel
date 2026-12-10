"""M1 module 2a: space.skeletons before and after symmetric_dims, per op of a case (small and full) and mesh:
  HEAD      the skeletons of the space.py at HEAD (HEAD_SPACE: a copy of it, loaded from its path);
  default   space.skeletons now (symmetric_dims=True);
  all       symmetric_dims=False (every listing order of an axis's digits across mesh dims);
per op: the counts, whether HEAD's and the default's tuples are equal (as lists, in order), how many tuples cut some
axis by several dims, and of the dropped ones (all - default) how many canonicalize (space.orders) to a default
tuple with the same op signature entry (space.op_entry; for the attention, its instantiated signature routine).
usage: python -P m1_counts.py HEAD_SPACE OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import importlib.util
import json
import time

from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c import space as S
from proto.ir_study.ir_c.ir import TIME, Digit, Family


def canonical(digits):
    """the dropped tuple's kept form: its spatial digits through space.orders (symmetric), shift indices following
    their digits"""
    spatial = [d for d in digits if d.role not in TIME]
    canon = next(S.orders(tuple(spatial), True))
    where = {}
    for i, d in enumerate(spatial):
        where[i] = canon.index(d)
    out = list(canon)
    for d in digits[len(spatial):]:
        out.append(Digit(d.axis, d.n, d.role, tuple(sorted(where[j] for j in d.shift)), d.zigzag))
    return tuple(out)


def main(head_path, out, case_name, mesh):
    spec = importlib.util.spec_from_file_location("space_head", head_path)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    res = {}
    for size in ("small", "full"):
        cs = case(case_name, size)
        g = cs.g
        tot = dict(head=0, default=0, all=0, multi=0, dropped=0, canon_kept=0, entry_equal=0, equal_ops=0)
        t0 = time.time()
        for op in cs.ops:
            o = g.op_by_name(op)
            head = list(H.skeletons(g, o, mesh))
            new = list(S.skeletons(g, o, mesh))
            full = list(S.skeletons(g, o, mesh, symmetric_dims=False))
            kept = set(new)
            dropped = [x for x in full if x not in kept]
            multi = sum(1 for x in new if len({d.axis for d in x if d.role not in TIME}) <
                        sum(1 for d in x if d.role not in TIME))
            ck = [canonical(x) for x in dropped]
            tot["head"] += len(head)
            tot["default"] += len(new)
            tot["all"] += len(full)
            tot["multi"] += multi
            tot["dropped"] += len(dropped)
            tot["canon_kept"] += sum(c in kept for c in ck)
            tot["entry_equal"] += sum(S.op_entry(g, mesh, Family(op, x)) == S.op_entry(g, mesh, Family(op, c))
                                      for x, c in zip(dropped, ck))
            tot["equal_ops"] += head == new
        tot.update(ops=len(cs.ops), seconds=time.time() - t0)
        res[size] = tot
        print(f"{case_name} {size} mesh {mesh_name(mesh)}: {tot}", flush=True)
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), counts=res), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("head_space")
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.head_space, args.out, *target(args))
