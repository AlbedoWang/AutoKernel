"""M2c: how many reader views w of the Stage 1 MILP (milp.MILP._transfers: one w[t, c, i, j] per reader MacroOp c of a
need key j several MacroOps read, per producer key i) belong to need keys whose readers are pairwise never computed
by one G' (coarsen._branches lifted to MacroOps: a MacroOp's G' set the intersection of its members'): for those at
most one reader is used, so its view is the transfer y itself.
usage: python -P m2c_exclusive.py OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import itertools
import json

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import _branches, coarsen
from proto.ir_study.ir_c.price import CONTRACT
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView


def main(out, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = MacroView(sp, prune=True)
    br = _branches(cs)
    mbr = {mc.name: frozenset.intersection(*(br[x] for x in mc.ops)) for mc in cg.macros}
    shared = excl = w_all = w_excl = 0
    for t, js in view.need.items():
        nprod = len(view.prod.get(t, {}))
        for j, users in js.items():
            if users[0][0] == CONTRACT:
                continue
            readers = sorted({c for _, c, _ in users})
            if len(readers) < 2:
                continue
            shared += 1
            w_all += len(readers) * nprod
            if all(not (mbr[a] & mbr[b]) for a, b in itertools.combinations(readers, 2)):
                excl += 1
                w_excl += len(readers) * nprod
    print(f"{name} {mesh_name(mesh)}: need keys read by several MacroOps {shared}, of which every two readers are "
          f"never computed together {excl}; reader views w {w_all}, of those keys {w_excl}")
    json.dump(dict(case=name, mesh=mesh_name(mesh), shared_keys=shared, exclusive_keys=excl, w=w_all,
                   w_exclusive=w_excl), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, *target(args))
