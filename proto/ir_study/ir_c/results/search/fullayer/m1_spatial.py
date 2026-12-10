"""M1 acceptance 3: spatial.SpatialSpace of a full-layer case's coarse graph on a mesh at full size, PROCS processes:
option and pair counts per MacroOp (SpatialSpace.counts: options, distinct need keys over its inputs, distinct
producer keys over its exits, pairs it reads), wall seconds (options, pairs, total), Blocks.fallback (asserted 0).
usage: python -P m1_spatial.py OUT.json PROCS --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.spatial import SpatialSpace


def main(out, procs, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    t0 = time.time()
    sp = SpatialSpace(cg, mesh, m, tab, procs=procs)
    total = time.time() - t0
    counts = sp.counts()
    print(f"{name} full {mesh_name(mesh)}: {len(cg.macros)} MacroOps, options "
          f"{sum(len(v) for v in sp.options.values())} in {sp.option_seconds:.1f} s; pairs {len(sp.pairs)} in "
          f"{sp.pair_seconds:.1f} s on {procs} processes; total {total:.1f} s; Blocks.fallback {sp.fallback}")
    for k, v in counts.items():
        print(f"  {k:28s} options {v[0]:4d}  need keys {v[1]:4d}  producer keys {v[2]:4d}  pairs read {v[3]:6d}")
    json.dump(dict(case=name, mesh=mesh_name(mesh), procs=procs, macros=len(cg.macros),
                   options=sum(len(v) for v in sp.options.values()), pairs=len(sp.pairs),
                   option_seconds=sp.option_seconds, pair_seconds=sp.pair_seconds, total_seconds=total,
                   fallback=sp.fallback, per_macro={k: dict(zip(("options", "need_keys", "prod_keys", "pairs"), v))
                                                    for k, v in counts.items()}), open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.procs, *target(args))
