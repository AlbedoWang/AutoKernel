"""Step 3 D, part 10 (hard constraint before a search): the attention pieces of a case's full factored option space that
tables/<host>/leaf_measured.jsonl has no row for.  Every op's options of the full space priced (FSpace, PROCS forked
workers; pairs not priced here: d2_price.py counts their pieces too and exits 1 when any is priced by the roofline),
and Blocks.fallback read -- the workers' counts included (factored.py carries them back).  Reports the count, the
unique missing shapes (op, head extents, rows, keys, diagonal), the wall time, and the exact number of pairs the full
pricing would price (FSpace.all_pairs: per class producer keys x need keys; counted, not priced).
usage: python -P d10_cover.py OUT.json CASE PROCS  (README section 5 environment)"""
import json
import sys
import time
from collections import Counter

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c.factored import FSpace

MESH = MESHES[0]


def main(out, case_name, procs):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace(cs, MESH, m, tab, pairs=False, procs=procs)
    wall = time.time() - t0
    fb = Counter(fs.blocks.fallback)
    res = dict(case=case_name, mesh=MESH, wall_seconds=wall, phases=fs.phase, skeletons=sum(fs.skeletons.values()),
               options_before=sum(fs.unpruned.values()), options_after=sum(len(v) for v in fs.options.values()),
               roofline_pieces=sum(fb.values()), unique_missing=len(fb), pairs=sum(1 for _ in fs.all_pairs()),
               producer_keys=sum(len(v) for v in fs.prod.values()), need_keys=sum(len(v) for v in fs.need.values()),
               missing=[dict(op=k[0], heads=k[1], rows=k[2], keys=k[3], diagonal=k[4], pieces=v)
                        for k, v in fb.most_common()])
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"{case_name}: {res['skeletons']} skeletons, {res['options_before']} options ({res['options_after']} after "
          f"dominance) priced in {wall:.0f} s on {procs} processes; attention pieces priced by the roofline: "
          f"{res['roofline_pieces']} ({res['unique_missing']} unique shapes); pairs to price {res['pairs']} "
          f"({res['producer_keys']} producer keys, {res['need_keys']} need keys over the classes)")
    for x in res["missing"][:40]:
        print(f"  {x}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
