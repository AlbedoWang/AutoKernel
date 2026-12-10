"""Step 3 D, part 2: the full space of a case on a mesh priced once in the factored encoding (factored.py: round-3
rules, 1/N weight starts), PROCS worker processes, saved to PICKLE for the build and the later solve; no MILP.
Reports exact counts (skeletons, options before / after dominance per op; per class producer keys -- untimed
interfaces, weight starts and the case input; chained value layouts -- need keys and pairs), the wall time per phase
(skeleton enumeration, options, dominance, pairs, save), the peak resident memory (this process; the largest worker)
and the attention pieces priced by the roofline over everything priced (Blocks.fallback, the workers' included; exit
1 when any).
usage: python -P d2_price.py OUT.json PICKLE PROCS --case CASE --mesh {8,2x4,4x2} [--legacy-sublayer-override]
       (README section 5 environment; C2 / C5 are frozen: SystemExit without the override, CLAUDE.md)"""
import argparse
import json
import os
from collections import Counter
import resource
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.factored import MERGED, FSpace

MESH = None                             # set by main (--mesh)


def main(out, path, procs, case_name, mesh):
    global MESH
    MESH = mesh
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(MESH)}", flush=True)
    m, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace(cs, MESH, m, tab, procs=procs)
    t_space = time.time() - t0
    t0 = time.time()
    fallback = dict(fs.blocks.fallback)
    fs.save(path)
    t_save = time.time() - t0
    per = Counter(k[0] for k in fs.pairs)
    classes = {}
    for t in set(fs.prod) | set(fs.need):
        ks = fs.prod.get(t, {})
        classes[t] = dict(producer_keys=sum(i[1] != MERGED or ks[i][0][0] != "op" for i in ks),
                          chained=sum(i[1] == MERGED and ks[i][0][0] == "op" for i in ks),
                          need_keys=len(fs.need.get(t, {})),
                          pairs=per[t])
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    res = dict(case=case_name, mesh=MESH, procs=procs, pickle=path, pickle_bytes=os.path.getsize(path),
               phases=dict(fs.phase, save=t_save, total=t_space + t_save),
               roofline_pieces=sum(fallback.values()), roofline_keys={str(k): v for k, v in fallback.items()},
               peak_rss_gib=dict(main=self_kb / 2**20, largest_worker=child_kb / 2**20),
               totals=dict(skeletons=sum(fs.skeletons.values()), options_before=sum(fs.unpruned.values()),
                           options_after=sum(len(v) for v in fs.options.values()),
                           producer_keys=sum(c["producer_keys"] for c in classes.values()),
                           chained=sum(c["chained"] for c in classes.values()),
                           need_keys=sum(c["need_keys"] for c in classes.values()), pairs=len(fs.pairs)),
               ops={op: dict(skeletons=fs.skeletons[op], options_before=fs.unpruned[op],
                             options_after=len(fs.options[op]), worker_seconds=fs.op_seconds[op]) for op in cs.ops},
               classes=classes)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("procs", "pickle_bytes", "phases", "peak_rss_gib", "totals",
                                          "roofline_pieces")}, indent=1))
    print("\n| op | skeletons | options before | after | worker seconds |\n|---|---|---|---|---|")
    for op, r in res["ops"].items():
        print(f"| {op} | {r['skeletons']} | {r['options_before']} | {r['options_after']} | "
              f"{r['worker_seconds']:.1f} |")
    print("\n| class | producer keys | chained layouts | need keys | pairs |\n|---|---|---|---|---|")
    for t, c in sorted(classes.items(), key=lambda kv: -kv[1]["pairs"]):
        print(f"| {t} | {c['producer_keys']} | {c['chained']} | {c['need_keys']} | {c['pairs']} |")
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, options and pairs): {res['roofline_pieces']}")
    if res["roofline_pieces"]:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pickle")
    ap.add_argument("procs", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.pickle, args.procs, *target(args))
