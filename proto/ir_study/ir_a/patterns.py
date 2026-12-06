"""Small-bound enumeration of IR A's new-pattern potential (NOTES.md section 4): on C2, one representative of every
signature class of the attention op (space.signature_classes), every other op sequence-sharded as the I/O contract,
reads at their default level, partial outputs left to their reader; each program lowered, checked (common.check) and
classified (common.catalog.family).

usage: patterns.py MESH_INDEX WORKERS OUT_JSON
"""
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import Illegal, lower
from proto.ir_study.ir_a.programs import family_program

CS = case("C2")
_REPS = []


def _one(i):
    mesh, (cls, sched) = _REPS[i]
    p = family_program(CS, mesh, "agkv")            # every op sequence-sharded, then the attention replaced
    p.sched[C.roles(CS).attention] = sched
    try:
        plan = lower(p)
    except Illegal as e:
        return i, "illegal", str(e).split(":")[0], str(e)[:200]
    r = check(CS, plan)
    if not r.ok:
        return i, "check", sorted(r.violations), None
    return i, "ok", C.family(CS, plan), signature(CS, plan).key


def main(mi, workers, out):
    mesh = MESHES[mi]
    att = C.roles(CS).attention
    _REPS.extend((mesh, x) for x in S.signature_classes(CS.g, mesh, att).items())
    C.catalog(CS, mesh)
    t0 = time.time()
    with Pool(workers) as pool:
        res = pool.map(_one, range(len(_REPS)), chunksize=4)
    status = Counter((s, str(f)) for _, s, f, _ in res)
    new = {k for _, s, f, k in res if s == "ok" and f is None}
    why = Counter(k.split(" on ")[0].split(":")[-1].strip()[:60] for _, s, _, k in res if s == "illegal")
    fams = Counter(f for _, s, f, _ in res if s == "ok" and f)
    summary = dict(mesh=mesh, classes=len(_REPS), seconds=round(time.time() - t0, 1),
                   status={f"{s}:{f}": n for (s, f), n in status.items()},
                   ok=sum(s == "ok" for _, s, _, _ in res), catalog_families=dict(fams),
                   distinct_new_signatures=len(new), illegal_reasons=dict(why.most_common(8)))
    print(json.dumps(summary, indent=1))
    examples = [dict(cls=str(_REPS[i][1][0]), sched=str(_REPS[i][1][1]))
                for i, s, f, _ in res if s == "ok" and f is None][:20]
    with open(out, "w") as fh:
        json.dump(dict(summary=summary, examples=examples,
                       results=[(str(_REPS[i][1][0]), s, str(f), k if s == "illegal" else None)
                                for i, s, f, k in res]), fh, indent=1)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
