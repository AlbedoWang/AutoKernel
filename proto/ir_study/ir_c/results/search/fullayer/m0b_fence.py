"""M0b fence check: the TOP programs of BASELINE_JSON (step3/b_baseline.py, coordinate-descent weight starts) by final
S1, each fused as b_baseline fuses it (milp.fuse) and then with fences=() (no barrier before the MLP block), its weight
starts by the same ir_c/weights.weight_coord_descent (aligned init, S1 by its own Blocks per process); the strict
expert baseline of a program is the faster of the fenced (BASELINE_JSON) and the fence-free run.  A program without
fences is the same program: not run again, marked.  Also the fence-free program (unfused) on the case's small instance
lowered and executed by common/check.py (values against the reference).  Blocks.fallback summed over the workers.
usage: python -P m0b_fence.py BASELINE_JSON OUT.json TOP --case CASE --mesh {8,2x4,4x2}  (README section 5
       environment)"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.check import check
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.weights import weight_coord_descent

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "step3"))
import b_baseline as B  # noqa: E402


def task(args):
    label, knobs = args
    e = B.env()
    cs, mesh = e["cs"], B.MESH
    seen = sum(e["blocks"].fallback.values())
    make = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == label and kn == knobs)
    fused, _ = fuse(cs, mesh, make(), e["m"], e["tab"], e["blocks"])
    out = dict(program=label, knobs=knobs, fences=list(fused.fences))
    small = case(B.CASE[0])
    prog = next(mk for lb, kn, mk in E.programs(small, mesh) if lb == label and kn == knobs)()
    r = check(small, lower(small, mesh, replace(prog, fences=())))
    out["small_check"] = dict(ok=r.ok, max_error=max(r.error.values()) if r.error else None,
                              violations=sorted(r.violations))
    if not fused.fences:
        return dict(out, same_program=True, roofline=sum(e["blocks"].fallback.values()) - seen)
    t0 = time.time()
    wc = weight_coord_descent(cs, mesh, replace(fused, fences=()), e["m"], e["tab"], e["blocks"])
    return dict(out, same_program=False, init=dict(makespan=wc.init_s1, params=B.axes(wc.init_params)),
                best=dict(makespan=wc.s1, params=B.axes(wc.params), breakdown=wc.breakdown), passes=wc.passes,
                evaluations=wc.evaluations, seconds=time.time() - t0,
                roofline=sum(e["blocks"].fallback.values()) - seen)


def main(baseline, out, top, case_name, mesh):
    B.CASE[0], B.MESH = case_name, mesh
    cs = B.env()["cs"]
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(mesh)}", flush=True)
    d = json.load(open(baseline))
    assert (d["case"], d["mesh"]) == (case_name, mesh_name(mesh)), (d["case"], d["mesh"])
    ranked = sorted((p for p in d["programs"] if "best" in p), key=lambda p: p["best"]["makespan"])[:top]
    with Pool(len(ranked)) as pool:
        res = pool.map(task, [(p["program"], p["knobs"]) for p in ranked])
    rows = []
    for p, r in zip(ranked, res):
        fenced = p["best"]["makespan"]
        free = fenced if r["same_program"] else r["best"]["makespan"]
        strict = min(fenced, free)
        rows.append(dict(r, fenced_s1=fenced, fence_free_s1=free, strict_s1=strict,
                         strict_fence="yes" if fenced <= free else "no"))
        print(f"{p['program']} {p['knobs']}: fenced {fenced * 1e3:.3f} ms, fence-free "
              f"{free * 1e3:.3f} ms{' (no fence: same program)' if r['same_program'] else ''} -> strict "
              f"{strict * 1e3:.3f} ms, fence {rows[-1]['strict_fence']}; small-instance check of the fence-free "
              f"program {r['small_check']}", flush=True)
    roofline = sum(r["roofline"] for r in res)
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), baseline=baseline, top=top, rows=rows,
                   roofline_pieces=roofline), open(out, "w"), indent=1, default=str)
    print(f"attention pieces priced by the roofline (every worker): {roofline}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("out")
    ap.add_argument("top", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.baseline, args.out, args.top, *target(args))
