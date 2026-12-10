"""M0b: the cost of the expert baseline's coordinate descent (step3/b_baseline.descent, one process, the task each pool
worker runs: fuse, own-placement S1, ir_c/weights.weight_coord_descent) on N programs drawn at random (seed 0) from
the applicable ones of a case and mesh; per program its wall seconds, passes and S1 evaluations.
usage: python -P m0b_sample.py N --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import os
import random
import sys
import time

from proto.ir_study.common.cases import add_target_args, mesh_name, target
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "step3"))
import b_baseline as B  # noqa: E402


def main(n, case_name, mesh):
    B.CASE[0], B.MESH = case_name, mesh
    cs = B.env()["cs"]
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(mesh)}", flush=True)
    ok = []
    for label, knobs, make in E.programs(cs, mesh):
        try:
            lower(cs, mesh, make())
            ok.append((label, knobs))
        except Exception:                       # noqa: BLE001 -- not applicable
            continue
    total = []
    for label, knobs in random.Random(0).sample(ok, n):
        t0 = time.time()
        r = B.descent((0, label, knobs))
        total.append(time.time() - t0)
        print(f"{label} {knobs}: {total[-1]:.1f} s, " + (f"passes {r['passes']}, evaluations {r['evaluations']}, own "
              f"{r['own']['makespan'] * 1e3:.3f}, init {r['init']['makespan'] * 1e3:.3f}, final "
              f"{r['best']['makespan'] * 1e3:.3f} ms" if "best" in r else f"error {r['error']}"), flush=True)
    print(f"{n} of {len(ok)} applicable programs: mean {sum(total) / n:.1f} s per program; estimated "
          f"{sum(total) / n * len(ok):.0f} CPU s for all {len(ok)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.n, *target(args))
