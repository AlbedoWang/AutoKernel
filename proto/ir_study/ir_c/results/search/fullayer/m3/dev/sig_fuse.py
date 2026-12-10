"""M3 development: does milp.fuse change a program's signature hash?  Per expert of experts.programs on one case x
mesh x size that lowers: lns.signature_hash of the program lowered as written vs fused (milp.fuse) then lowered, both
at the program's own params and at params ().  Signature.key leaves kernel grouping out (common/signature.py:44-46);
this measures whether the moves / shared loops it keeps also stay the same.
usage (README section 5 environment): python -P sig_fuse.py --case C4 --mesh 2x4 [--size small|full]"""
import argparse
import time
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse


def main(case_name, mesh, size):
    cs = case(case_name, size)
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    same = differ = skipped = 0
    t_lower = t_fuse = 0.0
    for label, knobs, make in E.programs(cs, mesh):
        for own in (True, False):
            try:
                prog = make() if own else replace(make(), params=())
                t0 = time.perf_counter()
                a = lns.signature_hash(cs, lower(cs, mesh, prog))
                t1 = time.perf_counter()
                b = lns.signature_hash(cs, lower(cs, mesh, fuse(cs, mesh, prog, m, tab, blocks)[0]))
                t2 = time.perf_counter()
            except (Illegal, ValueError, IndexError):
                skipped += 1
                continue
            t_lower, t_fuse = t_lower + t1 - t0, t_fuse + t2 - t1
            if a == b:
                same += 1
            else:
                differ += 1
                print(f"differs: {label} {knobs} own params {own}: {a} unfused, {b} fused")
    print(f"{case_name} {size} {mesh_name(mesh)}: {same} same, {differ} different, {skipped} not lowerable; seconds "
          f"lower + signature {t_lower:.1f}, fuse + lower + signature {t_fuse:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_target_args(ap)
    ap.add_argument("--size", default="small")
    a = ap.parse_args()
    main(*target(a), a.size)
