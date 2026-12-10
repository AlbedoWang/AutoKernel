"""M4 preparation, CPU: the device memory rank 0 of h100_anchor/execute.py needs for a full-layer case, before the box.
  reference   lib.reference keeps every tensor of the traced graph (no tensor freed): the sum over cs.traced.tensors of
              its size at fp32 (the fp32 reference) and at bf16 (the bf16 one; floating tensors only, others as declared)
              -- a lower bound of each run's peak (an op's own workspace not counted); execute.main runs the two one
              after the other, each freed before the next
  arena       execute.main's symmetric arena: max over the plans and devices of Layout.size after Executor.__init__
              (the same size on every rank; held while the reference runs)
usage (README section 5 environment): python -P mem_estimate.py --case C4|C6 --mesh 2x4 PLAN.json ...
  (plans whose NCCL collectives use a subgroup are skipped: Executor.__init__ makes their process groups)"""
import argparse
import math

from autokernel.price.machine import load as machine
from autokernel.runtime.expression import TORCH_DT
from proto.ir_study.common.cases import add_target_args, case, target
from proto.ir_study.common.cost import Blocks
from proto.ir_study.h100_anchor.execute import Executor
from proto.ir_study.h100_anchor.plans import load

GIB = 2 ** 30


def main(case_name, mesh, paths):
    cs = case(case_name, "full")
    g = cs.traced
    n = {t: math.prod(g.axes[a].size for a in g.tensors[t].axes) for t in g.tensors}
    fl = {t for t in g.tensors if TORCH_DT[g.tensors[t].dtype].is_floating_point}
    item = {t: TORCH_DT[g.tensors[t].dtype].itemsize for t in g.tensors}
    f32 = sum(n[t] * (4 if t in fl else item[t]) for t in g.tensors)
    b16 = sum(n[t] * (2 if t in fl else item[t]) for t in g.tensors)
    big = sorted(g.tensors, key=lambda t: -n[t])[:5]
    print(f"{case_name}: traced graph {len(g.tensors)} tensors, {len(g.ops)} ops; reference tensors fp32 "
          f"{f32 / GIB:.2f} GiB, bf16 {b16 / GIB:.2f} GiB; largest: "
          + ", ".join(f"{t} {[g.axes[a].size for a in g.tensors[t].axes]}" for t in big), flush=True)
    m, tab = machine("h100x8")
    blocks = Blocks(cs, m, tab)
    world = 8
    for p in paths:
        plan, s1, _ = load(p)
        if any(gr["chosen"].startswith("nccl:") and len(gr["members"]) < world for gr in s1["groups"]):
            print(f"{p}: skipped (subgroup NCCL collectives)", flush=True)
            continue
        ex = Executor(cs, plan, s1, blocks, 0, world)
        print(f"{p}: arena {max(ex.L.size.values()) / GIB:.2f} GiB (max over devices); rank 0 with the fp32 "
              f"reference >= {(max(ex.L.size.values()) + f32) / GIB:.2f} GiB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_target_args(ap)
    ap.add_argument("plans", nargs="+")
    args = ap.parse_args()
    main(*target(args), args.plans)
