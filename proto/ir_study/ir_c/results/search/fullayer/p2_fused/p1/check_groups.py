"""P1 build-time check (CPU, no GPU): for every fused plan JSON in PLANS_DIR, the executor's fused-node analysis
(execute.Executor.fused_groups on the plan's replay) and every device's fused function source
(fused_group.plan_group) -- legality, external inputs / outputs, internal classes, no NotImplementedError -- and
the plan's arena per device (execute.Layout) with and without the group-internal pieces (the unfused plan JSON's
arena too).  Prints the generated source of device 0's groups for the first plan.
usage (README section 5 environment): python -P check_groups.py PLANS_DIR"""
import glob
import json
import os
import sys
import types

from proto.ir_study.common.cases import case
from proto.ir_study.h100_anchor.execute import Executor, Layout, Replay
from proto.ir_study.h100_anchor.fused_group import plan_group
from proto.ir_study.h100_anchor.plans import load
from autokernel.runtime.expression import TORCH_DT


def main(d):
    cases, shown = {}, False
    for path in sorted(glob.glob(os.path.join(d, "*_fused.json"))):
        plan, s1, rec = load(path)[0], load(path)[1], json.load(open(path))
        cs = cases.setdefault(rec["case"], case(rec["case"], "full"))
        g = cs.g
        rp = Replay(cs, plan)
        ex = types.SimpleNamespace(g=g, plan=plan, rp=rp, s1=s1)
        fused, internal = Executor.fused_groups(ex)
        dtypes = {t: TORCH_DT[g.tensors[t].dtype] for t in g.tensors}
        a_int = max(Layout(cs, plan, rp, dtypes, internal).size.values())
        a_all = max(Layout(cs, plan, rp, dtypes).size.values())
        up, us = load(path.replace("_fused.json", "_unfused.json"))[:2]
        a_unf = max(Layout(cs, up, Replay(cs, up), dtypes).size.values())
        srcs = {}
        for k, (members, ext_in, ext_out, meta) in fused.items():
            fp = plan_group(g, [plan.tasks[i] for i in members], ext_in, ext_out, meta)
            srcs[k] = fp
        n_int = len({c for fp in srcs.values() for c in fp.internal_classes})
        print(f"{os.path.basename(path)}: {len(fused)} fused nodes, all built; group-internal pieces {len(internal)} "
              f"({n_int} classes); arena/device: fused plan {a_int / 2**30:.3f} GiB, fused plan with internal tiles "
              f"{a_all / 2**30:.3f} GiB, unfused plan {a_unf / 2**30:.3f} GiB; per group (ops: ext in / out / "
              f"internal classes):", flush=True)
        seen = set()
        for k, fp in srcs.items():
            if fp.ops in seen:
                continue
            seen.add(fp.ops)
            print(f"    {len(fp.ops)} ops {fp.ops[0]}..{fp.ops[-1]}: in {[(t, s, dt) for t, s, dt in fp.ext_in_specs]} "
                  f"out {[(t, s, dt) for t, s, dt in fp.ext_out_specs]} internal {len(fp.internal_classes)}")
            if not shown:
                print(fp.source)
        shown = True


if __name__ == "__main__":
    main(sys.argv[1])
