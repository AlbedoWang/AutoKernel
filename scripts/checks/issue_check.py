"""every plan in the given dirs: lower it and check that no task depends on a task issued in a later segment
(interp._issue_order's check, without importing the GPU runtime)"""
import json, sys, glob, os
from autokernel.workloads.registry import workload
from autokernel.search import export
from autokernel.mesh.schedule import apply_recompute
from autokernel.runtime.lower import lower
bad = 0
files = [f for d in sys.argv[1:] for f in sorted(glob.glob(os.path.join(d, "*.json"))) if not os.path.basename(f).startswith("_")]
for f in files:
    try:
        d = json.load(open(f))
        if "workload" not in d:
            continue
        g, _ = workload(d["workload"])
        asg = export.plan_from_json(d)
        g, asg = apply_recompute(g, asg)
        asg.kernels = d.get("kernels", [])
        plan = lower(g, asg, pred_us=d.get("pred_us", 0.0))
    except Exception as e:
        print("LOWER_ERR", os.path.basename(f), type(e).__name__, str(e)[:150], flush=True)
        bad += 1
        continue
    seg_of = {t.id: t.issue_seg for t in plan.tasks}
    errs = [(t.id, d_) for t in plan.tasks for d_ in list(t.deps) + list(getattr(t, "after", [])) if d_ in seg_of and seg_of[d_] > t.issue_seg]
    if errs:
        bad += 1
        print("ISSUE_ERR", os.path.basename(f), len(errs), errs[:3], flush=True)
print("checked", len(files), "bad", bad)
