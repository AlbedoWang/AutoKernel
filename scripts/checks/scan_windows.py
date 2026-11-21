"""plans whose kernel windows split a shared iteration axis differently across members (the {norm, qn, qr} bug)"""
import glob, json, sys
from autokernel.workloads.registry import workload
from autokernel.search import export
bad = []
n = 0
for d in sys.argv[1:]:
    for f in sorted(glob.glob(f"{d}/**/*.json", recursive=True)):
        try:
            p = json.load(open(f))
        except Exception:
            continue
        if "workload" not in p or not p.get("kernels"):
            continue
        n += 1
        try:
            g, _ = workload(p["workload"])
            asg = export.plan_from_json(p)
        except Exception as e:
            continue
        for k in p["kernels"]:
            seen = {}
            for name in k["ops"]:
                t = asg.tilings.get(name)
                if t is None:
                    continue
                op = g.op_by_name(name)
                for a in op.iter_axes:
                    if g.axes[a].parts:
                        continue
                    fct = 1
                    for u, axis, dd in t.map:
                        if axis == a and dd.kind != "routed":
                            fct *= g.mesh.size(u)
                    e = g.axes[a].size // fct
                    if seen.setdefault(a, e) != e:
                        bad.append((f, k["ops"], a))
print("plans", n, "bad", len(bad))
for b in sorted(set((f, tuple(o), a) for f, o, a in bad)):
    print("BAD", *b)
