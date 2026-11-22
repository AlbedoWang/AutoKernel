"""Time kernel-plan enumeration per fusion window (search cost diagnosis): workload JSON, window size bound."""
import json
import sys
import time

from autokernel.kernel.api import SearchBudget, plan_kernels, request_from_ops
from autokernel.price import machine as PM
from autokernel.search.boundary import joint_tilings, windows
from autokernel.workloads.registry import workload

wd = json.loads(sys.argv[1])
max_ops = int(sys.argv[2]) if len(sys.argv) > 2 else 8
g, _ = workload(wd)
m, _ = PM.load("h100x8")
rows = []
for w in windows(g, max_ops=max_ops):
    for tilings in joint_tilings(g, w, limit=1):
        t = time.time()
        try:
            req = request_from_ops(g, list(w.ops), tilings, budget=SearchBudget(depth=0, max_variants=1))
            ps = plan_kernels(req, g, m, tilings=tilings, stats=False)
            n = len(ps.entries)
        except Exception as e:  # noqa: BLE001
            n = type(e).__name__
        dt = time.time() - t
        rows.append((dt, w.ops, n))
        print(f"{dt:8.2f}s {n!s:>6} {w.ops}", flush=True)
        if dt > 300:
            sys.exit(0)
