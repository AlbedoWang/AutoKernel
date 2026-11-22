"""Count provider pricings, kernel enumerations and derived plans during a build, for SECONDS, then print and exit.
python scripts/checks/enum_counts.py SECONDS SPACE WORKLOAD_JSON"""
import collections
import json
import os
import sys
import threading
import time

seconds, space_name, wd = float(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
import autokernel.kernel.api as API  # noqa: E402
import autokernel.kernel.enum_kernel as EK  # noqa: E402
import autokernel.search.providers as PR  # noqa: E402

n = collections.Counter()
windows = collections.Counter()
t0 = time.time()


def wrap(mod, name, key):
    orig = getattr(mod, name)

    def f(*a, **k):
        n[key] += 1
        return orig(*a, **k)
    setattr(mod, name, f)


wrap(EK, "derive", "derive")
orig_plan = API.plan_kernels


def plan_kernels(req, *a, **k):
    n["plan_kernels"] += 1
    windows[(req.ops, tuple(sorted(dict(req.modes).items())) if getattr(req, "modes", None) else ())] += 1
    return orig_plan(req, *a, **k)


API.plan_kernels = plan_kernels
PR.plan_kernels = plan_kernels
orig_price = PR.GenProvider.price


def price(self, g, k):
    n["price"] += 1
    return orig_price(self, g, k)


PR.GenProvider.price = price


def report():
    time.sleep(seconds)
    print(f"after {time.time() - t0:.0f}s:", dict(n), "distinct (window, modes)", len(windows), flush=True)
    os._exit(0)


threading.Thread(target=report, daemon=True).start()
import dataclasses  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.space import BASE, FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402
space = {"base": lambda: BASE, "spec": lambda: dataclasses.replace(BASE, rewrites=False)}[space_name]()
m, tab = PM.load("h100x8")
g, kw = workload(wd)
p = build(g, m, tab, gen=PR.GenProvider(m, executable=PR.any_skeleton_executable, general=space.general_engine),
          realizations=LIB_REALIZATIONS, space=space, **kw)
print(f"build done {time.time() - t0:.0f}s:", dict(n), "distinct (window, modes)", len(windows), flush=True)
os._exit(0)
