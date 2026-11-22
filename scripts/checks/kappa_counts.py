"""How many kernel enumerations (window, tilings, boundary) a build asks for: plan_kernels stubbed to raise Illegal."""
import collections
import json
import sys
import time

space_name, wd = sys.argv[1], json.loads(sys.argv[2])
import autokernel.kernel.api as API  # noqa: E402
import autokernel.search.providers as PR  # noqa: E402
from autokernel.mesh.ir import Illegal  # noqa: E402

n = collections.Counter()
by_size = collections.Counter()


def plan_kernels(req, *a, **k):
    n["plan_kernels"] += 1
    by_size[len(req.ops)] += 1
    n["modes:" + ("hooked" if dict(req.modes or ()) else "local")] += 1

    class Empty:
        entries = []

        def best(self, *a, **k):
            return None
    return Empty()


API.plan_kernels = plan_kernels
PR.plan_kernels = plan_kernels
import dataclasses  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.space import BASE  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
space = {"base": lambda: BASE, "spec": lambda: dataclasses.replace(BASE, rewrites=False), "full": lambda: FULL,
         "fullspec": lambda: dataclasses.replace(FULL, rewrites=False)}[space_name]()
m, tab = PM.load("h100x8")
g, kw = workload(wd)
t = time.time()
build(g, m, tab, gen=PR.GenProvider(m, executable=PR.any_skeleton_executable, general=space.general_engine),
      realizations=LIB_REALIZATIONS, space=space, **kw)
print(f"{time.time() - t:.0f}s", dict(n), "by window size", dict(sorted(by_size.items())), flush=True)
