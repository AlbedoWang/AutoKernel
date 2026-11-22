"""Do the prefilter on/off builds differ in (op, modes) points or only in the digests of the same points?"""
import collections
import sys

sys.path.insert(0, "tests/unit")
import test_prefilters as T  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search import prefilter  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

m, tab = PM.load("h100x8")
g, kw = workload(T.CASES[sys.argv[1]])


def mk():
    p = build(g, m, tab, gen=GenProvider(m, executable=any_skeleton_executable, general=True),
              realizations=LIB_REALIZATIONS, space=FULL, **kw)
    by = collections.defaultdict(set)
    for c in p.cands:
        if c.frag is not None and getattr(c, "provider", "lib") == "gen":
            by[(c.op, tuple(sorted(c.modes.items())), c.tiling.describe())].add(c.frag.digest)
    return by


a, b = mk(), mk()
print("same build twice: identical", a == b, len(a))
with prefilter.disabled():
    c = mk()
only = [k for k in c if k not in a]
diff = [k for k in a if k in c and a[k] != c[k]]
print("points only without prefilters", len(only), only[:6])
print("same point, different digests", len(diff), diff[:6])
