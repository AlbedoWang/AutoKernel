"""Which usable candidates and transfers appear only with the registered prefilters switched off (test_prefilters)."""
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
case = sys.argv[1]
g, kw = workload(T.CASES[case])


def mk():
    return build(g, m, tab, gen=GenProvider(m, executable=any_skeleton_executable, general=True),
                 realizations=LIB_REALIZATIONS, space=FULL, **kw)


p1 = mk()
with prefilter.disabled():
    p2 = mk()
d1 = {c.frag.digest for c in p1.cands if c.frag is not None}
x1 = {x.frag.digest for x in p1.xfers if x.frag is not None}
delivered = {(k[0], k[2].split("|", 1)[1]) for k in (x.need_key() for x in p2.xfers) if "|" in k[2]}
extra = [c for c in p2.cands if c.frag is not None and c.frag.digest not in d1
         and all((t, mo) in delivered for t, mo in c.modes.items() if mo != "mat")]
xextra = [x for x in p2.xfers if x.frag is not None and x.frag.digest not in x1]
print(case, "usable extra cands", len(extra))
for c in extra[:8]:
    print("  ", c.op, getattr(c, "provider", "lib"), c.modes, {t: str(l) for t, l in c.ins.items()})
print(case, "extra xfers", len(xextra))
print(collections.Counter((x.tensor, x.real.kind, str(x.src), str(x.dst)) for x in xextra).most_common(10))
