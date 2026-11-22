"""Build the same problem twice in one process and diff the first candidate whose fragment differs."""
import json
import sys

sys.path.insert(0, "tests/unit")
import test_prefilters as T  # noqa: E402
from autokernel.mesh.frag import frag_to_json  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

m, tab = PM.load("h100x8")
g, kw = workload(T.CASES[sys.argv[1]])


def mk():
    p = build(g, m, tab, gen=GenProvider(m, executable=any_skeleton_executable, general=True),
              realizations=LIB_REALIZATIONS, space=FULL, **kw)
    return {(c.op, tuple(sorted(c.modes.items())), c.tiling.describe(), c.frag.digest): c for c in p.cands
            if c.frag is not None and getattr(c, "provider", "lib") == "gen"}


a, b = mk(), mk()
ka = {k[:3]: c for k, c in a.items()}
kb = {k[:3]: c for k, c in b.items()}
for key in ka:
    if key in kb and ka[key].frag.digest != kb[key].frag.digest:
        x, y = json.loads(json.dumps(frag_to_json(ka[key].frag))), json.loads(json.dumps(frag_to_json(kb[key].frag)))

        def diff(u, v, path=""):
            if type(u) != type(v):
                print(path, type(u).__name__, type(v).__name__)
            elif isinstance(u, dict):
                for k in sorted(set(u) | set(v)):
                    if u.get(k) != v.get(k):
                        diff(u.get(k), v.get(k), f"{path}.{k}")
            elif isinstance(u, list) and len(u) == len(v):
                for i, (p, q) in enumerate(zip(u, v)):
                    if p != q:
                        diff(p, q, f"{path}[{i}]")
            else:
                print(path, str(u)[:200], "|", str(v)[:200])
        print("point", key, "price", ka[key].time, kb[key].time)
        diff(x, y)
        break
else:
    print("no differing point", len(ka), len(kb))
