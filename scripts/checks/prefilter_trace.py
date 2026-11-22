"""Trace prefilter outcomes for one input of one window (test_prefilters diagnosis)."""
import sys
sys.path.insert(0, "tests/unit")
import test_prefilters as T  # noqa: E402
import autokernel.search.boundary as B  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.caps import caps, edge_layout, legal, limit_window, source_matches, chunks_fit  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

case, op_name, tensor = sys.argv[1], sys.argv[2], sys.argv[3]
g0, kw = workload(T.CASES[case])
m, tab = PM.load("h100x8")
orig = B.boundary_specs
seen = []


def traced(g, m_, w, tilings, sources, *a, **k):
    if w.ops == (op_name,) and not seen:
        seen.append(1)
        lay = B.layout_of(g, tensor, tilings[op_name], "in")
        print("window", w.ops, "inputs", w.inputs, "tensor layout", lay)
        srcs = sources(tensor)
        print("sources", [str(s) for s in srcs])
        for cap in [c for c in caps(impl="gen") if legal(c) and c.side == "in"]:
            el = edge_layout(g, cap, tensor, lay)
            print(f"  {cap.mode:8s} limit_window={limit_window(g, cap, w, tensor, m_)!r} edge_layout={el} "
                  f"source_matches={[source_matches(g, cap, tensor, s) for s in srcs]}")
    return orig(g, m_, w, tilings, sources, *a, **k)


B.boundary_specs = traced
import autokernel.search.problem as Pr  # noqa: E402
Pr.boundary_specs = traced if hasattr(Pr, "boundary_specs") else None
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
build(g0, m, tab, gen=GenProvider(m, executable=any_skeleton_executable, general=True), realizations=LIB_REALIZATIONS,
      space=FULL, **kw)
