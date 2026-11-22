"""A transfer lands by the earliest *chosen* consumer of its layout, not the earliest candidate consumer.  Found by the M2
regression's cross-pricing: in l8b_T8192 a fused window anchored at k_0's segment also reads Wv_0@R, so Wv_0's gather had
to land at segment 2 although the chosen consumer v_0 runs at 3 -- no depth-3 prefetch, a shorter overlap window, and the
restricted problem (old tilings fixed, fewer candidates) beat the full one by 0.5-1%."""
import copy
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.price import machine as PM  # noqa: E402
from autokernel.search import milp  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import BASE  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401

SIZES = dict(B=8, S=256, e=1024, h=8, d=128, f=2048, kv=2)


@pytest.fixture(scope="module")
def solved():
    m, tab = PM.load("h100x8")
    g, kw = workload(dict(kind="llama", L=1, sizes=SIZES, fwd_only=True, world=8, mesh=[8]))
    gp = GenProvider(m, executable=any_skeleton_executable, general=False)
    p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=SPEC, **kw)
    return g, p, milp.solve(p, time_limit=120)


def test_one_transfer_set_per_consumer_segment(solved):
    _, p, _ = solved
    multi = 0
    for k, d in p.needs.items():
        segs = set(d["segs"])
        plain = {xf.c_first for xf in p.xfers if xf.need_key() == k and xf.real.kind in ("lib", "async", "lamport_ag")}
        if len(segs) < 2 or not plain or d.get("mode") or k[1] == "opt":
            continue
        multi += 1
        # (async transfers of the earliest segments may be cut by depth; library ones exist for every segment)
        lib = {xf.c_first for xf in p.xfers if xf.need_key() == k and xf.real.kind == "lib"}
        assert segs <= lib, (k, sorted(segs), sorted(lib))
    assert multi > 0, "the layer has needs with consumers in several segments"


def test_chosen_transfer_lands_by_the_earliest_chosen_consumer(solved):
    _, p, sol = solved
    chosen = set(sol["pick"].values())
    for k, i in sol["real"].items():
        if i is None:
            continue
        d = p.needs[k]
        segs = [s for ci, s in zip(d["consumers"], d["segs"]) if ci in chosen]
        if segs:
            assert p.xfers[i].c_first <= min(segs), (k, p.xfers[i].c_first, segs)


def test_landing_at_the_earliest_candidate_is_a_restriction(solved):
    """the old rule (every transfer lands by the earliest candidate consumer) is the subset of transfers with c_first =
    min(segs): its optimum is never lower"""
    _, p, sol = solved
    q = copy.copy(p)
    q.xfers = [xf for xf in p.xfers if xf.c_first == min(p.needs[xf.need_key()]["segs"]) or xf.real.kind.startswith("fused")]
    assert len(q.xfers) < len(p.xfers)
    old = milp.solve(q, time_limit=120)
    assert old is not None and sol["obj"] <= old["obj"] * (1 + 1e-4)
