"""I2 (PLAN_redesign §3.3): a registered prefilter only saves work.

Each mechanism case is built twice, with the registered prefilters (search/prefilter.py) and with every one of them
switched to "accept"; the usable op candidates (every absorbed input delivered by some transfer) and the transfer
choices must be the same: every point a prefilter skips is rejected by its constructor or can never be selected."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.search import caps, prefilter  # noqa: E402,F401  (caps registers its prefilters)

CASES = {
    "C1_stream": dict(kind="single", case="C1", shape=dict(M=1024, K=1024, N=2048), world=8, mesh=[8]),
    "C2_push": dict(kind="single", case="C2", shape=dict(M=1024, K=2048, N=1024), world=8, mesh=[8]),
    "C3_allreduce": dict(kind="single", case="C3", shape=dict(M=8, H=1024), world=8, mesh=[8]),
    "C3_rows": dict(kind="single", case="C3", shape=dict(M=256, H=1024), world=8, mesh=[8]),
}


def _constructed(wd, gen):
    from autokernel.price import machine as PM
    from autokernel.search.problem import LIB_REALIZATIONS, build
    from autokernel.search.providers import GenProvider, any_skeleton_executable
    from autokernel.search.space import FULL
    from autokernel.workloads.registry import workload
    m, tab = PM.load("h100x8")
    g, kw = workload(wd)
    provider = GenProvider(m, executable=any_skeleton_executable, general=True) if gen else None
    p = build(g, m, tab, gen=provider, realizations=LIB_REALIZATIONS, space=FULL, **kw)
    # a candidate whose absorbed (moded) input no transfer delivers can never be selected: skipping it saves work
    delivered = {(k[0], k[2].split("|", 1)[1]) for k in (x.need_key() for x in p.xfers) if "|" in k[2]}
    usable = [c for c in p.cands if all((t, mode) in delivered for t, mode in c.modes.items() if mode != "mat")]
    cands = sorted((c.op, c.frag.digest if c.frag is not None else repr((c.name, c.tiling))) for c in usable)
    xfers = sorted((x.frag.digest if x.frag is not None else repr((x.need_key(), x.real))) for x in p.xfers)
    return cands, xfers


@pytest.mark.parametrize("gen", [False, True], ids=["lib", "gen"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_prefilters_only_save_work(case, gen):
    assert prefilter.REGISTRY, "no registered prefilters"
    with_filters = _constructed(CASES[case], gen)
    with prefilter.disabled():
        without = _constructed(CASES[case], gen)
    extra_cands = sorted(set(without[0]) - set(with_filters[0]))
    extra_xfers = sorted(set(without[1]) - set(with_filters[1]))
    assert not extra_cands and not extra_xfers, (extra_cands[:5], extra_xfers[:5])
    assert set(with_filters[0]) <= set(without[0]) and set(with_filters[1]) <= set(without[1])
