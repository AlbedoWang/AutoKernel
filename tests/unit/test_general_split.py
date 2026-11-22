"""The general engine merges a split (split-K) kernel once: merge_split ends with "parts that arrive early return", so a
second stage over the split axis would run in the last part only, and its workspace / flag / declarations collide with the
first merge's (nvcc: "W" / "is_last" already declared).  Found on the GPU in the E2E batch: MLA absorbed, window
{norm, qn, qr} split 8-way over e -- the RMSNorm's sum of squares and the projections' accumulation are two stages over
e.  The engine now rejects such programs (EngineError), so the search never keeps one."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402


def test_no_kept_general_kernel_merges_two_split_stages():
    """every generated-kernel candidate the search keeps: the general engine's source has at most one split merge"""
    from autokernel.search.providers import codegen_spec, general_codegen_spec
    m, tab = PM.load("h100x8")
    g, kw = workload(dict(kind="mla", B=32, N=1024, world=8, mesh=[8]))
    gp = GenProvider(m, executable=any_skeleton_executable, general=True)
    import dataclasses
    # (the specification's windows: the claim is about the general engine's split merges; the rewrite alternatives'
    # windows multiply the kernel enumeration of this MLA build past the suite's time limit)
    from tests.helpers.spaces import SPEC_FULL
    p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=dataclasses.replace(SPEC_FULL, windows="convex"), **kw)
    general, bad = 0, []
    for c in p.cands:
        if getattr(c, "provider", "lib") != "gen" or getattr(c, "kernel", None) is None:
            continue
        if codegen_spec(p.g, c.kappa, c.kernel) is not None:
            continue                                   # a skeleton kernel, not the general engine
        r = general_codegen_spec(p.g, c.kappa, c.kernel)
        if r is None:
            continue
        general += 1
        if r[1]["src"].count("float* W = p.ws") > 1:
            bad.append(c.name)
    assert general > 0, "the window set must contain general-engine kernels"
    assert not bad, bad[:5]
