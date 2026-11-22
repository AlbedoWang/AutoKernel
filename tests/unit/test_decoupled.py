"""The decoupled (two-stage) baseline of tools/solve.py and the fusion ablation switch."""
import dataclasses
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.tools.solve import fix_parallel  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


@pytest.fixture(scope="module")
def mt():
    return PM.load("h100x8")


def _c5():
    return workload(dict(kind="single", case="C5", shape=dict(S=16384, H=32, D=128), mesh=[8]))


def test_stage1_overlap_searches_serial_tilings(mt):
    """stage 1 (overlap) prices the ring / streamed serial ops with library kernels, so its tiling filter may fix a
    serial tiling; stage 1 (lib) never sees one"""
    m, tab = mt
    g, kw = _c5()
    kw2, rec = fix_parallel(g, m, tab, LIB_REALIZATIONS, dict(kw), 60, FULL, mode="overlap")
    p1 = build(g, m, tab, gen=None, realizations=LIB_REALIZATIONS, space=SPEC_FULL, **kw)
    assert any(c.tiling.mesh_serial for c in p1.cands), "stage 1 must see serial candidates"
    assert rec["serial"] and rec["mode"] == "overlap"
    # stage 2 admits exactly stage 1's tiling of every op
    attn = g.op_by_name("attn")
    from autokernel.mesh import candidates as C
    ok = [t for t in C.tilings(g, attn, serial=True) if kw2["tiling_filter"](attn, t)]
    assert ok and {t.describe() for t in ok} == {rec["tilings"]["attn"]}
    kw3, rec3 = fix_parallel(g, m, tab, LIB_REALIZATIONS, dict(kw), 60, FULL, mode="lib")
    assert not rec3["serial"] and " ser " not in rec3["tilings"]["attn"]


def test_fusion_switch_bounds_convex_windows(mt):
    """--off fusion with convex windows: one-op windows only (Space.max_window_ops = 1)"""
    from autokernel.search.windows import convex_windows
    from autokernel.mesh.schedule import order
    g, _ = workload(dict(kind="w1", L=1, M=4096, fwd_only=True, mesh=[8]))
    sp = dataclasses.replace(FULL, windows="convex", max_window_ops=1)
    ws = convex_windows(g, order(g), max_ops=sp.max_window_ops, max_dots=2)
    assert ws and max(len(w.ops) for w in ws) == 1
    ws8 = convex_windows(g, order(g), max_ops=FULL.max_window_ops, max_dots=2)
    assert max(len(w.ops) for w in ws8) > 1
