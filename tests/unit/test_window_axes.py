"""A fused window is one kernel with one extent per axis (kernel/lower_ops.local_sizes): its members must split every axis
they iterate alike, also siblings without an internal edge.  Found by the E2E batch's G5 + tools/check_ops on the GPU: MLA
absorbed, window {norm, qn, qr} with qn replicated over s and qr split over s -- the kernel's s extent was qr's (2 of 16),
so Qn was computed on 2 of its 16 s positions (rel 1.06) while Qr was right."""
import dataclasses
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402


def _extents(g, op, t):
    out = {}
    for a in op.iter_axes:
        if g.axes[a].parts:
            continue
        f = 1
        for u, axis, d in t.map:
            if axis == a and d.kind != "routed":
                f *= g.mesh.size(u)
        out[a] = g.axes[a].size // f
    return out


def test_window_members_split_shared_axes_alike():
    m, tab = PM.load("h100x8")
    g, kw = workload(dict(kind="mla", B=32, N=1024, world=8, mesh=[8]))
    gp = GenProvider(m, executable=any_skeleton_executable, general=True)
    p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=dataclasses.replace(FULL, windows="convex"), **kw)
    windows, bad = 0, []
    for c in p.cands:
        members = {c.op: c.tiling, **getattr(c, "cover_tilings", {})}
        if len(members) < 2:
            continue
        windows += 1
        seen = {}
        for name, t in members.items():
            for a, n in _extents(p.g, p.g.op_by_name(name), t).items():     # (the candidates' graph: extraction nodes)
                if seen.setdefault(a, (n, name))[0] != n:
                    bad.append((c.name, a, seen[a], (n, name)))
    assert windows > 0
    assert not bad, bad[:5]
