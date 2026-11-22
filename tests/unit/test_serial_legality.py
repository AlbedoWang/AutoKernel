"""The C6 export dimensions from test_runtime_cpu: a library logsumexp cannot sum finalized serial chunks.
The original solver exported this point and all eight H100 ranks rejected it in SerialExec._check_supported.
These tests exercise compiler behavior only; CUDA acceptance uses tools.run on the exported plan.
"""
import dataclasses
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")
pytest.importorskip("gurobipy")

from autokernel.mesh.ir import BLOCK, Tiling  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.runtime.lower import lower  # noqa: E402
from autokernel.search import export, mesh_problem, milp  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


def problem(allow_plain):
    wd = dict(kind="single", case="C6", shape=dict(M=64, E=64, V=256), mesh=[8])
    g, kw = workload(wd)
    m, tab = PM.load("h100x8")
    serial = Tiling("mesh", "lse", (), (("v", 1, ("u",), BLOCK),))
    p = mesh_problem.build(g, m, tab,
                          space=dataclasses.replace(SPEC_FULL, prune_serial=False, step_movers=("nccl",), serial_routes=("owner",)),
                          realizations=("lib",),
                          tiling_filter=lambda op, tl: tl == serial or
                          ((allow_plain or op.name != "lse") and tl == Tiling("mesh", op.name, (), ())), **kw)
    return wd, g, p


def test_unexecutable_serial_only_problem_is_infeasible():
    _, _, p = problem(False)
    assert milp.solve(p) is None


def test_search_exports_an_executable_alternative():
    _, g, p = problem(True)
    sol = milp.solve(p)
    assert sol is not None
    asg = export.plan_from_json(export.plan_to_json(export.from_solution(p, sol)))
    plan = lower(g, asg)
    assert not asg.tilings["lse"].mesh_serial
    assert any(t.args.get("op") == "lse" for t in plan.tasks)
