"""I1 (PLAN_redesign §4.1): an op's semantics is its expression; `op.kind` is a derived label that only library
dispatch, the library leaf price table and the declared grouped exception (D6) may read.

Every read of `Op.kind` during a whole pipeline -- expansion (graph rewrites), candidate construction, the MILP, export
and strict assembly -- is recorded by module; a module outside the allow-list fails the test."""
import os
import sys

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.mesh import ir  # noqa: E402

ALLOWED = {
    "autokernel.runtime.dispatch",          # library dispatch
    "autokernel.runtime.lib",               # library execution: runner table keyed by the label
    "autokernel.price.leaf",                # library leaf price table
    "autokernel.mesh.classify",             # computes the label from the expression
    "autokernel.mesh.extract",              # records the label on constructed ops
    "autokernel.mesh.semantics",            # Graph.op construction sugar: expr_of(kind, spec), once
    "autokernel.mesh.ir",                   # Graph.op construction and the grouped (D6) declared exception
    "autokernel.mesh.serialize",            # plan / graph JSON
    "autokernel.kernel.lower_ops",          # D6: the grouped leaf has no dense expression
    "dataclasses",                          # dataclasses.replace / asdict copy every field
}


def _pipeline(wd):
    from autokernel.price import machine as PM
    from autokernel.runtime.lower import assemble
    from autokernel.search import export, milp
    from autokernel.search.mesh_problem import build
    from autokernel.search.space import BASE
    from autokernel.workloads.registry import workload
    m, tab = PM.load("h100x8")
    g, kw = workload(wd)
    p = build(g, m, tab, space=BASE, **kw)
    sol = milp.solve(p, time_limit=60)
    assert sol is not None
    asg = export.plan_from_json(export.plan_to_json(export.from_solution(p, sol)))
    assemble(p.g, asg)


@pytest.mark.parametrize("wd", [
    dict(kind="llama", L=1, mesh=[8], world=8, fwd_only=True, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512)),
    dict(kind="mla", B=32, N=1024, world=8, mesh=[8]),
], ids=["llama", "mla"])
def test_only_library_matching_reads_the_op_label(monkeypatch, wd):
    readers = {}
    original = ir.Op.__getattribute__

    def read(self, name):
        if name == "kind":
            frame = sys._getframe(1)
            module = frame.f_globals.get("__name__", "?")
            readers.setdefault(module, set()).add(f"{frame.f_code.co_name}:{frame.f_lineno}")
        return original(self, name)

    monkeypatch.setattr(ir.Op, "__getattribute__", read)
    _pipeline(wd)
    outside = {m: sorted(sites) for m, sites in readers.items() if m not in ALLOWED}
    assert not outside, outside
