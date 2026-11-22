"""A real Llama norm waits on peers while a following projection prefetches its weight.

Shapes are the existing memory / mode-port regression graph. This checks solver feasibility, not tensor simulation.
"""
import pytest

from autokernel.kernel.api import SearchBudget
from autokernel.mesh.ir import BLOCK
from autokernel.price import machine as PM
from autokernel.search import milp
from autokernel.search.problem import build
from autokernel.search.providers import GenProvider
from autokernel.workloads.registry import workload
from tests.helpers.spaces import SPEC, SPEC_FULL  # noqa: E402,F401


def wait_problem(mode):
    wd = dict(kind="llama", L=1, sizes=dict(B=8, S=64, e=256, h=8, d=32, f=512),
              fwd_only=True, world=8, mesh=[8])
    g, kw = workload(wd)
    m, tab = PM.load("h100x8")
    gen = (GenProvider(m, general=True, only_general=mode == "general", budget=SearchBudget(depth=0))
           if mode in ("mc", "general") else None)
    p = build(g, m, tab, gen=gen, max_ops=1, realizations=("lib", "async", "fused_rread"),
              tiling_filter=lambda op, t: t.map == (("u", "h", BLOCK),) if op.name == "wo_0" else not t.map,
              resident_filter=lambda w, lay: (any(st.kind == "S" for _, st in lay.per_unit) if w == "Wup_0"
                                              else all(st.kind == "R" for _, st in lay.per_unit)), **kw, space=SPEC)
    restrictions = {
        "add1_0": lambda c: all(st.kind == "P" for _, st in c.outs["X2_0"].per_unit),
        "norm2_0": lambda c: c.modes.get("X2_0") == ("rread" if mode == "general" else mode)
                            and c.provider == ("lib" if mode == "rread" else "gen"),
        "up_0": lambda c: not c.modes,
    }
    for op, accepts in restrictions.items():
        p.by_op[op] = [i for i in p.by_op[op] if accepts(p.cands[i])]
        assert p.by_op[op], f"missing existing {mode} candidate for {op}"
    return wd, g, p


@pytest.mark.parametrize("mode", ["rread", "mc", "general"])
def test_peer_wait_and_overlapping_nccl_are_not_selected_together(mode):
    _, _, p = wait_problem(mode)
    assert milp.solve(p) is not None, "the wait kernel must be usable without the conflicting prefetch"
    xf = next(x for x in p.xfers if x.tensor == "Wup_0" and x.real.kind == "async" and x.real.depth == 1
              and x.c_first == p.pos["up_0"])
    p.xfers = [x for x in p.xfers if x.need_key() != xf.need_key() or x is xf]
    sol = milp.solve(p)
    if mode == "general":
        assert sol is not None, "general-engine peer reads use a separate barrier, without occupying a full wave"
    else:
        assert sol is None, "a full-wave peer wait and an overlapping NCCL prefetch can deadlock"


@pytest.mark.parametrize("sync", ["kernel", "memop"])
def test_remote_read_sync_survives_plan_roundtrip(sync):
    """The existing template RMSNorm must keep its selected synchronization protocol when saved and reloaded."""
    from dataclasses import replace
    import json
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    _, g, p = wait_problem("rread")
    sol = milp.solve(p)
    assert sol is not None
    asg = export.from_solution(p, sol)
    asg.real = {k: replace(r, sync=sync) if r.kind == "fused_consumer:remote_read" else r for k, r in asg.real.items()}
    expected = lower(g, asg).to_json()
    restored = export.plan_from_json(json.loads(json.dumps(export.plan_to_json(asg))))
    assert lower(g, restored).to_json() == expected
