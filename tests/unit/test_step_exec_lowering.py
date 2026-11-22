"""Host-engine step programs as one task (runtime/step_exec.py, AK_STEP_EXEC=1): the lowering of saved plans with
chunked library gathers / pushed reduce-scatters emits one `steps` task per program in place of the per-chunk copy,
GEMM, push and wait tasks; the default lowering is unchanged.  (CPU: lowering only; execution needs the GPU machine.)"""
import json
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

PLANS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans")
CHUNK_KINDS = {"ce_chunk", "op_chunk", "push_block", "wait_flags", "rs_add"}


def _lower(name, step_exec, monkeypatch):
    from autokernel.mesh.schedule import apply_recompute
    from autokernel.runtime import lower as L
    from autokernel.search import export
    from autokernel.workloads.registry import workload
    monkeypatch.setenv("AK_STEP_EXEC", "1" if step_exec else "0")
    d = json.load(open(os.path.join(PLANS, f"{name}.json")))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    return d, L.lower(g, asg)


@pytest.mark.parametrize("name", ["l70_S1024_8_full_1n", "l70_S4096_2x4_full_1n", "w1fwd_8_full", "w1fwd_4x2_full"])
def test_one_steps_task_per_program(name, monkeypatch):
    """one executor (PLAN_redesign 5.1): every chunked library stream / push runs as one StepProgram task of its
    library consumer / producer -- no per-chunk copy, GEMM, push or add tasks remain -- whatever AK_STEP_EXEC says"""
    if not os.path.exists(os.path.join(PLANS, f"{name}.json")):
        pytest.skip("fixture plan missing")
    d, new = _lower(name, True, monkeypatch)
    _, other = _lower(name, False, monkeypatch)
    assert other.to_json() == new.to_json()
    lib_reals = [k for k, v in d["real"].items() if v["kind"] in ("fused_consumer:stream_lib", "fused_producer:push_lib")]
    assert lib_reals
    steps = [t for t in new.tasks if t.kind == "steps" and "op" in t.args and t.args.get("program") in ("gather", "scatter")]
    assert steps
    assert not [t.id for t in new.tasks if t.kind in CHUNK_KINDS]
    ids = {t.id for t in new.tasks}
    assert all(dep in ids for t in new.tasks for dep in t.deps), "a dependency on a removed task"
    buffers = {b.id for b in new.buffers}
    for t in steps:
        a = t.args
        assert a["block_rows"] % a["chunks"] == 0
        if a["program"] == "gather":
            assert a["G"] in buffers
