"""T10: the fold of the whole-model problem (search/fold.py).  The small traced HF Llama decode model
(workloads/llama_torch.py at small sizes): head, eight layers, tail, mesh 8, the complete space (search/space.py).  The
problem is built on the layers at the two ends of the run of equivalent layers and one representative, solved with
Gurobi, and the solution expanded onto the whole graph, where search/milp.solve replays it: every real segment's
compute, communication, memory and time recomputed from the selected plan against the solver's rows.

Heavy: the build prices every fusion window class (run on a many-core CPU host with AK_PRICE_WORKERS set, e.g.
pro6000).  With AK_T8_PLAN=<path> the solved plan is also written there for the GPU end-to-end run (tools/check_ops and
tools/run on 8 GPUs).  usage: AK_PRICE_WORKERS=96 python -m pytest tests/system/test_folded_whole_model.py"""
import json
import os

import pytest

gp = pytest.importorskip("gurobipy")

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)
WORKLOAD = dict(kind="torch", model="llama_decode", L=8, batch=2, mesh=[8], config=SMALL,
                ends=dict(head=True, tail=True))


@pytest.fixture(scope="module")
def problem():
    from autokernel.price import machine as PM
    from autokernel.search.problem import build
    from autokernel.workloads.registry import workload

    g, kw = workload(WORKLOAD)
    m, tab = PM.load("h100x8")
    return build(g, m, tab, verbose=True, **kw)


@pytest.fixture(scope="module")
def solved(problem):
    from autokernel.search import milp
    sol = milp.solve(problem, time_limit=3600, threads=16)
    assert sol is not None, getattr(problem, "milp_status", "")
    return sol


def test_the_blocks_stood_for_are_not_built(problem):
    """the layers between the halo layers have no candidate, no need and no resident layout in the problem"""
    p = problem
    fold = p.fold
    assert fold is not None
    unbuilt = [s for s in range(len(p.seq)) if not fold.built(s)]
    assert unbuilt
    assert all(not p.by_op[p.seq[s]] for s in unbuilt)
    assert all(fold.built(c.seg) for c in p.cands)
    assert all(fold.built(s) for d in p.needs.values() for s in d["segs"])


def test_the_solution_is_of_the_whole_graph(problem, solved):
    """the expanded problem selects a candidate for every real op that runs, and its rows are every real segment's"""
    from autokernel.mesh.egraph import optional_ops
    from autokernel.search.mesh_problem import STEP_OVERHEAD

    whole = problem.solved
    assert whole is not problem and whole.seq == problem.seq
    assert set(whole.seq) - set(solved["pick"]) <= optional_ops(whole.g)
    assert all(len(solved[field]) == len(whole.seq) for field in ("t", "comp", "comm", "mem"))
    assert sum(solved["t"]) + STEP_OVERHEAD == pytest.approx(solved["obj"], rel=1e-5)


def test_the_blocks_stood_for_select_what_the_representative_selects(problem, solved):
    """every op of a block the representative stands for runs in the candidate of the op at its position in the
    representative block, moved by whole blocks: the same ops relative to the block, tiling, modes and price"""
    whole, pick = problem.solved, solved["pick"]
    run, = problem.fold.runs

    def selected(i):
        out = []
        for s in run.segments(i):
            ci = pick.get(whole.seq[s])
            if ci is None:
                out.append(None)
                continue
            c = whole.cands[ci]
            window = getattr(c, "window", (c.op,))
            out.append((getattr(c, "provider", "lib"), tuple(whole.pos[n] - run.segments(i).start for n in window),
                        c.tiling.map, sorted(c.modes.values()), c.time))
        return out
    representative = selected(1)
    for i in range(2, run.count - 1):
        assert selected(i) == representative, i


def test_write_plan_for_the_gpu_test(problem, solved):
    path = os.environ.get("AK_T8_PLAN")
    if not path:
        pytest.skip("AK_T8_PLAN not set")
    from autokernel.search import export
    d = export.plan_to_json(export.from_solution(problem.solved, solved))
    d.update(pred_us=solved["obj"] * 1e6, workload=WORKLOAD, machine="h100x8")
    with open(path, "w") as f:
        json.dump(d, f, indent=1, default=str)
