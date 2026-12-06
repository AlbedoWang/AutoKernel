"""T10: subgraph clustering of the whole-model problem (search/cluster.py), solved.  The small traced HF Llama decode
model (workloads/llama_torch.py at small sizes, eight layers, mesh 8) through the whole search (search/fusion.search:
proposal rounds, the last solve), the solution expanded onto the whole graph, where search/milp.solve replays it: every
real segment's compute, communication, memory and time recomputed from the selected plan against the solver's rows.

Heavy: the build prices every fusion window class (run on a many-core CPU host with AK_PRICE_WORKERS set, e.g.
pro6000).  With AK_T8_PLAN=<path> the solved plan is also written there for the GPU end-to-end run (tools/check_ops and
tools/run on 8 GPUs).  usage: AK_PRICE_WORKERS=32 python -m pytest tests/system/test_cluster_whole_model.py"""
import json
import os

import pytest

gp = pytest.importorskip("gurobipy")

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)
WORKLOAD = dict(kind="torch", model="llama_decode", L=8, batch=2, mesh=[8], config=SMALL,
                ends=dict(head=True, tail=True))


@pytest.fixture(scope="module")
def searched():
    from autokernel.price import machine as PM
    from autokernel.search import fusion
    from autokernel.workloads.registry import workload

    g, kw = workload(WORKLOAD)
    m, tab = PM.load("h100x8")
    p, sol, _ = fusion.search(g, m, tab, 3600, 16, **kw)
    assert sol is not None, getattr(p, "milp_status", "")
    return p, sol


def test_generic_blocks_are_built_only_where_they_carry(searched):
    """ops of generic blocks other than the representative have candidates only where they are carriers, and every
    candidate of such an op is equivalent to the representative's (milp: their rows are the representative's)"""
    p, _ = searched
    fold = p.fold
    run, = fold.runs
    linked = [s for s in range(len(p.seq)) if fold.role(s) is not None and fold.role(s)[1] == "linked"]
    assert linked
    assert all(not p.by_op[p.seq[s]] for s in linked if s not in fold.carriers)
    assert all(fold.built(c.seg) for c in p.cands)


def test_the_solution_is_of_the_whole_graph(searched):
    """the expanded problem selects a candidate for every real op that runs, and its rows are every real segment's"""
    from autokernel.mesh.egraph import optional_ops
    from autokernel.search.mesh_problem import STEP_OVERHEAD

    p, sol = searched
    whole = p.solved
    assert whole is not p and whole.seq == p.seq
    assert set(whole.seq) - set(sol["pick"]) <= optional_ops(whole.g)
    assert all(len(sol[field]) == len(whole.seq) for field in ("t", "comp", "comm", "mem"))
    assert sum(sol["t"]) + STEP_OVERHEAD == pytest.approx(sol["obj"], rel=1e-5)


def test_generic_blocks_select_what_the_representative_selects(searched):
    """every op of a generic block runs in the candidate of the op at its position in the representative, moved by
    whole blocks -- a window across two blocks (a block's last ops with the next block's first) included: the same ops
    relative to the block, provider, tiling, modes and price"""
    p, sol = searched
    whole, pick = p.solved, sol["pick"]
    run, = p.fold.runs

    def selected(i):
        base = min(run.segments(i))
        out = []
        for s in run.segments(i):
            ci = pick.get(whole.seq[s])
            if ci is None:
                out.append(None)
                continue
            c = whole.cands[ci]
            window = getattr(c, "window", (c.op,))
            out.append((getattr(c, "provider", "lib"), tuple(whole.pos[n] - base for n in window), c.tiling.map,
                        sorted(c.modes.values()), c.time))
        return out
    representative = selected(run.rep)
    for i in run.generic:
        assert selected(i) == representative, i


def test_write_plan_for_the_gpu_test(searched):
    path = os.environ.get("AK_T8_PLAN")
    if not path:
        pytest.skip("AK_T8_PLAN not set")
    from autokernel.search import export
    p, sol = searched
    d = export.plan_to_json(export.from_solution(p.solved, sol))
    d.update(pred_us=sol["obj"] * 1e6, workload=WORKLOAD, machine="h100x8")
    with open(path, "w") as f:
        json.dump(d, f, indent=1, default=str)
