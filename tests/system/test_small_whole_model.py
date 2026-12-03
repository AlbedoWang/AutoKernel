"""T5: subgraph clustering, e-graph extraction, persistent-program columns and L2-prefetch variants in one whole-model
problem.  The small traced HF Llama decode model (workloads/llama_torch.py at small sizes): head, two layers, tail,
mesh 8, the complete space (search/space.py), solved with Gurobi.

Heavy: the build prices every fusion window (run on a many-core CPU host with AK_PRICE_WORKERS set, e.g. pro6000).
With AK_T8_PLAN=<path> the solved plan is also written there for the GPU end-to-end test (T8: tools/check_ops on 8
GPUs).  usage: AK_PRICE_WORKERS=48 python -m pytest tests/system/test_small_whole_model.py"""
import json
import os

import pytest

gp = pytest.importorskip("gurobipy")

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)
WORKLOAD = dict(kind="torch", model="llama_decode", L=2, batch=2, mesh=[8], config=SMALL,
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


def test_layers_form_one_cluster(problem):
    """every op of the second layer is an occurrence of an op of the first (its role's representative)"""
    p = problem
    assert p.repeated is not None
    roles = p.repeated.roles
    layer1 = [n for n in p.seq if n.endswith("_1")]
    assert layer1 and all(roles[n][0] != n for n in layer1), [n for n in layer1 if roles[n][0] == n]


def test_columns_are_occurrences(problem):
    """generated windows, persistent programs and warm (L2-prefetch) variants of the second layer are occurrences of
    the first layer's columns: they share its decision variable (repeat_key)"""
    from autokernel.search.repeated import CandidateOccurrence
    p = problem
    occurrences = [c for c in p.cands if isinstance(c, CandidateOccurrence)]
    kinds = {getattr(c.template, "provider", "lib") for c in occurrences}
    assert {"gen", "lib"} <= kinds, kinds
    assert getattr(p, "programs", None), "no persistent-program column"
    assert any(getattr(c.template, "provider", "") == "program" for c in occurrences), "no program occurrence"
    if getattr(p, "prefetch", None):
        assert any(c.prefetched for c in occurrences), "warm variants exist but none is an occurrence"


def test_occurrences_read_their_own_values(problem):
    """every transfer occurrence moves its own tensor from one of that tensor's own value sources (a resident, a
    producer of its class) -- never the representative layer's (the bug of 2026-12-02: a layer-1 packed weight read
    from layer 0's resident)"""
    from autokernel.mesh.egraph import value_sources
    from autokernel.search.repeated import TransferOccurrence
    p = problem
    occurrences = [x for x in p.xfers if isinstance(x, TransferOccurrence)]
    assert occurrences
    for x in occurrences:
        own = {x.tensor, *value_sources(p.g, x.tensor)}
        assert all(lay.tensor in own for lay in x.sources), (x.tensor, [lay.tensor for lay in x.sources])
        assert x.src.tensor in own and x.dst.tensor == x.tensor


def test_clustered_solution_is_the_expanded_optimum(problem, solved):
    """the problem with one variable per occurrence class and the same problem with a variable per column tied by
    equalities have the same optimum (within the MIP gap)"""
    from autokernel.search import milp
    expanded = milp.solve(problem, time_limit=3600, threads=16, _expand_repeats=True)
    assert expanded is not None
    gap = 1e-4 * max(solved["obj"], expanded["obj"])
    assert abs(solved["obj"] - expanded["obj"]) <= 2 * gap, (solved["obj"], expanded["obj"])


def test_write_plan_for_the_gpu_test(problem, solved):
    path = os.environ.get("AK_T8_PLAN")
    if not path:
        pytest.skip("AK_T8_PLAN not set")
    from autokernel.search import export
    d = export.plan_to_json(export.from_solution(problem, solved))
    d.update(pred_us=solved["obj"] * 1e6, workload=WORKLOAD, machine="h100x8")
    with open(path, "w") as f:
        json.dump(d, f, indent=1, default=str)
