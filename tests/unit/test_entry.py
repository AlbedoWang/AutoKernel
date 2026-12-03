"""T6: the only entry (tools/solve.py -> workloads/registry.py -> search/problem.build) refuses what subgraph clustering
does not cover -- a training graph, a mesh of more than one dimension, a model not traced from its upstream code --
with an explicit error, before any search.  CPU; the traced HF Llama decode graph at small sizes."""
import subprocess
import sys

import pytest

from autokernel.mesh.ir import Unsupported
from autokernel.workloads.registry import model_workload, workload

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)


def small(**over):
    return dict(dict(kind="torch", model="llama_decode", L=1, batch=2, mesh=[8], config=SMALL), **over)


def test_two_dimensional_mesh_is_refused():
    with pytest.raises(Unsupported, match="one-dimensional"):
        workload(small(mesh=[2, 4]))


@pytest.mark.parametrize("d", [dict(kind="ir", model="llama_decode"), dict(model="llama")])
def test_a_model_not_traced_from_upstream_code_is_refused(d):
    with pytest.raises(Unsupported, match="upstream code"):
        workload(small(**d))
    if "kind" not in d:
        with pytest.raises(Unsupported, match="upstream code"):
            model_workload(d["model"], 8)


def test_a_training_graph_is_refused():
    """the traced model with its last op relabelled as a backward op: the only constructor of training graphs
    (mesh/autodiff.backward) cannot differentiate the traced model (no rule for rsqrt), so the guard is tested on the
    one property it reads, an op's phase"""
    import copy

    from autokernel.price import machine as PM
    from autokernel.search.problem import build

    g, kw = workload(small())
    trained = copy.deepcopy(g)
    trained.ops[-1].phase = "bwd"
    m, tab = PM.load("h100x8")
    with pytest.raises(Unsupported, match="inference graphs on one-dimensional meshes"):
        build(trained, m, tab, **kw)


def test_the_solver_entry_takes_no_space_switches():
    """the command line has the problem's own inputs only; a search-space switch of the deleted entries is an error"""
    run = [sys.executable, "-m", "autokernel.tools.solve", "--model", "llama_decode", "--mesh", "8", "--out", "x.json"]
    for switch in (["--windows", "contiguous"], ["--off", "egraph"], ["--max_window_ops", "4"], ["--mesh", "auto"]):
        r = subprocess.run(run + switch, capture_output=True, text=True)
        assert r.returncode == 2 and ("unrecognized arguments" in r.stderr or "invalid int value" in r.stderr), switch
