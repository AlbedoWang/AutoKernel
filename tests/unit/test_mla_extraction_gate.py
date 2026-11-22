"""PLAN_redesign §6 P2 gate on the CPU at a small MLA decode (tools/accept_extraction.py; the B32 runs and their GPU
execution are tests/gpu/test_mla_extraction.py): the single specification's extraction restricted to the as-written /
absorbed form has the optimum of the matching hand-written graph, and unrestricted is no worse."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")
pytest.importorskip("gurobipy")


def test_restricted_extraction_matches_the_hand_written_graphs(tmp_path):
    from autokernel.tools.accept_extraction import solve_arms
    c = solve_arms(dict(kind="mla", B=4, N=512, world=8, mesh=[8]), "h100x8", tmp_path, time_limit=300)
    assert c["restricted_matches_manual"], c
    assert c["unrestricted_not_worse"], c
