"""T8 (with T7): the small traced HF Llama decode model -- head, two layers, tail -- solved over the complete space
(tests/system/test_small_whole_model.py writes the plan to AK_T8_PLAN) runs on 8 GPUs and passes
  - tools/check_ops: every task's outputs against library / torch references on the plan's own inputs (tol 3e-2;
    numerics v1: declared dtypes), and every transfer against its producer's output;
  - T7, the KV cache writes (the point store of HF's index_copy_ at the decode position): every scatter task's output
    equals its reference exactly (a copy: no rounding is allowed to differ);
  - tools/run: the whole step against the single-GPU reference (tol 5e-2).
usage (8-GPU host): AK_T8_PLAN=plan.json python -m pytest tests/gpu/test_small_e2e.py"""
import json
import os
import subprocess
import sys

import pytest

PLAN = os.environ.get("AK_T8_PLAN")
pytestmark = pytest.mark.skipif(not PLAN, reason="AK_T8_PLAN (a solved small plan) not set")


def _torchrun(module, *args, timeout=3600):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "8", "-m", module, *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def test_every_task_and_transfer(tmp_path):
    rows = tmp_path / "rows.jsonl"
    r = _torchrun("autokernel.tools.check_ops", "--plan", PLAN, "--out", str(rows))
    assert r.returncode == 0 and "PASS" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    record = json.loads(rows.read_text().splitlines()[-1])
    # a task that only writes the cache (a library index_copy_ or a generated point store on its own) copies the value
    # its producer wrote: exact.  A write fused into the kernel that computes the value is held to the tolerance above.
    caches = [x for x in record["rows"] if "rel" in x and x.get("kind") != "edge" and x["tensor"].startswith(("Kc_", "Vc_"))]
    assert caches, "no KV cache write was checked"
    alone = [x for x in caches if all(op.startswith("scatter") for op in x["ops"])]
    assert all(x["rel"] == 0.0 for x in alone), [x for x in alone if x["rel"] != 0.0]


def test_whole_step_against_the_reference(tmp_path):
    out = tmp_path / "run.jsonl"
    r = _torchrun("autokernel.tools.run", "--plan", PLAN, "--out", str(out))
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
