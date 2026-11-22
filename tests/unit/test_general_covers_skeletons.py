"""P4 skeleton retirement, steps 1-2 on the CPU (PLAN_redesign §5.2): for each hand-written skeleton, a kernel plan
with the skeleton's own structure (step 1) -- the skeleton accepts it -- whose tile program (kernel/lower_plan.KProg,
what the general engine emits) simulates to the window's reference and is covered by the tile selection (step 2).
Step 3 (measured parity) and step 4 (deletion) need the GPU.

The FMHA skeleton is absent: it takes a single head axis (no batch x heads), which no current workload's prefill
attention has."""
import os
import types

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import random_env, rel_err  # noqa: E402
from autokernel.kernel.sim import reference  # noqa: E402
from autokernel.kernel.tsim import simulate  # noqa: E402
from autokernel.mesh.ir import Tiling  # noqa: E402
from autokernel.search.boundary import Kappa, windows  # noqa: E402
from autokernel.search.providers import codegen_specs  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

DECODE = dict(kind="llama_decode", L=1, sizes=dict(B=4, N=512, e=256, h=4, kv=2, d=128, f=512), world=8, mesh=[8])
# skeleton: (workload, the op, grid, serial loop, (CTA pattern, consumer warpgroups))
POINTS = {
    "gemm": (dict(kind="single", case="C1", shape=dict(M=256, K=256, N=512), world=8, mesh=[8]), "gemm",
             (("m", 128), ("n", 64)), (("k", 32),), ("coop", 2)),
    "skinny": (DECODE, "q_0", (("g", 1), ("s", 1)), (("e", 32),), ("coop", 2)),
    "decode": (DECODE, "attn_0", (("g", 1), ("b", 1)), (("k", 64),), ("coop", 1)),
    "ew": (dict(kind="single", case="C3", shape=dict(M=64, H=1024), world=8, mesh=[8]), "norm",
           (("m", 16),), (), ("coop", 1)),
}


@pytest.mark.parametrize("skeleton", sorted(POINTS))
def test_skeleton_point_runs_through_the_general_program(skeleton):
    from autokernel.codegen.selection import select
    wd, op, grid, serial, (pattern, wgs) = POINTS[skeleton]
    g, _ = workload(wd)
    w = next(w for w in windows(g, max_ops=1) if w.ops == (op,))
    tilings = {op: Tiling("mesh", op, ())}
    kg = lower(g, [op], tilings)
    plan = derive(kg, gpu_tiling(kg.key, grid, serial), cta_tiling(kg.key, pattern=pattern, consumer_wgs=wgs))
    entry = types.SimpleNamespace(plan=plan, provider="gen", rename=None, kernel=None)
    kinds = {kind for kind, _ in codegen_specs(g, Kappa(w, tilings, {}, {}), entry, general=False)}
    assert skeleton in kinds, (skeleton, kinds)                          # step 1: the skeleton's own plan point
    program = lower_plan(plan)
    env = random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes), seed=0)
    out, ref = simulate(program, env), reference(kg, env)
    for name in ref:
        assert rel_err(out[name], ref[name]) <= 1e-9, (skeleton, name)  # step 2: the general program computes it
    sel = select(program)
    assert sel.tiles, skeleton
