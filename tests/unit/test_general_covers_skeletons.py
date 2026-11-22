"""P4 skeleton retirement, steps 1-2 on the CPU (PLAN_redesign §5.2): for windows a hand-written skeleton accepts
(elementwise / normalization, skinny and TMA GEMM, split-KV decode, FMHA), the same kernel plan's tile program
(kernel/lower_plan.KProg) -- what the general engine emits -- simulates to the window's reference, and the tile
selection (codegen/selection.select) covers it. Step 3 (measured parity) and step 4 (deletion) need the GPU.

Small shapes: the fp64 reference broadcasts products before reducing (a 1024^3 GEMM is an 8 GB intermediate)."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.kernel.api import SearchBudget, plan_kernels, request_from_ops  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import random_env, rel_err  # noqa: E402
from autokernel.kernel.sim import reference  # noqa: E402
from autokernel.kernel.tsim import simulate  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.search.boundary import Kappa, joint_tilings, windows  # noqa: E402
from autokernel.search.providers import codegen_specs  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

# case: (workload, the op the window must contain, skeleton kinds of which one must be covered)
CASES = {
    "rmsnorm_allreduce": (dict(kind="single", case="C3", shape=dict(M=64, H=1024), world=8, mesh=[8]), "norm", {"ew"}),
    "gemm": (dict(kind="single", case="C1", shape=dict(M=256, K=256, N=512), world=8, mesh=[8]), "gemm",
             {"gemm", "skinny"}),
    "decode": (dict(kind="llama_decode", L=1, sizes=dict(B=4, N=256, e=256, h=4, kv=2, d=64, f=512), world=8, mesh=[8]),
               "attn_0", {"decode"}),
    "prefill": (dict(kind="llama", L=1, sizes=dict(B=1, S=128, e=256, h=4, d=64, f=512), fwd_only=True, world=8,
                     mesh=[8]), "attn_0", {"attn"}),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_general_engine_program_covers_skeleton_windows(case):
    from autokernel.codegen.selection import select
    wd, target, expected = CASES[case]
    g, _ = workload(wd)
    m, _ = PM.load("h100x8")
    covered, checked = {}, 0
    for w in windows(g, max_ops=2):
        if target not in w.ops:
            continue
        for tilings in joint_tilings(g, w, limit=6):
            k = Kappa(w, tilings, {}, {})
            try:
                req = request_from_ops(g, list(w.ops), tilings, budget=SearchBudget(depth=0, max_variants=1))
                ps = plan_kernels(req, g, m, tilings=tilings, stats=False)      # WGMMA plans: what skeletons take
            except Exception:  # noqa: BLE001  (a window with no kernel-level plan is not this test's subject)
                continue
            for e in ps.entries:
                if e.provider != "gen" or e.plan is None:
                    continue
                kinds = {kind for kind, _ in codegen_specs(g, k, e, general=False)} & expected
                if not kinds or kinds <= set(covered):
                    continue
                program = lower_plan(e.plan)
                kg = e.plan.kg
                env = random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes), seed=0)
                out, ref = simulate(program, env), reference(kg, env)
                for name in ref:
                    assert rel_err(out[name], ref[name]) <= 1e-9, (case, w.ops, kinds, name)
                select(program)                           # a Selection (or Unsupported raises)
                checked += 1
                for kind in kinds:
                    covered[kind] = (w.ops, e.plan.describe())
            if set(covered) >= expected or checked >= 4:
                break
    assert covered, f"{case}: no window of {target} that a skeleton in {sorted(expected)} executes"
    print(case, {kind: ops for kind, (ops, _) in covered.items()}, flush=True)
