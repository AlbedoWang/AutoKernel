"""The provider must price the tiling it emits: existing push GEMM and W3 grouped plan points.
These compiler checks use the full fixture dimensions; CUDA validation runs their exported plans.
"""
import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.codegen.general import general_spec  # noqa: E402
from autokernel.kernel.api import SearchBudget  # noqa: E402
from autokernel.kernel.cost import kernel_time  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.price.steps import hook_time  # noqa: E402
from autokernel.search.boundary import Sources, boundary_specs, windows  # noqa: E402
from autokernel.search.export import plan_from_json  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable, grouped_codegen  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def selected_entry(path, op, general):
    d = json.loads((ROOT / path).read_text())
    g, _ = workload(d["workload"])
    asg = plan_from_json(d)
    record = next(k for k in d["kernels"] if k["ops"] == [op])
    w = next(w for w in windows(g) if w.ops == (op,))
    m, _ = PM.load("h100x8")
    k = next(k for k in boundary_specs(g, m, w, {op: asg.tilings[op]}, Sources(g, asg.input_layouts))
             if k.modes == record["modes"])
    provider = GenProvider(m, budget=SearchBudget(depth=0, max_variants=1),
                           executable=any_skeleton_executable, general=general, only_general=general)
    e = provider.price(g, k)
    assert e is not None
    return g, k, e, m


@pytest.mark.parametrize("general,path,op", [
    (True, "tests/fixtures/plans/mech/push_gen.json", "gemm"),
    (False, "plans/h100x8/eval/base/w3_M16384_fwd.json", "eup_0"),
])
def test_emitted_tiling_is_the_priced_tiling(general, path, op):
    from autokernel.mesh.frag import frag_from_json, frag_to_json
    from autokernel.search.export import _codegen_record
    _, k, e, m = selected_entry(path, op, general)
    kind, spec = e.codegen
    assert frag_from_json(json.loads(json.dumps(frag_to_json(e.frag)))) == e.frag
    assert dict(e.frag.body.args)["spec"] == json.loads(json.dumps(_codegen_record(e.plan.kg, k.window.ops, kind, spec)))
    if general:
        rebuilt = general_spec(e.plan, spec["storage"], spec["src_modes"], spec["dst_modes"])
        assert rebuilt == spec
    else:
        q, rebuilt = grouped_codegen(e.plan)
        assert q is e.plan and rebuilt == spec
    # the price is the emitted program's (per-tile Selection prices, kernel/kstats.analyze_program)
    body, _ = kernel_time(e.plan, m, spec=spec)
    assert e.analytic == pytest.approx(body)
    kinds, W, chunks, args = e.hook_ctx
    price, link = hook_time(kinds, body, m, W=W, chunks=chunks, **args)
    assert (e.price, e.link_load) == pytest.approx((price, link))
    print(json.dumps(dict(op=op, kind=kind, plan=e.plan.describe(), emitted_tiles=spec.get("tiles"),
                          body_seconds=body, price_seconds=price, link_seconds=link)), flush=True)


def test_grouped_constructor_does_not_replace_the_cta_choice():
    from autokernel.kernel.kir import cta_tiling, derive
    _, _, e, _ = selected_entry("plans/h100x8/eval/base/w3_M16384_fwd.json", "eup_0", False)
    one_wg = derive(e.plan.kg, e.plan.gpu, cta_tiling(e.plan.kg.key, consumer_wgs=1), hooks=e.plan.hooks)
    assert grouped_codegen(one_wg) is None
