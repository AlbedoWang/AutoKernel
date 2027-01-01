"""The non-causal ablation cases (common/noncausal.py).  The transform leaves no causal mask, spec flag or axis flag
and the cached causal case as it was; its reference (check's) evaluates full attention.  On the small instance every
catalog program of IR C (experts.programs: the catalog families with their knobs, the Mercury hybrid) that stays
legal lowers, passes check against the non-causal reference and is classified as its family (against the catalog
generators that can build the case: experts.catalog_keys); the zigzag orders become illegal (compiler/ir/block.py: zigzag
needs a causal axis). At full size S1 uses the cheapest legal IR-0 leaf on the equivalent Tiling."""
import numpy as np
import pytest

from autokernel.kernel.expr import Mask, walk
from autokernel.mesh.ir import BLOCK, Illegal, Tiling
from autokernel.price.leaf import op_time
from autokernel.price.machine import load
from autokernel.runtime.dispatch import capable_impls, library_op
from tests.compiler import catalog as C
from workloads import cases
from tests.compiler import noncausal
from workloads.cases import MESHES
from autokernel.compiler.check import _values, check
from autokernel.compiler.cost import Blocks
from autokernel.compiler.ir.tasks import Compute
from autokernel.compiler.ir.signature import signature
from tests.compiler import experts as E
from autokernel.compiler.lower import lower
from tests.compiler.programs import program


def _masks(g):
    return [n for op in g.ops for n in walk([*op.roots.values(), *op.stats.values()]) if isinstance(n, Mask)]


@pytest.mark.parametrize("name", ["llama_prefill_attention", "deepseek_v3_prefill_attention"])
def test_transform_is_complete(name):
    c, nc = cases.case(name), noncausal.case(name)
    for before, after in ((c.traced, nc.traced), (c.g, nc.g)):
        assert _masks(before) and any(x.has("causal") for x in before.axes.values())            # untouched
        assert not _masks(after) and not any(x.has("causal") for x in after.axes.values())
        attention = [op for op in after.ops if op.kind == "attention"]
        assert attention and not any(op.spec.get("causal") or library_op(after, op).spec["causal"] for op in attention)
    ref, ref_nc = _values(c), _values(nc)
    assert all(np.array_equal(ref[t], ref_nc[t]) for t in (*c.inputs, *c.params) if t in ref)
    assert all(not np.allclose(ref[t], ref_nc[t]) for t in c.outputs)


@pytest.mark.parametrize("name,mesh", [(c, m) for c in ("llama_prefill_attention", "deepseek_v3_prefill_attention") for m in MESHES])
def test_catalog_programs_check(name, mesh):
    cs = noncausal.case(name)
    families = set(C.families(cs, mesh))
    keys, failed = E.catalog_keys(cs, mesh)
    bad, checked, illegal = {}, 0, 0
    for label, knobs, make in E.programs(cs, mesh):
        if label not in families and not label.startswith(C.MERCURY_HYBRID):
            continue
        if knobs.get("zigzag"):
            with pytest.raises(Illegal, match="^C2 "):
                lower(cs, mesh, make())
            illegal += 1
            continue
        plan = lower(cs, mesh, make())
        r = check(cs, plan)
        key = signature(cs, plan).key
        family = next((n for n, ks in keys.items() if key in ks), None)
        want = label if label in keys and "precomputed" not in knobs else None
        if not r.ok or family != want:
            bad[(label, str(knobs))] = (r.error, {k: v[:2] for k, v in r.violations.items()}, family)
        checked += 1
    assert not bad and checked
    print(f"{name} {dict(mesh)}: {checked} programs check OK, {illegal} zigzag variants illegal; catalog generators "
          f"that cannot build the non-causal case: {failed}")


@pytest.mark.parametrize("name,family", [("llama_prefill_attention", "ulysses"), ("llama_prefill_attention", "agkv"), ("deepseek_v3_prefill_attention", "ulysses"),
                                         ("deepseek_v3_prefill_attention", "agkv" + C.ABSORB)])
def test_noncausal_attention_block_equals_op_time(name, family):
    m, tab = load("h100x8")
    cs = noncausal.case(name, "full")
    prog = program(cs, MESHES[0], family)
    plan = lower(cs, MESHES[0], prog)
    blocks, fams = Blocks(cs, m, tab), {f.op: f for f in prog.mappings}
    attention = [t for t in plan.tasks if isinstance(t, Compute) and cs.g.op_by_name(t.op).kind == "attention"]
    for task in attention:
        op = cs.g.op_by_name(task.op)
        tiling = Tiling("mesh", op.name, tuple(("u", d.axis, BLOCK) for d in fams[task.op].splits))
        best = min(op_time(cs.g, op, tiling, m, tab, impl=impl) for impl in capable_impls(cs.g, op, tiling))
        assert blocks.compute(task.op, task.region) == best, (task.op, task.dev)
    assert len(attention) == 8
