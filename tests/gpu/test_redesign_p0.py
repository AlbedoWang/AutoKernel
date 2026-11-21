"""P0 CUDA regressions against the original workload's GPU library execution, without simulators.

Run with pytest on an H100. W1/head-tail dimensions come from the existing correctness tests;
the LoRA graph and dimensions come from test_kernel_rewrite. No performance measurements.
"""
import copy
import json

import pytest
import torch

from autokernel.codegen.general import WarpKernel
from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
from autokernel.kernel.lower_ops import lower, out_axes
from autokernel.kernel.lower_plan import lower_plan
from autokernel.kernel.rewrite import enumerate_variants, kernel_distinct
from autokernel.runtime.harness import seeded_values
from autokernel.runtime.lib import reference
from autokernel.workloads.llama import build as llama
from autokernel.workloads.transformer_layer import build
from tests.helpers import kernel_graphs as G

DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
         "int32": torch.int32, "int64": torch.int64}


def _check(graph, ops, grid, variants=False):
    values = {n: v.cuda().to(DTYPE[graph.tensors[n].dtype]) for n, v in seeded_values(graph).items()}
    full = reference(graph, values)
    kg = lower(graph, ops, G.no_tiling(graph))
    inputs = {n: full[n].to(DTYPE[bt.dtype]).contiguous() for n, bt in kg.inputs.items()}
    window = copy.copy(graph)
    window.ops = [graph.op_by_name(n) for n in ops]
    ref = reference(window, inputs)
    graphs = [kg]
    if variants:
        graphs = [kg.with_roots(v.roots) for v in kernel_distinct(enumerate_variants(kg.roots, depth=3, verify=False))]
    for variant, graph_kg in enumerate(graphs):
        plan = derive(graph_kg, gpu_tiling(graph_kg.key, grid=grid), cta_tiling(graph_kg.key, consumer_wgs=1), relaxed=True)
        kernel = WarpKernel(lower_plan(plan), storage={n: out_axes(graph, graph_kg, n) for n in graph_kg.roots})
        outputs = {n: torch.full(ref[n].shape, float("nan"), dtype=DTYPE[graph_kg.dtypes[n]], device="cuda")
                   for n in kernel.outputs}
        for repeat in range(2):
            kernel(inputs, outputs, stream=torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            for name, actual in outputs.items():
                expected = ref[name].float()
                error = ((actual.float() - expected).abs().max() / expected.abs().max().clamp_min(1e-30)).item()
                print(json.dumps(dict(ops=ops, variant=variant, repeat=repeat, output=name, relative_max_error=error,
                                      tolerance=2e-2, seed=0, inputs={n:list(v.shape) for n,v in inputs.items()},
                                      dtypes={n:str(v.dtype) for n,v in inputs.items()}, kernel=kernel.so)), flush=True)
                assert torch.isfinite(actual).all() and error <= 2e-2


@pytest.mark.parametrize("norm", [False, True])
def test_fused_attention_internal_axis_views(norm):
    graph = build(L=1, M=16, e=16, h=4, d=4, f=32, mesh=(("u", 1),))
    ops = (["norm1_0"] if norm else []) + ["q_0", "k_0", "v_0", "attn_0"]
    _check(graph, ops, (("s", 8), ("h", 1)))


@pytest.mark.parametrize("name", ["embed", "pick"])
def test_integer_index_outputs(name):
    graph = llama(L=1, B=2, S=4, e=16, h=4, d=4, f=32, mesh=(("u", 1),),
                  ends=dict(head=True, tail="loss", vocab=32))
    _check(graph, [name], (("b", 1), ("s", 4)))


def test_reassociation_variants_execute():
    graph = G.lora_graph(m=4, k=8, r=4, n=4)
    _check(graph, [o.name for o in graph.ops], (("m", 4), ("n", 4)), variants=True)
