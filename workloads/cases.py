"""Layer workloads and mesh targets shared by the example drivers.

The compiler receives a Region with alternative producers, fixed boundary
layouts and, for training, the gradient and parameter pairings.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from workloads.models import BATCH, CONFIGS
from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.topology import WORLD

MESHES = ((("u", WORLD),), (("a", 2), ("b", 4)), (("a", 4), ("b", 2)))
MESH_NAMES = {"8": MESHES[0], "2x4": MESHES[1], "4x2": MESHES[2]}       # the --mesh names of the run scripts
SEARCH_MESHES = {**MESH_NAMES, "2": (("u", 2),), "4": (("u", 4),), "2x8": (("a", 2), ("b", WORLD))}
SUB_LAYER = ("llama_prefill_attention", "deepseek_v3_prefill_attention")
FROZEN = "Use llama_prefill or deepseek_v3_prefill for full-layer execution."


def full_layer_gate(name, override=False):
    """Allow legacy sub-layer plans only on explicit request."""
    if name in SUB_LAYER and not override:
        raise SystemExit(FROZEN)
    return name


def mesh_name(mesh):
    """the --mesh name of a search target"""
    mesh = tuple(tuple(d) for d in mesh)
    return next(k for k, v in SEARCH_MESHES.items() if v == mesh)


def target_of(paths, override):
    """Read and check the common case and mesh of the supplied plans."""
    seen = set()
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if "case" not in d or "mesh" not in d:
            raise SystemExit(f"{p}: missing case or mesh. Regenerate the plan with examples.e2e.")
        if d["mesh"] not in SEARCH_MESHES:
            raise SystemExit(f"{p}: mesh {d['mesh']!r} is not one of {sorted(SEARCH_MESHES)}")
        seen.add((d["case"], d["mesh"]))
    if len(seen) != 1:
        raise SystemExit(f"the plans are for several cases / meshes: {sorted(seen)}")
    (name, mesh), = seen
    return full_layer_gate(name, override), SEARCH_MESHES[mesh]


SEQ = "s"                       # workloads/registry.SEQ_AXIS: the sequence axis of the prefill layers
CASES = {
    "llama_prefill_attention": ("llama_prefill", "above"),
    "llama_prefill_mlp": ("llama_prefill", "below"),
    "llama_prefill": ("llama_prefill", "whole"),
    "deepseek_v3_prefill_attention": ("deepseek_v3_prefill", "above"),
    "deepseek_v3_prefill": ("deepseek_v3_prefill", "whole"),
    "deepseek_v3_decode": ("deepseek_v3_decode", "whole"),
    "llama_layer_train": ("llama_layer_train", "train"),
}


@dataclass(frozen=True, eq=False)
class Case(Region):
    """A named workload region saved with training plans."""


def case(name, size="small", mesh=None):
    model, part = CASES[name]
    g0, g, sharded = _layer(model, size, tuple(n for _, n in mesh) if mesh is not None else (WORLD,))
    return Case.from_layer(name, size, model, part, g0, g, sharded)


@lru_cache(maxsize=None)
def _layer(model, size, shape):
    """(the traced layer, the extracted graph, the axis the registry's I/O layouts shard or None)"""
    from autokernel.search.problem import structure
    from workloads.registry import workload
    g0, kw = workload(dict(kind="torch", model=model, L=1, batch=BATCH[model], mesh=list(shape), ends={},
                           config=CONFIGS[model][size]))
    layouts = (*kw["input_layouts"].values(), *kw["output_layouts"].values())
    axes = {s.axis for lay in layouts for _, s in lay.per_unit if s.kind == "S"}
    if len(axes) > 1:
        raise ValueError(f"{model}: the I/O contract shards several axes {sorted(axes)}")
    return g0, structure(g0, kw["input_layouts"], kw["output_layouts"]).g, next(iter(axes), None)
