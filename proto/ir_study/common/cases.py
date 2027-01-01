"""The cases of the IR study (README section 2): cuts of one decoder layer traced alone through the system registry
(workloads/registry.workload, "ends": {}): the HF Llama-3-8B prefill layer (C2-C4) and the HF DeepSeek-V3 layer 0 (MLA
attention, dense MLP) in a prefill (C5, C6) and in a fixed-position decode step over a full latent cache (C7).

`g` is the graph search/problem.structure builds over the e-graph (mesh/extract.expand): every value is a class (the
tensor name ops read), every e-node an op writing its class through its own output tensor; several producers of one
class are alternatives.  A layer output bound to its class's producers (extract._bind_output_aliases: X1) names the
class.

The cut, by graph structure only.  The residual stream R: among the layer outputs, the one whose producer reads an
operand from which another of its operands is reachable (the residual sum and the branch that starts from it); R is
that operand.  "above" = every op R depends on (every alternative), "whole" = every op some layer output depends on,
"below" = whole - above.  A case's inputs are the classes its ops read and do not produce, parameters excepted; its
outputs are R (above) or the layer outputs (below, whole).

The I/O contract is the registry's: the axis its layouts shard the layer's inputs and outputs over (the sequence axis
of the prefills; none for the decode step, whose hidden state and caches are replicated) is block-sharded over all
devices in rank order on every boundary tensor holding it; any other boundary tensor is replicated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from proto.ir_study.common.models import BATCH, CONFIGS, _MLA as _MLA
from autokernel.compiler.frontend import Region, _classes, _residual, _upstream
from autokernel.compiler.ir.tasks import Box, leaves
from autokernel.compiler.topology import WORLD

MESHES = ((("u", WORLD),), (("a", 2), ("b", 4)), (("a", 4), ("b", 2)))
MESH_NAMES = {"8": MESHES[0], "2x4": MESHES[1], "4x2": MESHES[2]}       # the --mesh names of the run scripts
SEARCH_MESHES = {**MESH_NAMES, "2": (("u", 2),), "4": (("u", 4),), "2x8": (("a", 2), ("b", WORLD))}
SUB_LAYER = ("C2", "C5")                # attention-only sub-layers: frozen (CLAUDE.md, Hard Scope Gate, 2026-12-10)
FROZEN = "Sub-layer C2/C5 frozen; use C4/C6 full layer."


def full_layer_gate(name, override=False):
    """the Hard Scope Gate: a sub-layer case (C2, C5) only with the legacy override (existing unit tests and
    --legacy-sublayer-override); SystemExit(FROZEN) otherwise"""
    if name in SUB_LAYER and not override:
        raise SystemExit(FROZEN)
    return name


def add_target_args(ap):
    """the run scripts' required --case / --mesh and the --legacy-sublayer-override flag (argparse)"""
    ap.add_argument("--case", required=True, help="the case: C4 or C6 (full layer); C2 / C5 only with the override")
    ap.add_argument("--mesh", required=True, choices=tuple(MESH_NAMES), help="the mesh: 8, 2x4 or 4x2 (MESHES)")
    ap.add_argument("--legacy-sublayer-override", action="store_true",
                    help="allow the frozen sub-layers C2 / C5 (existing regression checks only)")


def target(args):
    """(case name, mesh) of parsed add_target_args flags, through full_layer_gate"""
    return full_layer_gate(args.case, args.legacy_sublayer_override), MESH_NAMES[args.mesh]


def mesh_name(mesh):
    """the --mesh name of a search target"""
    mesh = tuple(tuple(d) for d in mesh)
    return next(k for k, v in SEARCH_MESHES.items() if v == mesh)


def target_of(paths, override):
    """(case name, mesh) of the plan JSONs: their top-level case and mesh, one for all, through the full-layer gate"""
    seen = set()
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        if "case" not in d or "mesh" not in d:
            raise SystemExit(f"{p}: no top-level 'case' / 'mesh' (a plan JSON written before the full-layer "
                             f"gate); write it again with h100_anchor/plans.py or step3/d6_plans.py")
        if d["mesh"] not in SEARCH_MESHES:
            raise SystemExit(f"{p}: mesh {d['mesh']!r} is not one of {sorted(SEARCH_MESHES)}")
        seen.add((d["case"], d["mesh"]))
    if len(seen) != 1:
        raise SystemExit(f"the plans are for several cases / meshes: {sorted(seen)}")
    (name, mesh), = seen
    return full_layer_gate(name, override), SEARCH_MESHES[mesh]


SEQ = "s"                       # workloads/registry.SEQ_AXIS: the sequence axis of the prefill layers
CASES = {"C2": ("llama_prefill", "above"), "C3": ("llama_prefill", "below"), "C4": ("llama_prefill", "whole"),
         "C5": ("deepseek_v3_prefill", "above"), "C6": ("deepseek_v3_prefill", "whole"),
         "C7": ("deepseek_v3_decode", "whole"), "C8": ("llama_layer_train", "train")}


@dataclass(frozen=True, eq=False)
class Case(Region):
    """Retain the import path of the input graphs in case.pkl.gz and exterior.pkl.gz."""


def case(name, size="small", mesh=None):
    model, part = CASES[name]
    g0, g, sharded = _layer(model, size, tuple(n for _, n in mesh) if mesh is not None else (WORLD,))
    return Case.from_layer(name, size, model, part, g0, g, sharded)


@lru_cache(maxsize=None)
def _layer(model, size, shape):
    """(the traced layer, the extracted graph, the axis the registry's I/O layouts shard or None)"""
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload
    g0, kw = workload(dict(kind="torch", model=model, L=1, batch=BATCH[model], mesh=list(shape), ends={},
                           config=CONFIGS[model][size]))
    layouts = (*kw["input_layouts"].values(), *kw["output_layouts"].values())
    axes = {s.axis for lay in layouts for _, s in lay.per_unit if s.kind == "S"}
    if len(axes) > 1:
        raise ValueError(f"{model}: the I/O contract shards several axes {sorted(axes)}")
    return g0, structure(g0, kw["input_layouts"], kw["output_layouts"]).g, next(iter(axes), None)
