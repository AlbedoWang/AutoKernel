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

import math
from dataclasses import dataclass, field
from functools import lru_cache

from proto.ir_study.common.plan import Box

WORLD = 8  # ranks per H100 host
MESHES = ((("u", WORLD),), (("a", 2), ("b", 4)), (("a", 4), ("b", 2)))
MESH_NAMES = {"8": MESHES[0], "2x4": MESHES[1], "4x2": MESHES[2]}       # the --mesh names of the run scripts
SEARCH_MESHES = {**MESH_NAMES, "2x8": (("a", 2), ("b", WORLD))}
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
SEQ = "s"                       # workloads/registry.SEQ_AXIS: the sequence axis of the prefill layers
CASES = {"C2": ("llama_prefill", "above"), "C3": ("llama_prefill", "below"), "C4": ("llama_prefill", "whole"),
         "C5": ("deepseek_v3_prefill", "above"), "C6": ("deepseek_v3_prefill", "whole"),
         "C7": ("deepseek_v3_decode", "whole"), "C8": ("llama_layer_train", "train")}
# small: the same upstream modules at reduced widths (head counts divisible by 8); the MLA widths keep the orderings
# the e-graph's eps-Pareto choice depends on at full size (nope (q_lora + kv_lora) < q_lora kv_lora: q_nope W_UK beats
# W_UQ W_UK in FLOPs; v (kv_lora + hidden) < kv_lora hidden: O_lat W_UV then o_proj beats W_UV W_O; nope, v < kv_lora),
# so small and full have the same alternatives (NOTES_check.md).  full: the models' dimensions, prefill 32768 tokens,
# decode batch 8 at an 8192-token cache
_MLA = dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=32, q_lora_rank=128, kv_lora_rank=64,
            qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, intermediate_size=512)
CONFIGS = {"llama_prefill": {"small": dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8,
                                           intermediate_size=512, max_position_embeddings=256),
                             "full": dict(max_position_embeddings=32768)},
           "deepseek_v3_prefill": {"small": dict(_MLA, max_position_embeddings=256),
                                   "full": dict(max_position_embeddings=32768)},
           "deepseek_v3_decode": {"small": dict(_MLA, max_position_embeddings=64), "full": {}},
           # Meta-Llama-3-70B's widths over llama_torch.CONFIG (Llama-3-8B's: the same norm epsilon, RoPE theta and
           # vocabulary), a training sequence of 16384 tokens
           "llama_layer_train": {"small": dict(hidden_size=256, num_attention_heads=32, num_key_value_heads=8,
                                               intermediate_size=512, max_position_embeddings=256),
                                 "full": dict(hidden_size=8192, intermediate_size=28672, num_attention_heads=64,
                                              num_key_value_heads=8, max_position_embeddings=16384)}}
BATCH = {"llama_prefill": 1, "deepseek_v3_prefill": 1, "deepseek_v3_decode": 8, "llama_layer_train": 1}


@dataclass(frozen=True, eq=False)
class Case:
    name: str
    size: str
    traced: object              # the traced layer graph (mesh.ir.Graph)
    g: object                   # the extracted graph
    ops: tuple                  # the case's op names in topological order, alternatives included
    alternatives: dict          # class -> its producer ops
    choice: dict                # class -> op: the specification's own cut, the G' Plan.choice overrides
    class_of: dict              # op output tensor -> the class it writes
    inputs: tuple
    outputs: tuple
    params: tuple               # the parameters the ops read, and the resident parameters of the case's classes
    traced_names: dict          # boundary tensor -> the traced graph's tensor holding its value
    model: str                  # the registry model traced
    sharded: str | None         # the axis the registry's I/O contract shards (None: every boundary tensor replicated)
    paired: dict = field(default_factory=dict)  # a weight gradient output -> its weight (part "train")

    def io(self, mesh, starts=None):
        """(inputs, outputs), tensor -> [(dev, Box)]: a boundary tensor holding the contract axis block-sharded over it
        on all devices in rank order, any other replicated; but a weight's gradient (paired) ends where the plan starts
        its weight -- starts[weight], a plan's Plan.inputs placement of it -- and is left out without `starts`"""
        world = math.prod(n for _, n in mesh)

        def place(t):
            if self.sharded not in leaves(self.g, t):
                return [(r, Box()) for r in range(world)]
            n = self.g.axes[self.sharded].size
            return [(r, Box.of(**{self.sharded: [(r * n // world, (r + 1) * n // world)]})) for r in range(world)]
        outputs = {t: place(t) for t in self.outputs if t not in self.paired}
        if starts is not None:
            outputs.update({t: list(starts[w]) for t, w in self.paired.items()})
        return {t: place(t) for t in self.inputs}, outputs


def leaves(g, t):
    """the leaf axes of tensor t in storage order (composite axes split into their parts): the axes of its Boxes"""
    return tuple(p for a in g.tensors[t].axes for p in g.leaf_axes(a))


def case(name, size="small", mesh=None):
    model, part = CASES[name]
    g0, g, sharded = _layer(model, size, tuple(n for _, n in mesh) if mesh is not None else (WORLD,))
    class_of, producers = _classes(g)
    if part == "train":
        # a training step's layer: its outputs and every weight's gradient -- what the weight's optimizer op reads
        # (the trace pairs them); the optimizer ops themselves are not the case's
        paired = {class_of.get(o.inputs[1], o.inputs[1]): o.inputs[0] for o in g.ops if o.phase == "opt"}
        bad = [(t, w) for t, w in paired.items() if set(leaves(g, t)) != set(leaves(g, w))]
        if bad:
            raise ValueError(f"{name}: weight gradients without their weight's leaf axes {bad}")
        outputs = (*g.outputs, *paired)
        members = set().union(*(_upstream(g, producers, t)[0] for t in outputs))
    else:
        r = _residual(g, producers)
        above = _upstream(g, producers, r)[0]
        whole = set().union(*(_upstream(g, producers, o)[0] for o in g.outputs))
        members = {"above": above, "below": whole - above, "whole": whole}[part]
        outputs, paired = (r,) if part == "above" else tuple(g.outputs), {}
    ops = tuple(op.name for op in g.ops if op.name in members)
    made = {class_of[t]: None for n in ops for t in g.op_by_name(n).outputs}
    read = {t: None for n in ops for t in g.op_by_name(n).inputs}
    ex = g.extraction
    alternatives = {c: tuple(n for n in producers[c] if n in members) for c in made}
    choice = {}
    for c, ns in alternatives.items():
        pick = ns if len(ns) == 1 else [n for n in ns if n in ex.declared]
        if len(pick) == 1:
            choice[c] = pick[0]
    params = [t for t in read if t in g.params] + [ex.residents[c] for c in (*made, *read) if c in ex.residents]
    inputs = tuple(t for t in read if t not in made and t not in g.params)
    constants = g0.meta.get("torch", {}).get("consts", {})
    inputs += tuple(t for t in dict.fromkeys(params) if t in constants)
    params = [t for t in params if t not in constants]
    traced = {t: t for t in (*inputs, *outputs)}
    if part in ("above", "below"):
        traced[r] = _residual(g0, _classes(g0)[1])
    return Case(name, size, g0, g, ops, alternatives, choice,
                {t: class_of[t] for n in ops for t in g.op_by_name(n).outputs}, inputs, outputs,
                tuple(dict.fromkeys(params)), traced, model, sharded, paired)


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


def _classes(g):
    """(op output tensor -> class, class -> producer ops); a graph without an extraction: every tensor its own class"""
    class_of = {t: t for op in g.ops for t in op.outputs}
    if g.extraction is not None:
        for c, ts in g.extraction.sources.items():
            for t in ts:
                if t in class_of and (c in g.outputs or class_of[t] == t):
                    class_of[t] = c
    producers = {}
    for op in g.ops:
        for t in op.outputs:
            producers.setdefault(class_of[t], []).append(op.name)
    return class_of, producers


def _upstream(g, producers, t):
    """(the ops, the classes) class t depends on, t included"""
    ops, seen, todo = set(), set(), [t]
    while todo:
        c = todo.pop()
        if c in seen:
            continue
        seen.add(c)
        for n in producers.get(c, ()):
            ops.add(n)
            todo.extend(g.op_by_name(n).inputs)
    return ops, seen


def _residual(g, producers):
    """the operand of a layer output's producer from which another of its operands is reachable (one layer output
    has such a producer)"""
    found = []
    for out in g.outputs:
        top, = producers[out]
        reads = tuple(dict.fromkeys(g.op_by_name(top).inputs))
        found += [t for t in reads if any(u != t and t in _upstream(g, producers, u)[1] for u in reads)]
    r, = found
    return r
