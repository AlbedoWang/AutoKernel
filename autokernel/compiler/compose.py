"""Bind a region's Block IR at each occurrence and compose it with the rest of the graph."""
from dataclasses import replace

from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.block import BlockProgram, OpMapping


def bind_region(case: Region, program: BlockProgram, graph, traced, cb, t, axes, ops):
    """Apply the trace-derived substitutions to both the interface and the program."""
    def splits(ds):
        return tuple(replace(d, axis=axes[d.axis]) for d in ds)

    def choice(items):
        return tuple((t[k], ops[v] if v in ops else t[v]) for k,v in items)

    names = tuple(ops[n] for n in case.ops)
    inputs = tuple(t[x] for x in case.inputs)
    outputs = tuple(t[x] for x in case.outputs)
    layer = replace(case, g=graph, traced=traced, ops=names, inputs=inputs, outputs=outputs,
                    class_of={o:cb[o] for n in names for o in graph.op_by_name(n).outputs},
                    choice=dict(choice(case.choice.items())),
                    alternatives={t[k]:tuple(ops[v] for v in vs) for k,vs in case.alternatives.items()},
                    paired={t[k]:t[w] for k,w in case.paired.items()},
                    params=tuple(t[w] for w in case.params), sharded=axes[case.sharded],
                    traced_names={})
    mappings = tuple(replace(f, op=ops[f.op], splits=splits(f.splits),
                             routing=tuple((t[x], route) for x,route in f.routing)) for f in program.mappings)
    bound = replace(program, mappings=mappings, graph_selection=choice(program.graph_selection),
                    parameter_placement=tuple((t[w],splits(ds)) for w,ds in program.parameter_placement),
                    fences=tuple(ops[n] for n in program.fences))
    return layer, bound


def compose(pieces: list[BlockProgram], ops, updates, classes, params):
    """Namespace fusion groups by occurrence and colocate each update with its parameter."""
    mappings, placements, choices, fences = {}, {}, {}, []
    for i, piece in enumerate(pieces):
        for mapping in piece.mappings:
            if mapping.kernel.startswith("group:"):
                mapping = replace(mapping, kernel=f"group:{i}:{mapping.kernel}")
            if mapping.op in mappings:
                raise ValueError(("multiple owners", mapping.op))
            mappings[mapping.op] = mapping
        placements.update(piece.parameter_placement)
        choices.update(piece.graph_selection)
        fences.extend(piece.fences)
    assert placements.keys() == params
    paired = {}
    for op in updates:
        w, _ = op.inputs
        nxt, = op.outputs
        paired[classes[nxt]] = w
        mappings[op.name] = OpMapping(op.name, placements[w])
    assert set(ops) == mappings.keys()
    program = BlockProgram(tuple(mappings[n] for n in ops), tuple(placements.items()),
                           tuple(choices.items()), tuple(fences))
    return program, paired
