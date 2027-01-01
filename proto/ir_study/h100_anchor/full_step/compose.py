"""Lower a single program for the trainable graph, from token IDs to loss and updated weights."""

import gzip
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import replace

from autokernel.kernel.expr import Tensor, walk
from autokernel.mesh.egraph import saturate
from autokernel.compiler.ir.geometry import covers, make_box, project
from proto.ir_study.common.cases import leaves
from autokernel.compiler.topology import remote
from autokernel.compiler.cost import nbytes
from autokernel.compiler.ir.tasks import Box, Compute
from autokernel.compiler.artifacts import load, plan_from, plan_json, program_from_json, program_json
from autokernel.compiler.physical.layout import Replay
from autokernel.compiler.ir.block import OpMapping, BlockProgram
from autokernel.compiler.lower import lower
from binding import b, cb, bindings, g, instantiate, params, s, updates
from ends import part, initial


def trace_ports(inputs, outputs):
    """Bind the initialization frontier to original trace values, including e-graph aliases."""
    known = set(g.params) - params
    for op in g.ops:
        if set(op.inputs) <= known:
            known.update(op.outputs)
    frontier = {t for op in g.ops if not set(op.inputs) <= known for t in op.inputs if t in known - set(g.params)}
    roots = saturate(g).roots
    aliases = {roots[t]: t for t in sorted(frontier)}
    external = set(g.inputs) | set(g.params)
    assert set(inputs) - external == aliases.keys()
    traced = {t: aliases.get(t, t) for t in (*inputs, *outputs)}
    for t, name in traced.items():
        if name not in g.tensors or b.tensors[t].dtype != g.tensors[name].dtype:
            raise ValueError(("trace port", t, name))
        if tuple(b.axes[a].size for a in leaves(b, t)) != tuple(g.axes[a].size for a in leaves(g, name)):
            raise ValueError(("trace shape", t, name))
    print("initialization aliases", aliases, "bound ports", len(traced))
    return traced


def combine():
    frozen, _, record = load("full8.json")
    program = program_from_json(record["program"])
    with open("ends.json") as f:
        exterior = program_from_json(json.load(f)["program"])
    pieces = [exterior] + [instantiate(i, program)[1] for i in range(len(bindings))]
    families, placements, choices, fences = {}, {}, {}, []
    for i, piece in enumerate(pieces):
        for fam in piece.mappings:
            if fam.kernel.startswith("group:"):
                fam = replace(fam, kernel=f"group:{i}:{fam.kernel}")
            if fam.op in families:
                raise ValueError(("multiple owners", fam.op))
            families[fam.op] = fam
        placements.update(piece.parameter_placement)
        choices.update(piece.graph_selection)
        fences.extend(piece.fences)
    assert placements.keys() == params
    paired = {}
    for op in updates:
        w, _ = op.inputs
        (nxt,) = op.outputs
        paired[cb[nxt]] = w
        families[op.name] = OpMapping(op.name, placements[w])
    ops = tuple(n for n in s.seq if n not in initial)
    assert set(ops) == families.keys()
    ports = {t: cb[t] for n in ops for t in b.op_by_name(n).outputs}
    writers = defaultdict(list)
    for n in ops:
        for t in b.op_by_name(n).outputs:
            writers[cb[t]].append(n)
    read = dict.fromkeys(t for n in ops for t in b.op_by_name(n).inputs)
    inputs = tuple(t for t in read if t not in writers and t not in params)
    outputs = (*b.outputs, *paired)
    whole = replace(
        part,
        ops=ops,
        inputs=inputs,
        outputs=outputs,
        params=tuple(placements),
        alternatives={k: tuple(v) for k, v in writers.items()},
        class_of=ports,
        choice={k: v[0] for k, v in writers.items() if len(v) == 1},
        paired=paired,
        traced_names=trace_ports(inputs, outputs),
    )
    combined = BlockProgram(
        tuple(families[n] for n in ops), tuple(placements.items()), tuple(choices.items()), tuple(fences)
    )
    print("covered", len(initial), "fixed", len(ops), "dynamic", Counter(b.op_by_name(n).phase for n in ops))
    print("inputs", inputs, "outputs", len(outputs), "parameters", len(params))
    plan = lower(whole, frozen.mesh, combined, "full8")
    return whole, combined, plan


def validate(whole, plan):
    world = math.prod(dict(plan.mesh).values())
    replay = Replay(whole, plan)
    for name, places in plan.outputs.items():
        for dev, box in places:
            replay.values(dev, name, make_box(b, dict(box.ranges)))
    for t in b.outputs:
        assert dict(plan.outputs[t]) == {d: Box() for d in range(world)}
    coverage = {o.name: set() for o in updates}
    for op in updates:
        w, _ = op.inputs
        axes = tuple(leaves(b, w))
        actual = {
            t.name: t.axes for t in walk(op.roots.values()) if isinstance(t, Tensor) and t.name.startswith(w + ":")
        }
        expected = {w + ":" + k: axes for k in ("master", "m", "v")}
        expected[w + ":step"] = ()
        if actual != expected:
            raise ValueError(("optimizer axes", w, actual, expected))
    print("checked optimizer axes", len(coverage), "parameters")
    for t in plan.tasks:
        if not isinstance(t, Compute) or t.op not in coverage:
            continue
        o = b.op_by_name(t.op)
        w, grad = o.inputs
        (nxt,) = o.outputs
        target = dict(plan.inputs[w])[t.dev]
        for x in (w, grad, nxt):
            if project(b, o, t.region, x) != target:
                raise ValueError(("update layout", o.name, t.dev, x, target))
        if dict(plan.outputs[cb[nxt]])[t.dev] != target or t.dev in coverage[t.op]:
            raise ValueError(("writeback", o.name, t.dev))
        coverage[t.op].add(t.dev)
    assert all(v == set(range(world)) for v in coverage.values())
    if remote(range(world)):
        (_, cp), (_, tp) = plan.mesh
        length = b.axes[whole.sharded].size
        for name in ("tok", "labels"):
            expected = [(r, Box.of(**{whole.sharded: [(r // tp * length // cp, (r // tp + 1) * length // cp)]}))
                        for r in range(world)]
            if plan.inputs[name] != expected:
                raise ValueError(("CP input layout", name, plan.inputs[name]))
            print("input", name, plan.inputs[name])
    matrix, vector = 0, 0
    vector_shards = Counter()
    for w in params:
        size = nbytes(b, w, Box())
        places = plan.inputs[w]
        counts = Counter(box for _, box in places)
        if (sorted(d for d, _ in places) != list(range(world))
                or len(set(counts.values())) != 1 or not covers(b, list(counts), Box())
                or any(nbytes(b, w, box) * len(counts) != size for box in counts)):
            raise ValueError(("weight partition", w, places))
        if len(b.tensors[w].axes) > 1:
            matrix += 1
            if len(counts) != world:
                raise ValueError(("matrix replication", w, places))
        else:
            vector += 1
            vector_shards[len(counts)] += 1
    print("vector partitions", vector_shards)
    print("weights", matrix, "matrices", vector, "vectors", len(coverage) * world, "rank-local updates")
    print("tasks", Counter(type(t).__name__ for t in plan.tasks))
    print("PASS complete structural replay", len(plan.tasks), "tasks", len(whole.ops), "ops")


if __name__ == "__main__":
    start = time.monotonic()
    case, program, plan = combine()
    print("lowered", len(plan.tasks), time.monotonic() - start)
    with gzip.open("training-plan.json.gz", "wt") as f:
        json.dump(dict(program=program_json(program), plan=plan_json(plan)), f)
    with gzip.open("training-plan.json.gz", "rt") as f:
        saved = json.load(f)
    restored = plan_from(saved["plan"])
    assert restored == plan and program_from_json(saved["program"]) == program
    print("PASS serialized plan + program roundtrip")
    validate(case, restored)
