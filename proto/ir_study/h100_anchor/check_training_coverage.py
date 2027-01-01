"""Opt-in audit of the full C8 search, after selection. See TRAINING.md.

Match communication and loop structure on the lowered joint program.
A head split alone does not establish Ulysses. A time digit
alone does not establish a pipelined gather or reduce-scatter.
"""
from collections import Counter
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c import ir, programs
from proto.ir_study.ir_c.lower import lower


def _gradient_rotations(w, plan, fam, dims):
    for name, f in fam.items():
        op = w.g.op_by_name(name)
        if op.kind != "attention_bwd" or not any(d.shift for d in f.splits):
            continue
        sig = signature(w.case, plan)
        bind, loops = next((b, t) for n, b, t in sig.ops if n == name)
        q, k = op.spec["query_axis"], op.spec["key_axis"]
        grads = {w.case.class_of[o] for o in op.outputs}
        if not grads <= {t.tensor for t in plan.tasks if isinstance(t, Merge)}:
            continue
        for pattern, fixed, rotating in (("ring_bwd", q, k), ("passq_bwd", k, q)):
            if (rotating, dims) not in loops or not all(axes == {fixed} for _, axes in bind):
                continue
            operands = [t for t in op.inputs if rotating in ir.reads(w.g, op, t)]
            returned = [w.case.class_of[o] for o in op.outputs if fixed in op.out_contract(o)]
            if (operands and returned and all(f.route(t) == "relay" and (t, "rotation", dims) in sig.moves
                                             for t in operands)
                    and all((t, "partial-rotation", dims) in sig.moves for t in returned)):
                yield pattern


def _patterns(w, plan, program):
    g, roles = w.g, w.R
    dims = frozenset(dict(w.mesh))
    end = max(t.step for t in plan.tasks if isinstance(t, Compute) and g.op_by_name(t.op).phase != "bwd")
    tasks = [t for t in plan.tasks if t.step <= end]
    sig = signature(w.case, replace(plan, tasks=tasks))
    layout = {op: (bind, loops) for op, bind, loops in sig.ops}
    fam = {f.op: f for f in program.mappings}
    yield from _gradient_rotations(w, plan, fam, dims)

    def bound(op, axes):
        return all(fields and fields <= set(axes) for _, fields in layout[op][0])

    def splits(op, axis):
        return any(axis in fields for _, fields in layout[op][0])

    def moved(tensors, kind):
        return all((t, kind, dims) in sig.moves for t in tensors)

    att = roles.attention
    q, kv = w.q(), w.kv()
    out = w.case.class_of[g.op_by_name(att).outputs[0]]
    loops = layout[att][1]
    if loops:
        yield "attention_time"
    if bound(att, roles.heads) and not loops:
        yield "head_split"
        producers = [w.case.choice[t] for t in q + kv]
        readers = [n for n in roles.attn if out in g.op_by_name(n).inputs]
        if readers and moved(q + kv + [out], "all-to-all"):
            if all(bound(n, [roles.seq]) for n in producers + readers):
                yield "ulysses"
            elif all(splits(n, roles.seq) for n in producers + readers):
                yield "ulysses_mixed"
    for name, fixed, rotating, inputs, merge in (
        ("ring", roles.seq, roles.key, kv, "chain"),
        ("passq", roles.key, roles.seq, q, "consumer"),
    ):
        if (bound(att, [fixed]) and (rotating, dims) in loops and fam[att].reduction == merge
                and all(fam[att].route(t) == "relay" for t in inputs) and moved(inputs, "rotation")
                and any(isinstance(t, Merge) and t.tensor == out for t in tasks)
                and (name != "passq" or moved([out], "partial-rotation"))):
            yield name

    def pipelined(n):
        op = g.op_by_name(n)
        if (not any(splits(n, axis) for axis in roles.model)
                or not bound(n, roles.model | {roles.seq}) or (roles.seq, frozenset()) not in layout[n][1]):
            return False
        if w.gemm(n) == "column":
            t, = [t for t in op.inputs if t not in w.case.params]
            kind = "all-gather"
        else:
            t, kind = w.case.class_of[op.outputs[0]], "reduce-scatter"
        steps = {m.step for m in tasks if isinstance(m, Move) and m.tensor == t}
        return len(steps) > 1 and any({f"op:{n}", f"mv:{t}:{kind}"} <= group for group in sig.shared)

    if any(w.gemm(n) and ir.timed(fam[n].splits) for n in roles.attn + roles.mlp):
        yield "gemm_time"
    for block, ops in (("attn", roles.attn), ("mlp", roles.mlp)):
        projections = [n for n in ops if w.gemm(n)]
        matching = [n for n in projections if pipelined(n)]
        for n in matching:
            yield "async_" + w.gemm(n) + ("_mixed" if splits(n, roles.seq) else "")
        if matching and matching == projections:
            name = "asynctp_mixed" if any(splits(n, roles.seq) for n in projections) else "asynctp"
            yield name + "_" + block
            yield name


def _check(case, mesh, trials, winner):
    """Re-lower every proposal. Return the patterns unobserved in this bounded run."""
    # Restrict role inference to ancestors of the activation. dW also contracts the sequence.
    w = programs.Writer(replace(case, outputs=case.outputs[:1]), mesh)
    hits, total, rejected, selected = Counter(), 0, 0, False
    for total, (program, accepted) in enumerate(trials, 1):
        try:
            plan = lower(case, mesh, program)
        except Illegal:
            if accepted:
                raise
            rejected += 1
            continue
        if not accepted:
            raise AssertionError(f"trial {total} unexpectedly lowered")
        found = set(_patterns(w, plan, program))
        hits.update(found)
        selected |= program == winner
        print(total, "winner" if program == winner else "trial", *sorted(found))
    if not selected:
        raise AssertionError("selected program missing from accepted trials")
    print("observed", total, "rejected", rejected, "priced", total - rejected, "hits", dict(sorted(hits.items())))
    missing = {"asynctp", "ring", "passq", "ring_bwd", "passq_bwd", "ulysses"} - hits.keys()
    print("unobserved in trace", sorted(missing))
    return missing


def _witness(space, pattern):
    """Check one spatial precondition after selection, then use the real temporal generator."""
    if pattern not in ("asynctp", "ulysses"):
        return False  # Both rotation directions must occur in the actual training search.

    from proto.ir_study.ir_c._neighborhood import _tiles
    from proto.ir_study.ir_c._refine import _trial
    from proto.ir_study.ir_c.lns import Moves
    from proto.ir_study.ir_c.spatial_milp import MacroView, SpatialMILP, skeleton_programs

    case, mesh = space.case, space.mesh
    w = programs.Writer(replace(case, outputs=case.outputs[:1]), mesh)
    roles = w.R
    if pattern == "asynctp":
        required = {n: w.tp(n) for n in roles.attn + roles.mlp if w.gemm(n)}
    else:
        required = {roles.attention: programs.over(mesh, roles.heads[0])}

    # Only restrict spatial choices. Leave weights, backward, time, routes and merges to the system.
    view = MacroView(space, prune=True)
    problem = SpatialMILP(view, additive=True, zigzag=False)
    with problem.m as model:
        for op, digits in required.items():
            macro = space.cg.op_to_macro[op]
            options = [problem.x[macro, i] for i, opt in enumerate(view.options[macro]) if opt.splits == digits]
            if not options:
                print(pattern, "no matching spatial option", op)
                return False
            model.addConstr(sum(options) == 1)
        result = problem.run(30)
        if result is None:
            print(pattern, "no spatial witness, solver status", model.Status)
            return False

    _, program = skeleton_programs(view, result["sel"], result["mat"])
    params = tuple((w, space.placements[w][i]) for w, i in result["z"].items())
    seed = replace(program, parameter_placement=params)
    candidates = [seed, *_tiles(Moves(space.cg, mesh), seed)]
    for p in candidates:
        try:
            plan = lower(case, mesh, p)
        except Illegal:
            continue
        if pattern in set(_patterns(w, plan, p)) and _trial(space, None, None, p, 4, ("X1", "dX1")) is not None:
            print(pattern, "independent priced witness")
            return True
    print(pattern, "no witness among", len(candidates), "programs from one spatial solution")
    return False
