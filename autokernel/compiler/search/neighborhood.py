"""Local choices on lowered training graph candidates. Preserve unrelated fusion and placement decisions."""
from collections import defaultdict
from dataclasses import replace
from heapq import heapify, heappop, heappush
from math import prod

from autokernel.runtime.lib import _op_axes
from autokernel.compiler import cost
from autokernel.compiler.topology import WORLD
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.tasks import Box, Compute, Move
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.topology import remote
from autokernel.compiler.ir import block as ir
from autokernel.compiler.search import coarsen, space
from autokernel.compiler.schedule.queues import _endpoints
from autokernel.compiler.ir.block import is_spatial
from autokernel.compiler.search.lns import _spatial


def _gradient_owners(case, program):
    """Restrict replicated terminal contractions to the outputs consumed by each replica.

    A mesh coordinate used to cut the reduction varies between contributors. A
    coordinate unused by the contraction instead selects its own weight shard.
    Preserve an outer varying coordinate as a local digit for interleaved shards.
    """
    weights = dict(program.parameter_placement)
    read = {case.class_of.get(t, t) for f in program.mappings for t in case.g.op_by_name(f.op).inputs}
    patch = {}
    for f in program.mappings:
        op = case.g.op_by_name(f.op)
        if op.kind != "einsum" or len(op.outputs) != 1 or op.spec.get("fn"):
            continue
        out = case.class_of[op.outputs[0]]
        layout = weights.get(case.paired.get(out))
        if not layout or out in read or any(d.axis not in op.contract_axes for d in f.splits):
            continue
        used = {d.role for d in _spatial(f)}
        if all(d.role in used for d in layout):
            continue
        # Only plain weight axes can be projected into the producer directly.
        if op.spec.get("rename", {}).get(op.outputs[0]):
            continue
        if any(d.axis not in op.iter_axes or d.axis in op.contract_axes or d.zigzag for d in layout):
            continue
        extra, inner = [], set()
        for d in reversed(layout):
            if d.role not in used:
                extra.append(d)
                inner.add(d.axis)
            elif d.axis in inner:
                extra.append(replace(d, role=ir.LOCAL))
        patch[f.op] = replace(f, splits=f.splits + tuple(reversed(extra)))
    if not patch:
        return program
    return replace(program, mappings=tuple(patch.get(f.op, f) for f in program.mappings))


def _gather_layout(space, program):
    """Offer a rank-ordered layout for matrices every reader gathers in full."""
    weights = {w for w, _ in program.parameter_placement if len(space.g.tensors[w].axes) > 1}
    read, sliced = set(), set()
    for f in program.mappings:
        op = space.g.op_by_name(f.op)
        for t in weights.intersection(op.inputs):
            read.add(t)
            rename = op.spec.get("rename", {}).get(t, {})
            axes = {rename.get(a, a) for a in leaves(space.g, t)}
            if any(d.axis in axes for d in f.splits):
                sliced.add(t)
    params = []
    for t, layout in program.parameter_placement:
        if t in read and t not in sliced:
            lead = leaves(space.g, t)[0]
            layout = next((ds for ds in space.placements[t]
                           if tuple((d.role, d.n) for d in ds) == space.mesh
                           and all(d.axis == lead for d in ds)), layout)
        params.append((t, layout))
    return replace(program, parameter_placement=tuple(params))


def _consumer_splits(moves, program):
    """Try gathering the operands of an expanding contraction at its output owners."""
    case, g = moves.case, moves.g
    users = defaultdict(set)
    for f in program.mappings:
        for t in g.op_by_name(f.op).inputs:
            users[case.class_of.get(t, t)].add(_spatial(f))

    edits = defaultdict(dict)
    for f in program.mappings:
        op = g.op_by_name(f.op)
        if (op.kind != "einsum" or op.spec.get("fn") or len(op.outputs) != 1 or
                f.kernel.startswith("group:") or not all(is_spatial(d) for d in f.splits) or
                not any(d.axis in op.contract_axes for d in f.splits)):
            continue
        y, = op.outputs
        layouts = users[case.class_of[y]]
        if len(layouts) != 1 or cost.nbytes(g, y, Box()) <= sum(cost.nbytes(g, t, Box()) for t in op.inputs):
            continue
        digits, = layouts
        if (prod(d.n for d in digits) != prod(moves.dims.values()) or
                any(d.axis in op.contract_axes for d in digits) or
                f.op not in moves.cg.macro_by_name or digits not in moves.options(f.op)):
            continue
        mc = moves.macro(f.op)
        candidate = moves.family(mc, digits, like=f)
        if candidate is not None and moves.legal(candidate):
            edits[op.phase].update(coarsen.member_family(moves.cg, mc, candidate))

    for phases in _subsets(edits):
        patch = {op: fam for phase in phases for op, fam in edits[phase].items()}
        yield replace(program, mappings=tuple(patch.get(f.op, f) for f in program.mappings))


def _shared_reads(space, moves, program):
    """Offer either reader's layout when a backward contraction reuses all forward operands and a result."""
    families = {f.op: f for f in program.mappings if not f.kernel.startswith("group:")
                and f.op in moves.cg.macro_by_name and moves.macro(f.op).is_contracting
                and all(is_spatial(d) for d in f.splits)}
    for name, bwd in families.items():
        if moves.g.op_by_name(name).phase != "bwd":
            continue
        for parent in sorted(moves.up[name] & families.keys()):
            if (moves.g.op_by_name(parent).phase != "fwd"
                    or not set(moves.macro(parent).inputs) <= set(moves.macro(name).inputs)):
                continue
            fwd = families[parent]
            if fwd.splits == bwd.splits:
                continue
            for dst, src in ((fwd, bwd), (bwd, fwd)):
                if not any(o.splits == src.splits for o in space.options[dst.op]):
                    continue
                trial = moves.family(moves.macro(dst.op), src.splits, like=dst)
                if trial is not None and moves.legal(trial):
                    yield replace(program, mappings=tuple(trial if f.op == dst.op else f for f in program.mappings))


def _storage(case, mesh, program):
    """A full mesh partition already present in the graph can also be a persistent matrix layout."""
    targets = dict(program.parameter_placement)
    distributed = remote(range(prod(n for _, n in mesh)))
    cohorts = defaultdict(set)
    for family in program.mappings:
        op = case.g.op_by_name(family.op)
        digits = _spatial(family)
        if len(digits) <= len(mesh) or any(prod(d.n for d in digits if d.role == u) != n for u, n in mesh):
            continue
        for t in (*op.inputs, *(case.class_of[o] for o in op.outputs)):
            weight = case.paired.get(t, t)
            if weight not in targets or targets[weight] == digits:
                continue
            axes = leaves(case.g, weight)
            if all(d.axis in axes and not case.g.axes[d.axis].has("inner") for d in digits):
                cohorts[digits].add(weight)
            elif distributed and not any(d.zigzag for d in digits):
                # Keep the reader's weight coordinates, including their position
                # within a factored mesh dimension. Shard its replica coordinates
                # along an unused weight axis, retaining exactly one owner per block.
                used = {d.axis for d in digits if d.axis in axes}
                if not used:
                    continue
                copies = prod(d.n for d in digits if d.axis not in used)
                for a in axes:
                    if a in used or case.g.axes[a].has("inner") or case.g.axes[a].size % copies:
                        continue
                    layout = tuple(d if d.axis in used else replace(d, axis=a) for d in digits)
                    if layout != targets[weight]:
                        cohorts[layout].add(weight)
    for digits, tensors in cohorts.items():
        for cohort in _subsets(tensors):
            yield replace(program, parameter_placement=tuple((w, digits if w in cohort else ds) for w, ds in program.parameter_placement))


def _subsets(names):
    for name in sorted(names):
        yield {name}
    if len(names) > 1:
        yield names


def _projection_layouts(moves, program, macros):
    """Try a common mesh for a projection and its adjoints, individually and across siblings."""
    from autokernel.compiler.search.packing import _projection_groups

    groups = _projection_groups(moves.case)
    for anchor in range(3):
        aligned = {}
        for group in groups:
            edits = {}
            for fwd, dw, dx, weight, _ in group:
                ops = fwd, dw, dx
                source = ops[anchor]
                if source is None or any(n not in macros or macros[n].kernel != "own" for n in ops if n):
                    continue
                spatial = _spatial(macros[source])
                patch = {}
                for name in ops:
                    if name is None or _spatial(macros[name]) == spatial:
                        continue
                    if spatial not in moves.options(name):
                        break
                    f = macros[name]
                    times = moves.remap(tuple(d for _, d in ir.timed(f.splits)), f.splits, spatial)
                    trial = moves.family(moves.macro(name), spatial + (times or ()), like=f)
                    if trial is None or not moves.legal(trial):
                        break
                    patch[name] = trial
                else:
                    if patch:
                        edits[weight] = patch
                        aligned.update(patch)
            for weights in _subsets(edits):
                changes = {n: f for w in weights for n, f in edits[w].items()}
                yield replace(program, mappings=tuple(changes.get(f.op, f) for f in program.mappings))
        if aligned:
            yield replace(program, mappings=tuple(aligned.get(f.op, f) for f in program.mappings))


def _layouts(moves, program):
    """Align shared projections or split equal-incidence axes individually or in concert."""
    graph, cg = moves.g, moves.cg
    # Contractions are singleton macros. A separate pointwise chain may now end in a distributed sum.
    macros = {f.op: f for f in program.mappings if f.op in cg.macro_by_name}
    if remote(range(prod(moves.dims.values()))):
        yield from _projection_layouts(moves, program, macros)
    choices = defaultdict(set)
    for f in program.mappings:
        op = graph.op_by_name(f.op)
        if op.kind != "einsum" or len(op.inputs) != 2 or len(op.outputs) != 1:
            continue
        name = cg.op_to_macro[f.op]
        if name not in macros:
            continue
        axes = [_op_axes(graph, op, t) for t in (*op.inputs, *op.outputs)]
        for digit in _spatial(macros[name]):
            incidence = [digit.axis in group for group in axes]
            if sum(incidence) != 2:
                continue
            for axis in sorted(set.union(*map(set, axes)) - {digit.axis}):
                if [axis in group for group in axes] == incidence and graph.axes[axis].size % digit.n == 0:
                    choices[digit, axis].add(name)
    seen = {program}
    for (digit, axis), users in choices.items():
        for group in _subsets(users):
            for reverse in (False, True):
                patch = {}
                for name in sorted(group):
                    f, macro = macros[name], moves.macro(name)
                    ds = tuple(replace(d, axis=axis) if d == digit else d for d in _spatial(f))
                    if reverse:
                        ds = ds[::-1]
                    if ds not in moves.options(name):
                        break
                    time = moves.remap(tuple(d for d in f.splits if not is_spatial(d)), f.splits, ds)
                    trial = moves.family(macro, ds + (time or ()), like=f)
                    if trial is None or not moves.legal(trial):
                        trial = moves.anchored(macro, f, ds)
                    if trial is None or not moves.legal(trial):
                        break
                    patch.update(coarsen.member_family(cg, macro, trial))
                else:
                    # Re-expand only the changed macros. A group spanning an edited boundary must remain intact.
                    touched = {f.kernel for f in program.mappings if f.op in patch and f.kernel.startswith("group:")}
                    if any(f.kernel in touched and f.op not in patch for f in program.mappings):
                        continue
                    candidate = replace(program, mappings=tuple(patch.get(f.op, f) for f in program.mappings))
                    if candidate not in seen:
                        seen.add(candidate)
                        yield candidate


def _rotations(moves, program):
    """Jointly change ownership and time. Forward all operands eligible for the same rotation."""
    for i, family in enumerate(program.mappings):
        macro = moves.macro(moves.cg.op_to_macro[family.op])
        if len(macro.ops) != 1 or not macro.is_contracting or family.kernel != "own":
            continue
        op = moves.g.op_by_name(family.op)
        for digits in space._rotations(moves.g, op, moves.mesh):
            routes = tuple((t, "relay") for t, choices in moves.route_options(macro, digits).items()
                           if "relay" in choices)
            if not routes:
                continue
            for merge in ir.MERGES if moves.is_partial(macro, digits) else ("consumer",):
                trial = ir.OpMapping(macro.name, digits, reduction=merge, routing=routes)
                if moves.legal(trial):
                    families = program.mappings[:i] + (replace(trial, op=op.name),) + program.mappings[i+1:]
                    yield replace(program, mappings=families)


def _tiles(moves, program, parent=None):
    """Apply compatible time digits to contractions sharing a boundary axis."""
    axis = moves.case.sharded
    world = prod(moves.dims.values())
    # Only the final multi-host refinement has actual remote edges to preserve.
    local_dim = moves.mesh[-1][0] if parent is not None and world > WORLD and moves.mesh[-1][1] == WORLD else None
    remote_inputs = {g.tensor for g in parent.groups if remote(g.members)} if local_dim else set()
    edits = defaultdict(lambda: defaultdict(dict))
    for family in program.mappings:
        op = moves.g.op_by_name(family.op)
        if op.kind != "einsum":
            continue
        macro = moves.macro(moves.cg.op_to_macro[op.name])
        if len(macro.ops) != 1 or not macro.is_contracting or axis not in macro.axes:
            continue
        spatial = _spatial(family)
        # A spatial cut on the tiled axis already selects a disjoint data block.
        # Its owners can rotate that block without crossing the cut.
        used = prod(d.n for d in spatial if d.axis == axis)
        peers = world // used if remote(range(world)) else world
        for a, n, shift in space.time_options([axis], spatial):
            local_shift = bool(shift) and n != peers
            if local_shift and (local_dim is None or any(spatial[i].role != local_dim for i in shift)):
                continue
            prefixes = [()]
            if not shift and peers in space.LOCALS and (used == 1 or peers < world):
                prefixes.append((ir.AxisSplit(a, peers, ir.LOCAL),))
            for prefix in prefixes:
                digits = spatial + prefix + (ir.AxisSplit(a, n, ir.TIME[0], shift=shift),)
                trial = moves.family(macro, digits, like=family)
                if trial is not None and moves.legal(trial):
                    edits[n, bool(shift), bool(prefix), local_shift][a in op.contract_axes][op.name] = replace(
                        trial, op=op.name, kernel=family.kernel)
    for groups in edits.values():
        for subset in _subsets(groups):
            patch = {op: f for k in subset for op, f in groups[k].items()}
            tiled = replace(program, mappings=tuple(patch.get(f.op, f) for f in program.mappings))
            yield tiled
            if not remote_inputs:
                continue
            # Keep the streamed alternative. Hoist only inputs crossing hosts and sliced by this time digit.
            hoisted = {}
            for name, family in patch.items():
                op = moves.g.op_by_name(name)
                routes = {t: "hoist" for t in op.inputs if t in remote_inputs
                          and axis in ir.reads(moves.g, op, t) and family.route(t) == "stream"}
                if routes:
                    hoisted[name] = replace(family, routing=tuple(sorted((dict(family.routing) | routes).items())))
            if hoisted:
                yield replace(tiled, mappings=tuple(hoisted.get(f.op, f) for f in tiled.mappings))


def _joins(case, program):
    """Join compatible pointwise groups even when an intermediate has other readers."""
    ops = {f.op: case.g.op_by_name(f.op) for f in program.mappings}
    producers, successors, groups = defaultdict(set), defaultdict(set), defaultdict(set)
    legal = set()
    edges = []
    external = set(case.outputs) | set(case.params) | set(case.inputs)
    for f in program.mappings:
        op = ops[f.op]
        groups[f.kernel if f.kernel.startswith("group:") else f.op].add(f.op)
        for out in op.outputs:
            producers[case.class_of[out]].add(f.op)
        if (op.kind not in CONTRACTING and not space.partial(case, op, f.splits)
                and not f.routing and f.op not in program.fences):
            legal.add(f.op)
    for name, op in ops.items():
        for t in op.inputs:
            for src in sorted(producers[t]):
                successors[src].add(name)
                if len(producers[t]) == 1 and t not in external:
                    edges.append((src, name))

    def convex(group):
        todo = [v for u in group for v in successors[u] - group]
        seen = set()
        while todo:
            u = todo.pop()
            if u in group:
                return False
            if u not in seen:
                seen.add(u)
                todo.extend(successors[u])
        return True

    original = {u: group for group in groups.values() for u in group}
    current = original.copy()
    layout = {f.op: (ops[f.op].phase, f.splits) for f in program.mappings}
    changed = True
    while changed:
        changed = False
        for u, v in edges:
            if current[u] is current[v]:
                continue
            merged = current[u] | current[v]
            if merged <= legal and len({layout[x] for x in merged}) == 1 and convex(merged):
                current.update(dict.fromkeys(merged, merged))
                changed = True
    if current != original:
        yield replace(program, mappings=tuple(
            replace(f, kernel="group:grp:" + min(current[f.op])) if current[f.op] != original[f.op] else f
            for f in program.mappings))


def _coarser(case, mesh, program):
    """Retain lower's normal routes. Vary existing time splits alone and for matching contractions."""
    groups = defaultdict(set)
    families = {f.op: f for f in program.mappings}
    for f in program.mappings:
        ticks = [d for d in f.splits if d.role in ir.TIME]
        if len(ticks) != 1 or ticks[0].shift or any(d.role == ir.LOCAL for d in f.splits):
            continue
        op = case.g.op_by_name(f.op)
        if f.kernel != "own" or op.kind != "einsum":
            continue
        tick, = ticks
        for key in (f.op, _spatial(f), tick.axis in op.contract_axes, None):
            groups[tick, key].add(f.op)

    seen = set()
    for (digit, _), names in groups.items():
        for n in (1, *space.SPLITS):
            key = digit, frozenset(names), n
            if n >= digit.n or key in seen:
                continue
            seen.add(key)
            patch = {}
            for name in sorted(names):
                f = families[name]
                digits = tuple(replace(d, n=n) if d == digit else d for d in f.splits if d != digit or n != 1)
                trial = replace(f, splits=digits)
                if not space.contains(case, mesh, trial):
                    break
                patch[name] = trial
            else:
                yield replace(program, mappings=tuple(patch.get(f.op, f) for f in program.mappings))


def _bins(run):
    groups = defaultdict(list)
    for order, k in enumerate(sorted(range(len(run.nodes)), key=lambda k: run.nodes[k].order)):
        for j in run.nodes[k].tasks:
            t = run.tasks[j]
            name = t.op if isinstance(t, Compute) else t.tensor
            dev = t.dst if isinstance(t, Move) else t.dev
            groups[type(t), name, dev].append((j, order / len(run.nodes)))
    return groups


def _lift(parent, run, changed_axes, boundary):
    """Use old priorities only among ready nodes, projecting changed regions onto the axes still in common."""
    def keys(group, task):
        box = task.region if isinstance(task, Compute) else task.box
        clean = replace(task, step=0) if isinstance(task, Move) else replace(task, step=0, kernel="")
        remaining = tuple((a, iv) for a, iv in box.ranges if a not in changed_axes)
        return clean, (group, getattr(task, "src", None), remaining)

    bins = _bins(parent)
    reference = {}
    for group, items in bins.items():
        for j, v in items:
            for key in keys(group, parent.tasks[j]):
                reference[key] = None if key in reference else v
    ranks = {}
    for group, items in _bins(run).items():
        if group not in bins:
            continue
        old = bins[group]
        for index, (j, _) in enumerate(items):
            exact, projected = keys(group, run.tasks[j])
            rank = reference.get(exact)
            if rank is None:
                rank = reference.get(projected)
            ranks[j] = rank if rank is not None else old[index * len(old) // len(items)][1]

    parents = [set(n.deps) for n in run.nodes]
    for a, b in _endpoints(run, *boundary):
        parents[b].add(a)
    children, entries = defaultdict(list), {}
    for rank, k in enumerate(sorted(range(len(run.nodes)), key=lambda k: run.nodes[k].order)):
        node = run.nodes[k]
        priority = min(ranks[j] for j in node.tasks) if all(j in ranks for j in node.tasks) else rank / len(run.nodes)
        entries[k] = (priority, node.order, k)
        for p in parents[k]:
            children[p].append(k)
    ready = [key for k, key in entries.items() if not parents[k]]
    heapify(ready)
    for pos in range(len(entries)):
        if not ready:
            raise ValueError("cyclic queue priorities")
        k = heappop(ready)[2]
        run.nodes[k].order = pos, k
        for child in children[k]:
            parents[child].remove(k)
            if not parents[child]:
                heappush(ready, entries[child])
    cost.schedule(run.nodes)

def _sums(space, program):
    """Propagate input partitions through a pointwise chain ending in a sum."""
    from autokernel.compiler.check import _sum_chain

    cg, g = space.cg, space.case.g
    families = {f.op: f for f in program.mappings}
    choice = {**space.case.choice, **dict(program.graph_selection)}
    distributed = remote(range(prod(n for _, n in space.mesh)))
    patches = defaultdict(dict)
    for group in cg.macros:
        if len(group.outputs) != 1 or not all(x in families for x in group.ops):
            continue
        op = g.op_by_name(group.ops[-1])
        if op.kind != "rowwise" or len(op.outputs) != 1 or not op.contract_axes:
            continue
        if op.outputs[0] not in op.roots or _sum_chain(op.roots[op.outputs[0]], op.contract_axes) is None:
            continue
        if any(g.op_by_name(x).kind != "elementwise" for x in group.ops[:-1]):
            continue
        fused = {families[x].kernel for x in group.ops if families[x].kernel.startswith("group:")}
        if any(f.kernel in fused and f.op not in group.ops for f in families.values()):
            continue
        if any(not is_spatial(d) for name in group.ops for d in families[name].splits):
            continue
        incoming = dict.fromkeys(_spatial(families[choice[t]]) for t in group.inputs if choice.get(t) in families)
        if not distributed and len(incoming) != 1:
            continue
        for digits in incoming:
            if not any(d.axis in op.contract_axes for d in digits):
                continue
            update = {name: replace(families[name], splits=coarsen.member_digits(g, digits, name))
                      for name in group.ops}
            # Preserve the original cohort for agreeing inputs. A different
            # layout must never overwrite a second proposal for the same group.
            if any(families[name] != f for name, f in update.items()):
                patches[None if len(incoming) == 1 else digits][group.name] = update
            if distributed and all(update[name].splits == digits for name in group.ops):
                alternate = dict(update)
                alternate[op.name] = replace(update[op.name], reduction="replicated")
                if alternate != update:
                    patches[digits, "replicated"][group.name] = alternate
    for cohort in patches.values():
        for groups in _subsets(cohort):
            edits = {op: f for k in groups for op, f in cohort[k].items()}
            yield replace(program, mappings=tuple(edits.get(f.op, f) for f in program.mappings))
