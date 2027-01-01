"""Coarsening of a case's op graph into MacroOps (the full-layer plan, M1): every contracting op (kind einsum /
attention, signature.CONTRACTING) is a MacroOp of its own; non-contracting ops are merged along edges (t, p, c) --
class t, its producer p, a reader c -- by graph rules only (no op names, axis names, shapes):
  (a) G' boundary safety: on every edge inside the group, t has exactly one producer, is not a resident-parameter class
      (g.extraction.residents), a case input or a case output, and p and c are computed under exactly the same G'
      (both required under price.optional_ops, or both in the same G' branch: `_branches` enumerates every G') and in
      the same phase (a training step's backward starts after its forward: lower.py's barrier);
  (b) no external side leak: a class a member makes and a member reads is read by no op outside the group (a class
      no member reads, an exit, may fan out);
  (c) axis compatibility: every member's splittable non-inner iteration axes (space.splittable) less the group's
      forbidden axes are one set A, so one OpMapping over A copied to each member passes ir.check_family (an op whose
      axes differ -- a slice / concat / reshape renaming or dropping axes -- stays out);
  (d) DAG convexity: no path member -> op outside -> ... -> member in the op graph (every producer -> every reader);
  (e) rowwise safety: the reduction axes (contract_axes) of a reducing non-contracting member are the group's
      forbidden_spatial_axes, so a group never writes partials or Merge tasks (S1 refuses a kernel with a Merge, the
      D5 problem).  A single-op MacroOp forbids nothing (its kernel is its own; partials fold as the program says).
Edges are tried in case order of (reader, producer, class), in passes until none merges; a merge is kept when the
merged group passes (a)-(e).

unpack(cg, macro_prog): a macro program (OpMapping.op = a MacroOp's name) to an op program -- a single-op MacroOp's OpMapping
passed through with kernel "own"; a multi-op MacroOp's digits handed to each member, filtered to its iteration axes,
routes only on the member's external inputs, merge as the macro's, kernel "group:<macro>" -- for lower.py and S1
unchanged.  macro_program(cg, prog) maps an op program to a macro program when it is representable (raises
NotRepresentable naming the rule otherwise).  macro_compute_price: a macro family's per-device compute, net of S1's
fusion saving (compiler/cost.py ScheduledGraph.durations / fused: per joined task a launch, per member read of a piece the kernel
wrote and per member write read only inside the kernel its bytes / hbm.peak).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

from autokernel.mesh.ir import Mesh
from autokernel.compiler.ir.geometry import covers, intersect, project
from autokernel.compiler.cost import nbytes
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.block import AxisSplit, OpMapping, BlockProgram, instantiate
from autokernel.compiler.search.price import optional_ops
from autokernel.compiler.search.space import splittable

MAX_GPRIME = 1 << 20            # the G' enumeration of `_branches` refuses more


@dataclass(frozen=True)
class MacroOp:
    name: str
    ops: tuple                      # members, case order
    is_contracting: bool
    inputs: tuple                   # external input classes: read by a member, made by none
    outputs: tuple                  # exit classes: made by a member, read by an op outside or a case output
    internal_edges: tuple           # (class, producer, reader), both members
    forbidden_spatial_axes: tuple
    rep_op: str                     # the member whose iteration axes name the macro family's digits
    axes: tuple = ()                # the macro's splittable axes: A (multi-op) or space.splittable(rep_op)


@dataclass
class CoarseGraph:
    case: Region
    macros: tuple
    op_to_macro: dict
    macro_by_name: dict
    required: frozenset             # names of the MacroOps every G' computes


class NotRepresentable(ValueError):
    pass


def _branches(case):
    """op -> frozenset of the G' computing it, a G' being one distinct set of computed ops: every class the case outputs
    need takes one of its options -- its producer ops, and its resident parameter when it has one -- (lower.computed's
    semantics, enumerated depth first over the needed classes only, so choices of classes no G' needs are not
    multiplied out)"""
    g = case.g
    res = {c: w for c, w in g.extraction.residents.items() if w in case.params}
    start = set(case.inputs) | set(case.params)
    sets = set()

    def walk(need, chosen, ops):
        while need and (need[-1] in chosen or need[-1] in start):
            need = need[:-1]
        if not need:
            sets.add(frozenset(ops))
            if len(sets) > MAX_GPRIME:
                raise ValueError(f"{case.name}: more than {MAX_GPRIME} G' to enumerate")
            return
        t, rest = need[-1], need[:-1]
        for o in list(case.alternatives.get(t, ())) + ([res[t]] if t in res else []):
            if o in case.ops:
                walk(rest + tuple(g.op_by_name(o).inputs), {**chosen, t: o}, ops | {o})
            else:
                walk(rest, {**chosen, t: o}, ops)
    walk(tuple(case.outputs), {}, frozenset())
    out = defaultdict(set)
    for k, ops in enumerate(sorted(sets, key=sorted)):
        for op in ops:
            out[op].add(k)
    return {op: frozenset(out.get(op, ())) for op in case.ops}


def coarsen(case: Region) -> CoarseGraph:
    return _coarsen(case, None)


def _reduction_partitions(cg):
    """Keep the original graph. Also try a cut when successive reductions exhaust the remaining split axes."""
    yield cg
    g = cg.case.g
    parts = {}
    for m in cg.macros:
        if m.axes or len(m.forbidden_spatial_axes) < 2:
            continue
        remaining = set(splittable(g, g.op_by_name(m.rep_op)))
        for i, name in enumerate(m.ops):
            before = remaining.copy()
            remaining.difference_update(g.op_by_name(name).contract_axes)
            if before and not remaining:
                if any(g.op_by_name(n).contract_axes for n in m.ops[:i]):
                    parts.update((n, (m.name, j < i)) for j, n in enumerate(m.ops))
                break
    if parts:
        yield _coarsen(cg.case, parts)


def _coarsen(case, parts):
    g = case.g
    ops = list(case.ops)
    pos = {op: i for i, op in enumerate(ops)}
    kind = {op: g.op_by_name(op).kind for op in ops}
    readers = defaultdict(list)
    for op in ops:
        for t in dict.fromkeys(g.op_by_name(op).inputs):
            readers[t].append(op)
    made = {op: [case.class_of[t] for t in g.op_by_name(op).outputs] for op in ops}
    producers = {t: tuple(ns) for t, ns in case.alternatives.items()}
    succ = {op: {c for t in made[op] for c in readers[t]} for op in ops}
    residents = set(g.extraction.residents)
    branch = _branches(case)
    S = {op: frozenset(splittable(g, g.op_by_name(op))) for op in ops}
    reducing = {op: frozenset(g.op_by_name(op).contract_axes) for op in ops if kind[op] not in CONTRACTING}

    def forbidden(M):
        return frozenset().union(*(reducing[op] for op in M))

    def edge_ok(t, p, c):
        return (len(producers.get(t, ())) == 1 and t not in residents and t not in case.inputs
                and t not in case.outputs and branch[p] == branch[c]
                and g.op_by_name(p).phase == g.op_by_name(c).phase)

    def valid(M):
        inner = {t for op in M for t in made[op] if any(c in M for c in readers[t])}
        for t in inner:                                                     # (a), (b)
            p, = producers[t] if len(producers.get(t, ())) == 1 else (None,)
            if p is None or not all(edge_ok(t, p, c) for c in readers[t] if c in M):
                return False
            if any(c not in M for c in readers[t]):
                return False
        F = forbidden(M)                                                    # (c), (e)
        if len({S[op] - F for op in M}) != 1:
            return False
        seen, todo = set(), [x for op in M for x in succ[op] if x not in M]  # (d)
        while todo:
            x = todo.pop()
            if x in M:
                return False
            if x not in seen:
                seen.add(x)
                todo.extend(succ[x])
        return True

    group = {op: frozenset((op,)) for op in ops}
    edges = sorted(((t, p, c) for t, ps in producers.items() if len(ps) == 1 for p in ps for c in readers[t]
                    if kind[p] not in CONTRACTING and kind[c] not in CONTRACTING),
                   key=lambda e: (pos[e[2]], pos[e[1]], e[0]))
    grew = True
    while grew:                                     # passes until none merges: a merge can make an earlier edge valid
        grew = False
        for t, p, c in edges:
            if parts and parts.get(p) != parts.get(c):
                continue
            if group[p] is group[c] or not edge_ok(t, p, c):
                continue
            M = group[p] | group[c]
            if valid(M):
                for op in M:
                    group[op] = M
                grew = True
    macros, seen = [], set()
    for op in ops:
        M = group[op]
        if M in seen:
            continue
        seen.add(M)
        members = tuple(sorted(M, key=pos.get))
        mset = set(members)
        ins = tuple(dict.fromkeys(t for x in members for t in g.op_by_name(x).inputs
                                  if not any(t in made[y] for y in members)))
        outs = tuple(t for x in members for t in made[x]
                     if any(c not in mset for c in readers[t]) or t in case.outputs)
        internal = tuple((t, x, c) for x in members for t in made[x] for c in readers[t] if c in mset)
        F = tuple(sorted(forbidden(members))) if len(members) > 1 else ()
        rep = members[0]
        name = rep if len(members) == 1 else f"grp:{rep}"
        axes = tuple(a for a in g.op_by_name(rep).iter_axes if a in S[rep] and a not in F)
        macros.append(MacroOp(name, members, kind[rep] in CONTRACTING, ins, outs, internal, F, rep, axes))
    required = set(ops) - optional_ops(case)
    return CoarseGraph(case, tuple(macros), {x: m.name for m in macros for x in m.ops},
                       {m.name: m for m in macros},
                       frozenset(m.name for m in macros if all(x in required for x in m.ops)))


# ----------------------------------------------------------------------------------------------- macro <-> op program
def member_digits(g, digits, op):
    """`digits` filtered to op's iteration axes, shift indices remapped; ValueError when a kept time digit is shifted
    by a dropped one"""
    axes = set(g.op_by_name(op).iter_axes)
    keep = [i for i, d in enumerate(digits) if d.axis in axes]
    new = {i: k for k, i in enumerate(keep)}
    out = []
    for i in keep:
        d = digits[i]
        if any(j not in new for j in d.shift):
            raise ValueError(f"{op}: digit {d} is shifted by digits off its axes")
        out.append(AxisSplit(d.axis, d.n, d.role, tuple(new[j] for j in d.shift), d.zigzag))
    return tuple(out)


def member_family(cg, macro, fam):
    """op -> the member OpMapping of macro family `fam` (unpack's rule)"""
    g = cg.case.g
    if len(macro.ops) == 1:
        return {macro.ops[0]: replace(fam, op=macro.ops[0], kernel="own")}
    out = {}
    for op in macro.ops:
        ins = set(g.op_by_name(op).inputs) & set(macro.inputs)
        out[op] = OpMapping(op, member_digits(g, fam.splits, op), fam.reduction, f"group:{macro.name}",
                         tuple((t, r) for t, r in fam.routing if t in ins))
    return out


def unpack(cg, macro_prog):
    fams = []
    for f in macro_prog.mappings:
        fams += member_family(cg, cg.macro_by_name[f.op], f).values()
    pos = {op: i for i, op in enumerate(cg.case.ops)}
    fams.sort(key=lambda f: pos[f.op])
    fences = tuple(cg.macro_by_name[x].ops[0] for x in macro_prog.fences)
    return BlockProgram(tuple(fams), macro_prog.parameter_placement, macro_prog.graph_selection, fences)


def macro_program(cg, prog):
    """the macro program of op program `prog` (its kernels ignored: unpack assigns them); NotRepresentable naming the
    rule when some MacroOp's members cannot share one macro family"""
    fam = {f.op: f for f in prog.mappings}
    out = []
    for m in cg.macros:
        got = [op for op in m.ops if op in fam]
        if not got:
            continue
        if len(got) != len(m.ops):
            raise NotRepresentable(f"(a) {m.name}: G' computes {got} of its members {list(m.ops)}")
        rep = fam[m.rep_op]
        if len(m.ops) == 1:
            out.append(replace(rep, op=m.name, kernel="own"))
            continue
        bad = [d for d in rep.splits if d.axis in m.forbidden_spatial_axes]
        if bad:
            raise NotRepresentable(f"(e) {m.name}: {m.rep_op} splits the forbidden axes {bad}")
        routes = {}
        for op in m.ops:
            for t, r in fam[op].routing:
                if t not in m.inputs:
                    raise NotRepresentable(f"(b) {m.name}: {op} routes the internal class {t} ({r})")
                if routes.setdefault(t, r) != r:
                    raise NotRepresentable(f"routes {m.name}: {t} routed {routes[t]} and {r} by different members")
        mf = OpMapping(m.name, rep.splits, rep.reduction, "own", tuple(sorted(routes.items())))
        for op, f in member_family(cg, m, mf).items():
            have = fam[op]
            if (have.splits, have.reduction, dict(have.routing)) != (f.splits, f.reduction, dict(f.routing)):
                raise NotRepresentable(f"(c) {m.name}: {op}'s family {have.splits} {have.reduction} {have.routing} is not "
                                       f"the macro family's {f.splits} {f.reduction} {f.routing} ({m.rep_op}'s)")
        out.append(mf)
    fences = tuple(dict.fromkeys(cg.op_to_macro[op] for op in prog.fences))
    for x in fences:
        if cg.macro_by_name[x].ops[0] not in prog.fences:
            raise NotRepresentable(f"fence {x}: the program fences {[op for op in prog.fences]}, not its first member")
    return BlockProgram(tuple(out), prog.parameter_placement, prog.graph_selection, fences)


# ----------------------------------------------------------------------------------------------- pricing
def macro_compute_price(cg, macro, fam, blocks, mesh):
    """(per device: the macro family's compute net of the fusion saving, per device: the saving), S1's formula
    (compiler/cost.py ScheduledGraph.durations, ScheduledGraph.fused) on the macro's own tasks: per (device, slot) launch of k > 1 joined
    tasks (k - 1) launches, plus per member read of an internal class the bytes when every piece it reads there is the
    same launch's, plus per member write of an internal class the bytes when every task reading it is the same launch
    (rule (b): only members read it), over hbm.peak"""
    g, M = cg.case.g, Mesh(tuple(tuple(d) for d in mesh))
    fams = member_family(cg, macro, fam)
    slots = {op: instantiate(g, M, f) for op, f in fams.items()}
    net, saving = [0.0] * M.world, [0.0] * M.world
    hbm = blocks.m.memories["hbm"].peak
    internal = {t for t, _, _ in macro.internal_edges}
    maker = {t: p for t, p, _ in macro.internal_edges}
    for d in range(M.world):
        for op in macro.ops:
            net[d] += sum(blocks.compute(op, per[d][1]) for _, per in slots[op] if per[d][1] is not None)
        if len(macro.ops) == 1:
            continue
        nslots = len(slots[macro.ops[0]])
        for k in range(nslots):
            tasks = [op for op in macro.ops if slots[op][k][1][d][1] is not None]
            fused = 0
            for op in tasks:
                o, reg = g.op_by_name(op), slots[op][k][1][d][1]
                for t in dict.fromkeys(o.inputs):
                    if t not in internal:
                        continue
                    need = project(g, o, reg, t)
                    p = maker[t]
                    po = g.op_by_name(p)
                    out = next(x for x in po.outputs if cg.case.class_of[x] == t)
                    pieces = [(j, project(g, po, per[d][1], out)) for j, (_, per) in enumerate(slots[p])
                              if per[d][1] is not None]
                    hit = [(j, b) for j, b in pieces if intersect(g, b, need) is not None]
                    if {j for j, _ in hit} == {k} and covers(g, [b for _, b in hit], need):
                        fused += nbytes(g, t, need)
                for out in o.outputs:
                    t = cg.case.class_of[out]
                    if t not in internal:
                        continue
                    box = project(g, o, reg, out)
                    rd = [(c, j) for c in macro.ops if t in g.op_by_name(c).inputs
                          for j, (_, per) in enumerate(slots[c]) if per[d][1] is not None
                          and intersect(g, project(g, g.op_by_name(c), per[d][1], t), box) is not None]
                    if rd and all(j == k for _, j in rd):
                        fused += nbytes(g, out, box)
            if len(tasks) > 1:
                s = (len(tasks) - 1) * blocks.launch + fused / hbm
                saving[d] += s
                net[d] -= s
    return tuple(net), tuple(saving)
