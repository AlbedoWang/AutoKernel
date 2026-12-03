"""Assemble a selected solution and reconcile its exported executions with the solver's rows."""
from __future__ import annotations

import math

from autokernel.mesh.frag import frag_from_json
from autokernel.mesh.ir import Illegal


SOLVER_REL_TOL = 1e-5             # replay vs the solver's continuous rows (Gurobi feasibility tolerance)
PROTOCOL_TASKS = ("barrier", "flag_reset")


def replay(program, problem, sol, mem_model):
    from autokernel.runtime.alloc import PEER_SPACES, _ceil, allocate
    from autokernel.search.mesh_problem import _stream_copies, _stream_fragment, evaluate
    from autokernel.search.prefetch import audit_prices
    from dataclasses import replace

    audit_prices(problem, set(sol["pick"].values()))

    def identity(frag):
        return replace(frag, key=frag.key[:5] if frag.kind == "xfer" else frag.key,
                       place=replace(frag.place, live=()),
                       buffers=tuple(replace(b, live=("run",)) for b in frag.buffers)).digest

    found, executed, records = set(), {}, {}

    def read(value):
        key = id(value)
        if key not in records:
            frag = frag_from_json(value)
            records[key] = identity(frag)
        return records[key]

    def visit(value):
        if isinstance(value, dict):
            if "digest" in value and "body" in value and "place" in value:
                # Export can extend a materialization's lifetime after selected view/keep paths are resolved.
                found.add(read(value))
            else:
                for child in value.values():
                    visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)
    for task in program.tasks:
        visit(task.args)
        record = task.args.get("frag")
        if record is not None:
            executed.setdefault(read(record), []).append(task)

    def check_placement(frag, seg, issue, stream, dst=None):
        tasks = executed.get(identity(frag), ())
        if dst is not None:
            tasks = [task for task in tasks if task.args.get("dst") == dst]
        if not tasks:
            raise Illegal(f"{frag.key}: selected fragment has no executable task")
        for task in tasks:
            if (task.seg, task.issue_seg, task.stream) != (seg, issue, stream):
                raise Illegal(f"{task.id}: execution at {(task.seg, task.issue_seg, task.stream)} differs from "
                              f"selected placement {(seg, issue, stream)}")
        return tasks

    for i in set(sol["pick"].values()):
        c = problem.cands[i]
        if c.frag is not None:
            check_placement(c.frag, c.seg, c.seg, "sm")
    prefetched = [problem.prefetch[key][0][j] for key, j in sol.get("prefetch", ())]
    for f in prefetched:
        check_placement(f, f.place.seg, f.place._first_issue, "comm")
    selected = set(sol["real"].values()) - {None}
    stream_copies = _stream_copies(problem, set(sol["pick"].values()), selected)
    for i in selected:
        x = problem.xfers[i]
        f = _stream_fragment(problem, i, stream_copies)
        if f is None:
            continue
        call = dict(f.body.args)
        if f.body.impl != "edge" and any(b.name == "dst" for b in f.buffers):
            stream = call["stream"]
            issue = x.place._first_issue if stream == "comm" else x.place.seg
            tasks = check_placement(f, x.place.seg, issue, stream)
            for member in call.get("members", ()):
                member_stream = dict(member.body.args)["stream"]
                member_issue = member.place._first_issue if member_stream == "comm" else member.place.seg
                for task in tasks:
                    dst = f"{task.args['dst']}:member:{member.outs[0].tensor}"
                    check_placement(member, member.place.seg, member_issue, member_stream, dst)
        elif (x.real.kind != "ident" or "views" in call) and identity(f) not in found:
            raise Illegal(f"{f.key}: assembled program lost its selected fragment")
        if i in stream_copies:
            copies = [t for t in executed.get(identity(f), ()) if t.args.get("peer_slot") == 0]
            if len(copies) != 1 or (copies[0].seg, copies[0].issue_seg, copies[0].stream) != (x.c_first, x.c_first, "sm"):
                raise Illegal(f"{f.key}: streaming source copy is missing from its landing segment")

    # The program executes nothing else: every task that runs a fragment runs a selected one (a fragment's identity
    # includes its frozen price, so the segment rows below are the program's own prices), and the tasks without one
    # are the runtime's protocol (barriers, flag resets).
    from autokernel.mesh.frag import Place

    def unplaced(frag):            # placement is checked above; an absorbed edge is placed with its kernel
        key = frag.key[:5] if frag.kind == "xfer" else frag.key
        if frag.body.impl == "edge":
            # ... and takes its consumers' phase there (search/export: a backward push edge is keyed "bwd")
            key = (key[0], *key[2:])
        return replace(frag, key=key, place=Place(0, (0,), ()),
                       buffers=tuple(replace(b, live=("run",)) for b in frag.buffers)).digest

    chosen = {unplaced(f) for f in prefetched}
    for i in set(sol["pick"].values()):
        c = problem.cands[i]
        for f in (c.frag, *getattr(c, "edges", ())):
            if f is not None:
                chosen.add(unplaced(f))
    for i in selected:
        f = _stream_fragment(problem, i, stream_copies)
        if f is not None:
            chosen.add(unplaced(f))
            chosen.update(unplaced(m) for m in dict(f.body.args).get("members", ()))
    for task in program.tasks:
        record = task.args.get("frag")
        if record is not None and unplaced(frag_from_json(record)) not in chosen:
            raise Illegal(f"{task.id}: executes a fragment the solver did not select")
    if all(problem.cands[i].frag is not None for i in set(sol["pick"].values())):
        for task in program.tasks:
            if "frag" not in task.args and task.kind not in PROTOCOL_TASKS:
                raise Illegal(f"{task.id}: {task.kind} task has no selected fragment (unmodeled work)")

    nseg = len(program.segments)
    if nseg != len(problem.seq) or any(len(sol[field]) != nseg for field in ("comp", "comm", "mem", "t")):
        raise Illegal("assembled segments differ from the solver's segment ledger")
    total, detail = evaluate(problem, sol["pick"], sol["res"], sol["real"], sol["keep"], sol["recompute"],
                             mem_model=mem_model, return_detail=True, strict=True, prefetch=sol.get("prefetch", ()))
    # the solver's continuous segment rows are exact only to its feasibility tolerance (seen: 2.3e-6 relative on a
    # 330 MB memory row after binaries are rounded); a missing or extra row is orders of magnitude larger
    fields = (("comp", 1e-10), ("comm", 1e-10), ("mem", 1.0)) + ((("hbm", 1e-10),) if "hbm" in sol else ())
    for field, absolute in fields:
        for seg, (actual, expected) in enumerate(zip(detail[field], sol[field])):
            if not math.isclose(actual, expected, rel_tol=SOLVER_REL_TOL, abs_tol=absolute):
                raise Illegal(f"segment {seg}: assembled {field} {actual} differs from solver {expected}")
    if not math.isclose(total, sol["obj"], rel_tol=SOLVER_REL_TOL, abs_tol=1e-9):
        raise Illegal(f"assembled time {total} differs from solver objective {sol['obj']}")
    times = [detail["comp"], detail["comm"]]
    if "hbm" in detail:
        times.append(detail["hbm"])
    for seg, actual in enumerate(map(max, *times)):
        if not math.isclose(actual, sol["t"][seg], rel_tol=1e-6, abs_tol=1e-9):
            raise Illegal(f"segment {seg}: assembled time {actual} differs from solver {sol['t'][seg]}")
    changes = [0] * (nseg + 1)
    for b in program.buffers:
        if b.alias:
            continue
        first, last = (0, nseg - 1) if b.space in PEER_SPACES else b.live
        if not 0 <= first <= last < nseg:
            raise Illegal(f"{b.id}: buffer lifetime falls outside the assembled segments")
        size = _ceil(b.nbytes)
        changes[first] += size
        changes[last + 1] -= size
    actual = 0
    for seg, bound in enumerate(sol["mem"]):
        actual += changes[seg]
        if actual > bound + 1:
            raise Illegal(f"segment {seg}: assembled buffers {actual} exceed solver memory {bound}")
    # The solver's rows bound the live bytes of every segment (checked above, exactly). The arena of the static
    # allocator can exceed that peak by fragmentation (placement by live range is NP-hard; the peak is only its lower
    # bound), so the arena is checked against the memory the plan may use, and its fragmentation is reported.
    _, arenas, _ = allocate(program.buffers, nseg)
    arena = sum(arenas.values())
    if arena > problem.mem_cap + 1:
        raise Illegal(f"assembled arena {arena} exceeds the memory cap {problem.mem_cap}")
    detail["arena"] = arena
    detail["fragmentation"] = arena / max(max(sol["mem"], default=0), 1.0)
    return detail
