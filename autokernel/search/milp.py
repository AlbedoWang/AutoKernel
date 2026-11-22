"""Gurobi MILP for search.mesh_problem.Problem.  Units: microseconds and gigabytes."""
from __future__ import annotations

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import alloc_bytes
from autokernel.mesh.egraph import optional_ops, optional_residents
from autokernel.mesh.ledger import (live_segments, op_scratch, optimizer_reserve, resident_allocation_bytes,
                                    serial_scratch, workspace_groups)
from autokernel.mesh.schedule import BLOCKING_KINDS, MEM_MODEL, _checked_statistics, checked_tensors
from autokernel.price.frag import _cost, _priced
from autokernel.runtime.alloc import _ceil
from autokernel.search.mesh_problem import (
    _serial_peer_allocations, _stream_copy_time, _stream_groups, _view_uses, async_segments, input_storage_conflicts,
    serial_input_conflicts, wait_conflicts,
)

US, GB = 1e6, 1e-9


def solve(p, time_limit=120.0, verbose=False, gap=1e-4, mem_model=MEM_MODEL, pool=0, hint=None):
    from dataclasses import replace
    for c in p.cands:
        c.frag = _priced(c.frag, c.time, c.link)
    p.xfers = [replace(xf, frag=_priced(xf.frag, xf.time)) for xf in p.xfers]
    g = p.g
    S_ = len(p.seq)
    m = gp.Model("autokernel")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = gap
    if pool:
        m.Params.PoolSearchMode = 2
        m.Params.PoolSolutions = pool
    x = [m.addVar(vtype=GRB.BINARY, name=f"x[{i}]") for i in range(len(p.cands))]
    z = {(w, j): m.addVar(vtype=GRB.BINARY, name=f"z[{w},{j}]") for w, lays in p.resident.items() for j in range(len(lays))}
    need = {k: m.addVar(vtype=GRB.BINARY, name=f"need[{k[0]},{k[1]},{k[2]}]") for k in p.needs}
    y = [m.addVar(vtype=GRB.BINARY, name=f"y[{i}]") for i in range(len(p.xfers))]
    # keep: only where the forward transfer actually moves data (an identity "transfer" has nothing to keep;
    # the tensor itself is kept through ext)
    moving = {(xf.tensor, xf.phase, str(xf.dst)) for xf in p.xfers if xf.real.kind != "ident"}
    aliases = getattr(g, "recompute_aliases", {})
    keep = {}
    for (t, ph, d) in p.needs:
        if "|" in d:
            continue
        source = aliases.get(t, t)
        if ph == "bwd" and (source, "fwd", d) in p.needs and (source, "fwd", d) in moving:
            keep[(t, d)] = m.addVar(vtype=GRB.BINARY, name=f"keep[{t},{d}]")
    ts = [m.addVar(lb=0.0, name=f"t[{s}]") for s in range(S_)]
    comp = [gp.LinExpr() for _ in range(S_)]
    comm = [gp.LinExpr() for _ in range(S_)]
    input_bytes = sum(_ceil(alloc_bytes(g, lay)) for lay in p.fixed_inputs.values())
    mem = [gp.LinExpr(input_bytes * GB) for _ in range(S_)]
    # --- clusters
    optional = optional_ops(g)
    use = {op: m.addVar(vtype=GRB.BINARY, name=f"use[{op}]") for op in optional}
    for op, idx in p.by_op.items():
        m.addConstr(gp.quicksum(x[i] for i in idx) == (use[op] if op in use else 1), name=f"cover[{op}]")
    for op in use:
        if not p.by_op.get(op):            # an alternative nothing can execute is not available
            m.addConstr(use[op] == 0, name=f"cover[{op}]")
    extraction = getattr(g, "extraction", None)
    mat = {w: m.addVar(vtype=GRB.BINARY, name=f"mat[{w}]") for w in sorted(optional_residents(g))}
    derived = set(extraction.residents.values()) if extraction is not None else set()
    primary_reads = {w: [] for w in mat if w not in derived}
    reuse = {}
    if extraction is not None:
        reuse = {a: m.addVar(vtype=GRB.BINARY, name=f"reuse[{a}]") for a, c in aliases.items()
                 if a in extraction.sources and c in extraction.sources}
        classes = set(extraction.leaves) | set(extraction.required) | set(extraction.residents)
        classes.update(c for cs in extraction.outputs.values() for c in cs)
        classes.update(c for cs in extraction.inputs.values() for c in cs)
        available = {}
        for c in sorted(classes):
            available[c] = gp.quicksum(use[op] for op, outputs in extraction.outputs.items() if c in outputs)
            if c in extraction.leaves:
                available[c] += 1
            if c in extraction.residents:
                available[c] += mat[extraction.residents[c]]
            if c in reuse:
                available[c] += reuse[c]
            m.addConstr(available[c] <= 1, name=f"avail[{c}]")
            if c in extraction.required:
                m.addConstr(available[c] == 1, name=f"required[{c}]")
        for alias, selected in reuse.items():
            m.addConstr(selected <= available[aliases[alias]], name=f"reuse_source[{alias}]")
        for alias, parent in extraction._reuse_parents(aliases).items():
            m.addConstr(reuse[alias] <= reuse[parent], name=f"reuse_view[{alias}]")
        for op, inputs in extraction.inputs.items():
            for c in inputs:
                m.addConstr(use[op] <= available[c], name=f"input[{op},{c}]")
        # a derived resident exists only for a selected reader (otherwise it is memory and setup with no use)
        mandatory = {t for op in g.ops if op.name not in use for t in op.inputs} | set(extraction.required)
        for c, w in extraction.residents.items():
            if c in mandatory or w not in mat:
                continue
            readers = [use[op] for op, inputs in extraction.inputs.items() if c in inputs and op in use]
            m.addConstr(mat[w] <= gp.quicksum(readers), name=f"resident_read[{c}]")
    for i, c in enumerate(p.cands):
        compute, link = _cost(c)
        comp[c.seg] += compute * US * x[i]
        if link:
            comm[c.seg] += link * US * x[i]
        if getattr(c, "mem", 0) and (c.frag is None or c.frag.steps is None):
            mem[c.seg] += c.mem * GB * x[i]                  # a serial op's staging buffers
        for s, b in op_scratch(c.frag, S_).items():          # a library leaf's declared work / merge scratch
            mem[s] += b * GB * x[i]
    scratch = [(i, serial_scratch(c.frag)) for i, c in enumerate(p.cands) if c.frag is not None and c.frag.steps is not None]
    for space in ("local", "symm", "flags"):
        if any(b[space] for _, b in scratch):
            # Take the max in bytes: a few flag words expressed in GB fall below solver feasibility tolerance.
            size = m.addVar(lb=0.0, name=f"serial_scratch[{space}]")
            selected = []
            for i, b in scratch:
                if b[space]:
                    value = m.addVar(lb=0.0, ub=b[space])
                    m.addConstr(value == b[space] * x[i])
                    selected.append(value)
            m.addGenConstrMax(size, selected)
            for s in range(S_):
                mem[s] += size * GB
    for cs, xs in serial_input_conflicts(p):
        m.addConstr(gp.quicksum(x[i] for i in cs) + gp.quicksum(y[i] for i in xs) <= len(cs) + len(xs) - 1,
                    name=f"serial_inputs[{cs},{xs}]")
    for ci, guards in input_storage_conflicts(p, keep):
        m.addConstr(x[ci] + gp.quicksum(y[k] if isinstance(k, int) else keep[k] for k in guards) <= len(guards),
                    name=f"input_storage[{ci},{guards}]")
    persist = gp.LinExpr()        # bytes a layer holds for the whole step (periodic stacks: every layer at once)
    for i, c in enumerate(p.cands):
        reserved = optimizer_reserve(c.frag, mem_model) * GB
        if reserved:
            for s in range(S_):
                mem[s] -= reserved * x[i]
            persist -= reserved * x[i]
    workspaces = [(f, x[i]) for i, c in enumerate(p.cands) for f in (c.frag, *c.edges)]
    workspaces.extend((xf.frag, y[i]) for i, xf in enumerate(p.xfers))
    for j, (buf, users) in enumerate(workspace_groups(f for f, _ in workspaces)):
        selected = workspaces[users[0]][1]
        if len(users) > 1:
            selected = m.addVar(vtype=GRB.BINARY, name=f"workspace[{j}]")
            m.addGenConstrOr(selected, [workspaces[i][1] for i in users])
        b = _ceil(buf.bytes) * GB
        for s in range(S_):
            mem[s] += b * selected
        persist += b * selected
    for i, c in enumerate(p.cands):
        for edge in c.edges:
            if edge.steps.source != "scatter":
                continue
            b = sum(_ceil(b.bytes) for b in edge.buffers if b.space != "local" and not b.name.startswith("context:")) * GB
            for s in range(S_):
                mem[s] += b * x[i]
            persist += b * x[i]
    # --- residents
    for w, lays in p.resident.items():
        m.addConstr(gp.quicksum(z[w, j] for j in range(len(lays))) == mat.get(w, 1))
        for j, lay in enumerate(lays):
            b = resident_allocation_bytes(g, lay, mem_model) * GB
            for s in range(S_):
                mem[s] += b * z[w, j]
            persist += b * z[w, j]
        # the optimizer op's candidate must match the resident layout
        on = f"opt_{w}"
        if on in p.by_op:
            # (several kernels per layout -- library and generated -- choose among themselves)
            per = {}
            for i in p.by_op[on]:
                c = p.cands[i]
                j = next(jj for jj, lay in enumerate(lays) if str(lay) == str(c.ins[w]))
                per.setdefault(j, []).append(i)
            for j, ii in per.items():
                m.addConstr(gp.quicksum(x[i] for i in ii) == z[w, j])
    # --- needs
    for k, d in p.needs.items():
        for ci in d["consumers"]:
            m.addConstr(need[k] >= x[ci])
        if d.get("forced"):
            m.addConstr(need[k] == 1)                                             # required graph-output layout
        else:
            m.addConstr(need[k] <= gp.quicksum(x[ci] for ci in d["consumers"]))  # need = OR of its consumers
    # --- a tensor is streamed with one chunk count per phase (its consumers share the copies)
    groups = {}
    for (t, ph, d) in p.needs:
        if "|stream" in d or "|slib" in d:
            groups.setdefault((t, ph), []).append((t, ph, d))
    for ks in groups.values():
        if len(ks) > 1:
            m.addConstr(gp.quicksum(need[k] for k in ks) <= 1)
    # --- transfers: exactly one way to satisfy an active need
    by_need = {}
    for i, xf in enumerate(p.xfers):
        by_need.setdefault(xf.need_key(), []).append(i)
    for k in p.needs:
        terms = gp.quicksum(y[i] for i in by_need.get(k, []))
        if k[1] == "bwd" and (k[0], k[2]) in keep:
            terms = terms + keep[(k[0], k[2])]
        m.addConstr(terms == need[k], name=f"satisfy[{k}]")
    # --- landing: the chosen transfer of a need lands by its earliest *chosen* consumer (search/mesh_problem.py builds
    # the transfers once per distinct consumer segment; without this a candidate consumer anchored early -- a fused
    # window -- would make every consumer's transfer land that early)
    for k, d in p.needs.items():
        ii = by_need.get(k, [])
        segs = sorted(set(d["segs"]))
        if len(segs) < 2 or not ii:
            continue
        kv = keep.get((k[0], k[2])) if k[1] == "bwd" else None
        for s in segs[:-1]:
            cover = gp.quicksum(y[i] for i in ii if p.xfers[i].c_first <= s) + (kv if kv is not None else 0)
            for ci, sc in zip(d["consumers"], d["segs"]):
                if sc == s:
                    m.addConstr(cover >= x[ci], name=f"land[{k},{s},{ci}]")
    for (t, d), kv in keep.items():
        if t in reuse:
            m.addConstr(kv <= reuse[t])
        # keeping is only meaningful when the forward transfer actually moved data
        forward = [i for i in by_need.get((aliases.get(t, t), "fwd", d), []) if p.xfers[i].real.kind != "ident"]
        m.addConstr(kv <= gp.quicksum(y[i] for i in forward))
        nd = p.needs[(t, "bwd", d)]
        consumers = [(x[i], p.cands[i].seg) for i in nd["consumers"]]
        if nd.get("forced"):
            consumers.append((1, min(nd["segs"])))
        for selected, seg in consumers:
            m.addConstr(kv + selected <= 1 + gp.quicksum(y[i] for i in forward if p.xfers[i].c_first <= seg))
    # Selected free views and keeps extend a physical materialization, not its original producer's allocation.
    # Reuse each Boolean conjunction/disjunction across segments that have the same set of readers.
    booleans = {}

    def combine(kind, values):
        unique = {id(v): v for v in values}
        if not unique:
            return 0
        if len(unique) == 1:
            return next(iter(unique.values()))
        key = (kind, tuple(sorted(unique)))
        if key not in booleans:
            v = m.addVar(vtype=GRB.BINARY)
            (m.addGenConstrAnd if kind == "and" else m.addGenConstrOr)(v, list(unique.values()))
            booleans[key] = v
        return booleans[key]

    for group, aliased in _stream_groups(p):
        prior = [x[i] for i in aliased]
        for i in group:
            if prior:
                occupied = combine("or", prior)
                xf = p.xfers[i]
                comp[xf.c_first] += _stream_copy_time(p, xf) * US * combine("and", [y[i], occupied])
                prior = [occupied]
            prior.append(y[i])

    uses = _view_uses(p, keep)
    reads = {}
    retained = {}
    for i, xf in enumerate(p.xfers):
        if xf.via_need and xf.real.kind == "ident":
            continue
        spans = [(y[i], xf.c_last)]
        for guards, first, last in uses[xf.need_key()]:
            values = [y[i], *(y[k] if isinstance(k, int) else keep[k] for k in guards)]
            if xf.c_first > first:
                m.addConstr(gp.quicksum(values) <= len(values) - 1)
                continue
            spans.append((combine("and", values), max(xf.c_last, last)))
        retained[i] = spans
        source_spans = spans if xf.real.kind == "ident" else [(y[i], xf._source_read_end)]
        for j, source in enumerate(xf.sources):
            if xf.via_need and j == 0:
                continue
            if g.producer(source.tensor) is not None:
                reads.setdefault((source, xf.source_segment(j)), []).extend(source_spans)

    peer_reads = {}
    for owner, ci, guards in _serial_peer_allocations(p, range(len(p.cands)), by_need, keep):
        use_owner = combine("and", [x[ci], *(y[k] if isinstance(k, int) else keep[k] for k in guards)])
        peer_reads.setdefault(owner, []).append(use_owner)
    peer_allocations = {owner: combine("or", users) for owner, users in peer_reads.items()}

    def charge_retention(size, live, spans, landing, phase, promotion):
        nonlocal persist
        first = 0 if promotion is not None else landing
        last = S_ - 1 if promotion is not None else max(end for _, end in spans)
        for s in range(first, last + 1):
            if s in live:
                continue
            readers = [v for v, end in spans if landing <= s <= end]
            if promotion is not None:
                readers.append(promotion)
            mem[s] += size * combine("or", readers)
        held = [v for v, end in spans if phase == "fwd" and end >= p.nfwd]
        if promotion is not None:
            held.append(promotion)
        persist += size * combine("or", held)

    # --- transfer source availability (channelling) and costs
    for i, xf in enumerate(p.xfers):
        if xf.tensor in reuse and not xf.via_need and xf.src.tensor in extraction.sources[aliases[xf.tensor]]:
            m.addConstr(y[i] <= reuse[xf.tensor])
        for j, source in enumerate(xf.sources):
            t = source.tensor
            if xf.via_need and j == 0:
                m.addConstr(y[i] <= need[(t, xf.phase, str(source))])
            elif t in g.params:
                ri = next(jj for jj, lay in enumerate(p.resident[t]) if str(lay) == str(source))
                m.addConstr(y[i] <= z[t, ri])
                if t in primary_reads:
                    primary_reads[t].append(y[i])
            elif g.producer(t) is not None:
                prod = g.producer(t).name
                m.addConstr(y[i] <= gp.quicksum(x[ci] for ci in p.by_op.get(prod, ())
                                              if t in p.cands[ci].outs and p.cands[ci].outs[t] == source
                                              and p.cands[ci].seg == xf.source_segment(j)))
            elif p.fixed_inputs.get(t) != source:
                m.addConstr(y[i] == 0)
        if xf.real.kind == "ident":
            for b in xf.frag.buffers if xf.frag is not None else ():
                if b.name.startswith("context:"):
                    continue
                size = _ceil(b.bytes) * GB
                for s in live_segments(b, xf.frag.place, S_):
                    mem[s] += size * y[i]
                if b.live == ("run",):
                    persist += size * y[i]
            continue
        if xf.real.kind.startswith("fused"):
            # absorbed into a kernel / chunked library program: its time is in the candidate; its staging buffer is in
            # the peer-accessed space, held for the whole step (runtime/alloc.PEER_SPACES: never reused)
            b = (sum(_ceil(b.bytes) for b in xf.frag.buffers if not b.name.startswith("context:"))
                 if xf.frag is not None else _ceil(max(xf.bytes_dst, alloc_bytes(g, xf.src)))) * GB
            for s in range(S_):
                mem[s] += b * y[i]
            persist += b * y[i]
            continue
        b = _ceil(xf.bytes_dst) * GB
        promotion = peer_allocations.get(i)
        duration, _ = _cost(xf)
        if xf.real.kind in BLOCKING_KINDS:
            comp[xf.place.seg] += duration * US * y[i]
        else:
            issue, _ = async_segments(p, xf)           # (periodic layer problems wrap weight prefetches)
            n = len(issue)
            gamma_at = getattr(p, "gamma_at", None)          # optional: per (victim class, interferer) contention
            for s in issue:
                comm[s] += duration * p.scale * US / n * y[i]
                comp[s] += ((gamma_at(s, xf) if gamma_at else p.gamma) - 1) * duration * US / n * y[i]
        if xf.frag is not None:
            for buf in xf.frag.buffers:
                if buf.name.startswith("context:"):
                    continue
                size = _ceil(buf.bytes) * GB
                live = live_segments(buf, xf.frag.place, S_)
                for s in live:
                    mem[s] += size * y[i]
                if buf.live == ("xfer",) and buf.space == "local":
                    charge_retention(size, live, retained[i], xf.c_first, xf.phase, promotion if buf.name == "dst" else None)
                if buf.space in ("symm", "mc", "flags") or buf.live == ("run",):
                    persist += size * y[i]
        else:
            for s in xf.place.live:
                mem[s] += b * y[i]
            charge_retention(b, xf.place.live, retained[i], xf.c_first, xf.phase, promotion)
    for w, readers in primary_reads.items():
        m.addConstr(mat[w] <= gp.quicksum(readers), name=f"resident_read[{w}]")
    # A produced allocation exists at its production and while a selected reader still needs that physical
    # layout. Optional clones, coupled statistics and identity views use these same rows.
    checked = checked_tensors(g)
    requested = getattr(p, "output_layouts", {})
    extended = {}
    for ci, c in enumerate(p.cands):
        if g.op_by_name(c.op).phase == "opt":
            continue
        pinned = checked | _checked_statistics(g, checked, requested, c.outs)
        for t, layout in c.outs.items():
            b = _ceil(c.out_bytes[t]) * GB
            spans = reads.get((layout, c.seg), ())
            promotion = peer_allocations.get((layout, c.seg))
            if promotion is not None:
                owner = combine("and", [x[ci], promotion])
                for s in range(c.seg):
                    mem[s] += b * owner
                spans = [*spans, (promotion, S_ - 1)]
            mem[c.seg] += b * x[ci]
            end = S_ - 1 if t in pinned else max((s for _, s in spans), default=c.seg)
            for s in range(c.seg + 1, end + 1):
                live = x[ci] if t in pinned else combine("and", [x[ci], combine("or", [v for v, last in spans if last >= s])])
                mem[s] += b * live
            fwd = g.producer(t).phase == "fwd"
            readers = [v for v, last in spans if last >= p.nfwd] if fwd else []
            if readers:
                extended.setdefault(t, []).append(combine("and", [x[ci], combine("or", readers)]))
            if fwd and t in pinned:
                persist += b * x[ci]
            else:
                if promotion is not None:
                    readers.append(promotion)
                if readers:
                    persist += b * combine("and", [x[ci], combine("or", readers)])
    ext = {t: combine("or", readers) for t, readers in extended.items()}
    # --- segment rows: compute, and comm over intervals up to d_max + 1
    for s in range(S_):
        m.addConstr(ts[s] >= comp[s], name=f"comp[{s}]")
    for a in range(S_):
        acc = gp.LinExpr()
        for b_ in range(a, min(S_, a + p.d_max + 1)):
            acc = acc + comm[b_]
            m.addConstr(gp.quicksum(ts[s] for s in range(a, b_ + 1)) >= acc, name=f"comm[{a},{b_}]")
    if p.mem_cap < float("inf"):
        # a layer of a periodic stack of L (solve.py --persist_scale): the other L - 1 layers hold their parameters,
        # whole-step staging, saved activations and kept transfers at the same time
        extra = max(0, int(getattr(p, "persist_scale", 1)) - 1)
        for s in range(S_):
            m.addConstr(mem[s] + extra * persist <= p.mem_cap * GB, name=f"mem[{s}]")
    p.slot_rows = 0
    for ci, xi in wait_conflicts(p):
        m.addConstr(x[ci] + y[xi] <= 1, name=f"slot[{ci},{xi}]")
        p.slot_rows += 1
    if getattr(p, "extra_rows", None):
        p.extra_rows(p, m, x, y)
    m.setObjective(gp.quicksum(ts), GRB.MINIMIZE)
    if hint:
        for i, v in enumerate(hint.get("x", [])):
            x[i].Start = v
    m.optimize()
    if m.SolCount == 0:
        return None
    from autokernel.search.mesh_problem import STEP_OVERHEAD          # one CUDA-graph launch per step (constant: optimum unchanged)
    from autokernel.runtime.lower import assemble, lower
    from autokernel.search.export import from_solution
    from autokernel.search.replay import replay

    def value(expr):
        # binaries at their integral values: the solver's integrality tolerance (0.999999) times a large coefficient
        # (bytes, microseconds) is not a property of the selected plan
        def x_of(v):
            return round(v.Xn) if v.VType == GRB.BINARY else v.Xn
        return expr.getConstant() + sum(expr.getCoeff(i) * x_of(expr.getVar(i)) for i in range(expr.size()))

    best = None
    for number in range(min(pool or 1, m.SolCount)):
        m.Params.SolutionNumber = number
        sol = dict(obj=m.PoolObjVal / US + STEP_OVERHEAD, gap=m.MIPGap, secs=m.Runtime, status=m.Status,
                   nvars=m.NumVars, ncons=m.NumConstrs)
        sol["pick"] = {op: next(i for i in idx if x[i].Xn > 0.5) for op, idx in p.by_op.items()
                       if op not in use or use[op].Xn > 0.5}
        sol["res"] = {w: next(j for j in range(len(lays)) if z[w, j].Xn > 0.5) for w, lays in p.resident.items()
                      if w not in mat or mat[w].Xn > 0.5}
        sol["real"] = {k: next((i for i in by_need.get(k, []) if y[i].Xn > 0.5), None) for k in p.needs if need[k].Xn > 0.5}
        sol["keep"] = {k for k, v in keep.items() if v.Xn > 0.5}
        sol["ext"] = {t for t, v in ext.items() if v.Xn > 0.5}
        sol["recompute"] = set()
        sol["t"] = [v.Xn / US for v in ts]
        sol["mem"] = [value(e) / GB for e in mem]
        sol["persist"] = value(persist) / GB
        sol["comp"] = [value(e) / US for e in comp]
        sol["comm"] = [value(e) / US for e in comm]
        sol["programs"] = [j for j, pc in enumerate(getattr(p, "programs", ())) if x[pc.candidate].Xn > 0.5]
        assignment = from_solution(p, sol)
        picked = set(sol["pick"].values())
        if picked and all(p.cands[i].frag is not None for i in picked):
            program = assemble(g, assignment)
        else:
            # Analytic-only and legacy provider entries carry no executable fragment.
            program = lower(g, assignment)
        replay(program, p, sol, mem_model)
        if best is None:
            best = sol
    return best



def describe(p, sol):
    g = p.g
    lines = []
    for op in p.seq:
        if op not in sol["pick"]:
            continue
        c = p.cands[sol["pick"][op]]
        lines.append(f"{op:18s} {c.tiling.describe():18s} {c.time * 1e6:8.1f} us")
    lines.append("resident: " + ", ".join(f"{w}:{p.resident[w][j]}" for w, j in sol["res"].items()))
    for k, i in sol["real"].items():
        if i is None:
            continue
        xf = p.xfers[i]
        if xf.real.kind != "ident":
            lines.append(f"  xfer {xf.tensor:12s} {xf.phase:3s} {str(xf.src):>12s} -> {str(xf.dst):<12s} {xf.rs_desc:14s} "
                         f"{xf.real.kind}{xf.real.depth if xf.real.kind == 'async' else ''} {xf.time * 1e6:7.1f} us")
    for k in sol["keep"]:
        lines.append(f"  keep {k}")
    return "\n".join(lines)
