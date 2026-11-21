"""Gurobi MILP for search.mesh_problem.Problem.  Units: microseconds and gigabytes."""
from __future__ import annotations

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import alloc_bytes, bytes_local
from autokernel.mesh.ledger import live_segments, serial_scratch, workspace_groups
from autokernel.mesh.schedule import BLOCKING_KINDS, MEM_MODEL, resident_bytes_per_elt
from autokernel.search.mesh_problem import async_segments, serial_input_conflicts, wait_conflicts

US, GB = 1e6, 1e-9


def solve(p, time_limit=120.0, verbose=False, gap=1e-4, mem_model=MEM_MODEL, pool=0, hint=None):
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
    keep = {}
    for (t, ph, d) in p.needs:
        if "|" in d:
            continue
        if ph == "bwd" and (t, "fwd", d) in p.needs and (t, "fwd", d) in moving:
            keep[(t, d)] = m.addVar(vtype=GRB.BINARY, name=f"keep[{t},{d}]")
    ts = [m.addVar(lb=0.0, name=f"t[{s}]") for s in range(S_)]
    comp = [gp.LinExpr() for _ in range(S_)]
    comm = [gp.LinExpr() for _ in range(S_)]
    input_bytes = sum(alloc_bytes(g, lay) for lay in p.fixed_inputs.values())
    mem = [gp.LinExpr(input_bytes * GB) for _ in range(S_)]
    # --- clusters
    for op, idx in p.by_op.items():
        m.addConstr(gp.quicksum(x[i] for i in idx) == 1, name=f"cover[{op}]")
    for i, c in enumerate(p.cands):
        comp[c.seg] += c.time * US * x[i]
        if c.link:
            comm[c.seg] += c.link * US * x[i]
        if getattr(c, "mem", 0) and (c.frag is None or c.frag.steps is None):
            mem[c.seg] += c.mem * GB * x[i]                  # a serial op's staging buffers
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
    persist = gp.LinExpr()        # bytes a layer holds for the whole step (periodic stacks: every layer at once)
    for j, (buf, users) in enumerate(workspace_groups(c.frag for c in p.cands)):
        selected = x[users[0]]
        if len(users) > 1:
            selected = m.addVar(vtype=GRB.BINARY, name=f"workspace[{j}]")
            m.addGenConstrOr(selected, [x[i] for i in users])
        for s in range(S_):
            mem[s] += buf.bytes * GB * selected
        persist += buf.bytes * GB * selected
    for i, c in enumerate(p.cands):
        for edge in c.edges:
            if edge.steps.source != "scatter":
                continue
            b = sum(b.bytes for b in edge.buffers if b.space != "local") * GB
            for s in range(S_):
                mem[s] += b * x[i]
            persist += b * x[i]
    # --- residents
    for w, lays in p.resident.items():
        m.addConstr(gp.quicksum(z[w, j] for j in range(len(lays))) == 1)
        for j, lay in enumerate(lays):
            n = bytes_local(g, lay) // g.tensors[w].esize
            b = n * resident_bytes_per_elt(g, w, mem_model) * GB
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
        # keeping is only meaningful when the forward transfer actually moved data
        m.addConstr(kv <= gp.quicksum(y[i] for i in by_need.get((t, "fwd", d), []) if p.xfers[i].real.kind != "ident"))
    # --- transfer source availability (channelling) and costs
    for i, xf in enumerate(p.xfers):
        t = xf.tensor
        if xf.via_need:
            m.addConstr(y[i] <= need[(t, xf.phase, str(xf.src))])
        elif t in g.params:
            j = next(jj for jj, lay in enumerate(p.resident[t]) if str(lay) == str(xf.src))
            m.addConstr(y[i] <= z[t, j])
        elif g.producer(t) is not None:
            prod = g.producer(t).name
            m.addConstr(y[i] <= gp.quicksum(x[ci] for ci in p.by_op[prod]
                                          if t in p.cands[ci].outs and str(p.cands[ci].outs[t]) == str(xf.src)
                                          and p.cands[ci].seg == xf.p_seg))
        if xf.real.kind == "ident":
            continue
        if xf.real.kind.startswith("fused"):
            # absorbed into a kernel / chunked library program: its time is in the candidate; its staging buffer is in
            # the peer-accessed space, held for the whole step (runtime/alloc.PEER_SPACES: never reused)
            b = (sum(b.bytes for b in xf.frag.buffers) if xf.frag is not None else max(xf.bytes_dst, alloc_bytes(g, xf.src))) * GB
            for s in range(S_):
                mem[s] += b * y[i]
            persist += b * y[i]
            continue
        b = xf.bytes_dst * GB
        if xf.real.kind in BLOCKING_KINDS:
            comp[xf.place.seg] += xf.time * US * y[i]
        else:
            issue, _ = async_segments(p, xf)           # (periodic layer problems wrap weight prefetches)
            n = len(issue)
            gamma_at = getattr(p, "gamma_at", None)          # optional: per (victim class, interferer) contention
            for s in issue:
                comm[s] += xf.time * p.scale * US / n * y[i]
                comp[s] += ((gamma_at(s, xf) if gamma_at else p.gamma) - 1) * xf.time * US / n * y[i]
        if xf.frag is not None:
            for buf in xf.frag.buffers:
                for s in live_segments(buf, xf.frag.place, S_):
                    mem[s] += buf.bytes * GB * y[i]
                if buf.space in ("symm", "mc", "flags") or buf.live == ("run",):
                    persist += buf.bytes * GB * y[i]
        else:
            for s in xf.place.live:
                mem[s] += b * y[i]
    # --- produced tensors' live ranges: [producer seg, last active consumer seg]; the last consumer depends
    # on which consumers are active only through phases (fwd consumers always exist); the backward span is
    # paid when any backward need of t is active (ext) -- linearized with w = ext AND x[producer cand]
    last_fwd, last_bwd = {}, {}
    for (t, ph, d), nd in p.needs.items():
        if g.producer(t) is None:
            continue
        tgt = last_fwd if ph == "fwd" else last_bwd
        tgt[t] = max(tgt.get(t, -1), max(nd["segs"]))
    ext, rc, rc_first = {}, {}, {}
    for t in set(last_fwd) | set(last_bwd):
        prod = g.producer(t)
        if t in last_fwd:
            for ci in p.by_op[prod.name]:
                if t not in p.cands[ci].outs:
                    continue
                b = p.cands[ci].out_bytes[t] * GB
                for s in range(p.cands[ci].seg, last_fwd[t] + 1):
                    mem[s] += b * x[ci]
        if t in last_bwd:
            e = m.addVar(vtype=GRB.BINARY, name=f"ext[{t}]")
            ext[t] = e
            rcv = None
            if p.allow_recompute and prod.phase == "fwd" and prod.kind != "attention":
                rcv = m.addVar(vtype=GRB.BINARY, name=f"rc[{t}]")
                rc[t] = rcv
                m.addConstr(e + rcv <= 1)
            for k, nd in p.needs.items():
                if k[0] == t and k[1] != "fwd":
                    for i in by_need.get(k, []):
                        m.addConstr(y[i] <= e + (rcv if rcv is not None else 0))   # source alive or recomputed
            first_b = min(min(nd["segs"]) for k, nd in p.needs.items() if k[0] == t and k[1] != "fwd")
            for ci in p.by_op[prod.name]:
                if t not in p.cands[ci].outs:
                    continue                           # a fusion window that keeps t internal (never materialized)
                wv = m.addVar(vtype=GRB.BINARY, name=f"w[{t},{ci}]")
                m.addConstr(wv <= e)
                m.addConstr(wv <= x[ci])
                m.addConstr(wv >= e + x[ci] - 1)
                b = p.cands[ci].out_bytes[t] * GB
                s0 = last_fwd[t] + 1 if t in last_fwd else p.cands[ci].seg
                for s in range(s0, last_bwd[t] + 1):
                    mem[s] += b * wv
                if prod.phase == "fwd":
                    persist += b * wv              # saved across the forward / backward boundary
                if rcv is not None:
                    # recomputed: the producer runs again at the first backward consumer; its output lives
                    # from there to the last backward consumer
                    w2 = m.addVar(vtype=GRB.BINARY, name=f"w2[{t},{ci}]")
                    m.addConstr(w2 <= rcv)
                    m.addConstr(w2 <= x[ci])
                    m.addConstr(w2 >= rcv + x[ci] - 1)
                    comp[first_b] += p.cands[ci].time * US * w2
                    for s in range(first_b, last_bwd[t] + 1):
                        mem[s] += b * w2
            rc_first[t] = first_b
    for t, rcv in rc.items():
        prod = g.producer(t)
        for j in prod.inputs:
            if j in g.params or g.producer(j) is None:
                continue
            if j in ext:
                m.addConstr(ext[j] + rc.get(j, 0) >= rcv)
            else:
                # j has no backward consumer of its own: keeping it costs its span to the recompute point
                ej = m.addVar(vtype=GRB.BINARY, name=f"ext[{j}]")
                ext[j] = ej
                m.addConstr(ej >= rcv)
                pj = g.producer(j)
                s0 = last_fwd.get(j, p.pos[pj.name]) + 1
                for ci in p.by_op[pj.name]:
                    if j not in p.cands[ci].outs:
                        continue
                    wv = m.addVar(vtype=GRB.BINARY, name=f"w[{j},{ci}]")
                    m.addConstr(wv <= ej)
                    m.addConstr(wv <= x[ci])
                    m.addConstr(wv >= ej + x[ci] - 1)
                    b = p.cands[ci].out_bytes[j] * GB
                    for s in range(s0, rc_first[t] + 1):
                        mem[s] += b * wv
    # kept forward transfer results: bytes from the last forward consumer to the last backward consumer
    for (t, d), kv in keep.items():
        b = bytes_local(g, p.needs[(t, "fwd", d)]["dst"]) * GB
        s0 = max(p.needs[(t, "fwd", d)]["segs"]) + 1
        s1 = max(p.needs[(t, "bwd", d)]["segs"])
        for s in range(s0, s1 + 1):
            mem[s] += b * kv
        persist += b * kv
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
    # persistent-program columns: y_p <= x of every member, a window in at most one chosen program; a
    # chosen program saves its gain (members' separate times - its makespan)
    progs = getattr(p, "programs", None) or []
    yp = []
    for j, pc in enumerate(progs):
        v = m.addVar(vtype=GRB.BINARY, name=f"prog[{j}]")
        for i in pc.members:
            m.addConstr(v <= x[i], name=f"prog[{j}]<=x[{i}]")
        yp.append(v)
    for i in sorted({i for pc in progs for i in pc.members}):
        m.addConstr(gp.quicksum(yp[j] for j, pc in enumerate(progs) if i in pc.members) <= 1, name=f"one_prog[{i}]")
    m.setObjective(gp.quicksum(ts) - gp.quicksum(pc.gain * US * yp[j] for j, pc in enumerate(progs)), GRB.MINIMIZE)
    if hint:
        for i, v in enumerate(hint.get("x", [])):
            x[i].Start = v
    m.optimize()
    if m.SolCount == 0:
        return None
    from autokernel.search.mesh_problem import STEP_OVERHEAD          # one CUDA-graph launch per step (constant: optimum unchanged)
    sol = dict(obj=m.ObjVal / US + STEP_OVERHEAD, gap=m.MIPGap, secs=m.Runtime, status=m.Status, nvars=m.NumVars,
               ncons=m.NumConstrs)
    sol["pick"] = {op: next(i for i in idx if x[i].X > 0.5) for op, idx in p.by_op.items()}
    sol["res"] = {w: next(j for j in range(len(lays)) if z[w, j].X > 0.5) for w, lays in p.resident.items()}
    sol["real"] = {k: next((i for i in by_need.get(k, []) if y[i].X > 0.5), None) for k in p.needs if need[k].X > 0.5}
    sol["keep"] = {k for k, v in keep.items() if v.X > 0.5}
    sol["ext"] = {t for t, v in ext.items() if v.X > 0.5}
    sol["recompute"] = {t for t, v in rc.items() if v.X > 0.5}
    sol["t"] = [v.X / US for v in ts]
    sol["mem"] = [e.getValue() / GB for e in mem]                    # bytes per segment
    sol["persist"] = persist.getValue() / GB                         # bytes held for the whole step (one layer)
    sol["comp"] = [e.getValue() / US for e in comp]
    sol["comm"] = [e.getValue() / US for e in comm]
    sol["programs"] = [j for j, v in enumerate(yp) if v.X > 0.5]
    return sol


def describe(p, sol):
    g = p.g
    lines = []
    for op in p.seq:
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
