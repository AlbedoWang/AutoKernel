"""Step 3 D, part 7 (diagnosis only; no rule, row or S1 change): where the D6 MILP optimum o (signature f092c56412)
gains on the ulysses start (cf4257abb0) in the MILP -- the MILP orders o < ulysses (2.427 vs 2.445 ms) while S1 and the
H100 order ulysses first.  Both programs as the D6 solves wrote them (fused; d6/starts rows_[0], d6/nostart rows_[0]),
C2 full, flat 8, h100x8 model values.
  S1: the program lowered and priced (cost.price); its critical device d*; every launch on d* with the idle before it
    split exactly as cost._Run.report blames it (the chain of predecessors that ended the wait): per chain node, its
    tensor or op and whether it is (a) the transfer the launch (or the next chain node) depends on, (b) a transfer it
    queued behind on a copy engine (the receiver's "copy" or the source's "copy_src" queue: the chain's next node is a
    resource predecessor, not a dependence), (c) another device's launch (wait devices).
  MILP: the D6 factored MILP (the d6 pickle) with the program's x fixed as d5_diag.py fixes it (options mapped as
    d2_build.py; weight starts, residents, fused edges) and solved (MIPGap 0); then, to read one schedule, every binary
    fixed at its value, T bounded by its optimum and sum(S + F) minimized (the earliest S / F with that T; the MILP's
    T unchanged).  Per op S, F, the idle before it on the op-level stream (S_c - F of the op before it in the stream
    order, case.ops), the row that holds S_c (tight: slack 0) and its predecessor; the tight chain from the op ending at
    T back to a row with no predecessor; per (engine, device) the engine sums and their slack against T.
  Per edge (tensor t, producer p, consumer c) of the waits S1 blames on d*: S1 wait (own transfer / queueing / other
    devices), the MILP's gap S_c - F_p, its idle before c, the selected pair's lags (blocking = min over the reader
    devices of max over the latest producer devices; the same max at d*; tail; one slot's step), its realization (yr),
    and the pipe credit of the edge; the pair's own numbers too (Pair.latest, after_last and after_first from every
    producer device to d*, busy per (engine, device)).
usage: python -P d7_diag.py PICKLE D6_STARTS_JSON D6_NOSTART_JSON OUT.json  (README section 5 environment)"""
import json
import sys
from collections import defaultdict

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.ir_c.factored import FMILP, FSpace, _need_devices
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _d5():
    """d5_diag.py (this directory) as a module: program() and map_family (d2_build.py's)"""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("d5_diag", os.path.join(os.path.dirname(__file__), "d5_diag.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D5 = _d5()
MESH = MESHES[0]
SIG = {"ulysses": "cf4257abb0", "o": "f092c56412"}
TOL = 1e-4                          # us: a row with |slack| below this is tight


def prefer(var, h):
    """rank of a tight row as the one that holds var: an F by its duration row, an S by a timeline row before the CE
    rows and the stream monotonicity, then the smallest gap"""
    name = h["row"] or ""
    kind = 0 if (var.startswith("F[") and name.startswith("dur[")) else \
        2 if name.startswith(("ceprefix", "ceinterval")) else 3 if name.startswith("smono") else 1
    return (h["pred"] is None, kind, abs(h["gap"]))


# ----------------------------------------------------------------------------------------------- S1
def what(plan, nd):
    """the ops of a launch, or the tensor of a transfer"""
    ts = [plan.tasks[i] for i in nd.tasks]
    if nd.kind in ("ce", "nccl"):
        return ts[0].tensor
    return "+".join(dict.fromkeys(t.op if isinstance(t, Compute) else f"merge:{t.tensor}" for t in ts))


def s1_waits(rep, plan):
    """per launch on the critical device, in stream order: (node, idle before it, [(chain node, seconds, class)]) with
    the classes of cost._Run.report's blame, the transfers split into own (a dependence of the next chain node) and
    queued (the next chain node waited for it on a copy engine)"""
    nodes, crit = rep.nodes, rep.critical
    mine = sorted((k for k, nd in enumerate(nodes) if ("compute", crit) in nd.res), key=lambda k: nodes[k].order)
    out, prev = [], 0.0

    def blame(t, b, floor, nxt):
        parts = []
        while t > floor and b is not None:
            nd = nodes[b]
            sec = t - max(nd.start, floor)
            if nd.kind in ("ce", "nccl"):
                if nxt is None or b in nodes[nxt].deps:
                    cls = "own transfer"
                else:
                    shared = sorted(set(nd.res) & set(nodes[nxt].res))
                    cls = "queued behind (" + ", ".join(f"{e} {d}" for e, d in shared) + ")"
            else:
                cls = "other device" if ("compute", crit) not in nd.res else "own stream"
            parts.append((b, sec, cls))
            t, nxt, b = nd.start, b, nd.after
        return parts
    for k in mine:
        nd = nodes[k]
        out.append((k, max(nd.start - prev, 0.0), blame(nd.start, nd.after, prev, k)))
        prev = nd.finish
    return out


def producer(cs, t):
    return next((op for op in cs.ops if t in {cs.class_of.get(o, o) for o in cs.g.op_by_name(op).outputs}), None)


# ----------------------------------------------------------------------------------------------- MILP
def fix_program(mi, fs, prog, cs, builders):
    pick, notes = {}, []
    for f in prog.families:
        r, note = D5.map_family(fs, builders, f)
        if r is None:
            notes.append(note)
            continue
        pick[f.op] = r
        if note:
            notes.append(note)
    choice = {**cs.choice, **dict(prog.choice)}
    place = {w: fs.placements[w].index(d) for w, d in prog.params if d in fs.placements[w]}
    kern = {f.op: f.kernel for f in prog.families}
    fixed = []
    for (op, r), v in mi.x.items():
        fixed.append((v, v.LB, v.UB))
        v.LB = v.UB = float(pick.get(op) == r)
    for c, w in fs.residents.items():
        fixed.append((mi.mat[w], mi.mat[w].LB, mi.mat[w].UB))
        mi.mat[w].LB = mi.mat[w].UB = float(choice.get(c) == w)
    for (w, k), v in mi.z.items():
        if w in place:
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = float(place[w] == k)
    for e, v in mi.f.items():
        fixed.append((v, v.LB, v.UB))
        v.LB = v.UB = float(kern.get(e[1]) == kern.get(e[2]) != "own")
    return pick, notes, fixed


def holding_row(M, v):
    """the tight rows bounding variable v from below: [(name, predecessor S/F name, gap us, row terms)]"""
    col = M.getCol(v)
    out = []
    for i in range(col.size()):
        c, a = col.getConstr(i), col.getCoeff(i)
        low = (c.Sense == ">" and a > 0) or (c.Sense == "<" and a < 0)
        if not low or abs(c.Slack) > TOL:
            continue
        row = M.getRow(c)
        terms = [(row.getVar(k), row.getCoeff(k)) for k in range(row.size())]
        preds = [(x, b) for x, b in terms if x.VarName[:2] in ("S[", "F[") and x is not v and b * a < 0]
        pred = max(preds, key=lambda xb: xb[0].X)[0] if preds else None
        other = [(x.VarName, round(b, 3), round(x.X, 4)) for x, b in terms
                 if x is not v and (pred is None or x is not pred) and abs(x.X) > 1e-9]
        out.append(dict(row=c.ConstrName, pred=pred.VarName if pred is not None else None,
                        gap=v.X - pred.X if pred is not None else v.X, rhs=c.RHS, other=other[:8]))
    return out


def edge_pairs(mi, fs, t, p, c, dstar):
    """the selected pairs of edge (t, p, c): lags (us) and realization"""
    out = []
    ps = mi.pairs(t, p, c) if p is not None else [(i, j) for i, srcs in fs.prod[t].items() if srcs[0][0] != "op"
                                                   for j in mi.needs_of(t, c)]
    for i, j in ps:
        if (t, c, i, j) not in mi.w or mi.w[t, c, i, j].X < 0.5:
            continue
        r = mi.yr.get((t, i, j))
        pr = fs.pairs[t, i, j].nccl if r is not None and r.X > 0.5 else fs.pairs[t, i, j]
        readers = _need_devices(j, mi.world)
        block, tail = mi.lags(t, i, j, readers, pr)
        src = pr.latest or {e for e, _ in pr.after_last}
        at = max((pr.after_last.get((e, dstar), 0.0) for e in src), default=0.0)
        per = {d: max((pr.after_last.get((e, d), 0.0) for e in src), default=0.0) for d in readers}
        nccl = pr is not fs.pairs[t, i, j]
        out.append(dict(block=block * US, at_dstar=at * US, tail=tail * US,
                        step=None if pr.step is None else pr.step * US, realization="nccl" if nccl else "ce",
                        readers=len(readers), per_reader_min=min(per.values(), default=0.0) * US,
                        per_reader_max=max(per.values(), default=0.0) * US,
                        busy_copy_dstar=pr.busy.get(("copy", dstar), 0.0) * US,
                        latest=sorted(pr.latest), after_last_at_dstar={e: pr.after_last.get((e, dstar), 0.0) * US
                                                                       for e in range(mi.world)},
                        after_first_at_dstar={e: pr.after_first.get((e, dstar), 0.0) * US for e in range(mi.world)},
                        busy={f"{eng},{d}": v * US for (eng, d), v in sorted(pr.busy.items())}))
    pipes = [v.X for (t2, p2, c2, _), v in mi.pipe.items() if (t2, p2, c2) == (t, p, c)]
    return out, max(pipes, default=0.0)


def main(path, starts, nostart, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    rows = {"ulysses": next(r for r in json.load(open(starts))["rows_"] if r.get("signature") == SIG["ulysses"]),
            "o": next(r for r in json.load(open(nostart))["rows_"] if r.get("signature") == SIG["o"])}
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 300
    M.Params.MIPGap = 0.0
    builders, res = {}, {}
    ops = list(cs.ops)
    for name, row in rows.items():
        prog = D5.program(row["program"])
        plan = lower(cs, MESH, prog)
        rep = price(cs, plan, m, tab, blocks)
        dstar = rep.critical
        pick, notes, fixed = fix_program(mi, fs, prog, cs, builders)
        M.setObjective(mi.T, GRB.MINIMIZE)
        M.optimize()
        Tstar = mi.T.X
        status = M.Status
        bins = [(v, v.LB, v.UB) for v in M.getVars() if v.VType == GRB.BINARY]
        for v, _, _ in bins:
            v.LB = v.UB = round(v.X)
        tub = mi.T.UB
        mi.T.UB = Tstar + 1e-6
        M.setObjective(gp.quicksum(mi.Sv.values()) + gp.quicksum(mi.Fv.values()), GRB.MINIMIZE)
        M.optimize()
        S = {op: mi.Sv[op].X for op in ops}
        F = {op: mi.Fv[op].X for op in ops}
        engines = {f"{e},{d}": ex.getValue() for (e, d), ex in mi.engine.items()}
        held = {op: holding_row(M, mi.Sv[op]) for op in ops}
        heldF = {op: holding_row(M, mi.Fv[op]) for op in ops}
        span = {op: max(mi.dur(op, d).getValue() for d in range(mi.world)) for op in ops}
        # the tight chain from the op that ends at T
        chain, v = [], mi.Fv[max(ops, key=lambda op: F[op])]
        seen = set()
        while v is not None and v.VarName not in seen:
            seen.add(v.VarName)
            hs = holding_row(M, v)
            if not hs:
                chain.append(dict(var=v.VarName, value=v.X, row=None))
                break
            h = min(hs, key=lambda h: prefer(v.VarName, h))
            chain.append(dict(var=v.VarName, value=v.X, **h))
            v = M.getVarByName(h["pred"]) if h["pred"] else None
        ce_rows = [c for c in M.getConstrs() if c.ConstrName.startswith(("ceprefix", "ceinterval"))]
        ce_tight = [c.ConstrName for c in ce_rows if abs(c.Slack) < TOL]
        # per-device compute engine parts
        parts = {}
        chosen = [k for k in fs.pairs if mi.y[k].X > 1e-9]
        for d in range(mi.world):
            opsum = sum(mi.busy(op, d).getValue() for op in ops)
            sav = sum(gp.LinExpr(mi.sav[op, d]).getValue() for op in ops)
            pair_c = sum(gp.LinExpr(w).getValue() * pr.busy.get(("compute", d), 0.0) * US
                         for k in chosen for w, pr in mi.variants(*k))
            own_c = sum(mi.sel(t, i).getValue() * own.get(("compute", d), 0.0) * US for (t, i), own in fs.own.items())
            parts[d] = dict(options=opsum, savings=sav, pairs_compute=pair_c, own_compute=own_c,
                            compute_engine=engines[f"compute,{d}"], copy=engines[f"copy,{d}"],
                            copy_src=engines[f"copy_src,{d}"])
        yr = {f"{t}|{i}|{j}": v.X for (t, i, j), v in mi.yr.items() if mi.y[t, i, j].X > 0.5}
        # S1 per launch on d*, and per op
        waits = s1_waits(rep, plan)
        s1op = defaultdict(lambda: dict(first=None, last=None, busy=0.0, idle=0.0, comm_own=0.0, comm_queued=0.0,
                                        devices=0.0, launches=0))
        edges = defaultdict(lambda: dict(own=0.0, queued=defaultdict(float), devices=0.0))
        for k, idle, chain_s1 in waits:
            nd = rep.nodes[k]
            first_op = what(plan, nd).split("+")[0]
            op = first_op if not first_op.startswith("merge:") else producer(cs, first_op[6:]) or first_op
            r = s1op[op]
            r["first"] = nd.start if r["first"] is None else min(r["first"], nd.start)
            r["last"] = nd.finish if r["last"] is None else max(r["last"], nd.finish)
            r["busy"] += nd.dur
            r["idle"] += idle
            r["launches"] += 1
            need = None
            for b, sec, cls in chain_s1:
                bn = rep.nodes[b]
                if bn.kind in ("ce", "nccl"):
                    t = what(plan, bn)
                    if cls == "own transfer" and need is None:
                        need = t
                    e = edges[(need or t, op)]
                    if cls == "own transfer":
                        r["comm_own"] += sec
                        e["own"] += sec
                    else:
                        r["comm_queued"] += sec
                        e["queued"][f"{t} {cls}"] += sec
                else:
                    r["devices"] += sec
                    edges[(need or what(plan, bn), op)]["devices"] += sec
        etable = []
        for (t, c), e in edges.items():
            p = producer(cs, t)
            s1w = e["own"] + sum(e["queued"].values())
            pr_rows, pipe = edge_pairs(mi, fs, t, p, c, dstar) if t in fs.prod and c in ops else ([], 0.0)
            prev = ops[ops.index(c) - 1] if c in ops and ops.index(c) > 0 else None
            etable.append(dict(tensor=t, producer=p, consumer=c, s1_wait_comm=s1w * US, s1_own=e["own"] * US,
                               s1_queued={k: v * US for k, v in e["queued"].items()}, s1_devices=e["devices"] * US,
                               milp_gap=(S[c] - F[p]) if p in F and c in S else None,
                               milp_idle_before=(S[c] - F[prev]) if prev else None,
                               milp_row=[h["row"] for h in held.get(c, [])], pairs=pr_rows, pipe=pipe))
        etable.sort(key=lambda e: -(e["s1_wait_comm"] - max(e["milp_idle_before"] or 0.0, 0.0)))
        res[name] = dict(signature=row["signature"], milp_search=row["milp"] * 1e3, s1_search=row["s1"] * 1e3,
                         status=status, T=Tstar, s1=rep.makespan * US, dstar=dstar,
                         s1_breakdown={k: v * US if isinstance(v, float) else v for k, v in rep.breakdown.items()},
                         notes=notes, families={f.op: dict(digits=[(x.axis, x.n, x.role) for x in f.digits],
                                                           merge=f.merge, kernel=f.kernel, routes=f.routes,
                                                           option=pick.get(f.op)) for f in prog.families},
                         params={w: [x.axis for x in d] for w, d in prog.params}, yr=yr,
                         S=S, F=F, span=span, held={op: held[op] for op in ops}, heldF=heldF, chain=chain,
                         engines=engines, parts=parts, ce_rows=len(ce_rows), ce_tight=ce_tight,
                         s1_ops={op: dict(v, first=(v["first"] or 0) * US, last=(v["last"] or 0) * US,
                                          busy=v["busy"] * US, idle=v["idle"] * US, comm_own=v["comm_own"] * US,
                                          comm_queued=v["comm_queued"] * US, devices=v["devices"] * US)
                                 for op, v in s1op.items()},
                         edges=etable)
        for v, lb, ub in bins:
            v.LB, v.UB = lb, ub
        mi.T.UB = tub
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        report(name, res[name], ops)
    M.setObjective(mi.T, GRB.MINIMIZE)
    json.dump(res, open(out, "w"), indent=1, default=str)
    compare(res, ops)


def report(name, r, ops):
    b = r["s1_breakdown"]
    print(f"\n## {name} (signature {r['signature']}): MILP (fixed x) status {r['status']}, T {r['T']:.1f} us (search "
          f"{r['milp_search'] * 1e3:.1f}); S1 {r['s1']:.1f} us (search {r['s1_search'] * 1e3:.1f}), critical device "
          f"{r['dstar']}: compute {b['compute']:.1f}, merge {b['merge']:.1f}, NCCL {b['nccl']:.1f}, idle "
          f"{b['idle']:.1f} "
          f"(wait comm {b['wait_comm']:.1f}, wait devices {b['wait_devices']:.1f}), CE busy {b['ce']:.1f}, launches "
          f"{b['kernels']}; mapping notes {r['notes'] or '-'}")
    print(f"MILP per device (us): options busy / savings / pair compute-stream terms / own compute / compute engine / "
          f"copy / copy_src; slack to T of the compute engine:")
    for d, p in r["parts"].items():
        print(f"  {d}: {p['options']:.1f} / {p['savings']:.1f} / {p['pairs_compute']:.1f} / {p['own_compute']:.1f} / "
              f"{p['compute_engine']:.1f} / {p['copy']:.1f} / {p['copy_src']:.1f}; slack "
              f"{r['T'] - p['compute_engine']:.1f}")
    print(f"CE prefix / interval rows: {r['ce_rows']}, tight {len(r['ce_tight'])}: {r['ce_tight'][:8]}")
    print(f"realization binaries of the selected pairs: {r['yr'] or 'none'}")
    print("MILP tight chain from the op ending at T (var = value us; row; predecessor; gap us; other terms):")
    for h in r["chain"]:
        print(f"  {h['var']} = {h['value']:.1f}; {h.get('row')}; pred {h.get('pred')}; gap {h.get('gap', 0):.1f}; "
              f"{h.get('other', '')}")
    print("per op: MILP S / F / span / idle before (S - F of the stream predecessor) / row holding S | S1 on d*: first "
          "start / last end / busy / idle before (own transfer, queued, other devices) / launches")
    prev = None
    for op in ops:
        s = r["s1_ops"].get(op)
        idle = r["S"][op] - r["F"][prev] if prev else r["S"][op]
        rows = ",".join(h["row"] for h in r["held"][op]) or "-"
        s1 = (f"{s['first']:.1f} / {s['last']:.1f} / {s['busy']:.1f} / {s['idle']:.1f} ({s['comm_own']:.1f}, "
              f"{s['comm_queued']:.1f}, {s['devices']:.1f}) / {s['launches']}") if s else \
            "fused into another op's launch"
        print(f"  {op}: {r['S'][op]:.1f} / {r['F'][op]:.1f} / {r['span'][op]:.1f} / {idle:.1f} / {rows} | {s1}")
        prev = op
    print("edges S1 blames waits on (d*), by S1 wait comm - MILP idle before the consumer:")
    for e in r["edges"]:
        pr = "; ".join(f"block {x['block']:.1f}, at d* {x['at_dstar']:.1f}, per reader {x['per_reader_min']:.1f}-"
                       f"{x['per_reader_max']:.1f}, tail {x['tail']:.1f}, step "
                       f"{x['step'] if x['step'] is None else round(x['step'], 1)}"
                       f", {x['realization']}, CE busy at d* {x['busy_copy_dstar']:.1f}" for x in e["pairs"]) or "-"
        q = ", ".join(f"{k} {v:.1f}" for k, v in e["s1_queued"].items()) or "-"
        print(f"  {e['tensor'][:26]} {e['producer']} -> {e['consumer']}: S1 wait comm {e['s1_wait_comm']:.1f} (own "
              f"{e['s1_own']:.1f}; queued {q}), other devices {e['s1_devices']:.1f} | MILP S_c - F_p "
              f"{e['milp_gap'] if e['milp_gap'] is None else round(e['milp_gap'], 1)}, idle before c "
              f"{e['milp_idle_before'] if e['milp_idle_before'] is None else round(e['milp_idle_before'], 1)}, rows "
              f"{e['milp_row']}, pipe {e['pipe']:.0f}; pair: {pr}")


def compare(res, ops):
    a, b = res["ulysses"], res["o"]
    print("\n## o against ulysses")
    print(f"MILP T {b['T']:.1f} vs {a['T']:.1f} us ({b['T'] - a['T']:+.1f}); S1 {b['s1']:.1f} vs {a['s1']:.1f} "
          f"({b['s1'] - a['s1']:+.1f})")
    print("ops whose family differs (o vs ulysses):")
    for op in ops:
        fa, fb = a["families"].get(op), b["families"].get(op)
        if fa != fb:
            print(f"  {op}: {fb and {k: fb[k] for k in ('digits', 'merge', 'kernel', 'routes')}} vs "
                  f"{fa and {k: fa[k] for k in ('digits', 'merge', 'kernel', 'routes')}}")
    print(f"weight starts: o {b['params']} vs ulysses {a['params']}")
    print("per op (us): MILP span o / u, MILP idle before o / u | S1 d* busy o / u, S1 idle before o / u")
    pa = pb = None
    for op in ops:
        ia = a["S"][op] - (a["F"][pa] if pa else 0.0)
        ib = b["S"][op] - (b["F"][pb] if pb else 0.0)
        sa, sb = a["s1_ops"].get(op, {}), b["s1_ops"].get(op, {})
        print(f"  {op}: {b['span'][op]:.1f} / {a['span'][op]:.1f}, {ib:.1f} / {ia:.1f} | {sb.get('busy', 0):.1f} / "
              f"{sa.get('busy', 0):.1f}, {sb.get('idle', 0):.1f} / {sa.get('idle', 0):.1f}")
        pa = pb = op


if __name__ == "__main__":
    main(*sys.argv[1:5])
