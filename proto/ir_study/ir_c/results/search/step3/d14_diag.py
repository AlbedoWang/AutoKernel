"""Step 3 D, part 14 (diagnosis only; no rule, row or S1 change): C5's MILP optimum o (0f4a85e7cd) against ulysses
(815de7c4b1), the way d7_diag.py took C2's o apart.  Both programs as the D13 run wrote them (RUN_JSON rows_), C5 full,
flat 8, h100x8 model values, the factored model of PICKLE built by the current code.
  S1 (common/cost.py): the program lowered and priced; its critical device d* (Report.critical); its event timeline:
    every node (launch, CE copy, NCCL) with resources, order, dependences, the dependence that made it ready (its data
    ready time = the latest finish of its dependences), its queue predecessor on each resource (cost.schedule's
    in-order queues), start, finish, duration -- saved whole as CSV; per launch on d* the wait before it split exactly
    as cost._Run.report's blame splits it (cost.py:756-768): the chain of Node.after from the launch back to the
    previous launch's end, each link's seconds, the link kind (a dependence, or the queue predecessor on the copy
    engine of the receiver / the copy source of the sender), and its class:
      (a) an own transfer of an edge into an attention op or from an attention op (to the O projection);
      (b) an own transfer of an edge whose MILP pipe credit or overlap is 1 in the fixed solve;
      (c) a transfer of another tensor the chain queued behind (cross-edge copy-engine / copy-source FIFO);
      residual: an own transfer of any other edge (weights included), or time after the last launch;
      wait devices: another device's launch (not wait comm).
    (b) is tested before (a); a link of the waited tensor reached through a queue is that edge's (same-edge pieces).
    CE busy (Report.breakdown["ce"] = busy[d*]["copy"], cost.py:769) split by the same edge classes of the copied
    tensor, weights apart.  Each split is printed with its closure against the Report.
  MILP: FMILP of PICKLE, the program's x / residents / weight starts / fused edges fixed (d7_diag.fix_program), T
    minimized (MIPGap 0); then every binary fixed at its value, T bounded by its optimum and sum(S + F) minimized (one
    earliest schedule, T unchanged).  Recorded at that solution: the gates (pipe, overlap credits, realization yr, use,
    cu), every row of the classes block / slot / dagp / dags / dagi / dagc / engine / stream with its slack, the tight
    chain from the op ending at T, per device the engine sums; per edge S1 waits on: the selected pairs' lags
    (d7_diag.edge_pairs), the pipe / overlap values, and the rows that can charge that transfer -- block[t, c], dagp[c]
    and dags[p, c] (whether a cu of tensor t is among their cs terms), dagi[p, c, d*], dagc[p, c, d*], engine[copy, d*]
    and engine[copy_src, sources] -- each with its slack.
usage: python -P d14_diag.py PICKLE RUN_JSON OUT_DIR  (README section 5 environment)"""
import csv
import json
import os
import sys
from collections import defaultdict

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D7 = _module("d7_diag")
MESH = MESHES[0]
SIG = {"ulysses": "815de7c4b1", "o": "0f4a85e7cd"}
CLASSES = ("a", "b", "c", "residual")


# ----------------------------------------------------------------------------------------------- S1
def timeline(rep, plan):
    """every node of S1's schedule: what cost.schedule used to start it"""
    nodes = rep.nodes
    queues = defaultdict(list)
    for k, nd in enumerate(nodes):
        for r in nd.res:
            queues[r].append(k)
    qpred = {}
    for r, q in queues.items():
        q.sort(key=lambda k: nodes[k].order)
        for a, b in zip(q, q[1:]):
            qpred[b, r] = a
    rows = []
    for k, nd in enumerate(nodes):
        ready, rdep = max(((nodes[p].finish, p) for p in nd.deps), default=(0.0, None))
        qp = {f"{e}:{d}": qpred.get((k, (e, d))) for e, d in nd.res}
        tasks = [plan.tasks[i] for i in nd.tasks]
        rows.append(dict(node=k, name=nd.name, kind=nd.kind, res=[f"{e}:{d}" for e, d in nd.res],
                         order=list(nd.order), tensor=tasks[0].tensor if nd.kind in ("ce", "nccl") else None,
                         ops=sorted({t.op for t in tasks if isinstance(t, Compute)}),
                         deps=sorted(nd.deps), ready=ready * US, ready_dep=rdep, queue_pred=qp,
                         start=nd.start * US, finish=nd.finish * US, dur=nd.dur * US, after=nd.after))
    return rows


def waits(rep, plan, cs, used, gates):
    """the d* launches' waits split as cost._Run.report's blame (cost.py:756-768), each link classed (module
    docstring); returns (per launch rows, per class seconds, per edge seconds)"""
    nodes, crit = rep.nodes, rep.critical
    mine = sorted((k for k, nd in enumerate(nodes) if ("compute", crit) in nd.res), key=lambda k: nodes[k].order)
    out, per_class, per_edge = [], defaultdict(float), defaultdict(lambda: defaultdict(float))

    def reader_of(k, t):
        for i in nodes[k].tasks:
            task = plan.tasks[i]
            if isinstance(task, Compute) and t in cs.g.op_by_name(task.op).inputs:
                return task.op
        return None

    def klass(edge):
        return "b" if gates["edge"].get(edge, 0.0) > 0.5 else "a" if attention_edge(cs, edge) else "residual"

    def chain(t, b, floor, launch):
        """cost.py:756-768's blame walk; cur: the edge (tensor, producer, reader) whose transfer the walk is in"""
        links, cur, nxt = [], None, launch
        while t > floor and b is not None:
            nd = nodes[b]
            sec = t - max(nd.start, floor)
            dep = nxt is not None and b in nodes[nxt].deps
            res = sorted(set(nd.res) & set(nodes[nxt].res)) if nxt is not None and not dep else []
            if nd.kind in ("ce", "nccl"):
                tensor = plan.tasks[nd.tasks[0]].tensor
                if dep or nxt is None:
                    if nxt is not None and nodes[nxt].kind not in ("ce", "nccl"):
                        cur = (tensor, producer(cs, tensor, used), reader_of(nxt, tensor))
                    elif cur is None or cur[0] != tensor:
                        cur = (tensor, producer(cs, tensor, used), None)
                    edge, cls = cur, klass(cur)
                elif cur is not None and tensor == cur[0]:
                    edge, cls = cur, klass(cur)                 # queued behind a piece of the same edge
                else:
                    edge, cls = (tensor, producer(cs, tensor, used), None), "c"
            else:
                edge, cls, tensor = None, "wait devices", None
            links.append(dict(node=b, name=nd.name, kind=nd.kind, tensor=tensor, seconds=sec * US,
                              link="dependence" if dep else ("queue " + ",".join(f"{e}:{d}" for e, d in res)
                                                             if res else "-"),
                              cls=cls, edge=list(edge) if edge else None, start=nd.start * US, finish=nd.finish * US,
                              dur=nd.dur * US))
            if cls != "wait devices":
                per_class[cls] += sec * US
                per_edge[tuple(edge)][cls] += sec * US
            t, nxt, b = nd.start, b, nd.after
        return links
    prev = 0.0
    for k in mine:
        nd = nodes[k]
        links = chain(nd.start, nd.after, prev, k)
        out.append(dict(launch=k, name=nd.name, ops=sorted({plan.tasks[i].op for i in nd.tasks
                                                            if isinstance(plan.tasks[i], Compute)}),
                        prev_end=prev * US, start=nd.start * US, finish=nd.finish * US, gap=(nd.start - prev) * US,
                        links=links))
        prev = nd.finish
    last = max((k for k, nd in enumerate(nodes) if any(d == crit for _, d in nd.res)), key=lambda k: nodes[k].finish)
    out.append(dict(launch=None, name="after the last launch", ops=[], prev_end=prev * US, start=rep.makespan * US,
                    finish=rep.makespan * US, gap=(rep.makespan - prev) * US,
                    links=chain(rep.makespan, last, prev, None)))
    return out, dict(per_class), {"|".join(map(str, k)): dict(v) for k, v in per_edge.items()}


def ce_split(rep, plan, cs, used, gates, attention_tensors):
    """CE busy into d* (cost.py:769: busy[d*]["copy"], every node with ("copy", d*)) by the copied tensor's class"""
    crit, out, per_t = rep.critical, defaultdict(float), defaultdict(float)
    for nd in rep.nodes:
        if ("copy", crit) not in nd.res:
            continue
        t = plan.tasks[nd.tasks[0]].tensor
        per_t[t] += nd.dur * US
    for t, sec in per_t.items():
        p = producer(cs, t, used)
        readers = [c for c in used if t in cs.g.op_by_name(c).inputs]
        if any(gates["edge"].get((t, p, c), 0.0) > 0.5 for c in readers):
            cls = "b"
        elif t in attention_tensors:
            cls = "a"
        elif t in cs.params or p is None:
            cls = "weights"
        else:
            cls = "residual"
        out[cls] += sec
    return dict(out), dict(per_t)


def producer(cs, t, used):
    return next((p for p in cs.alternatives.get(t, ()) if p in used), None)


def attention_edge(cs, edge):
    t, p, c = edge
    kind = lambda op: cs.g.op_by_name(op).kind if op else None     # noqa: E731
    return kind(c) == "attention" or kind(p) == "attention"


# ----------------------------------------------------------------------------------------------- MILP
def rows_by_class(M, prefixes):
    cons = M.getConstrs()
    names = M.getAttr("ConstrName", cons)
    slacks = M.getAttr("Slack", cons)
    return {n: (c, s) for c, n, s in zip(cons, names, slacks) if n.startswith(prefixes)}


def cs_tensors(M):
    """cs variable name -> the tensors of the cu variables its definition sums (milp._whole_first_ce)"""
    out = {}
    for v in M.getVars():
        if not v.VarName.startswith("cs["):
            continue
        col = M.getCol(v)
        for i in range(col.size()):
            row = M.getRow(col.getConstr(i))
            names = [row.getVar(k).VarName for k in range(row.size())]
            if all(n == v.VarName or n.startswith("cu[") for n in names):
                out[v.VarName] = sorted({n[3:].rsplit(",", 1)[0] for n in names if n.startswith("cu[")})
                break
    return out


def row_terms(M, c):
    row = M.getRow(c)
    return [(row.getVar(k).VarName, row.getCoeff(k), row.getVar(k).X) for k in range(row.size())]


def main(path, run, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cs = case("C5", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    rows = {name: next(r for r in json.load(open(run))["rows_"] if r["signature"] == sig) for name, sig in SIG.items()}
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 900
    M.Params.MIPGap = 0.0
    cst = cs_tensors(M)
    builders, res = {}, {}
    for name, row in rows.items():
        prog = D7.D5.program(row["program"])
        plan = lower(cs, MESH, prog)
        rep = price(cs, plan, m, tab, blocks)
        dstar = rep.critical
        pick, notes, fixed = D7.fix_program(mi, fs, prog, cs, builders)
        used = set(pick)
        M.setObjective(mi.T, GRB.MINIMIZE)
        M.optimize()
        Tstar, status = mi.T.X, M.Status
        bins = [(v, v.LB, v.UB) for v in M.getVars() if v.VType == GRB.BINARY]
        for v, _, _ in bins:
            v.LB = v.UB = round(v.X)
        tub = mi.T.UB
        mi.T.UB = Tstar + 1e-6
        M.setObjective(gp.quicksum(mi.Sv.values()) + gp.quicksum(mi.Fv.values()), GRB.MINIMIZE)
        M.optimize()
        val = lambda e: e if isinstance(e, (int, float)) else (e.X if hasattr(e, "X") else e.getValue())  # noqa
        gates = dict(pipe={"|".join(map(str, k[:3])) + f"|{k[3]}": v.X for k, v in mi.pipe.items() if v.X > 1e-9},
                     overlap={"|".join(map(str, k)): val(v[0]) for k, v in mi.overlaps.items() if val(v[0]) > 1e-9},
                     yr=[(k[0], v.X) for k, v in mi.yr.items() if v.X > 1e-9],
                     use={op: val(v) for op, v in mi.use.items()},
                     cu={v.VarName: v.X for v in M.getVars() if v.VarName.startswith("cu[") and v.X > 1e-9})
        edge_gate = defaultdict(float)
        for k, v in mi.pipe.items():
            edge_gate[k[:3]] = max(edge_gate[k[:3]], v.X)
        for k, v in mi.overlaps.items():
            edge_gate[k] = max(edge_gate[k], val(v[0]))
        gates_e = dict(edge=edge_gate)
        S = {op: mi.Sv[op].X for op in cs.ops}
        F = {op: mi.Fv[op].X for op in cs.ops}
        engines = {f"{e},{d}": ex.getValue() for (e, d), ex in mi.engine.items()}
        R = rows_by_class(M, ("block[", "slot[", "dagp[", "dags[", "dagi[", "dagc[", "engine[", "stream["))
        tight = defaultdict(list)
        for n, (c, s) in R.items():
            if abs(s) < D7.TOL:
                tight[n.split("[")[0]].append(n)
        chain, v, seen = [], mi.Fv[max((op for op in cs.ops if op in used), key=lambda op: F[op])], set()
        while v is not None and v.VarName not in seen:
            seen.add(v.VarName)
            hs = D7.holding_row(M, v)
            if not hs:
                chain.append(dict(var=v.VarName, value=v.X, row=None))
                break
            h = min(hs, key=lambda h: D7.prefer(v.VarName, h))
            chain.append(dict(var=v.VarName, value=v.X, **h))
            v = M.getVarByName(h["pred"]) if h["pred"] else None
        # S1
        tl = timeline(rep, plan)
        with open(os.path.join(out_dir, f"timeline_{name}.csv"), "w", newline="") as fcsv:
            w = csv.DictWriter(fcsv, fieldnames=list(tl[0]))
            w.writeheader()
            for r in tl:
                w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
        wl, per_class, per_edge = waits(rep, plan, cs, used, gates_e)
        att_t = {t for c in used if cs.g.op_by_name(c).kind == "attention" for t in cs.g.op_by_name(c).inputs} | \
                {cs.class_of[o] for c in used if cs.g.op_by_name(c).kind == "attention"
                 for o in cs.g.op_by_name(c).outputs}
        ce_cls, ce_t = ce_split(rep, plan, cs, used, gates_e, att_t)
        # per edge with S1 wait: the MILP's lags and rows
        etable = []
        for key, cls in per_edge.items():
            t, p, c = key.split("|")
            p = None if p == "None" else p
            c = None if c == "None" else c
            info = dict(edge=[t, p, c], s1=cls, s1_total=sum(cls.values()))
            if c in used and t in fs.prod:
                pr_rows, pipe = D7.edge_pairs(mi, fs, t, p, c, dstar)
                info.update(pairs=pr_rows, gate=edge_gate.get((t, p, c), 0.0),
                            milp_gap=S[c] - F[p] if p in F else S[c])
                rel = {}
                for n in (f"block[{t},{c}]", f"dagp[{c}]", f"dags[{p},{c}]", f"dagi[{p},{c},{dstar}]",
                          f"dagc[{p},{c},{dstar}]", f"engine[copy,{dstar}]"):
                    if n in R:
                        con, s = R[n]
                        terms = row_terms(M, con)
                        charged = any(t in cst.get(x, ()) for x, _, _ in terms) if n.startswith(("dagp", "dags")) \
                            else None
                        rel[n] = dict(slack=s, rhs=con.RHS, sense=con.Sense, charges_t=charged,
                                      terms=[(x, round(a, 4), round(y, 4)) for x, a, y in terms][:40])
                info["rows"] = rel
            etable.append(info)
        etable.sort(key=lambda e: -e["s1_total"])
        parts = {}
        for d in range(mi.world):
            parts[d] = dict(options=sum(mi.busy(op, d).getValue() for op in cs.ops),
                            savings=sum(gp.LinExpr(mi.sav[op, d]).getValue() for op in cs.ops),
                            compute_engine=engines[f"compute,{d}"], copy=engines[f"copy,{d}"],
                            copy_src=engines[f"copy_src,{d}"])
        b = rep.breakdown
        res[name] = dict(signature=row["signature"], milp_run=row["milp"] * US, s1_run=row["s1"] * US, status=status,
                         T=Tstar, s1=rep.makespan * US, dstar=dstar, notes=notes,
                         s1_breakdown={k: v * US if isinstance(v, float) else v for k, v in b.items()},
                         families={f.op: dict(digits=[(x.axis, x.n, x.role, list(x.shift), x.zigzag)
                                                      for x in f.digits], merge=f.merge, kernel=f.kernel,
                                              routes=[list(r) for r in f.routes], option=pick.get(f.op))
                                   for f in prog.families},
                         params={w_: [x.axis for x in d] for w_, d in prog.params}, choice=dict(prog.choice),
                         gates=gates, S=S, F=F, engines=engines, parts=parts, chain=chain,
                         tight={k: v for k, v in tight.items()}, n_rows={k: sum(1 for n in R if n.startswith(k))
                                                                         for k in ("block", "slot", "dagp", "dags",
                                                                                   "dagi", "dagc", "engine",
                                                                                   "stream")},
                         waits=wl, wait_split=per_class, ce_split=ce_cls, ce_per_tensor=ce_t, edges=etable)
        json.dump(res[name], open(os.path.join(out_dir, f"diag_{name}.json"), "w"), indent=1, default=str)
        report(name, res[name])
        for v, lb, ub in bins:
            v.LB, v.UB = lb, ub
        mi.T.UB = tub
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        M.update()
    compare(res)


def report(name, r):
    b = r["s1_breakdown"]
    print(f"\n## {name} ({r['signature']}): MILP fixed T {r['T']:.1f} us (status {r['status']}; run "
          f"{r['milp_run']:.1f}); "
          f"S1 {r['s1']:.1f} us (run {r['s1_run']:.1f}); d* = {r['dstar']}", flush=True)
    print(f"S1 on d*: compute {b['compute']:.1f}, merge {b['merge']:.1f}, nccl {b['nccl']:.1f}, idle {b['idle']:.1f} = "
          f"wait comm {b['wait_comm']:.1f} + wait devices {b['wait_devices']:.1f}; ce {b['ce']:.1f}; launches "
          f"{b['kernels']}")
    p = r["parts"][r["dstar"]]
    print(f"MILP at d*: options {p['options']:.1f} - savings {p['savings']:.1f}; compute engine "
          f"{p['compute_engine']:.1f} (T - it = {r['T'] - p['compute_engine']:.1f}); copy {p['copy']:.1f}; copy_src "
          f"{p['copy_src']:.1f}")
    s = r["wait_split"]
    tot = sum(s.get(k, 0.0) for k in CLASSES)
    print(f"wait comm split: " + ", ".join(f"({k}) {s.get(k, 0.0):.1f}" for k in CLASSES) +
          f"; sum {tot:.1f} vs Report wait_comm {b['wait_comm']:.1f} (diff {tot - b['wait_comm']:.3e}); wait devices "
          f"(chain) {s.get('wait devices', 0.0):.1f}")
    c = r["ce_split"]
    print(f"CE split: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(c.items())) +
          f"; sum {sum(c.values()):.1f} vs Report ce {b['ce']:.1f} (diff {sum(c.values()) - b['ce']:.3e})")
    print(f"gates: pipe {r['gates']['pipe']}; overlap {r['gates']['overlap']}; yr {r['gates']['yr']}")
    print(f"tight rows: { {k: len(v) for k, v in r['tight'].items()} } of { r['n_rows'] }")
    print("MILP tight chain:")
    for h in r["chain"]:
        print(f"  {h['var']} = {h['value']:.1f}; {h.get('row')}; pred {h.get('pred')}; gap {h.get('gap', 0):.1f}")
    print("edges by S1 wait on d*:")
    for e in r["edges"][:20]:
        pr = "; ".join(f"block {x['block']:.1f} at d* {x['at_dstar']:.1f} per reader {x['per_reader_min']:.1f}-"
                       f"{x['per_reader_max']:.1f} tail {x['tail']:.1f} step {x['step']} {x['realization']} CE busy "
                       f"d* {x['busy_copy_dstar']:.1f}" for x in e.get("pairs", [])) or "-"
        rows = "; ".join(f"{n} slack {v['slack']:.1f}" + (f" charges t {v['charges_t']}" if v["charges_t"] is not None
                                                           else "") for n, v in e.get("rows", {}).items())
        print(f"  {e['edge']}: S1 {e['s1_total']:.1f} {e['s1']} | gate {e.get('gate')} | MILP S_c - F_p "
              f"{e.get('milp_gap')} | pairs: {pr} | rows: {rows}")


def compare(res):
    a, b = res["ulysses"], res["o"]
    print(f"\n## o against ulysses: MILP T {b['T']:.1f} vs {a['T']:.1f}; S1 {b['s1']:.1f} vs {a['s1']:.1f}")
    for op in sorted(set(a["families"]) | set(b["families"])):
        fa, fb = a["families"].get(op), b["families"].get(op)
        if fa is None or fb is None or any(fa[k] != fb[k] for k in ("digits", "merge", "kernel", "routes")):
            print(f"  {op}: o {fb and {k: fb[k] for k in ('digits', 'merge', 'kernel', 'routes')}} | ulysses "
                  f"{fa and {k: fa[k] for k in ('digits', 'merge', 'kernel', 'routes')}}")
    print(f"  params: o {b['params']} | ulysses {a['params']}; choice o {b['choice']} | ulysses {a['choice']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
