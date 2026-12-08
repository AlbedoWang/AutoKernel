"""Step 3 D, part 5 (diagnosis only; no rule, row or S1 change): why the searched plans' S1 communication wait is not in
the factored MILP.  Plans (C2 full, flat 8, h100x8 model values): A = d4/starts S1 rank 1, B = d4/nostart S1 rank 1,
C = D3's MILP-best plan; D = the d4/nostart plan S1 rejected.
  1. S1's critical path: from the critical device's last launch back along Node.after (what each start waited for);
     each link classified: compute / merge on the critical device; (i) a transfer the next link depends on (its
     latency is on the path); (ii) a transfer the next link waited behind in its copy-engine queue (CE queueing: the
     queued transfer, the op it feeds and when that op starts); (iii) another device's launch.
  2. S1 counterfactual (a subclass of cost._Run in this script, cost.py untouched): every device's CE queue ordered by
     its transfers' need -- the order of the first compute / merge launch on the receiving device that depends on it
     -- instead of the plan's (step, position).  And the plan's x fixed in the D4 factored MILP (the d4 pickle; options
     mapped as d2_build.py; weight starts, residents and fused edges fixed): T, the MILP lags of the critical path's
     transfers, and the slack of the CE prefix / interval rows on S1's critical device.
  3. Plan D: the launches S1 rejects and the families that put them in one kernel.
usage: python -P d5_diag.py PICKLE D3_JSON D4_STARTS_JSON D4_NOSTART_JSON  (README section 5 environment)"""
import sys
from collections import defaultdict

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common import cost
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.ir_c.factored import FMILP, Builder, FSpace
from proto.ir_study.ir_c.ir import Digit, Family, Program
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _d2_build():
    """d2_build.py (this directory) as a module: its map_family maps a family onto the factored options"""
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("d2_build", os.path.join(os.path.dirname(__file__), "d2_build.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


map_family = _d2_build().map_family

MESH = MESHES[0]


def program(pj):
    """a Program from search.program_json's form"""
    dig = lambda ds: tuple(Digit(d["axis"], d["n"], d["role"], tuple(d["shift"]), d["zigzag"]) for d in ds)
    fams = tuple(Family(f["op"], dig(f["digits"]), f["merge"], f["kernel"], tuple(tuple(r) for r in f["routes"]))
                 for f in pj["families"])
    return Program(fams, tuple((w, dig(ds)) for w, ds in pj["params"]), tuple(tuple(c) for c in pj["choice"]),
                   tuple(pj["fences"]))


class NeedOrdered(cost._Run):
    """S1 with every copy-engine queue ordered by its transfers' need (module docstring, item 2)"""

    def durations(self):
        super().durations()
        users = defaultdict(list)
        for k, nd in enumerate(self.nodes):
            for q in nd.deps:
                users[q].append(k)
        for k, nd in enumerate(self.nodes):
            if nd.kind == "ce":
                d = nd.res[0][1]
                need = [self.nodes[u].order for u in users[k] if self.nodes[u].kind in ("compute", "merge")
                        and ("compute", d) in self.nodes[u].res]
                nd.order = (min(need) if need else (float("inf"), 0)) + nd.order


def critical(rep, plan):
    """the critical path, latest first: [(node index, class)] and seconds per class"""
    nodes, crit = rep.nodes, rep.critical
    k = max((i for i, nd in enumerate(nodes) if any(d == crit for _, d in nd.res)), key=lambda i: nodes[i].finish)
    chain, per = [], defaultdict(float)
    nxt = None
    while k is not None:
        nd = nodes[k]
        if nd.kind in ("compute", "merge") and ("compute", crit) in nd.res:
            cls = "compute / merge on the critical device"
        elif nd.kind in ("ce", "nccl"):
            cls = "(i) dependency latency" if nxt is None or k in nodes[nxt].deps else "(ii) CE queueing"
        else:
            cls = "(iii) other devices"
        chain.append((k, cls))
        per[cls] += nd.dur
        nxt, k = k, nd.after
    return chain, per


def tensor_of(plan, nd):
    t = plan.tasks[nd.tasks[0]]
    return t.tensor if isinstance(t, (Move, Merge)) else t.op


def consumers(rep, plan, k):
    """(op, start) of the first launches on the receiving device that depend on node k"""
    out = []
    d = rep.nodes[k].res[0][1]
    for u, nd in enumerate(rep.nodes):
        if k in nd.deps and ("compute", d) in nd.res:
            out.append((tensor_of(plan, nd), nd.start))
    return sorted(out, key=lambda x: x[1])[:2]


def main(path, d3, d4s, d4n):
    import json
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    rows3 = json.load(open(d3))["rows_"]
    plans = {"A d4/starts S1 rank 1": json.load(open(d4s))["rows_"][0],
             "B d4/nostart S1 rank 1": json.load(open(d4n))["rows_"][0],
             "C D3 MILP-best": min((r for r in rows3 if r["s1"] is not None), key=lambda r: r["milp"])}
    bad = next(r for r in json.load(open(d4n))["rows_"] if r["s1"] is None)
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = 120
    builders = {}
    for name, row in plans.items():
        prog = program(row["program"])
        plan = lower(cs, MESH, prog)
        rep = price(cs, plan, m, tab, blocks)
        print(f"\n## {name}: MILP {row['milp'] * 1e3:.3f} ms (search), S1 {rep.makespan * 1e3:.3f} ms, critical device "
              f"{rep.critical}, breakdown wait comm {rep.breakdown['wait_comm'] * 1e6:.1f} us, wait devices "
              f"{rep.breakdown['wait_devices'] * 1e6:.1f} us, CE {rep.breakdown['ce'] * 1e6:.1f} us")
        chain, per = critical(rep, plan)
        print("critical path seconds per class (us): " + ", ".join(f"{c} {v * 1e6:.1f}" for c, v in per.items()))
        print("critical path, latest first (node: kind, what, devices, start-finish us, class):")
        for k, cls in chain:
            nd = rep.nodes[k]
            extra = ""
            if nd.kind == "ce":
                extra = f"; feeds {consumers(rep, plan, k)} (op, start s); order {nd.order}"
            print(f"  {k}: {nd.kind} {tensor_of(plan, nd)[:28]} {sorted({d for _, d in nd.res})} "
                  f"{nd.start * 1e6:.1f}-{nd.finish * 1e6:.1f} ({nd.dur * 1e6:.1f}) {cls}{extra}")
        crit_ce = [rep.nodes[k] for k, cls in chain if rep.nodes[k].kind == "ce"]
        q = [k for k, nd in enumerate(rep.nodes) if ("copy", rep.critical) in nd.res]
        print(f"copy-engine queue of device {rep.critical}: {len(q)} launches, busy "
              f"{sum(rep.nodes[k].dur for k in q) * 1e6:.1f} us; in plan order (tensor, start-finish us, first "
              f"consumer):")
        for k in sorted(q, key=lambda k: rep.nodes[k].order):
            nd = rep.nodes[k]
            print(f"  {tensor_of(plan, nd)[:28]} {nd.start * 1e6:.1f}-{nd.finish * 1e6:.1f} order {nd.order} feeds "
                  f"{consumers(rep, plan, k)[:1]}")
        try:
            alt = NeedOrdered(cs, plan, blocks).report()
            print(f"counterfactual (CE queues in need order): S1 {alt.makespan * 1e3:.3f} ms (was "
                  f"{rep.makespan * 1e3:.3f}), wait comm {alt.breakdown['wait_comm'] * 1e6:.1f} us (was "
                  f"{rep.breakdown['wait_comm'] * 1e6:.1f}), wait devices {alt.breakdown['wait_devices'] * 1e6:.1f}"
                  f" us, critical device {alt.critical}")
        except ValueError as e:
            print(f"counterfactual: not schedulable ({e})"[:300])
        # the plan's x in the D4 MILP
        pick, notes = {}, []
        for f in prog.families:
            r, note = map_family(fs, builders, f)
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
        M.optimize()
        print(f"D4 MILP with this x fixed: status {M.Status}, T {mi.T.X / US * 1e3 if M.SolCount else None:.3f} ms; "
              f"mapping notes {notes or '-'}")
        if M.SolCount:
            crit = rep.critical
            ce = [c for c in M.getConstrs() if c.ConstrName.startswith(("ceprefix", "ceinterval"))
                  and c.ConstrName.endswith(f",{crit}]")]
            sl = sorted((abs(c.Slack), c.ConstrName, c.RHS) for c in ce)    # a >= row's Slack is rhs - lhs <= 0
            tight = [(n, r) for s, n, r in sl if s < 1e-6]
            print(f"CE rows on device {crit}: {len(ce)}, tight {len(tight)} {tight[:6]}; smallest nonzero slacks (us): "
                  + ", ".join(f"{n} {s:.1f}" for s, n, _ in [x for x in sl if x[0] >= 1e-6][:4]))
            used = defaultdict(list)
            for (t, i, j), v in mi.y.items():
                if v.X > 0.5 and fs.pairs[t, i, j].busy:
                    lag = mi.lags(t, i, j, range(mi.world))
                    used[t].append((round(lag[0] * US, 1), round(lag[1] * US, 1),
                                    round(fs.pairs[t, i, j].busy.get(("copy", crit), 0.0) * US, 1)))
            on_path = {tensor_of(plan, rep.nodes[k]) for k, cls in chain if rep.nodes[k].kind in ("ce", "nccl")}
            for t in sorted(on_path):
                print(f"  MILP pair of {t[:28]} (blocking lag, tail lag, CE busy on {crit}; us): {used.get(t, '-')}")
            print(f"  F of the ops (us): " + ", ".join(f"{op} {mi.Fv[op].X:.0f}" for op in cs.ops
                                                      if op in pick and op.startswith(("einsum", "attention"))))
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
    # 3. the rejected plan
    prog = program(bad["program"])
    plan = lower(cs, MESH, prog)
    launches = defaultdict(list)
    for i, t in enumerate(plan.tasks):
        if isinstance(t, (Compute, Merge)):
            launches[(t.dev, t.kernel)].append(t)
    print(f"\n## D d4/nostart rejected plan (MILP {bad['milp'] * 1e3:.3f} ms): {bad.get('error')}")
    for (dev, k), ts in launches.items():
        if len(ts) > 1 and (any(not isinstance(t, Compute) or cs.g.op_by_name(t.op).kind in cost.CONTRACTING
                                for t in ts) or len({t.op for t in ts}) < len(ts)):
            print(f"  kernel {k} on device {dev}: " + "; ".join(
                f"{type(t).__name__} {getattr(t, 'op', None) or t.tensor} step {t.step}" for t in ts))
            if dev == 0:
                break
    groups = defaultdict(list)
    for f in prog.families:
        if f.kernel.startswith("group:"):
            groups[f.kernel].append(f)
    for g_, fs_ in groups.items():
        print(f"  fused group {g_}:")
        for f in fs_:
            o = cs.g.op_by_name(f.op)
            red = {x: sorted(o.out_contract(x)) for x in o.outputs}
            print(f"    {f.op} ({o.kind}) digits {[(d.axis, d.n, d.role) for d in f.digits]} merge {f.merge} "
                  f"reduced axes per output {red}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
