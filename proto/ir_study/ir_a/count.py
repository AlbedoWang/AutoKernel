"""IR-A space size, signature bound, objects to price and MILP size per case x mesh, by the formulas of space.py
substituted on the traced graph (no plan built, nothing priced; NOTES.md sections 3-6).

usage: count.py small|full OUT_JSON
Per op o: N_o schedules (space.count), sigma_o signature classes (space.signature_classes), N_o(n) / sigma_o(n) those
whose time level 1 has trip count n (they can share a nest of trip count n).  Graph level (G' = case.choice):
  log10 #programs   <= sum_o log10 N_o + (n-1) log10 2 (nests = contiguous runs of the topological order)
                       + sum_reads log10 3 (read level 0..2) + sum_partial-writes log10 5 ((0, home) | (1..2) x 2)
                       + sum_weights log10(1 + #shardable axes) + n log10 3 (kernel boundary per nest)
  log10 #signatures <= sum_o log10 sigma_o + (n-1) log10 2 + #edges log10 2 (a transfer inside / outside a loop)
                       + #weights log10 2 (resident / gathered)
  nest candidates   sum over contiguous runs S of 2..8 ops, sum_n prod_{o in S} N_o(n)   (sigma_o(n): class level)
  MILP (class level: one representative per signature class)
    x  = sum_o sigma_o;  z = class-level nest candidates;  y = sum_edges |L_p,t| |L_c,t| * 3 (layout classes of t
         at the producer / consumer, read level)
    rows = cover (one per op) + one per class with alternatives + sum_edges (|L_c,t| * 3 + |L_p,t| |L_c,t| * 3)
  linear nest encoding (NOTES.md section 7): a nest variable per (run, trip count n), a member copy x_{o,s,run} per
    class of trip count n, a pipeline bottleneck M_run >= tau_o; edges inside a run priced per member layout pair:
    nest_vars = sum_runs sum_n (2 + sum_{o in run} sigma_o(n) + sum_{e inside run} |L_p,t(n)| |L_c,t(n)|)
"""
import json
import math
import sys
import time

from proto.ir_study.common.cases import MESHES, WORLD, case, leaves
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import computed

WINDOW = 8          # the longest nest candidate counted (IR-0's window cap)


def layout_classes(g, op, t, classes):
    """the projections of op's signature classes onto the axes op reads / writes t with"""
    o = g.op_by_name(op)
    ren = o.spec.get("rename", {}).get(t, {})
    axes = {ren.get(x, x) for x in leaves(g, t)}
    return {(tuple((u, a & axes) for u, a in bind), frozenset(x for x in loops if x[0] in axes))
            for bind, loops in classes}


def out_of(cs, op, t):
    """op's output tensor that writes class t"""
    return next(x for x in cs.g.op_by_name(op).outputs if cs.class_of[x] == t)


def edge_layouts(cs, p, c, t, mesh, n):
    """(producer, consumer) layout classes of t among the classes of trip count n"""
    g = cs.g
    return (len(layout_classes(g, p, out_of(cs, p, t), S.signature_classes(g, mesh, p, n))),
            len(layout_classes(g, c, t, S.signature_classes(g, mesh, c, n))))


def per_case(cs, mesh):
    g = cs.g
    ops = computed(cs, cs.choice)
    F = S.factors(mesh)
    made = {cs.class_of[x]: op for op in ops for x in g.op_by_name(op).outputs}
    rows = {}
    for op in ops:
        cl = S.signature_classes(g, mesh, op)
        rows[op] = dict(N=S.count(g, mesh, op), sigma=len(cl), axes=len(S.split_axes(g, op)),
                        N1={n: S.count(g, mesh, op, n) for n in F},
                        sigma1={n: len(S.signature_classes(g, mesh, op, n)) for n in F}, classes=cl)
    edges = [(made[t], op, t) for op in ops for t in dict.fromkeys(g.op_by_name(op).inputs) if t in made]
    reads = sum(len(dict.fromkeys(g.op_by_name(op).inputs)) for op in ops)
    pwrites = sum(1 for op in ops for x in g.op_by_name(op).outputs if g.op_by_name(op).out_contract(x))
    weights = list(dict.fromkeys(t for op in ops for t in g.op_by_name(op).inputs if t in cs.params))
    wchoice = [1 + sum(1 for a in leaves(g, w) if not g.axes[a].has("inner") and g.axes[a].size % WORLD == 0)
               for w in weights]
    alts = [len(ns) for ns in cs.alternatives.values() if len(ns) > 1]
    n = len(ops)
    log_prog = (sum(math.log10(r["N"]) for r in rows.values()) + (n - 1) * math.log10(2) + reads * math.log10(3)
                + pwrites * math.log10(5) + sum(math.log10(c) for c in wchoice) + n * math.log10(3))
    log_sig = (sum(math.log10(r["sigma"]) for r in rows.values()) + (n - 1) * math.log10(2)
               + len(edges) * math.log10(2) + len(weights) * math.log10(2))
    cand_full = cand_class = nest_vars = 0
    runs = 0
    lay_n = {}
    for k in range(2, WINDOW + 1):
        for i in range(n - k + 1):
            run = ops[i:i + k]
            runs += 1
            cand_full += sum(math.prod(rows[o]["N1"][f] for o in run) for f in F)
            cand_class += sum(math.prod(rows[o]["sigma1"][f] for o in run) for f in F)
            for f in F:
                nest_vars += 2 + sum(rows[o]["sigma1"][f] for o in run)
                for p, c, t in edges:
                    if p in run and c in run:
                        if (p, c, t, f) not in lay_n:
                            lay_n[(p, c, t, f)] = edge_layouts(cs, p, c, t, mesh, f)
                        nest_vars += lay_n[(p, c, t, f)][0] * lay_n[(p, c, t, f)][1]
    lay = {(p, c, t): (len(layout_classes(g, p, out_of(cs, p, t), rows[p]["classes"])),
                       len(layout_classes(g, c, t, rows[c]["classes"]))) for p, c, t in edges}
    x = sum(r["sigma"] for r in rows.values())
    y = sum(lp * lc * 3 for lp, lc in lay.values())
    milp_rows = n + len(alts) + sum(lc * 3 + lp * lc * 3 for lp, lc in lay.values())
    return dict(ops=n, edges=len(edges), reads=reads, partial_writes=pwrites, weights=len(weights),
                g_alternatives=alts, log10_g=sum(math.log10(a) for a in alts),
                sum_N=sum(r["N"] for r in rows.values()), sum_sigma=x,
                log10_programs=log_prog, log10_signatures=log_sig, runs=runs,
                log10_nest_candidates_full=math.log10(cand_full), nest_candidates_class=cand_class,
                nest_vars_linear=nest_vars,
                milp_class=dict(x=x, z=cand_class, y=y, use=n, vars=x + cand_class + y + n, rows=milp_rows),
                edge_pairs_full=sum(rows[p]["N"] * rows[c]["N"] for p, c, _ in edges),
                per_op={op: {k: v for k, v in r.items() if k != "classes"} for op, r in rows.items()})


def main(size, out):
    res = {}
    for cn in ("C2", "C3", "C4"):
        cs = case(cn, size)
        for mesh in MESHES:
            t0 = time.time()
            r = per_case(cs, mesh)
            key = f"{cn} {'x'.join(str(n) for _, n in mesh) if len(mesh) > 1 else 'flat8'}"
            res[key] = r
            m = r["milp_class"]
            print(f"{key}: ops {r['ops']} edges {r['edges']} sumN {r['sum_N']:.3e} sumSigma {r['sum_sigma']} "
                  f"log10 programs {r['log10_programs']:.1f} signatures {r['log10_signatures']:.1f} "
                  f"G' x{10 ** r['log10_g']:.0f} nest cand full 10^{r['log10_nest_candidates_full']:.1f} "
                  f"class {r['nest_candidates_class']:.3e} linear nest vars {r['nest_vars_linear']:.3e} edge pairs full {r['edge_pairs_full']:.3e} | MILP class "
                  f"x {m['x']} z {m['z']:.3e} y {m['y']} vars {m['vars']:.3e} rows {m['rows']:.3e} "
                  f"({time.time() - t0:.1f} s)", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
