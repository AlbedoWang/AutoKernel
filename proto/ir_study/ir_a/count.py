"""IR-A space size, signature bound, objects to price and MILP size per case x mesh, by the formulas of space.py
substituted on the traced graph (no plan built, nothing priced; NOTES.md sections 3-6, 10.4).

usage: count.py small|full OUT_JSON [CASE ...]      (default C2 .. C7; every number with sums off and on)
Per op o: N_o schedules (space.count), sigma_o signature classes (space.signature_classes), N_o(n) / sigma_o(n) those
whose time level 1 has trip count n (they can share a nest of trip count n).  sums: the extension `sumsplit` in the
bounds (space.py).  Per G' (its op set in topological order, n ops; its resident choices):
  log10 #programs   <= sum_o log10 N_o + (n-1) log10 2 (nests = contiguous runs of the topological order)
                       + sum_reads log10 3 (read level 0..2) + sum_partial-writes log10 6 (left to the reader |
                       (0, home) | (1..2) x {home, next}) + sum_weights log10(1 + #shardable axes) (a weight: a parameter
                       read or a resident class G' takes) + n log10 3 (kernel boundary per nest)
  log10 #signatures <= sum_o log10 sigma_o + (n-1) log10 2 + #edges log10 2 (a transfer inside / outside a loop)
                       + #weights log10 2 (resident / gathered)
  spec = G' = case.choice; union = every G' the e-graph admits (gprimes): #programs = sum over G' (a sum of
  disjoint spaces: different op sets), likewise #signatures.
Objects and MILP (class level: one representative per signature class) over an op set U (spec: G' = case.choice;
union: the ops of any G'), its edges E (producer, consumer, class) inside some G' and its runs (contiguous runs of 2..8
ops of some G''s topological order):
    x = sum_{o in U} sigma_o;  y = sum_E 3 |L_p,t| |L_c,t| (layout classes of t at producer / consumer x read level)
    z = sum_runs sum_n prod_{o in run} sigma_o(n) (nest candidates, product encoding: not a variable count);
    use = |U|;  vars (no nests) = x + y + use (+ union: sum over resident classes of 1 + #shardable axes: placement)
    rows (no nests) = |U| (cover) + G' rows + sum_{(c, t) read} 3 |L_c,t| (satisfy) + sum_E 3 |L_p,t| |L_c,t|
        (available)
        G' rows: spec one per class with alternatives; union one per class with a choice (several producers in U or a
        resident) plus one `need` row per (reader in U, such class), plus one placement row per resident class
  linear nest encoding (section 6.1): nest_vars = sum_runs sum_n (2 + sum_{o in run} sigma_o(n)
                                                                     + sum_{e inside run} |L_p,t(n)| |L_c,t(n)|)
    vars with nests = vars + nest_vars;  rows with nests <= rows + 3 nest_vars (member, pipeline, satisfy, available)
"""
import json
import math
import sys
import time

from proto.ir_study.common.cases import MESHES, WORLD, case, leaves
from proto.ir_study.ir_a import space as S
from proto.ir_study.ir_a.ir import computed

WINDOW = 8          # the longest nest candidate counted (IR-0's window cap)
RESIDENT = None     # a class G' takes as its resident parameter (gprimes)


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


def gprimes(cs):
    """every G' the e-graph admits: (its ops in case order, the classes it takes as resident parameters).  From the
    case outputs, every needed class takes one of its producers or (a class with a resident) its resident; an op is
    chosen for every class it writes (plan.py)"""
    g, res = cs.g, cs.g.extraction.residents
    writes = {n: [cs.class_of[x] for x in g.op_by_name(n).outputs] for n in cs.ops}
    out = set()

    def walk(assign, todo):
        while todo and (todo[0] in assign or todo[0] not in cs.alternatives):
            todo = todo[1:]
        if not todo:
            ops = {n for n in assign.values() if n is not RESIDENT}
            out.add((tuple(n for n in cs.ops if n in ops), frozenset(c for c, n in assign.items() if n is RESIDENT)))
            return
        t, rest = todo[0], todo[1:]
        if t in res:
            walk({**assign, t: RESIDENT}, rest)
        for n in cs.alternatives[t]:
            if all(assign.get(c, n) == n for c in writes[n]):
                walk({**assign, **{c: n for c in writes[n]}}, rest + list(g.op_by_name(n).inputs))
    walk({}, list(cs.outputs))
    return sorted(out)


def edges_of(cs, ops):
    made = {cs.class_of[x]: op for op in ops for x in cs.g.op_by_name(op).outputs}
    return [(made[t], op, t) for op in ops for t in dict.fromkeys(cs.g.op_by_name(op).inputs) if t in made]


def runs_of(ops):
    return {tuple(ops[i:i + k]) for k in range(2, WINDOW + 1) for i in range(len(ops) - k + 1)}


def shardable(g, w):
    return sum(1 for a in leaves(g, w) if not g.axes[a].has("inner") and g.axes[a].size % WORLD == 0)


def logs(cs, ops, resid, rows):
    """(log10 #programs, log10 #signatures) of one G'"""
    g, n = cs.g, len(ops)
    weights = list(dict.fromkeys(t for op in ops for t in g.op_by_name(op).inputs if t in cs.params or t in resid))
    reads = sum(len(dict.fromkeys(g.op_by_name(op).inputs)) for op in ops)
    pwrites = sum(1 for op in ops for x in g.op_by_name(op).outputs if g.op_by_name(op).out_contract(x))
    prog = (sum(math.log10(rows[o]["N"]) for o in ops) + (n - 1) * math.log10(2) + reads * math.log10(3)
            + pwrites * math.log10(6) + sum(math.log10(1 + shardable(g, w)) for w in weights) + n * math.log10(3))
    sig = (sum(math.log10(rows[o]["sigma"]) for o in ops) + (n - 1) * math.log10(2)
           + len(edges_of(cs, ops)) * math.log10(2) + len(weights) * math.log10(2))
    return prog, sig


def log_sum(xs):
    m = max(xs)
    return m + math.log10(math.fsum(10 ** (x - m) for x in xs))


class _Counter:
    def __init__(self, cs, mesh, sums):
        self.cs, self.g, self.mesh, self.sums = cs, cs.g, mesh, sums
        self.F = S.factors(mesh)
        self.rows, self.lay, self.lay_n = {}, {}, {}

    def row(self, op):
        if op not in self.rows:
            g, mesh, sums = self.g, self.mesh, self.sums
            cl = S.signature_classes(g, mesh, op, sums=sums)
            self.rows[op] = dict(N=S.count(g, mesh, op, sums=sums), sigma=len(cl),
                                 axes=len(S.split_axes(g, op, sums)), classes=cl,
                                 N1={n: S.count(g, mesh, op, n, sums) for n in self.F},
                                 sigma1={n: len(S.signature_classes(g, mesh, op, n, sums)) for n in self.F})
        return self.rows[op]

    def layouts(self, p, c, t, n=None):
        """(|L_p,t|, |L_c,t|) over all classes (n None) or those of trip count n"""
        key = (p, c, t, n)
        if key not in self.lay:
            cp = self.row(p)["classes"] if n is None else S.signature_classes(self.g, self.mesh, p, n, self.sums)
            cc = self.row(c)["classes"] if n is None else S.signature_classes(self.g, self.mesh, c, n, self.sums)
            self.lay[key] = (len(layout_classes(self.g, p, out_of(self.cs, p, t), cp)),
                             len(layout_classes(self.g, c, t, cc)))
        return self.lay[key]

    def solver(self, ops, edges, runs):
        """objects to price and the class-level MILP over op set `ops`, edges and nest runs"""
        F, rows = self.F, {o: self.row(o) for o in ops}
        x = sum(r["sigma"] for r in rows.values())
        y = sum(3 * lp * lc for lp, lc in (self.layouts(*e) for e in edges))
        read = {(c, t): p for p, c, t in edges}         # satisfy rows: per (consumer, class), whichever producer
        satisfy = sum(3 * self.layouts(p, c, t)[1] for (c, t), p in read.items())
        by_consumer = {}
        for e in edges:
            by_consumer.setdefault(e[1], []).append(e)
        cand_full = cand_class = nest_vars = 0
        for run in runs:
            inside = [e for c in run for e in by_consumer.get(c, ()) if e[0] in run]
            for n in F:
                cand_full += math.prod(rows[o]["N1"][n] for o in run)
                cand_class += math.prod(rows[o]["sigma1"][n] for o in run)
                nest_vars += 2 + sum(rows[o]["sigma1"][n] for o in run) + sum(
                    math.prod(self.layouts(*e, n)) for e in inside)
        return dict(ops=len(ops), edges=len(edges), runs=len(runs), sum_N=sum(r["N"] for r in rows.values()),
                    sum_sigma=x, y=y, satisfy_rows=satisfy, available_rows=y, nest_candidates_class=cand_class,
                    log10_nest_candidates_full=math.log10(cand_full) if cand_full else None, nest_vars_linear=nest_vars,
                    edge_pairs_full=sum(rows[p]["N"] * rows[c]["N"] for p, c, _ in edges))


def per_case(cs, mesh, sums):
    k = _Counter(cs, mesh, sums)
    g = cs.g
    spec = computed(cs, cs.choice)
    out = dict(spec=k.solver(spec, edges_of(cs, spec), runs_of(spec)))
    sp = out["spec"]
    alts = [c for c, ns in cs.alternatives.items() if len(ns) > 1]
    sp["log10_programs"], sp["log10_signatures"] = logs(cs, spec, frozenset(), k.rows)
    sp["milp_vars"] = sp["sum_sigma"] + sp["y"] + sp["ops"]
    sp["milp_rows"] = sp["ops"] + len(alts) + sp["satisfy_rows"] + sp["available_rows"]
    gps = gprimes(cs)
    U = [o for o in cs.ops if any(o in ops for ops, _ in gps)]
    edges = sorted({e for ops, _ in gps for e in edges_of(cs, ops)})
    runs = set().union(*(runs_of(ops) for ops, _ in gps))
    un = out["union"] = k.solver(U, edges, runs)
    ls = [logs(cs, ops, r, k.rows) for ops, r in gps]
    un["gprimes"], un["log10_programs"], un["log10_signatures"] = len(gps), log_sum([a for a, _ in ls]), log_sum(
        [b for _, b in ls])
    resident = sorted(set().union(*(r for _, r in gps)))
    choice = [c for c in {cs.class_of[x] for o in U for x in g.op_by_name(o).outputs}
              if len([n for n in cs.alternatives[c] if n in U]) + (c in resident) > 1]
    need = sum(1 for o in U for t in dict.fromkeys(g.op_by_name(o).inputs) if t in choice)
    place = sum(1 + shardable(g, c) for c in resident)
    un.update(resident_classes=len(resident), choice_classes=len(choice), need_rows=need)
    un["milp_vars"] = un["sum_sigma"] + un["y"] + un["ops"] + place
    un["milp_rows"] = un["ops"] + len(choice) + need + len(resident) + un["satisfy_rows"] + un["available_rows"]
    for x in (sp, un):
        x["milp_vars_nests"], x["milp_rows_nests_bound"] = (x["milp_vars"] + x["nest_vars_linear"],
                                                            x["milp_rows"] + 3 * x["nest_vars_linear"])
    out["per_op"] = {op: {key: v for key, v in r.items() if key != "classes"} for op, r in k.rows.items()}
    return out


def main(size, out, cases):
    res = {}
    for cn in cases:
        cs = case(cn, size)
        for mesh in MESHES:
            for sums in (False, True):
                t0 = time.time()
                r = per_case(cs, mesh, sums)
                key = f"{cn} {'x'.join(str(n) for _, n in mesh) if len(mesh) > 1 else 'flat8'}{' sums' if sums else ''}"
                res[key] = r
                for part in ("spec", "union"):
                    x = r[part]
                    print(f"{key} {part}: ops {x['ops']} edges {x['edges']} runs {x['runs']} "
                          f"{'G-primes ' + str(x['gprimes']) + ' ' if part == 'union' else ''}"
                          f"sumN {x['sum_N']:.3e} sumSigma {x['sum_sigma']} log10 programs {x['log10_programs']:.1f} "
                          f"signatures {x['log10_signatures']:.1f} y {x['y']} nest class {x['nest_candidates_class']:.3e} "
                          f"nest full 10^{x['log10_nest_candidates_full']:.1f} linear nest vars "
                          f"{x['nest_vars_linear']:.3e} edge pairs full {x['edge_pairs_full']:.3e} | MILP vars "
                          f"{x['milp_vars']:.3e} rows {x['milp_rows']:.3e}, with nests vars {x['milp_vars_nests']:.3e} "
                          f"rows <= {x['milp_rows_nests_bound']:.3e}", flush=True)
                print(f"{key}: {time.time() - t0:.1f} s", flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["C2", "C3", "C4", "C5", "C6", "C7"])
