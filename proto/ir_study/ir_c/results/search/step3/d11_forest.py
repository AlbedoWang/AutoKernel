"""Step 3 D, part 11 (i): the forest encoding of the MILP (milp.forest_rows over milp.core_parts) on the real fusion
candidate graphs, against Kruskal and against D10's subset rows.  The candidate graph is milp.candidates() of CASE's
factored space (PICKLE, as priced); per connected 2-core part, N random instances (random.Random(SEED)): every edge
fused (f = 1) with a probability drawn per instance from [0.2, 1], w_e uniform in [0, 1).  Per instance:
  - new: the LP max sum w_e l_e, 0 <= l <= f, l under forest_rows (the code the MILP runs);
  - Kruskal: the max-weight forest of the fused edges (heaviest first, an edge kept when it joins two components);
  - old (parts of <= 16 ops): the same LP under D10's rows, sum of l over the edges inside S <= |S| - 1 for every op
    set S of the part holding >= |S| edges (milp._forest_sets of 00f7669, copied below as `old_rows`).
Required: |new - Kruskal| <= 1e-9 and |old - Kruskal| <= 1e-9 on every instance.  Also reported: the candidate graph
(edges, ops), its parallel edges (one op pair joined through two tensors), D10's 2-core parts (adjacency sets) against
core_parts', and per part what forest_rows adds (variables, rows).  Gurobi LP: one thread, FeasibilityTol and
OptimalityTol 1e-9.
usage: python -P d11_forest.py OUT.json PICKLE CASE N SEED  (README section 5 environment)"""
import itertools
import json
import random
import sys
import time
from collections import Counter, defaultdict

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FSpace
from proto.ir_study.ir_c.milp import candidates, core_parts, forest_rows

TOL = 1e-9


def old_parts(edges):
    """D10's 2-core parts (milp._forest_sets of 00f7669: adjacency sets, a pair of parallel edges counts once)"""
    adj = defaultdict(set)
    for e in edges:
        adj[e[1]].add(e[2])
        adj[e[2]].add(e[1])
    core = set(adj)
    while True:
        drop = {v for v in core if len(adj[v] & core) < 2}
        if not drop:
            break
        core -= drop
    out, seen = [], set()
    for v in sorted(core):
        if v in seen:
            continue
        part, todo = set(), [v]
        while todo:
            u = todo.pop()
            if u not in part:
                part.add(u)
                todo.extend(adj[u] & core)
        seen |= part
        out.append(sorted(part))
    return out


def old_rows(m, ops, edges, ell):
    """D10's rows on one part (milp._forest_sets of 00f7669, its loop body)"""
    n_rows = 0
    for n in range(2, len(ops) + 1):
        for S in itertools.combinations(sorted(ops), n):
            inside = [e for e in edges if e[1] in S and e[2] in S]
            if len(inside) >= n:
                m.addConstr(gp.quicksum(ell[e] for e in inside) <= n - 1)
                n_rows += 1
    return n_rows


def lp(ops, edges, rows):
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    m.Params.FeasibilityTol = TOL
    m.Params.OptimalityTol = TOL
    ell = {e: m.addVar(ub=1, name=f"l[{k}]") for k, e in enumerate(edges)}
    m.update()
    v0, r0 = m.NumVars, m.NumConstrs
    claimed = rows(m, ell)
    m.update()
    return m, ell, (m.NumVars - v0, m.NumConstrs - r0), claimed


def kruskal(ops, edges, f, w):
    root = {v: v for v in ops}

    def find(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v
    total, picked = 0.0, 0
    for e in sorted((e for e in edges if f[e]), key=lambda e: -w[e]):
        a, b = find(e[1]), find(e[2])
        if a != b and w[e] > 0:
            root[a] = b
            total += w[e]
            picked += 1
    return total, picked


def solve(m, ell, f, w):
    for e, v in ell.items():
        v.UB = f[e]
    m.setObjective(gp.quicksum(w[e] * v for e, v in ell.items()), GRB.MAXIMIZE)
    m.optimize()
    assert m.Status == GRB.OPTIMAL, m.Status
    return m.ObjVal


def main(out, path, case_name, n, seed):
    cs = case(case_name, "full")
    mach, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace.load(path, cs, mach, tab)
    edges = list(candidates(fs))
    load_s = time.time() - t0
    pairs = Counter(frozenset(e[1:]) for e in edges)
    parallel = [sorted(k) for k, c in pairs.items() if c > 1]
    parts = core_parts(edges)
    same_parts = sorted(map(tuple, old_parts(edges))) == sorted(tuple(v) for v, _ in parts)
    print(f"{case_name}: candidate graph {len(edges)} edges over {len({v for e in edges for v in e[1:]})} ops; "
          f"parallel edge pairs {len(parallel)} {parallel}; {len(parts)} 2-core parts, D10's parts the same: "
          f"{same_parts} (load + candidates {load_s:.1f} s)", flush=True)
    rng = random.Random(seed)
    res = dict(case=case_name, pickle=path, instances=n, seed=seed, tol=TOL, edges=len(edges), parallel=parallel,
               same_parts_as_d10=same_parts, parts=[])
    ok_all = True
    for k, (ops, es) in enumerate(parts):
        new, new_ell, new_size, claimed = lp(ops, es, lambda m, ell: forest_rows(m, ops, es, ell, k))
        old = lp(ops, es, lambda m, ell: old_rows(m, ops, es, ell)) if len(ops) <= 16 else None
        worst_new = worst_old = 0.0
        stats = Counter()
        t1 = time.time()
        for _ in range(n):
            p = rng.uniform(0.2, 1.0)
            f = {e: int(rng.random() < p) for e in es}
            w = {e: rng.random() for e in es}
            ref, picked = kruskal(ops, es, f, w)
            a = solve(new, new_ell, f, w)
            worst_new = max(worst_new, abs(a - ref))
            if old is not None:
                b = solve(old[0], old[1], f, w)
                worst_old = max(worst_old, abs(b - ref))
            stats["fused"] += sum(f.values())
            stats["picked"] += picked
            stats["cyclic"] += sum(f.values()) > picked
        ok = worst_new <= TOL and (old is None or worst_old <= TOL)
        ok_all &= ok
        row = dict(ops=ops, edges=[list(e) for e in es], n_ops=len(ops), n_edges=len(es),
                   added_variables=new_size[0], added_rows=new_size[1], forest_rows_returns=list(claimed),
                   old_rows=old[2][1] if old else None, worst_new_vs_kruskal=worst_new,
                   worst_old_vs_kruskal=worst_old if old else None, instances_with_a_fused_cycle=stats["cyclic"],
                   mean_fused=stats["fused"] / n, mean_forest=stats["picked"] / n, seconds=time.time() - t1, ok=ok)
        res["parts"].append(row)
        print(f"part {k}: {len(ops)} ops, {len(es)} edges; forest_rows adds {new_size[0]} variables, "
              f"{new_size[1]} rows (returns {claimed}); old rows {row['old_rows']}; {n} instances "
              f"({stats['cyclic']} with a cycle among the fused edges, mean {row['mean_fused']:.1f} fused, forest "
              f"{row['mean_forest']:.1f}): max |new - Kruskal| {worst_new:.2e}, max |old - Kruskal| "
              f"{row['worst_old_vs_kruskal']}; ok {ok}", flush=True)
    res["ok"] = ok_all
    json.dump(res, open(out, "w"), indent=1)
    print(f"\nall parts ok: {ok_all}")
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
