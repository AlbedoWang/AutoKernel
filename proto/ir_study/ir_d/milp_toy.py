"""A toy-size check of the IR-D search encoding (NOTES.md section 7.3): the typed-edge MILP of autokernel/search
(x per op type, need / y per tensor-type pair) plus loops as intervals of the canonical order, solved with Gurobi and
compared with brute force over the same cost model.  Validation of the encoding only: the prices are seeded random
numbers (the study prices nothing) and no time is reported.

Cost model (both sides).  Every op picks a type; an edge costs D(source type, destination type) of its tensor (0 when
equal).  Ops whose type binds a phase are covered by loops, disjoint intervals of the canonical order whose members all
bind it; ops without a phase are in none.  Outside loops a segment costs its compute plus the transfers into it.  A loop
costs max(A, (A + D_in) / 2): A its members' compute plus the transfers entering it, D_in the transfers between members,
which may overlap the loop's compute (the linear rows split D_in between the segments and the loop's interval row).

MILP: x[o,tau] (sum 1), need[e,lambda] >= sum x over the consumer types projecting to lambda, y[e,ls,ld] >= 0 with
sum_ls y = need[e,ld] and y <= sum x over the producer types projecting to ls; v[I] per interval with
sum_{I ∋ s} v[I] = sum x over the phased types of s; per edge beta_e + sum_{I ⊇ e} w[e,I] = sum D y,
w[e,I] <= M_e v[I] (the one big-M family); t_s >= compute_s + sum beta into s; sum_{s in I} t_s >= sum_{e in I} w[e,I];
min sum t_s.
"""
from __future__ import annotations

import itertools
import random

from proto.ir_study.ir_d.ir import mesh_factors, tensor_type
from proto.ir_study.ir_d.space import PHASES, generate


def toy_types(g, op, mesh, limit):
    """up to `limit` types of op: every factor on one axis in mesh order or none, at most one major chunk-2 phase"""
    out = []
    for t in generate(g, op, mesh, levels=1, chunks=(2,), rank=False):
        axes = [a for a, s in t.items() if any(f.on not in PHASES for f in s.factors)]
        ph = [f for s in t.values() for f in s.factors if f.on in PHASES]
        if len(axes) > 1 or any(s.zigzag or s.prefix for s in t.values()):
            continue
        if axes and [f.on for f in t[axes[0]].factors if f.on not in PHASES] != list(mesh_factors(mesh)):
            continue
        if ph and (ph[0].skew or t[next(a for a, s in t.items() if ph[0] in s.factors)].factors[0] != ph[0]):
            continue
        out.append(t)
    return out[:limit]


def problem(case, ops, mesh, seed, limit=6):
    """types, edges (producer, consumer, tensor class, producer output), prices"""
    g, rnd = case.g, random.Random(seed)
    types = {o: toy_types(g, o, mesh, limit) for o in ops}
    made = {case.class_of[t]: (o, t) for o in ops for t in g.op_by_name(o).outputs}
    E = [(made[t][0], o, t, made[t][1]) for o in ops for t in dict.fromkeys(g.op_by_name(o).inputs) if t in made]
    comp = {(o, i): rnd.uniform(1, 10) for o in ops for i in range(len(types[o]))}
    src = {e: [tensor_type(g, e[0], tau, e[3], output=True) for tau in types[e[0]]] for e in E}
    dst = {e: [tensor_type(g, e[1], tau, e[2]) for tau in types[e[1]]] for e in E}
    D = {}
    for e in E:
        for ls in set(src[e]):
            for ld in set(dst[e]):
                D[(e, ls, ld)] = 0.0 if ls == ld else rnd.uniform(1, 10)
    phased = {o: [any(f.on in PHASES for s in t.values() for f in s.factors) for t in types[o]] for o in ops}
    return dict(ops=list(ops), types=types, E=E, comp=comp, src=src, dst=dst, D=D, phased=phased)


def brute(P, picks=None):
    """the optimum over the type choices `picks` (default: all) and every loop cover"""
    ops, E = P["ops"], P["E"]
    pos = {o: i for i, o in enumerate(ops)}
    best = None
    for pick in picks or itertools.product(*(range(len(P["types"][o])) for o in ops)):
        ph = [P["phased"][o][k] for o, k in zip(ops, pick)]
        cost_e = {e: P["D"][(e, P["src"][e][pick[pos[e[0]]]], P["dst"][e][pick[pos[e[1]]]])] for e in E}
        for loops in _loop_sets(ph):
            of = {s: I for I in loops for s in range(I[0], I[1] + 1)}
            seg = {s: P["comp"][(o, pick[s])] for s, o in enumerate(ops)}
            inner = {I: 0.0 for I in loops}
            for e in E:
                c, p = pos[e[1]], pos[e[0]]
                if c in of and of.get(p) == of[c]:
                    inner[of[c]] += cost_e[e]
                else:
                    seg[c] += cost_e[e]
            total = sum(v for s, v in seg.items() if s not in of)
            for I in loops:
                A = sum(seg[s] for s in range(I[0], I[1] + 1))
                total += max(A, (A + inner[I]) / 2)
            best = total if best is None else min(best, total)
    return best


def _loop_sets(ph):
    """the ways to cover the phased positions by disjoint intervals of phased positions"""
    runs, i = [], 0
    while i < len(ph):
        if ph[i]:
            j = i
            while j + 1 < len(ph) and ph[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    per_run = []
    for a, b in runs:
        opts = []
        for cuts in itertools.product((False, True), repeat=b - a):
            ivs, lo = [], a
            for k, cut in enumerate(cuts):
                if cut:
                    ivs.append((lo, a + k))
                    lo = a + k + 1
            ivs.append((lo, b))
            opts.append(ivs)
        per_run.append(opts)
    for combo in itertools.product(*per_run):
        yield [I for ivs in combo for I in ivs]


def milp(P, fix=None, threads=1):
    """(optimum, variables, constraints); fix: one type index per op"""
    import gurobipy as gp
    from gurobipy import GRB
    ops, E = P["ops"], P["E"]
    n, pos = len(ops), {o: i for i, o in enumerate(ops)}
    env = gp.Env(params={"OutputFlag": 0, "Threads": threads})
    m = gp.Model(env=env)
    x = {(o, k): m.addVar(vtype=GRB.BINARY) for o in ops for k in range(len(P["types"][o]))}
    for o in ops:
        m.addConstr(gp.quicksum(x[(o, k)] for k in range(len(P["types"][o]))) == 1)
    for o, k in zip(ops, fix or ()):
        x[(o, k)].LB = 1
    flow = {}
    for e in E:
        p, c = e[0], e[1]
        need = {ld: m.addVar(ub=1) for ld in set(P["dst"][e])}
        for k, ld in enumerate(P["dst"][e]):
            m.addConstr(need[ld] >= x[(c, k)])
        have = {ls: gp.quicksum(x[(p, k)] for k, l in enumerate(P["src"][e]) if l == ls) for ls in set(P["src"][e])}
        y = {(ls, ld): m.addVar(ub=1) for ls in have for ld in need}
        for ld in need:
            m.addConstr(gp.quicksum(y[(ls, ld)] for ls in have) == need[ld])
        for (ls, ld), v in y.items():
            m.addConstr(v <= have[ls])
        flow[e] = gp.quicksum(P["D"][(e, ls, ld)] * v for (ls, ld), v in y.items())
    intervals = [(i, j) for i in range(n) for j in range(i, n)]
    v = {I: m.addVar(vtype=GRB.BINARY) for I in intervals}
    for s, o in enumerate(ops):
        m.addConstr(gp.quicksum(v[I] for I in intervals if I[0] <= s <= I[1]) ==
                    gp.quicksum(x[(o, k)] for k, f in enumerate(P["phased"][o]) if f))
    beta = {e: m.addVar() for e in E}
    big = {e: max(P["D"][k] for k in P["D"] if k[0] == e) for e in E}
    w = {}
    for e in E:
        lo, hi = sorted((pos[e[0]], pos[e[1]]))
        inside = [I for I in intervals if I[0] <= lo and hi <= I[1]]
        for I in inside:
            w[(e, I)] = m.addVar()
            m.addConstr(w[(e, I)] <= big[e] * v[I])
        m.addConstr(beta[e] + gp.quicksum(w[(e, I)] for I in inside) == flow[e])
    t = [m.addVar() for _ in ops]
    for s, o in enumerate(ops):
        comp = gp.quicksum(P["comp"][(o, k)] * x[(o, k)] for k in range(len(P["types"][o])))
        m.addConstr(t[s] >= comp + gp.quicksum(beta[e] for e in E if pos[e[1]] == s))
    for I in intervals:
        m.addConstr(gp.quicksum(t[s] for s in range(I[0], I[1] + 1)) >=
                    gp.quicksum(w[(e, J)] for (e, J) in w if J == I))
    m.setObjective(gp.quicksum(t), GRB.MINIMIZE)
    m.optimize()
    return m.ObjVal, m.NumVars, m.NumConstrs
