"""S3 of the IR C search plan, part 2: the MILP over a priced space (price.Space), on Gurobi.  Objective min T, a
relaxation of S1's timeline (critical path + per device and engine busy sums); search.py re-ranks its pool by S1.

  x[o, r]       binary: op o takes option r; sum_r x = use[o] (1 for an op every G' computes)
  use, mat      G' as IR-0's optional ops (autokernel/search/milp.py:364-441): per class avail = its used producers +
                its resident weight (mat) + 1 for a case input or weight, <= 1, == 1 for a case output; an op's input
                classes available; a resident only with a reader
  z[w, k]       binary: weight w starts at placement k (sum = 1, = mat for a resident)
  need[t, j]    >= every x of a reader option with need class j, <= their sum (milp.py:569-579): readers with one
                need class share one transfer
  y[t, i, j]    sum_i y = need[t, j], y <= the selection of producer class i: the transfer and folds priced once
                (a chain producer's partial passing and folds: once per selected producer class, Space.own)
  w[t, c, i, j] the pair reader c sees (precedence): w <= y, sum_i w = c's options with need class j
  pipe[t, p, c] = the w of pipelinable pairs; indicator pipe = 0 (and both ops used): S_c >= F_p + lag;
                pipe = 1: S_c >= S_p + first_p + lag and F_c >= F_p + last_c (first / last: the option's shortest
                first / last task over devices)
  f[t, p, c]    fusion of a contraction-free edge: only over fusable pairs (Space.fusable); convexity: <= f of every
                edge on another directed path p -> c (0 when one is not fusable); search mode: = the largest value
                those rows allow (savings only lower T, and equal-T fusion variants would fill the pool)
  savings       per device, from both the duration rows and the compute-stream resource rows: a fused read
                (reads / hbm.peak, <= M f), a write all of whose readers are fused (fall <= f[t, p, c] + 1 - use[c]
                for every reader c, 0 for a case output; writes / hbm.peak), a launch per consumer task for every
                edge of a spanning forest of the fused edges (l <= f; sum of l over the edges inside a vertex set S
                <= |S| - 1 on the 2-cores of the candidate graph: S1 saves (kernel size - 1) launches)
  S, F, T       F_o >= S_o + o's busy on device d - its savings on d (every d); T >= F_o; T >= every device's
                compute-stream sum (options + NCCL + folds - savings) and copy-engine sum (CE); a case output's
                contract fetch: T >= F_p + lag.  Times in microseconds (US).
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import replace

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import Mesh
from proto.ir_study.ir_c.ir import Program
from proto.ir_study.ir_c.price import CONTRACT

US = 1e6                        # every time in microseconds: seconds sit at Gurobi's 1e-6 feasibility tolerance


class MILP:
    def __init__(self, space, fused=None, threads=8):
        """fused: None (search mode) or the set of candidate edges (t, p, c) a fixed program fuses"""
        S, cs = space, space.case
        self.space = S
        m = self.m = gp.Model("ir_c")
        m.Params.Threads = threads
        self.world = Mesh(S.mesh).world
        devs = range(self.world)
        ops = list(cs.ops)
        x = self.x = {(op, r): m.addVar(vtype=GRB.BINARY, name=f"x[{op},{r}]")
                      for op in ops for r in range(len(S.options[op]))}
        use = self.use = {op: m.addVar(vtype=GRB.BINARY, name=f"use[{op}]") if op in S.optional else 1 for op in ops}
        for op in ops:
            m.addConstr(gp.quicksum(x[op, r] for r in range(len(S.options[op]))) == use[op], name=f"cover[{op}]")
        self._gprime(cs, use)
        self.z = {(w, k): m.addVar(vtype=GRB.BINARY, name=f"z[{w},{k}]")
                  for w, ks in S.placements.items() for k in range(len(ks))}
        for w, ks in S.placements.items():
            m.addConstr(gp.quicksum(self.z[w, k] for k in range(len(ks))) == self.mat.get(w, 1), name=f"place[{w}]")
        self._transfers(S)
        self.Sv = {op: m.addVar(name=f"S[{op}]") for op in ops}
        self.Fv = {op: m.addVar(name=f"F[{op}]") for op in ops}
        self.T = m.addVar(name="T")
        self.sav = {(op, d): gp.LinExpr() for op in ops for d in devs}
        self._fusion(S, fused)
        for op in ops:
            for d in devs:
                m.addConstr(self.Fv[op] >= self.Sv[op] + self.busy(op, d) - self.sav[op, d], name=f"dur[{op},{d}]")
            m.addConstr(self.T >= self.Fv[op])
        self._precedence(S)
        self.engine = {}
        for d in devs:
            self.engine["compute", d] = gp.quicksum(self.busy(op, d) - self.sav[op, d] for op in ops)
            self.engine["copy", d] = gp.LinExpr()
        for (t, i, j), pr in S.pairs.items():
            for (eng, d), s in pr.busy.items():
                self.engine[eng, d] += s * US * self.y[t, i, j]
        for (t, i), own in S.own.items():
            for (eng, d), s in own.items():
                self.engine[eng, d] += s * US * self.sel(t, i)
        for (eng, d), e in self.engine.items():
            m.addConstr(self.T >= e, name=f"engine[{eng},{d}]")
        if fused is None:
            m.setObjective(self.T, GRB.MINIMIZE)
        else:                       # T3: T first, then the savings the fixed fusion allows (terms at their values)
            m.ModelSense = GRB.MINIMIZE
            m.setObjectiveN(self.T, 0, priority=1)
            m.setObjectiveN(-gp.quicksum(self.sav.values()), 1, priority=0)

    def busy(self, op, d):
        return gp.quicksum(self.x[op, r] * opt.dur(d) * US for r, opt in enumerate(self.space.options[op]))

    # ---- G'
    def _gprime(self, cs, use):
        m, g = self.m, self.space.g
        res = self.space.residents
        self.mat = {w: m.addVar(vtype=GRB.BINARY, name=f"mat[{w}]") for w in res.values()}
        classes = {t for op in cs.ops for t in g.op_by_name(op).inputs} | set(cs.outputs)
        classes |= {cs.class_of[o] for op in cs.ops for o in g.op_by_name(op).outputs}
        avail = {}
        for c in classes:
            avail[c] = gp.quicksum(use[p] for p in cs.alternatives.get(c, ())) + (self.mat[res[c]] if c in res else 0) \
                + int(c in cs.inputs or c in cs.params)
            m.addConstr(avail[c] <= 1, name=f"avail[{c}]")
            if c in cs.outputs:
                m.addConstr(avail[c] == 1, name=f"required[{c}]")
        for op in cs.ops:
            for c in dict.fromkeys(g.op_by_name(op).inputs):
                m.addConstr(use[op] <= avail[c], name=f"input[{op},{c}]")
        for c, w in res.items():
            m.addConstr(self.mat[w] <= gp.quicksum(use[op] for op in self.space.readers(c)), name=f"resident[{c}]")

    def sel(self, t, i):
        out = []
        for kind, name, k in self.space.prod[t][i]:
            if kind == "op":
                out.append(self.x[name, k])
            elif kind == "place":
                out.append(self.z[name, k])
            else:
                return 1
        return gp.quicksum(out)

    # ---- need, y, w
    def _transfers(self, S):
        m = self.m
        self.y, self.w, self.X = {}, {}, {}
        for t in S.prod:
            for j, users in S.need[t].items():
                if users[0][0] == CONTRACT:
                    nd = 1
                else:
                    xs = [self.x[c, r] for _, c, r in users]
                    nd = m.addVar(ub=1, name=f"need[{t},{len(self.y)}]")
                    for v in xs:
                        m.addConstr(nd >= v)
                    m.addConstr(nd <= gp.quicksum(xs))
                ys = {i: m.addVar(ub=1) for i in S.prod[t]}
                m.addConstr(gp.quicksum(ys.values()) == nd)
                for i, v in ys.items():
                    m.addConstr(v <= self.sel(t, i))
                    self.y[t, i, j] = v
                readers = {c for _, c, _ in users}
                for c in readers:
                    X = gp.quicksum(self.x[c, r] for _, c2, r in users if c2 == c) if c != t else 1
                    self.X[t, c, j] = X
                    for i in S.prod[t]:
                        if len(readers) == 1:
                            self.w[t, c, i, j] = self.y[t, i, j]
                        else:
                            self.w[t, c, i, j] = m.addVar(ub=1)
                            m.addConstr(self.w[t, c, i, j] <= self.y[t, i, j])
                    if len(readers) > 1:
                        m.addConstr(gp.quicksum(self.w[t, c, i, j] for i in S.prod[t]) == X)

    def needs_of(self, t, c):
        return [j for j in self.space.need[t] if (t, c, j) in self.X]

    # ---- time
    def both(self, p, c):
        """1 when both ops are used (a binary, or the constant 1)"""
        a, b = self.use[p], self.use.get(c, 1)
        if isinstance(a, int) or isinstance(b, int):
            return b if isinstance(a, int) else a
        v = self.m.addVar(vtype=GRB.BINARY)
        self.m.addConstr(v <= a)
        self.m.addConstr(v <= b)
        self.m.addConstr(v >= a + b - 1)
        return v

    def _precedence(self, S):
        m, cs = self.m, S.case
        first = {op: gp.quicksum(self.x[op, r] * o.first * US for r, o in enumerate(S.options[op])) for op in cs.ops}
        last = {op: gp.quicksum(self.x[op, r] * o.last * US for r, o in enumerate(S.options[op])) for op in cs.ops}
        self.pipe = {}
        for t in S.prod:
            for c in S.readers(t) + ([t] if t in cs.outputs else []):       # t itself: the case output contract
                js = self.needs_of(t, c)
                start = self.Sv[c] if c != t else self.T
                by = defaultdict(list)
                for i, srcs in S.prod[t].items():
                    by[srcs[0][1] if srcs[0][0] == "op" else None].append(i)
                for p, I in by.items():
                    lag = gp.quicksum(S.pairs[t, i, j].lag * US * self.w[t, c, i, j] for i in I for j in js)
                    if p is None:                                   # a case input or a weight: there at time 0
                        m.addConstr(start >= lag)
                        continue
                    pp = [(i, j) for i in I for j in js if S.pairs[t, i, j].pipelinable]
                    active = self.both(p, c) if c != t else self.use[p]
                    if pp:
                        pipe = self.pipe[t, p, c] = m.addVar(vtype=GRB.BINARY, name=f"pipe[{t},{p},{c}]")
                        m.addConstr(pipe == gp.quicksum(self.w[t, c, i, j] for i, j in pp))
                        q0 = m.addVar(vtype=GRB.BINARY)
                        m.addConstr(q0 == active - pipe)
                        m.addConstr((q0 == 1) >> (start - self.Fv[p] - lag >= 0))
                        m.addConstr((pipe == 1) >> (start - self.Sv[p] - first[p] - lag >= 0))
                        m.addConstr((pipe == 1) >> (self.Fv[c] - self.Fv[p] - last[c] >= 0))
                    elif isinstance(active, int):
                        m.addConstr(start - self.Fv[p] - lag >= 0)
                    else:
                        m.addConstr((active == 1) >> (start - self.Fv[p] - lag >= 0))

    # ---- fusion
    def _fusion(self, S, fused):
        m, cs = self.m, S.case
        hbm, launch = S.m.memories["hbm"].peak / US, S.blocks.launch * US
        cand = self.cand = candidates(S)
        f = self.f = {e: m.addVar(vtype=GRB.BINARY, name=f"f[{e}]") for e in cand}
        fw = {e: gp.quicksum(self.w[e[0], e[2], i, j] for i, j in pairs) for e, pairs in cand.items()}
        edges = [(t, p, c) for t in S.prod for c in S.readers(t) for p in cs.alternatives.get(t, ()) if S.options[p]]
        out = defaultdict(list)
        for e in edges:
            out[e[1]].append(e)
        for e in cand:
            m.addConstr(f[e] <= fw[e])
            paths = [q for q in _paths(out, e[1], e[2]) if q != [e]]
            free = True
            for q in paths:
                relax = gp.quicksum(1 - self.use[o] for o in {a[2] for a in q[:-1]} if o in S.optional)
                free = free and not any(a[2] in S.optional for a in q[:-1])
                for a in q:
                    m.addConstr(f[e] <= (f[a] if a in f else 0) + relax)
                free = free and all(a in f for a in q)
            if fused is None and free:
                m.addConstr(f[e] >= fw[e] - gp.quicksum(1 - f[a] for q in paths for a in q))
        if fused is not None:
            for e in cand:
                f[e].lb = f[e].ub = int(e in fused)
            if set(fused) - set(cand):
                raise ValueError(f"the program fuses edges the space cannot fuse: {sorted(set(fused) - set(cand))}")
        ell = {e: m.addVar(ub=1, name=f"l[{e}]") for e in cand}
        for e in cand:
            m.addConstr(ell[e] <= f[e])
        for S_, E_ in _forest_sets(list(cand)):
            m.addConstr(gp.quicksum(ell[e] for e in E_) <= len(S_) - 1)
        fall = {}
        for t, p, _ in cand:
            if (t, p) in fall:
                continue
            v = fall[t, p] = m.addVar(ub=0 if t in cs.outputs else 1, name=f"fall[{t},{p}]")
            for c in S.readers(t):
                m.addConstr(v <= (f[t, p, c] if (t, p, c) in f else 0) + 1 - self.use[c])
        self.saving = {}                # ("read" | "launch", edge, d) / ("write", (t, p), d) -> variable
        for d in range(self.world):
            for e in cand:
                t, p, c = e
                cap = [(o.reads[t][d] / hbm, o.tasks[d] * launch) for o in S.options[c]]
                sr = self.saving["read", e, d] = m.addVar(name=f"sr[{e},{d}]")
                sl = self.saving["launch", e, d] = m.addVar(name=f"sl[{e},{d}]")
                m.addConstr(sr <= gp.quicksum(self.x[c, r] * a for r, (a, _) in enumerate(cap)))
                m.addConstr(sr <= max(a for a, _ in cap) * f[e])
                m.addConstr(sl <= gp.quicksum(self.x[c, r] * b for r, (_, b) in enumerate(cap)))
                m.addConstr(sl <= max(b for _, b in cap) * ell[e])
                self.sav[c, d] += sr + sl
            for (t, p), v in fall.items():
                cap = [o.writes[t][d] / hbm for o in S.options[p]]
                sw = self.saving["write", (t, p), d] = m.addVar(name=f"sw[{t},{p},{d}]")
                m.addConstr(sw <= gp.quicksum(self.x[p, r] * a for r, a in enumerate(cap)))
                m.addConstr(sw <= max(cap) * v)
                self.sav[p, d] += sw

    # ---- solutions
    def solve(self, limit, pool=0, log=""):
        m = self.m
        m.Params.TimeLimit = limit
        m.Params.LogFile = log
        if pool:
            m.Params.PoolSearchMode, m.Params.PoolSolutions = 2, pool
        m.optimize()
        return m.SolCount

    def program(self, k=None):
        """the IR C program of pool solution k (None: the incumbent), fused components as group kernels"""
        S, cs = self.space, self.space.case
        if k is not None:
            self.m.Params.SolutionNumber = k
        val = (lambda v: v if isinstance(v, int) else v.Xn) if k is not None else \
            (lambda v: v if isinstance(v, int) else v.X)
        root = {}

        def find(a):
            while root.setdefault(a, a) != a:
                a = root[a]
            return a
        for (t, p, c), v in self.f.items():
            if val(v) > 0.5:
                root[find(p)] = find(c)
        groups = defaultdict(list)
        for a in root:
            groups[find(a)].append(a)
        kernel = {a: f"group:{min(ms)}" for ms in groups.values() if len(ms) > 1 for a in ms}
        fams = []
        for op in cs.ops:
            for r, o in enumerate(S.options[op]):
                if val(self.x[op, r]) > 0.5:
                    fams.append(replace(o.fam, kernel=kernel[op]) if op in kernel else o.fam)
        used = {f.op for f in fams}
        choice = {c: p for c, ps in cs.alternatives.items() for p in ps if p in used and cs.choice.get(c) != p}
        choice.update((c, w) for c, w in S.residents.items() if val(self.mat[w]) > 0.5)
        params = [(w, S.placements[w][k_]) for (w, k_), v in self.z.items()
                  if val(v) > 0.5 and S.placements[w][k_] is not None]
        return Program(tuple(fams), tuple(params), choice=tuple(sorted(choice.items())))


def candidates(S):
    """(t, p, c) -> the fusable pairs (i, j) of a producer class of op p and a need class of reader c"""
    out = {}
    for t in S.prod:
        for c in S.readers(t):
            js = [j for j, users in S.need[t].items() if any(u[:2] == ("op", c) for u in users)]
            for i, srcs in S.prod[t].items():
                pairs = [(i, j) for j in js if S.fusable(t, i, j)]
                if pairs:
                    out.setdefault((t, srcs[0][1], c), []).extend(pairs)
    return out


def _paths(out, a, b, memo=None):
    """every directed path a -> b (edge lists) in the op graph `out` (op -> its out-edges (t, a, c)), a DAG"""
    memo = {} if memo is None else memo
    if a == b:
        return [[]]
    if a not in memo:
        memo[a] = [[e] + q for e in out.get(a, ()) for q in _paths(out, e[2], b, memo)]
    return memo[a]


def _forest_sets(edges):
    """(vertex set S, the edges inside S) for every S of at least two ops inside one connected part of the 2-core of the
    candidate graph holding at least |S| edges: the rows that keep sum(l) a forest's size"""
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
        if len(part) > 16:
            raise ValueError(f"forest rows over a 2-core part of {len(part)} ops")
        for n in range(2, len(part) + 1):
            for S in itertools.combinations(sorted(part), n):
                inside = [e for e in edges if e[1] in S and e[2] in S]
                if len(inside) >= n:
                    out.append((S, inside))
    return out
