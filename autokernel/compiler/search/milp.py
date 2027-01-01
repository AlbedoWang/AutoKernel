"""S3 of the Block IR search plan, part 2: the MILP over a priced space (price.Space), on Gurobi.  Objective min T, a
relaxation of S1's timeline (op-level dependences, the compute stream and copy engines along the data DAG, per device
and engine busy sums),
linear rows only (big-M with a tight M per edge, no indicator); search.py re-ranks its pool by S1.

  x[o, r]       binary: op o takes option r; sum_r x = use[o] (1 for an op every G' computes)
  use, mat      G' (autokernel/search/milp.py:364-441; the optional ops: price.optional_ops, D12): per class avail = its
                used producers + its resident weight (mat) + 1 for a case input or weight, <= 1, == 1 for a case
                output; an op's input classes available; a resident only with a reader
  z[w, k]       binary: weight w starts at placement k (sum = 1, = mat for a resident)
  need[t, j]    >= every x of a reader option with need class j, <= their sum (milp.py:569-579): readers with one
                need class share one transfer; the case output contract 1, a weight gradient's contract key k
                (Case.paired: one per start placement of its weight) z[weight, k] -- it ends where the weight starts
  y[t, i, j]    sum_i y = need[t, j], y <= the selection of producer class i: the transfer and folds priced once
                (a chain producer's partial passing and folds: once per selected producer class, Space.own)
  w[t, c, i, j] the pair reader c sees (precedence): w <= y, sum_i w = c's options with need class j
  yr[t, i, j]   binary, for a pair whose moves admit a collective (Pair.nccl: priced with those groups on their
                NCCL option, otherwise every group on CE, cost.py's CE-first rule): yr <= y selects the NCCL
                realization; every pair term (busy, lags, collective time, CE) is (y - yr) x the CE
                pair's + yr x the NCCL pair's, a reader's w split the same way (wr = w AND yr, linear rows).  The pair
                relaxation uses a single collective choice. S1 can refine choices by tensor and collective kind.
  S, F          per op: the start of its first task and the end of its last one, the same on every device (a
                synchronized-op relaxation); F_o >= S_o + dur(o, d) on every device d (dur: the option's time on d less
                the fusion savings there)
  pair lags     op-level aggregates of Pair's per (producer device e, reader device d) gaps, measured from the
                producer devices that finish last (Pair.latest: F_p is their end; all devices when the producer is
                balanced): a pair is blocking when the reader's first task on every device it runs on waits for the
                last task of one of them; its lag = min over reader devices d of max over those e (exact for
                balanced, symmetric plans; a collective's reader waits for every producer, and the min over d keeps
                the slowest delivery of the fastest reader -- min over all (e, d) would be 0, the reader's own piece);
                tail lag = max over those e and every d; the contract max over those e; first-task lag min over d of
                max over every e of after_first (0 when none); a case input or weight min over d
  precedence    per edge (t, p, c), sums over its pairs of w x the pair's lag: S_c >= S_p + first_p + lag_first and
                F_c >= F_p + lag_tail + last_c (no gate; first / last: the option's shortest first / last task over
                devices less its largest possible fusion saving there, linear in x); S_c >= F_p + lag_last - M_e
                (overlap_e + 1 - use_p + 1 - use_c), overlap_e = the w of the edge's non-blocking pairs (the chosen pair
                interleaves) and the use terms for an unused alternative (G'); M_e = the largest duration of p plus that
                of c plus the edge's largest lag (inside an interleaved p sit c's slots and the transfer waits); a case
                input or weight: S_c >= lag; the contract: T >= F_p + lag
  stream        adjacent ops a, b of case.ops that a data edge joins (b reads a class a writes), per device d:
                S_b >= F_a + in(b, d) - M_ab overlap_ab and F_b >= S_a + dur(a, d) + dur(b, d) + in(b, d), in(b, d)
                the NCCL and fold time on d of b's inputs from a; overlap_ab = the edge's overlap (one binary when a
                feeds b through several edges); M_ab = M_e + the largest in(b, d).  Adjacent ops no data edge joins
                get no row: the lowering places a task at its earliest dataflow step (lower.py Builder.earliest) and
                S1 runs a stream in (step, position) order, so their order is the program's (D9: 27 single-slot pairs
                of 66 programs interleave or reorder); the DAG rows below hold the stream's capacity instead
  f[t, p, c]    fusion of a contraction-free edge: only over fusable pairs (Space.fusable); convexity: <= f of every
                edge on another directed path p -> c (0 when one is not fusable); search mode: = the largest value
                those rows allow (savings only lower T, and equal-T fusion variants would fill the pool)
  savings       per device, from both the duration rows and the compute-stream resource rows: a fused read
                (reads / hbm.peak, <= M f), a write all of whose readers are fused (fall <= f[t, p, c] + 1 - use[c]
                for every reader c, 0 for a case output; writes / hbm.peak), a launch per consumer task for every
                edge of a spanning forest of the fused edges (l <= f; l in the forest polytope of every connected
                part of the 2-core of the candidate graph, by the exact flow formulation of `forest_rows` -- D11,
                replacing the rows sum of l inside S <= |S| - 1 enumerated over subsets: S1 saves (kernel size - 1)
                launches)
  T             T >= F_o; T >= every device's compute-stream sum (options + folds - savings), collective sum, copy-engine
                sum (CE into it) and copy-source sum (CE pulled from it: S1's "copy_src" queue, cost.py).  Times in
                microseconds (US).
  DAG rows      (2026-12-09, replacing the case-order S-monotone, CE interval and CE start rows of D4 / D8)
                u < v iff a chain of data edges leads from u to v (`ancestors`: G' alternatives included); Anc(v) =
                {o : o < v}; B(u, v) = {o : u < o < v}.  D[o, d] = the op's task seconds - savings (one continuous
                variable per op and device; its one-sided compute -- FMILP's chain passes and merges of its partial
                outputs -- apart, per (op, the readers it must precede: its chained classes', else its outputs'));
                per (producer op, reader ops of the need class) and device one continuous variable for the
                copy-engine seconds of the pairs (their y / realization weights) and one for their compute-stream
                folds. Collectives have their own busy bound above. A chain producer's own passing and one-sided CE are
                keyed by its op and the readers its chain passing must precede.  For every u < v and device d: (1)
                F_v - S_u >= sum of D[o, d] over o in {u, v} U B(u, v) + the one-sided compute of an op of that set
                when one of the readers it precedes is in the set (it ends before that reader starts; v's own merges,
                read after v, run after F_v, the end of v's last task) + the compute-stream seconds of the groups
                whose producer and readers are all in that set; (3) F_v - S_u >= the copy seconds into d of
                the groups whose producer is u or after u and whose readers are v or before v (pipeable edges
                included); per v (2) S_v >= the u (D8: per class, need class and producer op, switched by the
                reader's x, the least CE over devices) of the need classes whose whole-first readers are in Anc(v)
                U {v}; for every u < v (3') S_v - S_u >= those u whose producer op is u or after u (a weight start or
                case input never) and whose whole-first readers are in Anc(v) U {v} (2026-12-09, D10: the copies
                start after the producer's first task, >= S_u, and end before a reader's start, <= S_v; one row, the
                least over devices, as (2)).  An unused G' end (use = 0) relaxes its rows by 1e5 us + the sum of
                the ops' largest durations.  Valid for S1 read as every row reads it (S_o the earliest start over
                devices, F_o the latest end): (1) and (3) hold when every op of B(u, v) and u end before F_v (v's last
                task needs them) and run on d's one stream / copy engine inside [S_u, F_v]; (2) and (3') when the
                whole-first readers' inputs into a device end before v's earliest start -- checked against S1
                schedules (D9 and D10, NOTES_search.md sections 17, 18)
  objective     fixed mode (T3): T, then the savings; search mode: T.  Pool: PoolIgnore on every variable but the op
                options and G' (Gurobi still lists solutions equal in all the others: NOTES_search.md section 10)
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import Mesh
from autokernel.compiler.topology import remote
from autokernel.compiler.ir.block import BlockProgram
from autokernel.compiler.search.price import CONTRACT, Space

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
                m.addConstr(self.Fv[op] >= self.Sv[op] + self.dur(op, d), name=f"dur[{op},{d}]")
            m.addConstr(self.T >= self.Fv[op])
        self._precedence(S)
        self._stream(S)
        self.engine = {}
        for d in devs:
            self.engine["compute", d] = gp.quicksum(self.busy(op, d) - self.sav[op, d] for op in ops)
            self.engine["copy", d] = gp.LinExpr()
            self.engine["copy_src", d] = gp.LinExpr()
            self.engine["nccl", d] = gp.LinExpr()
            if remote(range(self.world)):
                self.engine["efa", d] = gp.LinExpr()
        for (t, i, j) in S.pairs:
            for weight, pr in self.variants(t, i, j):
                for (eng, d), s in pr.busy.items():
                    self.engine[eng, d] += s * US * weight
        for (t, i), own in S.own.items():
            for (eng, d), s in own.items():
                self.engine[eng, d] += s * US * self.sel(t, i)
        self._extra_engines()
        for (eng, d), e in self.engine.items():
            m.addConstr(self.T >= e, name=f"engine[{eng},{d}]")
        self._dag_rows(S)
        if fused is None:
            m.setObjective(self.T, GRB.MINIMIZE)
        else:                       # T3: T first, then the savings the fixed fusion allows (terms at their values)
            m.ModelSense = GRB.MINIMIZE
            m.setObjectiveN(self.T, 0, priority=1)
            m.setObjectiveN(-gp.quicksum(self.sav.values()), 1, priority=0)

    def _dag_rows(self, S):
        """the DAG rows (module docstring); self.ce_stats: their sizes"""
        m, ops, devs = self.m, list(S.case.ops), range(self.world)
        anc = self.anc = ancestors(S)
        stats = dict(pairs_dag=0, d_vars=0, d_nonzeros=0, group_vars=0, group_nonzeros=0, u_vars=0, u_rows=0,
                     u_nonzeros=0, cap_rows=0, cap_nonzeros=0, prefix_rows=0, prefix_nonzeros=0, interval_rows=0,
                     interval_nonzeros=0)
        D = self.D = {}
        for op in ops:
            for d in devs:
                v = D[op, d] = m.addVar(lb=-GRB.INFINITY, name=f"D[{op},{d}]")
                e = gp.LinExpr(self.compute_part(op, d) - self.sav[op, d])
                m.addConstr(v == e)
                stats["d_vars"] += 1
                stats["d_nonzeros"] += e.size() + 1
        # transfer groups: (producer op, its readers) -> per device the copy / compute-stream terms
        copy, comp = defaultdict(list), defaultdict(list)
        for (t, i, j) in S.pairs:
            users = S.need[t][j]
            src = S.prod[t][i][0]
            if users[0][0] == CONTRACT or src[0] != "op":
                continue
            key = (src[1], frozenset(c for _, c, _ in users))
            for weight, pr in self.variants(t, i, j):
                for (eng, d), sec in pr.busy.items():
                    if sec > 0 and eng in ("copy", "compute"):
                        (copy if eng == "copy" else comp)[key, d] += [(sec * US * k, v) for k, v in _lin(weight)]
        for (t, i), own in S.own.items():
            src = S.prod[t][i][0]
            if src[0] != "op" or not S.readers(t):
                continue
            key = (src[1], frozenset(S.readers(t)))
            for (eng, d), sec in own.items():
                if sec > 0 and eng in ("copy", "compute"):
                    (copy if eng == "copy" else comp)[key, d] += [(sec * US * c, v) for c, v in _lin(self.sel(t, i))]
        for (op, ends, d), items in self._one_sided_ce(S).items():
            copy[(op, frozenset(ends) | {op}), d] += items
        own_comp = defaultdict(list)        # (op, the readers its one-sided compute precedes), device -> terms
        for (op, ends, d), items in self._one_sided_compute(S).items():
            own_comp[(op, frozenset(ends)), d] += items
        G = self.G = {}                     # (kind, (producer op, readers), device) -> its variable
        for kind, terms in (("copy", copy), ("compute", comp), ("own", own_comp)):
            for (key, d), items in terms.items():
                v = G[kind, key, d] = m.addVar(name=f"G[{kind},{key[0]},{len(G)}]")
                m.addConstr(v == gp.LinExpr([c for c, _ in items], [x for _, x in items]))
                stats["group_vars"] += 1
                stats["group_nonzeros"] += len(items) + 1
        P, Q = self._whole_first_ce(S, stats)
        stats.update(start_rows=0, start_nonzeros=0)
        big = 1e5 + sum(self.maxdur(op) for op in ops)

        def gate(*xs):
            return gp.quicksum(1 - self.use[x] for x in xs if not isinstance(self.use[x], int))
        for v in ops:
            low = anc[v] | {v}
            sub = [w for W, w in P.items() if W <= low]
            if sub:
                e = gp.quicksum(sub) - big * gate(v)
                m.addConstr(self.Sv[v] >= e, name=f"dagp[{v}]")
                stats["prefix_rows"] += 1
                stats["prefix_nonzeros"] += len(sub) + 1
            for u in sorted(anc[v], key=ops.index):
                stats["pairs_dag"] += 1
                sub = [w for (p, W), w in Q.items() if (p == u or u in anc[p]) and W <= low]
                if sub:
                    m.addConstr(self.Sv[v] - self.Sv[u] >= gp.quicksum(sub) - big * gate(u, v),
                                name=f"dags[{u},{v}]")
                    stats["start_rows"] += 1
                    stats["start_nonzeros"] += len(sub) + 2
                omega = {u, v} | {o for o in ops if u in anc[o] and o in anc[v]}
                cap_groups = [(kind, key, d) for (kind, key, d) in G
                              if kind == "compute" and key[0] in omega and key[1] <= omega
                              or kind == "own" and key[0] in omega and key[1] & omega]
                ce_groups = [(key, d) for (kind, key, d) in G if kind == "copy" and (key[0] == u or u in anc[key[0]])
                             and key[1] <= low]
                for d in devs:
                    terms = [D[o, d] for o in omega] + [G[g] for g in cap_groups if g[2] == d]
                    m.addConstr(self.Fv[v] - self.Sv[u] >= gp.quicksum(terms) - big * gate(u, v),
                                name=f"dagc[{u},{v},{d}]")
                    stats["cap_rows"] += 1
                    stats["cap_nonzeros"] += len(terms) + 2
                    terms = [G["copy", key, dd] for key, dd in ce_groups if dd == d]
                    if terms:
                        m.addConstr(self.Fv[v] - self.Sv[u] >= gp.quicksum(terms) - big * gate(u, v),
                                    name=f"dagi[{u},{v},{d}]")
                        stats["interval_rows"] += 1
                        stats["interval_nonzeros"] += len(terms) + 2
        self.ce_stats = stats

    def _whole_first_ce(self, S, stats):
        """(W -> the sum of the u of the transfers whose whole-first reader ops are W, (producer op, W) -> the same over
        the transfers from that op; module docstring)"""
        m = self.m
        whole, groups = {}, defaultdict(lambda: [[], 0.0])
        for (t, i, j) in S.pairs:
            users = S.need[t][j]
            if users[0][0] == CONTRACT:
                continue
            if (t, j) not in whole:
                q = defaultdict(list)
                for _, c, r in users:
                    if self._whole_first(t, c, r):
                        q[c].append(self.x[c, r])
                whole[t, j] = q
            if not whole[t, j]:
                continue
            src = S.prod[t][i][0]
            g = groups[t, j, src[1] if src[0] == "op" else None]
            for weight, pr in self.variants(t, i, j):
                sec = min(pr.busy.get(("copy", d), 0.0) for d in range(self.world)) * US
                if sec > 0:
                    g[0] += [(sec * k, v) for k, v in _lin(weight)]
                    g[1] = max(g[1], sec)
        sums, by_producer = defaultdict(list), defaultdict(list)
        for (t, j, p), (terms, cap) in groups.items():
            if not terms:
                continue
            u = m.addVar(name=f"cu[{t},{stats['u_vars']}]")
            stats["u_vars"] += 1
            expr = gp.LinExpr([c for c, _ in terms], [x for _, x in terms])
            for xs in whole[t, j].values():
                m.addConstr(u >= expr - cap * (1 - gp.quicksum(xs)), name=f"cudef[{t},{stats['u_rows']}]")
                stats["u_rows"] += 1
                stats["u_nonzeros"] += len(terms) + len(xs) + 1
            sums[frozenset(whole[t, j])].append(u)
            if p is not None:
                by_producer[p, frozenset(whole[t, j])].append(u)
        P, Q = {}, {}
        for W, us in sums.items():
            v = P[W] = m.addVar(name=f"cs[{len(P)}]")
            m.addConstr(v == gp.quicksum(us))
        for key, us in by_producer.items():
            v = Q[key] = m.addVar(name=f"cs[{key[0]},{len(Q)}]")
            m.addConstr(v == gp.quicksum(us))
        return P, Q

    def _whole_first(self, t, c, r):
        """reader option r of op c needs all of its t boxes at its first task: one task per device"""
        return all(len(x) <= 1 for x in self.space.options[c][r].time)

    def _one_sided_ce(self, S):
        """(op, the ops its one-sided CE must end before, device) -> [(coefficient, variable)] (none here;
        factored.FMILP's)"""
        return {}

    def _one_sided_compute(self, S):
        """(op, the ops its one-sided compute must end before, device) -> [(coefficient, variable)] (none here: an
        option's busy is its task seconds; factored.FMILP's)"""
        return {}

    def compute_part(self, op, d):
        """op's task seconds on d (us), its one-sided work apart (here: all of busy)"""
        return self.busy(op, d)

    def _extra_engines(self):
        """engine terms beyond the options' compute and the pairs' transfers (none here; factored.FMILP's one-sided
        terms)"""

    def busy(self, op, d):
        return gp.quicksum(self.x[op, r] * opt.dur(d) * US for r, opt in enumerate(self.space.options[op]))

    def dur(self, op, d):
        return self.busy(op, d) - self.sav[op, d]

    def task(self, op, which):
        """op's first (0) or last (-1) task: the chosen option's shortest over devices, less its largest possible
        fusion saving on that device (linear in x)"""
        return gp.quicksum(self.x[op, r] * min(max(o.task(d, which) * US - self.smax[op, r, d], 0.0)
                                               for d in range(self.world) if o.tasks[d])
                           for r, o in enumerate(self.space.options[op]))

    def maxdur(self, op):
        return max((o.dur(d) * US for o in self.space.options[op] for d in range(self.world)), default=0.0)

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
        self.y, self.w, self.X, self.yr, self.wr = {}, {}, {}, {}, {}
        for t in S.prod:
            for j, users in S.need[t].items():
                if users[0][0] == CONTRACT:
                    nd = self.z[S.case.paired[t], users[0][2]] if t in S.case.paired else 1
                else:
                    xs = [self.x[c, r] for _, c, r in users]
                    nd = m.addVar(ub=1, name=f"need[{t},{len(self.y)}]")
                    for v in xs:
                        m.addConstr(nd >= v)
                    m.addConstr(nd <= gp.quicksum(xs))
                # Missing producer/reader pairs have no legal realization, even at zero objective weight.
                ys = {i: m.addVar(ub=1) for i in S.prod[t] if (t, i, j) in S.pairs}
                m.addConstr(gp.quicksum(ys.values()) == nd)
                for i, v in ys.items():
                    m.addConstr(v <= self.sel(t, i))
                    self.y[t, i, j] = v
                    if S.pairs[t, i, j].nccl is not None:
                        r = self.yr[t, i, j] = m.addVar(vtype=GRB.BINARY, name=f"yr[{t},{len(self.yr)}]")
                        m.addConstr(r <= v)
                readers = {c for _, c, _ in users}
                same = len(readers) == 1 or self._view_is_y(t, j, readers)
                for c in readers:
                    X = gp.quicksum(self.x[c, r] for _, c2, r in users if c2 == c) if c != t else 1
                    self.X[t, c, j] = X
                    for i in S.prod[t]:
                        if same or i not in ys:
                            self.w[t, c, i, j] = ys.get(i, 0.)
                        else:
                            self.w[t, c, i, j] = m.addVar(ub=1)
                            m.addConstr(self.w[t, c, i, j] <= self.y[t, i, j])
                    if not same:
                        m.addConstr(gp.quicksum(self.w[t, c, i, j] for i in S.prod[t]) == X)

    def _view_is_y(self, t, j, readers):
        """the readers of need class j of class t see its transfer y itself (no view variables w); here only a
        single reader (spatial_milp.SpatialMILP: also readers no G' computes together)"""
        return False

    def needs_of(self, t, c):
        return [j for j in self.space.need[t] if (t, c, j) in self.X]

    # ---- time
    def pairs(self, t, p, c):
        """the (producer class of p, need class of c) pairs of edge (t, p, c)"""
        S = self.space
        return [(i, j) for i, srcs in S.prod[t].items() if srcs[0][1] == p for j in self.needs_of(t, c)]

    def edge(self, t, p, c):
        """(the overlap of edge (t, p, c): a linear expression in w, the blocking lag, first-task lag and tail lag
        expressions, M_e)"""
        ps = self.pairs(t, p, c)
        lags = [(weight, _lags(pr, _readers(j, self.world))) for i, j in ps
                for weight, pr in self.variants(t, i, j, c)]

        def total(n):
            return gp.quicksum(weight * US * (lag[n] or 0.0) for weight, lag in lags)
        overlap = gp.quicksum(weight for weight, (last, _, _) in lags if last is None)
        big = max([0.0] + [US * (v or 0.0) for _, lag in lags for v in lag])
        return overlap, total(0), total(1), total(2), self.maxdur(p) + self.maxdur(c) + big

    def variants(self, t, i, j, c=None):
        """[(linear weight, Pair)] of pair (t, i, j) as the transfer (c None: its y) or as reader c sees it (its w):
        the CE pair, and with yr the NCCL one (module docstring)"""
        S = self.space
        if (t, i, j) not in S.pairs:
            return []
        base = self.y[t, i, j] if c is None else self.w[t, c, i, j]
        r = self.yr.get((t, i, j))
        if r is None:
            return [(base, S.pairs[t, i, j])]
        if base is not self.y[t, i, j]:
            if (t, c, i, j) not in self.wr:
                v = self.wr[t, c, i, j] = self.m.addVar(ub=1, name=f"wr[{t},{c},{len(self.wr)}]")
                self.m.addConstr(v <= base)
                self.m.addConstr(v <= r)
                self.m.addConstr(v >= base + r - 1)
            r = self.wr[t, c, i, j]
        return [(base - r, S.pairs[t, i, j]), (r, S.pairs[t, i, j].nccl)]

    def _precedence(self, S):
        cs, m = S.case, self.m
        self.overlaps = {}                  # (t, p, c) -> (overlap expression, last-task expression of c)
        for t in S.prod:
            for c in S.readers(t) + ([t] if t in cs.outputs else []):       # t itself: the case output contract
                for p in {srcs[0][1] if srcs[0][0] == "op" else None for srcs in S.prod[t].values()}:
                    if p is None:                           # a case input or a weight: there at time 0
                        ps = [(i, j) for i, srcs in S.prod[t].items() if srcs[0][0] != "op"
                              for j in self.needs_of(t, c)]
                        m.addConstr(self.Sv[c] >= gp.quicksum(
                            weight * US * min((pr.after_last.get((d, d), 0.0) for d in _readers(j, self.world)),
                                              default=0.0)
                            for i, j in ps for weight, pr in self.variants(t, i, j, c)))
                    elif c == t:
                        m.addConstr(self.T >= self.Fv[p] + gp.quicksum(
                            weight * US * max((v for (e, _), v in pr.after_last.items() if e in pr.latest),
                                              default=0.0)
                            for i, j in self.pairs(t, p, c) for weight, pr in self.variants(t, i, j)))
                    else:
                        overlap, last, first, tail, M = self.edge(t, p, c)
                        unused = (1 - self.use[p]) + (1 - self.use[c])
                        m.addConstr(self.Sv[c] >= self.Fv[p] + last - M * (overlap + unused), name=f"block[{t},{c}]")
                        m.addConstr(self.Sv[c] >= self.Sv[p] + self.task(p, 0) + first)
                        m.addConstr(self.Fv[c] >= self.Fv[p] + tail + self.task(c, -1))
                        self.overlaps[t, p, c] = (overlap, self.task(c, -1))

    def _stream(self, S):
        """the compute stream, ops in the lowering's order (module docstring)"""
        m, ops = self.m, list(S.case.ops)
        self.streams = {}                   # (a, b) -> the overlap binary of a pair joined by several edges
        for a, b in zip(ops, ops[1:]):
            edges = [t for t in dict.fromkeys(S.g.op_by_name(b).inputs) if (t, a, b) in self.overlaps]
            if not edges:                   # no data edge: no order (the DAG rows hold the stream's capacity)
                continue
            inflow = {d: gp.quicksum(pr.busy.get(("compute", d), 0.0) * US * weight for t in edges
                                     for i, j in self.pairs(t, a, b) for weight, pr in self.variants(t, i, j, b))
                      for d in range(self.world)}
            big = max([0.0] + [s * US for t in edges for i, j in self.pairs(t, a, b)
                               for _, pr in self.variants(t, i, j) for (eng, _), s in pr.busy.items()
                               if eng == "compute"])
            M = max([self.edge(t, a, b)[-1] for t in edges], default=0.0) + big
            if len(edges) > 1:
                overlap = self.streams[a, b] = m.addVar(vtype=GRB.BINARY, name=f"overlap[{a},{b}]")
                for t in edges:
                    m.addConstr(overlap >= self.overlaps[t, a, b][0])
                m.addConstr(overlap <= gp.quicksum(self.overlaps[t, a, b][0] for t in edges))
            else:
                overlap = self.overlaps[edges[0], a, b][0]
            for d in range(self.world):
                m.addConstr(self.Sv[b] >= self.Fv[a] + inflow[d] - M * overlap, name=f"stream[{a},{b},{d}]")
                m.addConstr(self.Fv[b] >= self.Sv[a] + self.dur(a, d) + self.dur(b, d) + inflow[d])

    # ---- fusion
    def _fusion(self, S, fused):
        m, cs = self.m, S.case
        hbm, launch = S.m.memories["hbm"].peak / US, S.blocks.launch * US
        cand = self.cand = candidates(S)
        f = self.f = {e: m.addVar(vtype=GRB.BINARY, name=f"f[{e}]") for e in cand}
        self.forced = {}                # e -> (its search-mode row f >= rhs, rhs)
        fw = {e: gp.quicksum(self.w[e[0], e[2], i, j] for i, j in pairs) for e, pairs in cand.items()}
        out = op_graph(S)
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
                rhs = fw[e] - gp.quicksum(1 - f[a] for q in paths for a in q)
                self.forced[e] = (m.addConstr(f[e] >= rhs), rhs)
        if fused is not None:
            for e in cand:
                f[e].lb = f[e].ub = int(e in fused)
            if set(fused) - set(cand):
                raise ValueError(f"the program fuses edges the space cannot fuse: {sorted(set(fused) - set(cand))}")
        ell = {e: m.addVar(ub=1, name=f"l[{e}]") for e in cand}
        for e in cand:
            m.addConstr(ell[e] <= f[e])
        self.forest_stats = []          # per 2-core part: its ops, edges and what forest_rows adds
        for k, (ops_, edges) in enumerate(core_parts(list(cand))):
            nv, nr = forest_rows(m, ops_, edges, ell, k)
            self.forest_stats.append(dict(ops=len(ops_), edges=len(edges), variables=nv, rows=nr))
        fall = {}
        for t, p, _ in cand:
            if (t, p) in fall:
                continue
            v = fall[t, p] = m.addVar(ub=0 if t in cs.outputs else 1, name=f"fall[{t},{p}]")
            for c in S.readers(t):
                m.addConstr(v <= (f[t, p, c] if (t, p, c) in f else 0) + 1 - self.use[c])
        self.saving = {}                # ("read" | "launch", edge, d) / ("write", (t, p), d) -> variable
        self.smax = defaultdict(float)  # (op, option, d) -> its largest possible saving there (US)
        for t, p, c in cand:
            for r, o in enumerate(S.options[c]):
                for d in range(self.world):
                    self.smax[c, r, d] += o.reads[t][d] / hbm + o.tasks[d] * launch
        for t, p in {(t, p) for t, p, _ in cand}:
            for r, o in enumerate(S.options[p]):
                for d in range(self.world):
                    self.smax[p, r, d] += o.writes[t][d] / hbm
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
    def solve(self, limit, pool=0, log="", callback=None):
        m = self.m
        m.Params.TimeLimit = limit
        m.Params.LogFile = log
        if pool:
            m.Params.PoolSearchMode, m.Params.PoolSolutions = 2, pool
            m.update()                          # (a variable's index is -1 until then)
            keep = {v.index for v in [*self.x.values(), *self.mat.values(), *self.use.values()]
                    if not isinstance(v, int)}
            for v in m.getVars():
                if v.index not in keep:
                    v.PoolIgnore = 1            # pool solutions differ in op options or G', not in what follows
        m.optimize(callback)
        return m.SolCount

    def program(self, k=None):
        """the Block IR program of pool solution k (None: the incumbent), fused components as group kernels"""
        S = self.space
        if k is not None:
            self.m.Params.SolutionNumber = k
        val = (lambda v: v if isinstance(v, int) else v.Xn) if k is not None else \
            (lambda v: v if isinstance(v, int) else v.X)
        return assemble(S, {op: r for (op, r), v in self.x.items() if val(v) > 0.5},
                        [e for e, v in self.f.items() if val(v) > 0.5], {w: val(v) for w, v in self.mat.items()},
                        {w: k_ for (w, k_), v in self.z.items() if val(v) > 0.5})


def assemble(S, x, fused, mat, z):
    """the Block IR program of op options x (op -> option index), fused edges (t, p, c), resident choices mat (weight ->
    0 / 1) and weight starts z (weight -> placement index) in space S: families in case order, fused components as
    group kernels (MILP.program's, also for a start's values: d4_solve.py)"""
    cs = S.case
    fams = grouped([S.options[op][x[op]].fam for op in cs.ops if op in x], list(fused))
    used = {f.op for f in fams}
    choice = {c: p for c, ps in cs.alternatives.items() for p in ps if p in used and cs.choice.get(c) != p}
    choice.update((c, w) for c, w in S.residents.items() if mat.get(w, 0) > 0.5)
    params = [(w, S.placements[w][k]) for w, k in z.items() if S.placements[w][k] is not None]
    return BlockProgram(tuple(fams), tuple(params), graph_selection=tuple(sorted(choice.items())))


def ancestors(S):
    """op -> its data ancestors: u < v iff a chain of data edges leads from u to v (the writers of a class every
    reader reads, G' alternatives included; case.ops is topological)"""
    writers = defaultdict(set)
    for t, prods in S.prod.items():
        for srcs in prods.values():
            if srcs[0][0] == "op":
                writers[t].add(srcs[0][1])
    out = {}
    for op in S.case.ops:
        ps = {w for t in dict.fromkeys(S.g.op_by_name(op).inputs) for w in writers.get(t, ()) if w != op}
        out[op] = set(ps).union(*(out[p] for p in ps if p in out))
    return out


def _readers(j, world):
    """the devices a need class's reader runs tasks on"""
    return [d for d in range(world) if any(slot[d] is not None for slot in j[1])] if j[0] != CONTRACT else []


def _lags(pr, readers):
    """(blocking lag or None, first-task lag, tail lag) of a pair, op-level (module docstring)"""
    def per_reader(gaps, src=None):
        return {d: max(v for (e2, d2), v in gaps.items() if d2 == d and (src is None or e2 in src))
                for e, d in gaps if src is None or e in src}
    last, first = per_reader(pr.after_last, pr.latest), per_reader(pr.after_first)
    blocking = bool(readers) and all(d in last for d in readers)
    return (min(last[d] for d in readers) if blocking else None, min(first.values(), default=0.0),
            max((v for (e, _), v in pr.tail.items() if e in pr.latest), default=0.0))


def _lin(e):
    """[(coefficient, variable)] of a linear expression or a variable (a constant 1: none)"""
    if isinstance(e, (int, float)):
        return []
    if isinstance(e, gp.Var):
        return [(1.0, e)]
    return [(e.getCoeff(k), e.getVar(k)) for k in range(e.size())]


def candidates(S):
    """(t, p, c) -> the fusable pairs (i, j) of a producer class of op p and a need class of reader c"""
    out = {}
    for t in S.prod:
        for c in S.readers(t):
            js = [j for j, users in S.need[t].items() if any(u[:2] == ("op", c) for u in users)]
            for i, srcs in S.prod[t].items():
                # Need keys can alias readers in different phases. Check the actual edge.
                if srcs[0][0] == "op" and S.g.op_by_name(srcs[0][1]).phase != S.g.op_by_name(c).phase:
                    continue
                pairs = [(i, j) for j in js if S.fusable(t, i, j)]
                if pairs:
                    out.setdefault((t, srcs[0][1], c), []).extend(pairs)
    return out


def op_graph(S):
    """op -> its out-edges (t, op, reader) between ops with options"""
    out = defaultdict(list)
    for t in S.prod:
        for c in S.readers(t):
            for p in S.case.alternatives.get(t, ()):
                if S.options[p] and S.options[c]:
                    out[p].append((t, p, c))
    return out


def grouped(fams, fused):
    """the families with the ops of every connected component of the fused edges (t, p, c) in one kernel group"""
    root = {}

    def find(a):
        while root.setdefault(a, a) != a:
            a = root[a]
        return a
    for _, p, c in fused:
        root[find(p)] = find(c)
    groups = defaultdict(list)
    for a in root:
        groups[find(a)].append(a)
    kernel = {a: f"group:{min(ms)}" for ms in groups.values() if len(ms) > 1 for a in ms}
    return [replace(f, kernel=kernel[f.op]) if f.op in kernel else f for f in fams]


def fuse(case, mesh, prog, m, tab, blocks=None):
    """`prog` with every fusable edge fused, the search-mode MILP's rule over the program's own options: a candidate
    edge stays fused while every edge on every other directed path between its ends does (the convexity rows), to the
    fixpoint (the largest set those rows allow); -> (program, fused edges)"""
    from autokernel.compiler.search.space import param_options
    starts = dict(prog.parameter_placement)
    placements = {w: [starts.get(w)] for w in case.params}
    for w in set(case.paired.values()) - starts.keys():
        placements[w] = param_options(case.g, w, mesh)
    S = Space(case, mesh, {f.op: [replace(f, kernel="own")] for f in prog.mappings},
              placements, m, tab, blocks)
    out, keep = op_graph(S), set(candidates(S))
    paths = {e: [q for q in _paths(out, e[1], e[2]) if q != [e]] for e in keep}
    while True:
        drop = {e for e in keep if any(a not in keep for q in paths[e] for a in q)}
        if not drop:
            break
        keep -= drop
    return replace(prog, mappings=tuple(grouped(prog.mappings, keep))), keep


def _paths(out, a, b, memo=None):
    """every directed path a -> b (edge lists) in the op graph `out` (op -> its out-edges (t, a, c)), a DAG"""
    memo = {} if memo is None else memo
    if a == b:
        return [[]]
    if a not in memo:
        memo[a] = [[e] + q for e in out.get(a, ()) for q in _paths(out, e[2], b, memo)]
    return memo[a]


def core_parts(edges):
    """the connected parts (ops, edges) of the 2-core of the candidate graph (edges (t, p, c); two edges between one op
    pair -- two tensors -- count as two): the forest rows of a vertex set S reduce to those of the 2-core of S's edges
    (an op with at most one edge inside S leaves the row of S, by l <= 1), so the parts carry every forest row"""
    core = {v for e in edges for v in e[1:]}
    while True:
        deg = defaultdict(int)
        for _, a, b in edges:
            if a in core and b in core:
                deg[a] += 1
                deg[b] += 1
        drop = {v for v in core if deg[v] < 2}
        if not drop:
            break
        core -= drop
    adj = defaultdict(set)
    for _, a, b in edges:
        if a in core and b in core:
            adj[a].add(b)
            adj[b].add(a)
    parts, seen = [], set()
    for v in sorted(core):
        if v in seen:
            continue
        part, todo = set(), [v]
        while todo:
            u = todo.pop()
            if u not in part:
                part.add(u)
                todo.extend(adj[u])
        seen |= part
        parts.append((sorted(part), [e for e in edges if e[1] in part and e[2] in part]))
    return parts


def forest_rows(m, ops, edges, ell, tag):
    """rows keeping ell (edge -> variable) on the edges of one 2-core part H = (ops, edges) inside H's forest polytope,
    exactly, with continuous variables only.  The forests of H are the restrictions to its edges of the spanning trees
    of H + r (r a new root joined to every op), and the spanning-tree polytope is the projection of the directed
    multicommodity-flow formulation (Magnanti and Wolsey, "Optimal trees", Handbooks in OR & MS vol. 7, 1995, section
    4, P_dmcf): arc variables y >= 0 both ways along every edge and r -> v for every op v, exactly one arc into every
    op and none into r, and per op k a unit flow g^k from r to k on the arcs, g^k <= y (r's balance follows from the
    ops'); then ell_e <= the y of e's two arcs.  Returns (variables, rows) added."""
    arcs = [(a, b) for _, a, b in edges] + [(b, a) for _, a, b in edges] + [(None, v) for v in ops]
    into, out = defaultdict(list), defaultdict(list)
    for k, (a, b) in enumerate(arcs):
        out[a].append(k)
        into[b].append(k)
    y = [m.addVar(name=f"fy[{tag},{k}]") for k in range(len(arcs))]
    for v in ops:
        m.addConstr(gp.quicksum(y[k] for k in into[v]) == 1, name=f"parent[{tag},{v}]")
    for r in ops:
        g = [m.addVar(name=f"fg[{tag},{r},{k}]") for k in range(len(arcs))]
        for k in range(len(arcs)):
            m.addConstr(g[k] <= y[k])
        for v in ops:
            m.addConstr(gp.quicksum(g[k] for k in into[v]) - gp.quicksum(g[k] for k in out[v]) == int(v == r))
    for i, e in enumerate(edges):
        m.addConstr(ell[e] <= y[i] + y[len(edges) + i], name=f"forest[{e}]")
    return len(arcs) * (1 + len(ops)), len(ops) + len(ops) * len(arcs) + len(ops) ** 2 + len(edges)
