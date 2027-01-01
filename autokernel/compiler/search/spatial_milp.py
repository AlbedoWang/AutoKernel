"""Stage 1 of the two-stage search (the full-layer plan, M2): a MILP over a SpatialSpace (spatial.py) -- one spatial
option per MacroOp -- on Gurobi, reusing milp.MILP's verified rows through `MacroView`, which shows the SpatialSpace
as milp.py reads a price.Space (MacroOps as its ops, producer kinds "macro" as "op"):
  x[o, r], use[o]   one option per used MacroOp; use binary for an optional MacroOp (coarsen.CoarseGraph.required:
                    price.optional_ops' exact rule, lifted to MacroOps -- the members of one are all required or all
                    optional), 1 otherwise
  mat, z            G' (milp.MILP._gprime over the MacroOps' external inputs and exits: cover / avail rows, a
                    resident only with a reader; `_needed`: an optional MacroOp only when a used one reads it -- the
                    used MacroOps are a G''s ops) and the 1/N weight starts (space.param_options, the 2-D 1/8
                    placements included), sum z = mat (1 for a model weight)
  need, y, yr, w    milp.MILP._transfers and .variants: one transfer per (class, need key), its producer key, the
                    NCCL realization of an eligible pair (yr), the reader's view (w; y itself when one MacroOp reads
                    the key or no G' computes two of its readers, `_view_is_y`, M2c); plus the product rows of
                    `_pair_rows` (per reader MacroOp and producer key, its w over its need keys = the producer key's
                    selection when the reader is used)
  S, F              F_o >= S_o + dur(o, d) on every device d (dur: the option's per-device compute net of its
                    internal fusion saving, coarsen.macro_compute_price)
  T_fwd             a training step (MacroOps of both phases): F_o <= T_fwd for a forward MacroOp, S_o >= T_fwd for
                    a backward one -- the backward starts after the forward (lower.py's phase barrier)
  edge blocking     per edge (t, p, c) between MacroOps: S_c >= F_p + lag_block - M (overlap + 2 - use_p - use_c)
                    (milp.MILP.edge: lag_block the w-weighted blocking lags of the edge's pairs, overlap the w of its
                    non-blocking pairs -- a reader device not waiting for the producer's last devices -- which a
                    blocking row would overstate; the blocking form when every pair blocks); a case input or weight:
                    S_c >= its lag; the contract: T >= F_p + its lag
  engines           per device: compute(d) = the options' dur + folds, nccl(d) = collective time,
                    copy(d), copy_src(d) = the pairs' CE seconds into / out of d (the copy / compute terms of the
                    pairs between MacroOps through the DAG rows' transfer-group variables, milp.MILP._dag_rows's G,
                    the same sums written once)
  DAG rows          milp.MILP._dag_rows over the MacroOps' ancestor pairs (dagc / dagi / dagp / dags; every
                    spatial option runs one task per device, so every reader is whole-first)
  T_comp_branch     the variable T: T >= F_o for every MacroOp (the dependence chain with its blocking lags) and
                    T >= compute(d) and T >= nccl(d) for every device
  CE_max            >= copy(d) and copy_src(d) for every device (the copy branch); max(T, CE_max) is milp.MILP's T
                    over these rows (`bound`: the fixed-program bound)
  Comm_sum          sum over the transfers of their weight (y, or y - yr / yr per realization) x (the largest copy
                    busy over devices + the largest compute-stream busy over devices) of the pair
Not here: milp.py's pipe / stream rows, its time-digit (tg) rows, cross-MacroOp fusion and its forest rows (fusion
across MacroOps is milp.fuse's, after unpacking).

solve_pareto_skeletons: over the options `dominated` leaves (Stage 1 only), per lambda min T + lambda CE_max +
1e-3 Comm_sum in one solve with Gurobi's solution pool (the incumbents met), started from the static SPMD solution,
keeping up to k_per_lambda solutions with distinct contracting projections (no-good cuts on those projections -- sum
of their x <= their count - 1 -- when the pool has fewer, only with `fallback`); the solutions deduped (same options
and G') and unpacked.  The
static SPMD baseline (Alpa / AutoParallel style, `static_spmd`): one solve with the default G' fixed (no rewrite),
no zigzag option, one slot (every spatial option), objective the additive sum over the MacroOps of their largest
per-device compute + over the transfers of their largest busy (engine, device) seconds; also with G' free.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace

import gurobipy as gp
from gurobipy import GRB

from autokernel.mesh.ir import Mesh
from autokernel.compiler.topology import remote
from autokernel.compiler.search.coarsen import _branches, unpack
from autokernel.compiler.ir.block import OpMapping, BlockProgram
from autokernel.compiler.lower import computed
from autokernel.compiler.search.milp import MILP, US, _lags
from autokernel.compiler.search.price import CONTRACT, INPUT


def dominated(options):
    """the indices of the options another one dominates (Stage 1's lossless pruning): identical producer and need
    keys, the same merge, per-device dur <= on every device (on equal dur the later index is dropped).  The pairs and
    every row term of a dominated option are its dominator's, its dur is not smaller: the MILP's optimum over the kept
    options is the full one's"""
    out = set()
    for r, o in enumerate(options):
        for q, p in enumerate(options):
            if q == r or q in out:
                continue
            if (p.prod_keys == o.prod_keys and p.need_keys == o.need_keys and p.reduction == o.reduction
                    and all(a <= b for a, b in zip(p.dur, o.dur)) and (p.dur != o.dur or q < r)):
                out.add(r)
                break
    return out


class MacroView:
    """a SpatialSpace as milp.MILP reads a price.Space; prune: without the options `dominated` drops (Stage 1 only:
    the SpatialSpace itself keeps every option for Stage 2 and the expert mapping).  Option indices are the view's
    (self.options); self.original maps them back to the SpatialSpace's"""

    def __init__(self, sp, prune=False):
        cg, cs = sp.cg, sp.case
        self.sp, self.cg = sp, cg
        made = {}
        for mc in cg.macros:
            for t in mc.outputs:
                made.setdefault(t, []).append(mc.name)
        g = SimpleNamespace(op_by_name=lambda n: SimpleNamespace(inputs=list(cg.macro_by_name[n].inputs),
                                                                 outputs=list(cg.macro_by_name[n].outputs)))
        self.case = SimpleNamespace(ops=tuple(mc.name for mc in cg.macros), alternatives={t: tuple(v) for t, v in
                                                                                          made.items()},
                                    class_of={t: t for t in made}, inputs=cs.inputs, outputs=cs.outputs,
                                    params=cs.params, g=g, name=cs.name, paired=cs.paired)
        self.g = g
        self.mesh, self.m, self.blocks = sp.mesh, sp.m, sp.blocks
        self.placements, self.residents, self.pairs = sp.placements, sp.residents, sp.pairs
        self.own = {}
        self.optional = {mc.name for mc in cg.macros if mc.name not in cg.required}
        self.original, self.options = {}, {}
        for mc, opts in sp.options.items():
            drop = dominated(opts) if prune else set()
            self.original[mc] = [r for r in range(len(opts)) if r not in drop]
            self.options[mc] = [opts[r] for r in self.original[mc]]
        new = {mc: {r: k for k, r in enumerate(rs)} for mc, rs in self.original.items()}

        def users(us):
            return [("op", n, new[n][r]) if k == "macro" else (k, n, r) for k, n, r in us
                    if k != "macro" or r in new[n]]
        self.prod = {t: {i: users(srcs) for i, srcs in ps.items()} for t, ps in sp.prod.items()}
        self.need = {t: {j: users(us) for j, us in js.items()} for t, js in sp.need.items()}
        for t in self.prod:                         # every key keeps a user: a dominated option's keys are its
            assert all(self.prod[t].values()), t    # dominator's, so the pairs are the same
        for t in self.need:
            assert all(self.need[t].values()), t
        self._readers = {}
        for mc in cg.macros:
            for t in mc.inputs:
                self._readers.setdefault(t, []).append(mc.name)
        br = _branches(cs)
        self.branch = {mc.name: frozenset.intersection(*(br[x] for x in mc.ops)) for mc in cg.macros}

    def readers(self, t):
        return list(self._readers.get(t, ()))

    def exclusive(self, macros):
        """no G' computes two of these MacroOps (coarsen._branches lifted: a MacroOp's G' are its members')"""
        ms = sorted(macros)
        return all(not (self.branch[a] & self.branch[b]) for k, a in enumerate(ms) for b in ms[k + 1:])


def reader_devices(j, world):
    """the devices the reading members of a need key (spatial.option: per member price._need_key, and the zigzag
    flags) run tasks on"""
    if j[0] == CONTRACT:
        return []
    return [d for d in range(world) if any(slot[d] is not None for key in j[0] for slot in key[1])]


class SpatialMILP(MILP):
    def __init__(self, view, threads=8, additive=False, default_gprime=False, zigzag=True, exclusive=True, method=3):
        S, cs = view, view.case
        self.space = S
        self.exclusive_views = exclusive
        m = self.m = gp.Model("stage1")
        m.Params.Threads = len(os.sched_getaffinity(0)) if remote(range(Mesh(S.mesh).world)) else threads
        m.Params.OutputFlag = 0
        m.Params.Method = method        # root LP: 3 deterministic concurrent (M2c: barrier 53.5 s, dual simplex 2.2
                                        # s on C6 2x4; barrier 3-9 s, dual simplex 4-32 s on C4 2x4)
        self.world = Mesh(S.mesh).world
        devs = range(self.world)
        ops = list(cs.ops)
        self.x = {(op, r): m.addVar(vtype=GRB.BINARY, name=f"x[{op},{r}]")
                  for op in ops for r in range(len(S.options[op]))}
        if not zigzag:
            for (op, r), v in self.x.items():
                if any(d.zigzag for d in S.options[op][r].splits):
                    v.ub = 0
        self.use = {op: m.addVar(vtype=GRB.BINARY, name=f"use[{op}]") if op in S.optional else 1 for op in ops}
        if default_gprime:
            dflt = set(computed(S.cg.case, S.cg.case.choice))
            for op in ops:
                if op in S.optional:
                    self.use[op].lb = self.use[op].ub = int(set(S.cg.macro_by_name[op].ops) <= dflt)
        for op in ops:
            m.addConstr(gp.quicksum(self.x[op, r] for r in range(len(S.options[op]))) == self.use[op],
                        name=f"cover[{op}]")
        self._gprime(cs, self.use)
        self._needed(S)
        self.z = {(w, k): m.addVar(vtype=GRB.BINARY, name=f"z[{w},{k}]")
                  for w, ks in S.placements.items() for k in range(len(ks))}
        for w, ks in S.placements.items():
            m.addConstr(gp.quicksum(self.z[w, k] for k in range(len(ks))) == self.mat.get(w, 1), name=f"place[{w}]")
        self._transfers(S)
        self._pair_rows(S)
        self.sav = {(op, d): gp.LinExpr() for op in ops for d in devs}
        self.comm_sum = gp.LinExpr()
        for (t, i, j) in S.pairs:
            for weight, pr in self.variants(t, i, j):
                peak = sum(max((s for (e, _), s in pr.busy.items() if e == engine), default=0.)
                           for engine in ("copy", "compute", "nccl", "efa"))
                self.comm_sum += peak * US * weight
        self.cuts = []
        if additive:
            self._additive(S)
            return
        self.Sv = {op: m.addVar(name=f"S[{op}]") for op in ops}
        self.Fv = {op: m.addVar(name=f"F[{op}]") for op in ops}
        self.T = m.addVar(name="T")
        self.CE = m.addVar(name="CE_max")
        self.Comm = m.addVar(name="Comm_sum")
        m.addConstr(self.Comm == self.comm_sum)
        for op in ops:
            for d in devs:
                m.addConstr(self.Fv[op] >= self.Sv[op] + self.dur(op, d), name=f"dur[{op},{d}]")
            m.addConstr(self.T >= self.Fv[op])
        phase = {op: S.cg.case.g.op_by_name(S.cg.macro_by_name[op].ops[0]).phase for op in ops}
        if {"fwd", "bwd"} <= set(phase.values()):
            self.Tf = m.addVar(name="T_fwd")
            for op in ops:
                if phase[op] == "fwd":
                    m.addConstr(self.Fv[op] <= self.Tf, name=f"phase[{op}]")
                else:
                    m.addConstr(self.Sv[op] >= self.Tf, name=f"phase[{op}]")
        self._blocking(S)
        self._dag_rows(S)
        self.engine = {}
        for d in devs:
            self.engine["compute", d] = gp.quicksum(self.busy(op, d) for op in ops)
            self.engine["copy", d] = gp.LinExpr()
            self.engine["copy_src", d] = gp.LinExpr()
            self.engine["nccl", d] = gp.LinExpr()
            if remote(range(self.world)):
                self.engine["efa", d] = gp.LinExpr()
        for (kind, _, d), v in self.G.items():          # the DAG rows' transfer groups: their copy / compute terms
            if kind in ("copy", "compute"):
                self.engine[kind, d] += v
        for (t, i, j) in S.pairs:
            grouped = S.need[t][j][0][0] != CONTRACT and S.prod[t][i][0][0] == "op"
            for weight, pr in self.variants(t, i, j):
                for (eng, d), s in pr.busy.items():
                    if s > 0 and not (grouped and eng in ("copy", "compute")):
                        self.engine[eng, d] += s * US * weight
        for (eng, d), e in self.engine.items():
            m.addConstr((self.T if eng in ("compute", "nccl", "efa") else self.CE) >= e, name=f"engine[{eng},{d}]")
        m.update()
        self.engine, self.comm_sum = None, None         # the rows hold them: the Python expressions' memory freed
                                                        # before a solve (M2c: Stage 1's peak RSS)

    def _needed(self, S):
        """an optional MacroOp is used only when a used MacroOp reads one of its exits or it makes a case output:
        use_p <= sum of its readers' use (M2c).  A used MacroOp no used one reads adds only nonnegative terms to
        every row and blocks its exits' other producers (avail <= 1), so no optimum needs one: the optimum is
        unchanged, and the used MacroOps are exactly the ops of a G' (lower.computed's), so `_view_is_y`'s
        exclusive readers (coarsen._branches: no G' computes two of them) are never used together"""
        cg = S.cg
        self.need_rows = 0
        for mc in cg.macros:
            u = self.use[mc.name]
            if isinstance(u, int) or any(t in S.case.outputs for t in mc.outputs):
                continue
            readers = {c for t in mc.outputs for c in S.readers(t)}
            self.m.addConstr(u <= gp.quicksum(self.use[c] for c in readers), name=f"needed[{mc.name}]")
            self.need_rows += 1

    def _view_is_y(self, t, j, readers):
        """exclusive readers (M2c, lossless): when no G' computes two readers of need class j, at most one is used,
        and its view w equals y (sum_i w = X_c = need_j, w <= y); an unused reader's rows are relaxed by its use term
        (edge: M covers every key of it the others may use, `edge`; _pair_rows: the <= row by the number of such
        keys).  So y stands for the views and the view rows (w <= y, sum_i w = X) go"""
        return self.exclusive_views and self.space.exclusive(readers)

    def shared_view(self, t, c, j):
        """c's view of need class j of class t is the y several readers use (`_view_is_y`)"""
        readers = {u[1] for u in self.space.need[t][j]}
        return len(readers) > 1 and self._view_is_y(t, j, readers)

    def _pair_rows(self, S):
        """the transfers' product rows: a used reader MacroOp c sees exactly one need key of class t (its option's),
        so per producer key i its views w[t, c, i, j] over c's need keys sum to the producer key's selection when c is
        used, to 0 otherwise: sum_j w[t, c, i, j] <= sel(t, i) and >= sel(t, i) - (1 - use_c) (milp.MILP._transfers
        implies only w <= y <= sel per pair; these are the products' exact linearization: one producer key is
        selected, and the reader's need keys other than its option's carry no w).  Per reader, not per need key: a
        need key readers share (equal boxes) is one transfer of several readers"""
        m = self.m
        self.pair_stats = dict(rows=0, nonzeros=0)
        for t in S.prod:
            for c in S.readers(t):
                js = self.needs_of(t, c)
                # an unused c may see several keys others use when its views are y (`_view_is_y`)
                shared = sum(1 for j in js if self.shared_view(t, c, j))
                for i in S.prod[t]:
                    total = gp.quicksum(self.w[t, c, i, j] for j in js)
                    sel = self.sel(t, i)
                    m.addConstr(total <= sel + shared * (1 - self.use[c]))
                    m.addConstr(total >= sel - (1 - self.use[c]))
                    self.pair_stats["rows"] += 2
                    self.pair_stats["nonzeros"] += 2 * (len(js) + 2)

    # ---- the options are SpatialOption (dur: a per-device tuple, one task per device)
    def busy(self, op, d):
        return gp.quicksum(self.x[op, r] * o.dur[d] * US for r, o in enumerate(self.space.options[op]))

    def dur(self, op, d):
        return self.busy(op, d)

    def maxdur(self, op):
        return max((v * US for o in self.space.options[op] for v in o.dur), default=0.0)

    def _whole_first(self, t, c, r):
        return True

    def edge(self, t, p, c):
        """milp.MILP.edge with the need keys' reader devices (reader_devices); when c's views of a key are y
        (`_view_is_y`), an unused c may see one pair per such key at once: M then covers the sum over the keys of
        their largest lag"""
        items = [(j, weight, _lags(pr, reader_devices(j, self.world))) for i, j in self.pairs(t, p, c)
                 for weight, pr in self.variants(t, i, j, c)]

        def total(n):
            return gp.quicksum(weight * US * (lag[n] or 0.0) for _, weight, lag in items)
        overlap = gp.quicksum(weight for _, weight, (last, _, _) in items if last is None)
        big = max([0.0] + [US * (v or 0.0) for _, _, lag in items for v in lag])
        shared = {j for j, _, _ in items if self.shared_view(t, c, j)}
        if shared:
            per = defaultdict(float)
            for j, _, lag in items:
                per[j] = max(per[j], max(US * (v or 0.0) for v in lag))
            big = max(big, sum(per.values()))
        return overlap, total(0), total(1), total(2), self.maxdur(p) + self.maxdur(c) + big

    def _blocking(self, S):
        cs, m = S.case, self.m
        for t in S.prod:
            for c in S.readers(t) + ([t] if t in cs.outputs else []):
                for p in {srcs[0][1] if srcs[0][0] == "op" else None for srcs in S.prod[t].values()}:
                    if p is None:
                        ps = [(i, j) for i, srcs in S.prod[t].items() if srcs[0][0] != "op"
                              for j in self.needs_of(t, c)]
                        m.addConstr(self.Sv[c] >= gp.quicksum(
                            weight * US * min((pr.after_last.get((d, d), 0.0) for d in reader_devices(j, self.world)),
                                              default=0.0)
                            for i, j in ps for weight, pr in self.variants(t, i, j, c)))
                    elif c == t:
                        m.addConstr(self.T >= self.Fv[p] + gp.quicksum(
                            weight * US * max((v for (e, _), v in pr.after_last.items() if e in pr.latest),
                                              default=0.0)
                            for i, j in self.pairs(t, p, c) for weight, pr in self.variants(t, i, j)))
                    else:
                        overlap, last, _, _, M = self.edge(t, p, c)
                        unused = (1 - self.use[p]) + (1 - self.use[c])
                        m.addConstr(self.Sv[c] >= self.Fv[p] + last - M * (overlap + unused), name=f"block[{t},{c}]")

    def _additive(self, S):
        """the static SPMD objective: per MacroOp the largest per-device compute of its option, per transfer the
        largest busy (engine, device) seconds of its pair (realization by yr)"""
        m = self.m
        self.comp = {}
        for op in S.case.ops:
            v = self.comp[op] = m.addVar(name=f"comp[{op}]")
            for d in range(self.world):
                m.addConstr(v >= self.busy(op, d))
        self.comm = gp.LinExpr()
        for (t, i, j) in S.pairs:
            for weight, pr in self.variants(t, i, j):
                self.comm += max(pr.busy.values(), default=0.0) * US * weight
        m.setObjective(gp.quicksum(self.comp.values()) + self.comm, GRB.MINIMIZE)

    # ---- solving
    def objective(self, lam):
        self.m.setObjective(self.T + lam * self.CE + 1e-3 * self.Comm, GRB.MINIMIZE)

    def run(self, limit):
        self.m.Params.TimeLimit = limit
        t0 = time.time()
        self.m.optimize()
        sec = time.time() - t0
        if self.m.SolCount == 0:
            return None
        m = self.m
        sel = {op: r for (op, r), v in self.x.items() if v.X > 0.5}
        mat = {w: v.X for w, v in self.mat.items()}
        z = {w: k for (w, k), v in self.z.items() if v.X > 0.5}
        out = dict(sel=sel, mat=mat, z=z, seconds=sec, status=m.Status, objective=m.ObjVal, bound=m.ObjBound,
                   gap=m.MIPGap if m.IsMIP else 0.0)
        if hasattr(self, "T"):
            out.update(T=self.T.X, CE_max=self.CE.X, Comm_sum=self.Comm.X)
        else:
            out.update(comp=sum(v.X for v in self.comp.values()), comm=self.comm.getValue())
        return out

    def start(self, sel, mat, z):
        """a MIP start: the options, G' and weight starts of a solve record (the rest Gurobi completes)"""
        for (op, r), v in self.x.items():
            v.Start = int(sel.get(op) == r)
        for op, u in self.use.items():
            if not isinstance(u, int):
                u.Start = int(op in sel)
        for w, v in self.mat.items():
            v.Start = int(mat.get(w, 0) > 0.5)
        for (w, k), v in self.z.items():
            v.Start = int(z.get(w) == k)

    def pool_run(self, limit, size, k, mode=2):
        """one solve with Gurobi's solution pool (PoolSearchMode `mode`, PoolSolutions `size`, every variable but the
        contracting MacroOps' x ignored by the pool: its solutions differ there); -> (up to k records whose
        contracting projections are distinct, best objective first; the solve record; the MIP start's log lines)"""
        m, cg = self.m, self.space.cg
        m.Params.TimeLimit = limit
        m.Params.PoolSearchMode, m.Params.PoolSolutions = mode, size
        m.update()
        keep = {v.index for (op, _), v in self.x.items() if cg.macro_by_name[op].is_contracting}
        for v in m.getVars():
            v.PoolIgnore = int(v.index not in keep)
        lines = []

        def cb(model, where):
            if where == GRB.Callback.MESSAGE:
                msg = model.cbGet(GRB.Callback.MSG_STRING)
                if "start" in msg.lower():
                    lines.append(msg.strip())
        m.Params.OutputFlag, m.Params.LogToConsole = 1, 0
        t0 = time.time()
        m.optimize(cb)
        sec = time.time() - t0
        m.Params.OutputFlag, m.Params.PoolSearchMode = 0, 0
        rec = dict(seconds=sec, status=m.Status, solutions=m.SolCount, bound=m.ObjBound,
                   objective=m.ObjVal if m.SolCount else None, gap=m.MIPGap if m.SolCount else None)
        return self._pool(k), rec, lines

    def _pool(self, k):
        """Read distinct contraction choices from this solve, including additive incumbents."""
        m, cg = self.m, self.space.cg
        out, seen = [], set()
        for n in range(m.SolCount):
            m.Params.SolutionNumber = n
            sel = {op: r for (op, r), v in self.x.items() if v.Xn > 0.5}
            proj = tuple(sorted((op, r) for op, r in sel.items() if cg.macro_by_name[op].is_contracting))
            if proj in seen:
                continue
            seen.add(proj)
            out.append(dict(sel=sel, mat={w: v.Xn for w, v in self.mat.items()},
                            z={w: k_ for (w, k_), v in self.z.items() if v.Xn > 0.5}, objective=m.PoolObjVal))
            if hasattr(self, "T"):
                out[-1].update(T=self.T.Xn, CE_max=self.CE.Xn, Comm_sum=self.Comm.Xn)
            if len(out) == k:
                break
        m.Params.SolutionNumber = 0
        return out

    def cut(self, sel):
        """the no-good cut on the contracting MacroOps' chosen options"""
        cg = self.space.cg
        xs = [self.x[op, r] for op, r in sel.items() if cg.macro_by_name[op].is_contracting]
        c = self.m.addConstr(gp.quicksum(xs) <= len(xs) - 1)
        self.cuts.append(c)
        return c

    def fix(self, sel, mat, z):
        """fix the program (options, G', weight starts) for `bound`"""
        for (op, r), v in self.x.items():
            v.lb = v.ub = int(sel.get(op) == r)
        for op, u in self.use.items():
            if not isinstance(u, int):
                u.lb = u.ub = int(op in sel)
        for w, v in self.mat.items():
            v.lb = v.ub = int(mat.get(w, 0) > 0.5)
        for (w, k), v in self.z.items():
            v.lb = v.ub = int(z.get(w) == k)

    def bound(self, limit=60.0):
        """min max(T, CE_max) under the current fixing: milp.MILP's T over these rows"""
        m = self.m
        top = m.addVar(name="T_all")
        rows = [m.addConstr(top >= self.T), m.addConstr(top >= self.CE)]
        m.setObjective(top, GRB.MINIMIZE)
        m.Params.TimeLimit = limit
        m.optimize()
        out = (m.ObjVal, m.ObjBound, m.Status)
        m.remove(rows + [top])
        return out


@dataclass
class Skeleton:
    sel: dict                       # MacroOp -> option index of the (pruned) view
    original: dict                  # MacroOp -> option index of the SpatialSpace
    mat: dict
    z: dict
    program: BlockProgram                # unpacked (op level), no weight starts
    macro_program: BlockProgram
    found: list                     # [(lambda, rank in its sweep, solve record)]


def skeleton_programs(view, sel, mat):
    """(macro program, unpacked op program) of a Stage 1 choice: the used MacroOps G' computes, their options' spatial
    families, G' as the choice of the producers and residents taken"""
    cg, sp = view.cg, view.sp
    cs = cg.case
    used = {op for mc in sel for op in cg.macro_by_name[mc].ops}
    choice = {c: p for c, ps in cs.alternatives.items() for p in ps if p in used and cs.choice.get(c) != p}
    choice.update((c, w) for c, w in sp.residents.items() if mat.get(w, 0) > 0.5)
    keep = set(computed(cs, {**cs.choice, **choice}))
    fams = [OpMapping(mc.name, view.options[mc.name][sel[mc.name]].splits, view.options[mc.name][sel[mc.name]].reduction)
            for mc in cg.macros if mc.name in sel and set(mc.ops) <= keep]
    mp = BlockProgram(tuple(fams), (), tuple(sorted(choice.items())))
    return mp, unpack(cg, mp)


def solve_pareto_skeletons(sspace, lambdas=(0.0, 0.25, 0.6, 1.0, 2.0), k_per_lambda=5, time_limit_per_solve=30.0,
                           threads=8, log=print, pool=50, pool_mode=0, fallback=False):
    """-> (skeletons, static_spmd_baseline, stats).  Over the SpatialSpace with `dominated` options pruned: first the
    static SPMD baselines (`static_spmd`), then per lambda one solve of min T + lambda CE_max + 1e-3 Comm_sum with
    Gurobi's solution pool (SpatialMILP.pool_run: PoolSearchMode `pool_mode`, `pool` solutions, distinct in the
    contracting MacroOps' options; mode 0, the incumbents met, M2c: modes 1 / 2 keep presolve from its reductions --
    C6 2x4 presolved 124k rows / 3.4M nonzeros against 47k / 0.59M -- and the root LP does not end in 30 s), started
    from the free-G' static SPMD solution (a MIP start), keeping up to k_per_lambda solutions with distinct
    contracting projections, best objective first; with `fallback`, when the pool has fewer, single solves with
    no-good cuts on the projections found (the previous path) until k_per_lambda or infeasible -- off by default
    (M2c: a no-good cut keeps presolve from its reductions as pool modes 1 / 2 do, and on C6 2x4 those solves end at
    the time limit with their root LP unsolved and a 99% gap).  Solutions
    deduped across lambdas (same options and G') and unpacked.  stats: pruning, model size, every solve's record, the
    MIP start's log lines"""
    t0 = time.time()
    view = MacroView(sspace, prune=True)
    stats = dict(prune_seconds=time.time() - t0, solves=[],
                 options_before={mc: len(v) for mc, v in sspace.options.items()},
                 options_after={mc: len(v) for mc, v in view.options.items()}, pairs=len(sspace.pairs))
    extra = [] if sspace.case.paired and remote(range(Mesh(view.mesh).world)) else None
    base = _static_spmd(view, threads, time_limit_per_solve, log, extra)
    start = base["free"]
    t0 = time.time()
    milp = SpatialMILP(view, threads)
    milp.m.update()
    stats.update(build_seconds=time.time() - t0, vars=milp.m.NumVars, binaries=milp.m.NumBinVars,
                 rows=milp.m.NumConstrs, nonzeros=milp.m.NumNZs)
    found = {}

    def keep(lam, k, rec):
        key = (tuple(sorted(rec["sel"].items())), tuple(sorted((w, v > 0.5) for w, v in rec["mat"].items())))
        if extra is not None:
            key += (tuple(sorted(rec["z"].items())),)
        if key not in found:
            mp, prog = skeleton_programs(view, rec["sel"], rec["mat"])
            orig = {mc: view.original[mc][r] for mc, r in rec["sel"].items()}
            found[key] = Skeleton(rec["sel"], orig, rec["mat"], rec["z"], prog, mp, [])
        if lam is not None:
            found[key].found.append((lam, k, {q: v for q, v in rec.items() if q not in ("sel", "mat", "z")}))
    for lam in lambdas:
        milp.objective(lam)
        milp.m.reset()
        milp.start(start["sel"], start["mat"], start["z"])
        recs, rec, lines = milp.pool_run(time_limit_per_solve, pool, k_per_lambda, mode=pool_mode)
        rec.update(lam=lam, kind="pool", kept=len(recs), start_log=lines)
        stats["solves"].append(rec)
        log(f"lambda {lam}: pool solve {rec['seconds']:.1f} s, {rec['solutions']} pool solutions, {len(recs)} distinct "
            f"contracting projections; best {rec['objective']}, bound {rec['bound']:.1f}, gap {rec['gap']}; MIP start: "
            f"{lines}")
        cuts = [milp.cut(r["sel"]) for r in recs] if fallback else []
        while fallback and len(recs) < k_per_lambda:
            milp.start(start["sel"], start["mat"], start["z"])
            r = milp.run(time_limit_per_solve)
            if r is None:
                break
            stats["solves"].append(dict({q: v for q, v in r.items() if q not in ("sel", "mat", "z")}, lam=lam,
                                        kind="no-good"))
            log(f"lambda {lam}: no-good solve {r['seconds']:.1f} s, objective {r['objective']:.1f}, gap {r['gap']:.3g}")
            recs.append(r)
            cuts.append(milp.cut(r["sel"]))
        milp.m.remove(cuts)
        milp.cuts = []
        for k, r in enumerate(recs):
            keep(lam, k, r)
    # A static incumbent has no lambda or rank in the Pareto sweep.
    for k, r in enumerate(extra or ()):
        keep(None, k, r)
    stats["sweep_seconds"] = sum(s["seconds"] for s in stats["solves"])
    return list(found.values()), base, stats


def static_spmd(view, threads=8, limit=30.0, log=print):
    """{"default": ..., "free": ...}: the static SPMD baseline with G' fixed to the default / free (module
    docstring), each its solve record, macro program and unpacked program"""
    return _static_spmd(view, threads, limit, log, None)


def _static_spmd(view, threads, limit, log, extra):
    out = {}
    for name, default in (("default", True), ("free", False)):
        t0 = time.time()
        milp = SpatialMILP(view, threads, additive=True, default_gprime=default, zigzag=False)
        build = time.time() - t0
        rec = milp.run(limit)
        if extra is not None:
            rows = milp._pool(milp.m.SolCount)
            extra.extend(rows[1:])
            log(f"static {name}: {len(rows)} distinct contraction layouts in {milp.m.SolCount} incumbents")
        mp, prog = skeleton_programs(view, rec["sel"], rec["mat"])
        rec.update(build_seconds=build, macro_program=mp, program=prog)
        out[name] = rec
        log(f"static SPMD ({name} G'): additive {rec['objective']:.1f} us = compute {rec['comp']:.1f} + comm "
            f"{rec['comm']:.1f} (gap {rec['gap']:.3g}); {rec['seconds']:.1f} s")
    return out


def additive_value(view, sel, mat, z):
    """(compute, comm) of the static SPMD objective recomputed from the view's options and the SpatialSpace's pairs
    alone for options `sel` (the view's indices), G' `mat` and weight starts `z`: per used MacroOp the largest
    per-device compute of its option; per class and need key a chosen reader option has (or the contract: a weight
    gradient's, its weight's start's), the pair from the chosen producer key -- the producing MacroOp's option, the
    weight's start, the case input -- at the smaller of its CE / NCCL largest busy (engine, device)"""
    sp = view.sp
    comp = sum(max(view.options[op][r].dur) for op, r in sel.items())
    made = {t: op for op in sel for t in sp.cg.macro_by_name[op].outputs}
    comm = 0.0
    for t, js in view.need.items():
        if t in made:
            i = view.options[made[t]][sel[made[t]]].prod_keys[t]
        else:
            w = sp.residents.get(t, t if t in sp.case.params else None)
            i = ("place", w, sp.placements[w][z[w]]) if w is not None and w in z else (INPUT, t)
        for j, users in js.items():
            contract = users[0][0] == CONTRACT and (t not in sp.case.paired or users[0][2] == z[sp.case.paired[t]])
            if contract or any(sel.get(c) == r for _, c, r in users):
                pr = sp.pairs[t, i, j]
                comm += min(max(p.busy.values(), default=0.0) for p in (pr, pr.nccl) if p is not None)
    return comp * US, comm * US
