"""S3 driver of the IR C search plan (CP3).  Model values (h100x8 library tables and models), for ranking plans.

sizes: the exact encoding (price.py / milp.py over every option of the generated space) on a case x mesh, counted
  without building it: per op the skeletons, the options (space.cores: skeleton x local digits x zigzag) and the
  families with kernel own (x routes x merge rules); the exact interface classes on every edge counted on the skeletons
  (every skeleton instantiated, each route / merge rule keyed as price.option does; hashed), hence the pairs y of the
  skeleton-level subspace, a lower bound for the full one; option and pair pricing time from random samples.
run: the search over a priced space -- build (price.Space, milp.MILP), solve on Gurobi with a pool (PoolSearchMode 2,
  PoolSolutions 200), lower every pool solution to a full-size plan, dedupe by common.signature (the best MILP
  objective per signature), price the best 20 by S1 and re-rank; label each by its catalog family (exact signature),
  "<family> + rewrite" (G' differs from the specification and every op both compute has the family's entry, the moves
  and shared loops are the family's: test_ir_c.test_rewrite_only_is_the_family_plus_a_rewrite's rule) or "outside";
  T4: the chosen program lowered on the small instance and checked (common.check).

usage (README section 5 environment, from the worktree root):
  python -P proto/ir_study/ir_c/search.py sizes CASE MESH_INDEX OUT.json [SAMPLES_PER_OP]
  python -P proto/ir_study/ir_c/search.py run CASE MESH_INDEX OUT_DIR SPACE [LIMIT_SECONDS]
SPACE: "experts" = the union, per op, of the families of every evaluation program of experts.py (the catalog families
with their knobs, Mercury, the programs outside the catalog) with kernel own, and of their weight placements (plus
"where read"): a restricted space, stated as such, not the generated one; "factored" = the whole generated space in
the skeleton-level factored encoding (factored.py; 1/N weight starts).
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace

from gurobipy import GRB

from autokernel.mesh.ir import Illegal, Mesh
from autokernel.price.machine import load
from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.ir import MERGES, Family, instantiate, timed
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import Space, _need_key, _prod_key, option, pair

POOL, TOP = 200, 20


# ----------------------------------------------------------------------------------------------- sizes
def sizes(cs, mesh, samples, rng):
    g, M = cs.g, Mesh(tuple(mesh))
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    ops, prod, need, fams = {}, defaultdict(set), defaultdict(set), {}
    for op in cs.ops:
        o, t0 = g.op_by_name(op), time.time()
        row = dict(skeletons=0, cores=0, families_own=0, families_own_skeletons=0)
        for digits in SP.skeletons(g, o, mesh):
            layouts, rules = SP.multiplicity(cs, o, digits)
            own = rules // (2 if timed(digits) else 1)
            row["skeletons"] += 1
            row["cores"] += layouts
            row["families_own"] += layouts * own
            row["families_own_skeletons"] += own
            slots = instantiate(g, M, Family(op, digits))
            for t in dict.fromkeys(o.inputs):
                for r in SP.route_options(g, o, digits, t):
                    need[t].add(hash(_need_key(g, M, Family(op, digits, routes=((t, r),)), o, slots, t)))
            for out in o.outputs:
                for merge in MERGES:
                    prod[cs.class_of[out]].add(hash(_prod_key(cs, M, Family(op, digits, merge=merge), o, slots, out)))
        row["count_seconds"] = round(time.time() - t0, 1)
        fams[op] = [_sample(cs, o, mesh, rng) for _ in range(samples)]
        t0 = time.time()
        for f in fams[op]:
            option(cs, mesh, f, blocks)
        row["option_seconds_each"] = (time.time() - t0) / samples
        ops[op] = row
        print(op, row, flush=True)
    edges = []
    for t in need:
        w = t if t in cs.params else g.extraction.residents.get(t)          # a weight, or the class's resident
        places = SP.param_options(g, w, mesh) if w in cs.params else []
        n_prod = len(prod[t]) + len(places) + (t in cs.inputs)
        t0, k = time.time(), 0
        for _ in range(samples):
            c = rng.choice([op for op in cs.ops if t in g.op_by_name(op).inputs])
            ps = list(cs.alternatives.get(t, ()))
            producer = rng.choice(fams[rng.choice(ps)]) if ps else None
            placement = None if producer or t in cs.inputs else (w, rng.choice(places))
            try:
                pair(cs, mesh, t, blocks, producer, rng.choice(fams[c]), placement)
                k += 1
            except (Illegal, ValueError):
                pass
        edges.append(dict(tensor=t, producer_classes=n_prod, need_classes=len(need[t]) + (t in cs.outputs),
                          pairs=n_prod * (len(need[t]) + (t in cs.outputs)),
                          pair_seconds_each=(time.time() - t0) / max(k, 1), sampled=k))
        print(edges[-1], flush=True)
    for t in cs.outputs:
        if t not in need:
            edges.append(dict(tensor=t, producer_classes=len(prod[t]), need_classes=1, pairs=len(prod[t])))
    tot = dict(ops=len(ops), skeletons=sum(r["skeletons"] for r in ops.values()),
               cores=sum(r["cores"] for r in ops.values()),
               families_own=sum(r["families_own"] for r in ops.values()),
               x_skeleton_level=sum(r["families_own_skeletons"] for r in ops.values()),
               need_classes_skeleton_level=sum(e["need_classes"] for e in edges),
               pairs_skeleton_level=sum(e["pairs"] for e in edges),
               option_pricing_cpu_seconds=sum(r["cores"] * r["option_seconds_each"] for r in ops.values()),
               pair_pricing_cpu_seconds_skeleton_level=sum(e["pairs"] * e.get("pair_seconds_each", 0) for e in edges))
    return dict(case=cs.name, mesh=mesh, samples=samples, ops=ops, edges=edges, totals=tot)


def _sample(cs, o, mesh, rng):
    """a random family of op o with kernel own (space.sample_family's draw)"""
    return replace(SP.sample_family(cs, o, mesh, rng), kernel="own")


# ----------------------------------------------------------------------------------------------- run
def experts_space(cs, mesh, one_n=False):
    """op -> families, weight -> placements of the evaluation programs (kernel own; "where read" always offered);
    one_n: every weight's placements are space.param_options' 1/N starts instead (the 1/N rule)"""
    fams, places = defaultdict(list), {w: [None] for w in cs.params}
    names = []
    for label, knobs, make in E.programs(cs, mesh):
        try:
            prog = make()
            lower(cs, mesh, prog)
        except (Illegal, ValueError, IndexError):
            continue
        names.append((label, knobs))
        for f in prog.families:
            f = replace(f, kernel="own")
            if f not in fams[f.op]:
                fams[f.op].append(f)
        for w, d in prog.params:
            if d not in places[w]:
                places[w].append(d)
    if one_n:
        places = {w: SP.param_options(cs.g, w, mesh) for w in cs.params}
    return dict(fams), places, names


def catalog_sigs(cs, mesh):
    out = {}
    for name, variants in C.families(cs, mesh).items():
        try:
            out[name] = [signature(cs, C.generate(cs, mesh, name, **v)) for v in variants]
        except ValueError:
            pass
    return out


def label(cs, plan, sig, cat):
    for name, ss in cat.items():
        if any(s.key == sig.key for s in ss):
            return name
    if any(cs.choice.get(c) != n for c, n in plan.choice.items()):
        mine = {op: e for op, *e in sig.ops}
        for name, ss in cat.items():
            for s in ss:
                theirs = {op: e for op, *e in s.ops}
                if (s.moves, s.shared) == (sig.moves, sig.shared) and \
                        all(mine[op] == theirs[op] for op in set(mine) & set(theirs)):
                    return name + " + rewrite"
    return "outside"


def translate(prog, src, dst):
    """prog, written for case `src`, with the names of case `dst` (the same cut at another size): classes and e-graph
    alternatives carry shape hashes, so ops are matched by position in the case order (same kind and arity), tensors by
    op and input / output position, resident weights by their class; axes and the model's weights keep their names"""
    name = {}
    for x, y in zip(src.ops, dst.ops):
        a, b = src.g.op_by_name(x), dst.g.op_by_name(y)
        if (a.kind, len(a.inputs), len(a.outputs)) != (b.kind, len(b.inputs), len(b.outputs)):
            raise ValueError(f"{src.name}: op {x} has no counterpart in the {dst.size} case ({y})")
        name[x] = y
        name.update(zip(a.inputs, b.inputs))
        name.update((src.class_of[u], dst.class_of[v]) for u, v in zip(a.outputs, b.outputs))
    name.update((w, dst.g.extraction.residents[name[c]]) for c, w in src.g.extraction.residents.items() if c in name)
    fams = tuple(replace(f, op=name[f.op], routes=tuple((name[t], r) for t, r in f.routes)) for f in prog.families)
    return replace(prog, families=fams, params=tuple((name.get(w, w), d) for w, d in prog.params),
                   choice=tuple((name[c], name.get(n, n)) for c, n in prog.choice),
                   fences=tuple(name[op] for op in prog.fences))


def program_json(prog):
    return dict(families=[asdict(f) for f in prog.families], params=[[w, [asdict(d) for d in ds]]
                                                                      for w, ds in prog.params],
                choice=list(prog.choice), fences=list(prog.fences))


def run(cs, mesh, out_dir, space, limit):
    m, tab = load("h100x8")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{cs.name}_{'x'.join(str(n) for _, n in mesh)}_{space}"
    t0 = time.time()
    if space == "experts":
        fams, places, names = experts_space(cs, mesh)
        sp = Space(cs, mesh, fams, places, m, tab)
    elif space == "factored":
        names = []
        sp = FSpace(cs, mesh, m, tab)
    else:
        raise ValueError(f"space {space}: 'experts' or 'factored' (the exact full space: see `sizes`)")
    t_price = time.time() - t0
    t0 = time.time()
    mi = (FMILP if space == "factored" else MILP)(sp)
    mi.m.update()
    t_build = time.time() - t0
    t0 = time.time()
    log = os.path.join(out_dir, f"{tag}_gurobi.log")
    callback, events = tracker()
    n = mi.solve(limit, pool=POOL, log=log, callback=callback)
    t_solve = time.time() - t0
    root = re.search(r"Root relaxation: objective ([-+0-9.eE]+)", open(log).read())
    found = min((t for t, obj in events["found"] if obj <= mi.m.ObjVal * (1 + 1e-9)), default=None)
    solver = dict(root_relaxation=float(root.group(1)) / US if root else None, nodes=mi.m.NodeCount,
                  simplex_iterations=mi.m.IterCount, runtime=mi.m.Runtime, optimum_found=found,
                  optimum_proved=events["proved"], pool_seconds=mi.m.Runtime - (events["proved"] or mi.m.Runtime))
    best, pool, options = {}, [], set()
    for k in range(n):
        prog = mi.program(k)
        mi.m.Params.SolutionNumber = k
        obj = mi.T.Xn / US
        plan = lower(cs, mesh, prog)
        sig = signature(cs, plan)
        pool.append(obj)
        options.add(tuple(sorted(key for key, v in mi.x.items() if v.Xn > 0.5)))
        if sig not in best or obj < best[sig][0]:
            best[sig] = (obj, k, prog, plan)
    cat = catalog_sigs(cs, mesh)
    rows = []
    for sig, (obj, k, prog, plan) in sorted(best.items(), key=lambda kv: kv[1][0])[:TOP]:
        row = dict(pool_index=k, milp=obj, label=label(cs, plan, sig, cat), program=program_json(prog),
                   signature=sig.describe())
        try:
            r = price(cs, plan, m, tab, sp.blocks)
            row.update(s1=r.makespan, breakdown=r.breakdown, weight_bytes=max(r.weight_bytes.values()),
                       peak_bytes=max(r.peak_bytes.values()))
        except ValueError as e:                 # a kernel cycle: the lowered fused plan is not schedulable
            row.update(s1=None, error=str(e)[:300])
        rows.append(row)
    rows.sort(key=lambda r: (r["s1"] is None, r["s1"] or 0.0))
    small = case(cs.name, "small")
    chosen = rows[0]
    rep = check(small, lower(small, mesh, translate(mi.program(chosen["pool_index"]), cs, small)))
    result = dict(case=cs.name, mesh=mesh, space=space, programs=[f"{a} {b}" for a, b in names],
                  options_before=sp.unpruned, options_after={op: len(v) for op, v in sp.options.items()},
                  pairs=len(sp.pairs),
                  counts=dict(x=len(mi.x), need=sum(len(v) for v in sp.need.values()), y=len(mi.y), f=len(mi.f),
                              w=len({id(v) for v in mi.w.values()} - {id(v) for v in mi.y.values()}),
                              overlap_binaries=len(mi.streams), pipe=len(getattr(mi, "pipe", {}))),
                  variables=mi.m.NumVars, binaries=mi.m.NumBinVars, rows=mi.m.NumConstrs,
                  general_constraints=mi.m.NumGenConstrs, seconds=dict(price=t_price, options=sp.option_seconds,
                                                                       pairs=sp.pair_seconds, build=t_build,
                                                                       solve=t_solve), solver=solver,
                  status=mi.m.Status, objective=mi.m.ObjVal / US, bound=mi.m.ObjBound / US, gap=mi.m.MIPGap,
                  T=mi.T.X / US,
                  pool=len(pool), pool_objectives=[min(pool), max(pool)], pool_options=len(options),
                  deduped=len(best), rows_=rows,
                  t4=dict(ok=rep.ok, violations={k: v[:3] for k, v in rep.violations.items()}, error=rep.error,
                          counts=rep.counts))
    with open(os.path.join(out_dir, f"{tag}.json"), "w") as f:
        json.dump(result, f, indent=1, default=str)
    print(table(result), flush=True)
    return result


def tracker():
    """(a Gurobi callback, its record): when each solution is found (runtime, objective) and when the bound first
    closes the gap to Gurobi's default MIPGap (1e-4): the optimum proved, the pool still filling"""
    events = dict(found=[], proved=None)

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            events["found"].append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ)))
        elif where == GRB.Callback.MIP and events["proved"] is None:
            best, bound = model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND)
            if best < GRB.INFINITY and best - bound <= 1e-4 * abs(best):
                events["proved"] = model.cbGet(GRB.Callback.RUNTIME)
    return cb, events


def table(res):
    lines = [f"{res['case']} {dict(res['mesh'])} space={res['space']}: {sum(res['options_before'].values())} options "
             f"({sum(res['options_after'].values())} after dominance), {res['pairs']} pairs, {res['counts']}, "
             f"{res['variables']} "
             f"variables ({res['binaries']} binary), {res['rows']} rows + {res['general_constraints']} indicators; "
             f"price {res['seconds']['price']:.1f} s, build {res['seconds']['build']:.1f} s, solve "
             f"{res['seconds']['solve']:.1f} s ({res['solver']}), status {res['status']}, T {res['T'] * 1e3:.3f} ms, "
             f"bound {res['bound'] * 1e3:.3f} ms, "
             f"gap {res['gap']:.2%}; "
             f"pool {res['pool']} (T "
             f"{res['pool_objectives'][0] * 1e3:.3f}-{res['pool_objectives'][1] * 1e3:.3f} ms, {res['pool_options']} "
             f"distinct op-option assignments) -> {res['deduped']} signatures; T4 (small instance check) "
             f"ok={res['t4']['ok']} error={res['t4']['error']}",
             "", "| S1 rank | MILP ms | S1 ms | MILP / S1 | label | compute | merge | NCCL | CE | wait comm | wait "
             "devices | launches | weights GiB | peak GiB |", "|" + "---|" * 14]
    for k, r in enumerate(res["rows_"], 1):
        if r["s1"] is None:
            lines.append(f"| - | {r['milp'] * 1e3:.3f} | n/a | | {r['label']} | {r['error'][:80]} |")
            continue
        b = r["breakdown"]
        lines.append(f"| {k} | {r['milp'] * 1e3:.3f} | {r['s1'] * 1e3:.3f} | "
                     f"{r['milp'] / r['s1']:.3f}{' (> 1)' if r['milp'] > r['s1'] else ''} | "
                     f"{r['label']} | " + " | ".join(f"{b[x] * 1e3:.3f}" for x in ("compute", "merge", "nccl", "ce",
                                                                                   "wait_comm", "wait_devices"))
                     + f" | {b['kernels']} | {r['weight_bytes'] / 2**30:.3f} | {r['peak_bytes'] / 2**30:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cmd, name, mi_ = sys.argv[1], sys.argv[2], int(sys.argv[3])
    cs_ = case(name, "full")
    if cmd == "sizes":
        res = sizes(cs_, MESHES[mi_], int(sys.argv[5]) if len(sys.argv) > 5 else 20, random.Random(0))
        with open(sys.argv[4], "w") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res["totals"], indent=1))
    else:
        run(cs_, MESHES[mi_], sys.argv[4], sys.argv[5], float(sys.argv[6]) if len(sys.argv) > 6 else 1800.0)
