"""M2c step 1: the size of the Stage 1 MILP (spatial_milp.SpatialMILP over the pruned MacroView) of a full-layer case
and mesh, per family of variables / rows / nonzeros (Gurobi's counts after update, read before and after each part of
the build: the methods are wrapped, the parts between them are the rest of SpatialMILP.__init__), the SpatialSpace's
options and pairs per MacroOp, and the counts behind candidate lossless reductions:
  identical pairs   per class t, producer keys of one producer MacroOp whose Pair (every field, the NCCL variant
                    included) is the same for every need key of t (one y could stand for them), and per (t, need key)
                    the producer keys sharing one Pair (the per-need-key grouping)
  coexistence       pairs whose producer MacroOp and every reader MacroOp of the need key are computed together by
                    no G' (coarsen._branches lifted to MacroOps): y is 0 in every feasible solution
  device symmetry   engine / DAG rows whose coefficients are equal to another device's row of the same kind
usage: python -P m2c_size.py OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import time
from collections import Counter, defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c import milp as MI
from proto.ir_study.ir_c import spatial_milp as SM
from proto.ir_study.ir_c.coarsen import _branches, coarsen
from proto.ir_study.ir_c.price import CONTRACT
from proto.ir_study.ir_c.spatial import SpatialSpace

MARKS = []


def mark(model, tag):
    model.update()
    MARKS.append((tag, model.NumVars, model.NumConstrs, model.NumNZs, model.NumBinVars, time.time()))


def wrap(cls, name):
    orig = getattr(cls, name)

    def f(self, *a, **k):
        mark(self.m, f"{name} start")
        out = orig(self, *a, **k)
        mark(self.m, f"{name} end")
        return out
    setattr(cls, name, f)


def main(out, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=16)
    view = SM.MacroView(sp, prune=True)
    for meth in ("_gprime", "_transfers", "_pair_rows", "_blocking", "_dag_rows"):
        wrap(SM.SpatialMILP, meth)
    wrap(MI.MILP, "_whole_first_ce")
    t0 = time.time()
    milp = SM.SpatialMILP(view)
    mark(milp.m, "end")
    build = time.time() - t0
    at = {tag: (v, r, z, b) for tag, v, r, z, b, _ in MARKS}
    spans = [("x, use, cover", None, "_gprime start"), ("G' (_gprime: mat, avail, input, resident)", "_gprime start",
                                                         "_gprime end"),
             ("z, place", "_gprime end", "_transfers start"), ("_transfers (need, y, yr, w)", "_transfers start",
                                                                "_transfers end"),
             ("_pair_rows", "_pair_rows start", "_pair_rows end"),
             ("S, F, T, CE, Comm; dur, T >= F, Comm row", "_pair_rows end", "_blocking start"),
             ("_blocking (edge rows; wr vars)", "_blocking start", "_blocking end"),
             ("_dag_rows without cu", "_dag_rows start", "_dag_rows end"),
             ("  of which cu (_whole_first_ce)", "_whole_first_ce start", "_whole_first_ce end"),
             ("engine rows", "_dag_rows end", "end")]
    rows = []
    for label, a, b in spans:
        va = at[a] if a else (0, 0, 0, 0)
        vb = at[b]
        d = [vb[k] - va[k] for k in range(4)]
        if label.startswith("_dag_rows"):
            c = [at["_whole_first_ce end"][k] - at["_whole_first_ce start"][k] for k in range(4)]
            d = [d[k] - c[k] for k in range(4)]
        rows.append(dict(part=label, vars=d[0], rows=d[1], nonzeros=d[2], binaries=d[3]))
    total = at["end"]
    nd = sum(1 for t in view.need for j, us in view.need[t].items() if us[0][0] != CONTRACT)
    multi = sum(1 for (t, c, i, j), v in milp.w.items() if v is not milp.y[t, i, j])
    detail = dict(need=nd, y=len(milp.y), yr=len(milp.yr), w=multi, wr=len(milp.wr), G=len(milp.G), dag=milp.ce_stats)
    print(f"{name} {mesh_name(mesh)}: {len(cg.macros)} MacroOps, options {sum(len(v) for v in view.options.values())}, "
          f"pairs {len(sp.pairs)}; MILP {total[0]} variables ({total[3]} binary), {total[1]} rows, {total[2]} "
          f"nonzeros; built in {build:.1f} s\n")
    print("| part | variables | binary | rows | nonzeros |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['part']} | {r['vars']} | {r['binaries']} | {r['rows']} | {r['nonzeros']} |")
    print(f"\ninside _transfers: need {nd}, y {len(milp.y)}, yr {len(milp.yr)}, w (multi-reader views) {multi}; "
          f"wr (from _blocking / _dag_rows) {len(milp.wr)}; DAG {milp.ce_stats}")
    # per MacroOp
    per = []
    for mc in cg.macros:
        opts = len(view.options[mc.name])
        rd = sum(1 for (t, i, j) in sp.pairs if any(u[1] == mc.name for u in view.need[t][j]))
        pr = sum(1 for (t, i, j) in sp.pairs if view.prod[t][i][0][1] == mc.name)
        per.append(dict(macro=mc.name, options=opts, inputs=len(mc.inputs), pairs_read=rd, pairs_made=pr))
    # identical pairs
    same_all, same_j, groups_j = 0, 0, 0
    for t, prods in view.prod.items():
        js = list(view.need.get(t, {}))
        byp = defaultdict(list)
        for i, srcs in prods.items():
            byp[srcs[0][1] if srcs[0][0] == "op" else (srcs[0][0], i)].append(i)
        for p, keys in byp.items():
            sig = Counter(tuple(repr(sp.pairs[t, i, j].__dict__) for j in js) for i in keys)
            same_all += sum(n - 1 for n in sig.values())
            for j in js:
                sj = Counter(repr(sp.pairs[t, i, j].__dict__) for i in keys)
                same_j += sum(n - 1 for n in sj.values())
                groups_j += len(sj)
    # coexistence
    br = _branches(cs)
    mbr = {mc.name: frozenset.intersection(*(br[x] for x in mc.ops)) for mc in cg.macros}
    never = 0
    for (t, i, j) in sp.pairs:
        src = view.prod[t][i][0]
        users = view.need[t][j]
        if src[0] != "op" or users[0][0] == CONTRACT:
            continue
        if all(not (mbr[src[1]] & mbr[c]) for _, c, _ in users):
            never += 1
    # device symmetry of the per-device rows (engine, dur, dagc, dagi)
    M = milp.m
    sym = Counter()
    rows_by = defaultdict(list)
    for c in M.getConstrs():
        nm = c.ConstrName
        if nm.startswith(("engine[", "dagc[", "dagi[", "dur[")):
            kind = nm.split("[")[0]
            body = nm[nm.index("[") + 1:-1].rsplit(",", 1)[0]
            row = M.getRow(c)
            key = tuple(sorted((row.getVar(k).index, round(row.getCoeff(k), 9)) for k in range(row.size())))
            rows_by[kind, body].append((key, round(c.RHS, 9)))
    for (kind, body), lst in rows_by.items():
        seen = set()
        for x in lst:
            if x in seen:
                sym[kind] += 1
            seen.add(x)
    red = dict(identical_all_needs=same_all, identical_per_need=same_j, groups_per_need=groups_j,
               never_coexist=never, duplicate_device_rows=dict(sym),
               device_rows=dict(Counter(k for k, _ in rows_by for _ in rows_by[k, _])))
    print(f"\ncandidate reductions: y identical over every need key {same_all} of {len(milp.y)}; per (class, need key) "
          f"groups {groups_j} for {same_j + groups_j} pairs ({same_j} mergeable per need key); pairs whose producer and "
          f"readers never coexist {never}; per-device rows equal to another device's row of the same kind "
          f"{dict(sym)}")
    print("\n| MacroOp | options | inputs | pairs read | pairs made |\n|---|---|---|---|---|")
    for r in sorted(per, key=lambda r: -r["pairs_read"]):
        print(f"| {r['macro']} | {r['options']} | {r['inputs']} | {r['pairs_read']} | {r['pairs_made']} |")
    json.dump(dict(case=name, mesh=mesh_name(mesh), total=dict(vars=total[0], rows=total[1], nonzeros=total[2],
                                                                binaries=total[3]),
                   build_seconds=build, parts=rows, detail=detail, per_macro=per, reductions=red), open(out, "w"),
              indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, *target(args))
