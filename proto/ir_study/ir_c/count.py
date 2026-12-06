"""Space size, signature count, objects to price and MILP size of IR C per case x mesh (NOTES.md sections 2, 4, 5).

usage: count.py SIZE MESH_INDEX OUT.json      (SIZE small | full; MESH_INDEX into common.cases.MESHES)

Per op of C4 (C2 / C3 are subsets; the per-op counts do not depend on the cut): x (splittable axes), skeletons
(enumerated) and the closed form without divisibility, families (knobs counted by space.multiplicity), distinct
signature entries (enumerated) and their closed form, interface classes per tensor on each side of every edge (the
y variables of the MILP pair them).  Per weight its start options.  Per case: log10 of the products, optional ops as in
IR-0 (+1), edge pair counts, MILP rows.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict

from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c.ir import TIME, Family, is_spatial, reads
from proto.ir_study.ir_c.lower import computed
from proto.ir_study.ir_c.space import (MERGES, multiplicity, op_entry, op_signature, param_options, partial,
                                       route_options, signatures_closed, skeletons, skeletons_closed, splittable)


def interface(digits, axes):
    """what a family's tasks look like from one tensor (axes: the op's names of the tensor's axes): its digits on those
    axes (with the dims and placement of their shift digits), the dims it binds off them (replication / partial
    holders), its time levels off them (repetition over slots)"""
    on = tuple((d.axis, d.n, d.role, tuple((digits[j].role, digits[j].n, digits[j].axis in axes) for j in d.shift))
               for d in digits if d.axis in axes)
    return (on, frozenset(d.role for d in digits if d.axis not in axes and is_spatial(d)),
            tuple(sorted(d.role for d in digits if d.axis not in axes and d.role in TIME)))


def per_op(cs, mesh, op):
    g = cs.g
    o = g.op_by_name(op)
    t0 = time.time()
    n_sk = n_fam = n_core = 0
    sigs = set()
    side = {k: defaultdict(set) for k in ("cons", "prod", "cons_layout", "prod_layout", "cons_time", "prod_time")}
    ins = list(dict.fromkeys(o.inputs))
    causal = bool(o.spec.get("causal"))
    for digits in skeletons(g, o, mesh):
        n_sk += 1
        layouts, rules = multiplicity(cs, o, digits)
        n_core += layouts
        n_fam += layouts * rules
        sigs.add(op_entry(g, mesh, Family(op, digits)) if causal else op_signature(mesh, digits))
        views = [("cons", t, reads(g, o, t), route_options(g, o, digits, t)) for t in ins]
        views += [("prod", cs.class_of[out], set(o.iter_axes) - set(o.out_contract(out)),
                   MERGES if partial(cs, o, digits) else ("consumer",)) for out in o.outputs]
        for kind, t, axes, rules_t in views:
            on, off, off_time = interface(digits, axes)
            side[kind][t].update((on, off, off_time, r) for r in rules_t)
            side[kind + "_layout"][t].add((tuple(x for x in on if x[2] not in TIME), off))
            back = {v: k for k, v in o.spec.get("rename", {}).get(t, {}).items()} if kind == "cons" else {}
            loops = frozenset((back.get(x[0], x[0]), x[1], bool(x[3])) for x in on if x[2] in TIME)
            side[kind + "_time"][t].update((loops, tuple(x for x in on if x[2] in TIME), off_time, r) for r in rules_t)
    x = len(splittable(g, o))
    loops = {k: {t: entry_counts(v) for t, v in d.items()} for k, d in side.items() if k.endswith("_time")}
    return dict(op=op, x=x, skeletons=n_sk, skeletons_closed=skeletons_closed(x, mesh), cores=n_core,
                families=n_fam, signatures=len(sigs), signatures_closed=signatures_closed(x, mesh),
                **{k: {t: len(v) for t, v in d.items()} for k, d in side.items()},
                **{k + "_entries": v for k, v in loops.items()}, seconds=round(time.time() - t0, 2))


def entry_counts(classes):
    """time classes of one side of an edge -> (A, B): per loop entry (tensor axis, extent, shifted) the number of
    classes holding it, per pair of entries the number holding both"""
    A, B = defaultdict(int), defaultdict(int)
    for loops, *_ in classes:
        es = sorted(loops)
        for e in es:
            A[e] += 1
        for i, e in enumerate(es):
            for f in es[i + 1:]:
                B[(e, f)] += 1
    return dict(A), dict(B)


def aligned(p, c):
    """pairs of time classes sharing a loop entry (inclusion-exclusion: a class has at most two entries)"""
    (Ap, Bp), (Ac, Bc) = p, c
    return sum(n * Ac.get(e, 0) for e, n in Ap.items()) - sum(n * Bc.get(k, 0) for k, n in Bp.items())


def totals(cs, rows, mesh):
    """per case: log10 #families / #signatures (optional ops +1, as IR-0), weights, edge pairs, MILP size"""
    g = cs.g
    base = set(computed(cs, cs.choice))
    opt = {op for op in cs.ops if op not in base or any(len(cs.alternatives.get(cs.class_of[t], ())) > 1
                                                         for t in g.op_by_name(op).outputs)}
    by = {r["op"]: r for r in rows}
    fam = sum(math.log10(by[op]["families"] + (op in opt)) for op in cs.ops)
    sig = sum(math.log10(by[op]["signatures"] + (op in opt)) for op in cs.ops)
    weights = {w: len(param_options(g, w, mesh)) for w in cs.params}
    residents = g.extraction.residents
    edges, sums = 0, defaultdict(int)
    for op in cs.ops:
        for t in by[op]["cons"]:
            prods = [by[p] for p in cs.alternatives.get(t, ())]
            fixed = [weights[w] for w in (residents.get(t), t) if w in weights] + ([1] if t in cs.inputs else [])
            for kind in ("", "_layout", "_time"):
                nc = by[op]["cons" + kind][t]
                for npi in [p["prod" + kind][t] for p in prods] + fixed:
                    sums["pairs" + kind] += npi * nc
                    sums["rows" + kind] += npi + nc
            cons_e = by[op]["cons_time_entries"][t]
            for p in prods:
                sums["pairs_aligned"] += aligned(p["prod_time_entries"][t], cons_e)
                sums["pipe_vars"] += len(set(p["prod_time_entries"][t][0]) & set(cons_e[0]))
            edges += len(prods) + len(fixed)
    fam_vars = sum(by[op]["families"] for op in cs.ops)
    cores = sum(by[op]["cores"] for op in cs.ops)
    n = len(cs.ops)
    return dict(log10_families=round(fam + sum(math.log10(k) for k in weights.values()), 1),
                log10_signatures=round(sig, 1), ops=n, optional=len(opt), weights=weights, edges=edges,
                family_vars=fam_vars, cores=cores, skeleton_vars=sum(by[op]["skeletons"] for op in cs.ops), **sums,
                naive_vars=fam_vars + sums["pairs"] + 2 * n + 1, naive_rows=n + sums["rows"] + 2 * edges + 2 * n,
                factored_vars=cores + sums["pairs_layout"] + sums["pairs_aligned"] + 2 * n + 1,
                factored_rows=n + sums["rows_layout"] + sums["rows_time"] + 2 * edges + 2 * n,
                skeleton_level_vars=sum(by[op]["skeletons"] for op in cs.ops) + sums["pairs_layout"]
                + sums["pipe_vars"] + 2 * n + 1,
                skeleton_level_rows=n + sums["rows_layout"] + sums["pipe_vars"] * 2 + 2 * edges + 2 * n)


def main():
    size, mi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    mesh = MESHES[mi]
    c4 = case("C4", size)
    rows = []
    for op in c4.ops:
        rows.append(per_op(c4, mesh, op))
        r = rows[-1]
        print(f"{op:24s} x={r['x']} skel={r['skeletons']:>8} closed={r['skeletons_closed']:>8} cores={r['cores']:.3e} "
              f"fam={r['families']:.3e} "
              f"sig={r['signatures']:>6} sigclosed={r['signatures_closed']:>6} {r['seconds']}s", flush=True)
    result = dict(size=size, mesh=mesh, cases={})
    for cn in ("C2", "C3", "C4"):
        cs = case(cn, size)
        result["cases"][cn] = totals(cs, rows, mesh)
        print(cn, json.dumps(result["cases"][cn]), flush=True)
    result["ops"] = [{k: v for k, v in r.items() if not k.endswith("_entries")} for r in rows]
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
