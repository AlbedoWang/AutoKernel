"""Step 3 D, part 2: the MILP of a case's full factored space on a mesh (the pickle d2_price.py saved), built and not
solved, and the MIP starts for the later solve. Build: FMILP in search mode (objective min T), its size and build
time. Starts: every evaluation program of experts.py with its best 1/N weight starts (b_baseline.json), fused as
NOTES_search section 10.3 (milp.fuse), mapped onto the factored options -- per op its family with local digits and
zigzag stripped, resolved by the factored rule, with its merge rule (consumer where the digits leave nothing partial)
and routes; an option dominance removed is replaced by a kept option dominating it (reported) --, G' (the use /
resident variables) and the weight starts fixed by bounds; that fixed model solved (fusion, pairs, pipes free; LIMIT
seconds, 8 threads): feasible or not, its T, against S1 of the program at its best 1/N starts (b_baseline) and S1 of
the program the mapped options stand for (FMILP.program() of the fixed solution, lowered and priced). Bounds restored
after each. Also the attention pieces those S1 prices took from the roofline (Blocks.fallback; exit 1 when any).
usage: python -P d2_build.py PICKLE BASELINE_JSON OUT.json LIMIT --case CASE --mesh {8,2x4,4x2}
       [--legacy-sublayer-override]  (README section 5 environment; C2 / C5 frozen without the override, CLAUDE.md)"""
import argparse
import json
import sys
import time
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.factored import FMILP, Builder, FSpace, _vector, strip
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import US, fuse

MESH = None                             # set by main (--mesh); map_family reads it


def group(r):
    return (tuple(sorted((str(t), r.keys[t]) for t in r.keys)), tuple(sorted(r.cm.items())),
            (r.tclass, tuple(sorted(r.reads.items())), tuple(sorted(r.writes.items())), r.tasks) if r.fusable else ())


def dominates(q, r):
    return all(r.loops[t] <= q.loops[t] for t in r.loops) and all(a <= b for a, b in zip(_vector(q), _vector(r)))


def map_family(fs, builders, f):
    """(option index, note) of family f in the factored space, or (None, why)"""
    cs = fs.case
    op = fs.g.op_by_name(f.op)
    b = builders.setdefault(f.op, Builder(cs, MESH, f.op, fs.blocks))
    digits = b.resolve(strip(f.digits))
    merge = f.merge if SP.partial(cs, op, digits) else "consumer"
    routes = {t: r for t, r in f.routes if r != "stream"}
    for r, o in enumerate(fs.options[f.op]):
        if o.fam.digits == digits and o.fam.merge == merge and dict(o.fam.routes) == routes:
            return r, ""
    try:
        opt = b.options(strip(f.digits), [(merge, tuple((t, routes.get(t, "stream"))
                                                        for t in dict.fromkeys(op.inputs)))])[0]
    except (Illegal, ValueError, IndexError) as e:
        return None, f"{f.op}: not an option of the space ({type(e).__name__}: {e})"[:200]
    for r, o in enumerate(fs.options[f.op]):
        if group(o) == group(opt) and dominates(o, opt):
            return r, f"{f.op}: its option was removed by dominance; started from option {r}, which dominates it"
    return None, f"{f.op}: its option is not among the kept options and none dominates it"


def main(path, baseline, out, limit, case_name, mesh):
    global MESH
    MESH = mesh
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(MESH)}", flush=True)
    m, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace.load(path, cs, m, tab)
    t_load = time.time() - t0
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    t_build = time.time() - t0
    M = mi.m
    size = dict(variables=M.NumVars, binaries=M.NumBinVars, integers=M.NumIntVars, rows=M.NumConstrs,
                nonzeros=M.NumNZs, general_constraints=M.NumGenConstrs, sos=M.NumSOS, quadratic=M.NumQConstrs,
                x=len(mi.x), y=len(mi.y), f=len(mi.f), pipe=len(mi.pipe), tg=len(mi.tg),
                w=len({id(v) for v in mi.w.values()} - {id(v) for v in mi.y.values()}),
                overlap_binaries=len(mi.streams), load_seconds=t_load, build_seconds=t_build,
                forest=getattr(mi, "forest_stats", None), **getattr(mi, "ce_stats", {}))
    print("MILP", json.dumps(size), flush=True)
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    builders, rows, starts = {}, [], {}
    M.Params.OutputFlag = 0
    M.Params.TimeLimit = limit
    for label, knobs, make in E.programs(cs, MESH):
        name = f"{label} {knobs}"
        ref = best.get((label, json.dumps(knobs, sort_keys=True)))
        if not ref or "best" not in ref:
            rows.append(dict(program=name, mapped=False,
                             why=f"no 1/N baseline (not applicable on {case_name} mesh {mesh_name(MESH)})"))
            continue
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
        prog, edges = fuse(cs, MESH, make(), m, tab, fs.blocks)
        prog = replace(prog, params=params)
        choice = {**cs.choice, **dict(prog.choice)}
        ops = set(computed(cs, choice))
        pick, notes, why = {}, [], None
        for f in prog.families:
            r, note = map_family(fs, builders, f)
            if r is None:
                why = note
                break
            pick[f.op] = r
            if note:
                notes.append(note)
        place = {}
        for w, d in params:
            if d not in fs.placements[w]:
                why = why or f"weight {w}: start {d} is not a 1/N placement"
                break
            place[w] = fs.placements[w].index(d)
        if why:
            rows.append(dict(program=name, mapped=False, why=why))
            continue
        fixed = []
        for (op, r), v in mi.x.items():
            val = 1 if pick.get(op) == r else 0
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = val
        for c, w in fs.residents.items():
            v = mi.mat[w]
            fixed.append((v, v.LB, v.UB))
            v.LB = v.UB = int(choice.get(c) == w)
        for (w, k), v in mi.z.items():
            if w in place:
                fixed.append((v, v.LB, v.UB))
                v.LB = v.UB = int(place[w] == k)
        t0 = time.time()
        M.optimize()
        row = dict(program=name, mapped=True, notes=notes, status=M.Status, seconds=time.time() - t0,
                   s1_one_n=ref["best"]["makespan"], ops=len(pick), computed=len(ops))
        if M.SolCount:
            row.update(milp=mi.T.X / US, fused=sum(v.X > 0.5 for v in mi.f.values()))
            try:
                row["s1_resolved"] = price(cs, lower(cs, MESH, mi.program()), m, tab, fs.blocks).makespan
            except (Illegal, ValueError, IndexError) as e:
                row["resolved_error"] = f"{type(e).__name__}: {e}"[:200]
            starts[name] = dict(x={op: r for op, r in pick.items()}, z=place,
                                mat={w: int(choice.get(c) == w) for c, w in fs.residents.items()},
                                f=[list(e) for e, v in mi.f.items() if v.X > 0.5])
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        M.update()                      # a bound read before the update returns the fixed value (D11, NOTES 19.3)
        rows.append(row)
        print(_line(row), flush=True)
    fallback = sum(fs.blocks.fallback.values())
    json.dump(dict(size=size, rows=rows, starts=starts, roofline_pieces=fallback), open(out, "w"), indent=1,
              default=str)
    print("\n| program | maps | status | MILP T ms | S1 1/N ms | MILP / S1 | S1 resolved ms | MILP / S1 resolved | "
          "seconds | notes |\n|" + "---|" * 10)
    for r in rows:
        print(_line(r))
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, the S1 prices above): {fallback}")
    if fallback:
        sys.exit(1)


def _line(r):
    if not r.get("mapped"):
        return f"| {r['program']} | no | | | | | | | | {r['why']} |"
    f = lambda v: "n/a" if v is None else f"{v * 1e3:.3f}"
    q = lambda a, b: "n/a" if a is None or b is None else f"{a / b:.3f}" + (" (> 1)" if a > b * (1 + 1e-9) else "")
    milp = r.get("milp")
    return (f"| {r['program']} | yes | {r['status']} | {f(milp)} | {f(r['s1_one_n'])} | {q(milp, r['s1_one_n'])} | "
            f"{f(r.get('s1_resolved'))} | {q(milp, r.get('s1_resolved'))} | {r['seconds']:.1f} | "
            f"{'; '.join(r['notes']) or '-'} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle")
    ap.add_argument("baseline")
    ap.add_argument("out")
    ap.add_argument("limit", type=float)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.pickle, args.baseline, args.out, args.limit, *target(args))
