"""Step 3 item B: the fair expert baseline under the 1/N weight rule (a case at full size on a mesh, h100x8 model
values).  Every evaluation program of experts.py (catalog families with their knobs, Mercury, the programs outside the
catalog), fused as NOTES_search.md section 10.3 (milp.fuse), its weights (ir_c/weights.program_weights: model weights
read by its computed ops, and the resident weights its G' takes) started at 1/N placements (space.param_options),
lowered and priced by S1:
  full layers (the default): the weight starts by ir_c/weights.weight_coord_descent (aligned init, coordinate descent
    on S1; the routine Stage 2 uses), per program its S1 at its own placement (fused, weights as the program placed
    them: where read, or FSDP's hidden-axis shards), at the aligned init and at the descent's end, the passes and S1
    evaluations; the JSON's weight_start says so;
  --legacy-sublayer-override (the frozen sub-layers C2 / C5): every combination of the 1/N placements, per program
    the best by S1 -- the enumeration the past C2 / C5 results were made with, unchanged.
Next to them the section 10.3 value of REF (fused, own weights), when given.  Also the attention pieces the S1 prices
took from the roofline (Blocks.fallback, summed over the worker processes; exit 1 when any).  An error a program's
construction, lowering or pricing raises (Illegal, ValueError, IndexError) is recorded with the file:line it was
raised at; any other exception stops the run.
usage: python -P b_baseline.py OUT.json CP3B_CP2_FUSED_C2_8.json|- [PROCESSES] --case CASE --mesh {8,2x4,4x2}
       [--legacy-sublayer-override]  (README section 5 environment; - : no section 10.3 column; C2 / C5 frozen without
       the override, CLAUDE.md)"""
import argparse
import itertools
import json
import sys
import time
import traceback
from dataclasses import replace
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.weights import program_weights as weights
from proto.ir_study.ir_c.weights import weight_coord_descent

MESH = None                     # the mesh (set by main before the pool forks)
_ENV = {}
CASE = [None]                   # the case name (set by main before the pool forks)
WEIGHT_START = ("coordinate-descent local optimum (ir_c/weights.weight_coord_descent, aligned init; same routine as "
                "Stage 2)")


def where(ex):
    """file:line the exception was raised at"""
    f = traceback.extract_tb(ex.__traceback__)[-1]
    return f"{f.filename}:{f.lineno}"


def env():
    if not _ENV:
        cs = case(CASE[0], "full")
        m, tab = load("h100x8")
        _ENV.update(cs=cs, m=m, tab=tab, blocks=Blocks(cs, m, tab))
    return _ENV


def task(args):
    k, label, knobs, combo = args
    e = env()
    cs = e["cs"]
    make = next(mk for lb, kn, mk in E.programs(cs, MESH) if lb == label and kn == knobs)
    seen = sum(e["blocks"].fallback.values())
    fused, edges = fuse(cs, MESH, make(), e["m"], e["tab"], e["blocks"])
    prog = replace(fused, params=combo)
    t0 = time.time()
    try:
        r = price(cs, lower(cs, MESH, prog), e["m"], e["tab"], e["blocks"])
        return dict(k=k, makespan=r.makespan, breakdown=r.breakdown, fused_edges=len(edges),
                    seconds=time.time() - t0, roofline=sum(e["blocks"].fallback.values()) - seen)
    except (Illegal, ValueError, IndexError) as ex:
        return dict(k=k, error=f"{type(ex).__name__}: {ex}"[:200], where=where(ex),
                    roofline=sum(e["blocks"].fallback.values()) - seen)


def axes(params):
    return [[w, [x.axis for x in d]] for w, d in params]


def descent(args):
    """one program: fused, its own placement's S1, then weight_coord_descent from the aligned init"""
    k, label, knobs = args
    e = env()
    cs = e["cs"]
    make = next(mk for lb, kn, mk in E.programs(cs, MESH) if lb == label and kn == knobs)
    seen = sum(e["blocks"].fallback.values())
    t0 = time.time()
    try:
        fused, edges = fuse(cs, MESH, make(), e["m"], e["tab"], e["blocks"])
        own = price(cs, lower(cs, MESH, fused), e["m"], e["tab"], e["blocks"])
        wc = weight_coord_descent(cs, MESH, fused, e["m"], e["tab"], e["blocks"])
    except (Illegal, ValueError, IndexError) as ex:
        return dict(k=k, error=f"{type(ex).__name__}: {ex}"[:200], where=where(ex),
                    roofline=sum(e["blocks"].fallback.values()) - seen)
    return dict(k=k, fused_edges=len(edges), fences=list(fused.fences),
                own=dict(makespan=own.makespan, breakdown=own.breakdown),
                init=dict(makespan=wc.init_s1, params=axes(wc.init_params),
                          gather_bytes={w: min(wc.init_gather[w]) for w in wc.order}),
                best=dict(makespan=wc.s1, params=axes(wc.params), breakdown=wc.breakdown),
                order=list(wc.order), options=wc.options, gather_bytes_all=wc.init_gather, passes=wc.passes,
                evaluations=wc.evaluations, trace=list(wc.trace), seconds=time.time() - t0,
                roofline=sum(e["blocks"].fallback.values()) - seen)


def main(out, ref_path, procs, case_name, mesh, legacy=False):
    global MESH
    CASE[0], MESH = case_name, mesh
    e = env()
    cs = e["cs"]
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(MESH)}", flush=True)
    ref = {(r["program"], json.dumps(r["knobs"], sort_keys=True)): r
           for r in (json.load(open(ref_path))["rows"] if ref_path != "-" else [])}
    if not legacy:
        return main_descent(out, ref, procs, case_name, e)
    jobs, progs = [], []
    for label, knobs, make in E.programs(cs, MESH):
        try:
            prog = make()
            lower(cs, MESH, prog)
        except (Illegal, ValueError, IndexError) as ex:
            progs.append(dict(program=label, knobs=knobs, applicable=False, error=f"{type(ex).__name__}: {ex}"[:200],
                              where=where(ex)))
            continue
        ws = weights(cs, prog)
        opts = [[(w, d) for d in SP.param_options(cs.g, w, MESH)] for w in ws]
        combos = list(itertools.product(*opts))
        progs.append(dict(program=label, knobs=knobs, applicable=True, weights=ws, own_params=[
            [w, [list(map(str, (x.axis, x.n, x.role))) for x in d]] for w, d in prog.params], combos=len(combos)))
        for combo in combos:
            jobs.append((len(jobs), label, knobs, tuple(combo)))
    print(f"{len(progs)} programs, {sum(p['applicable'] for p in progs)} applicable; {len(jobs)} plans to price",
          flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        res = {r["k"]: r for r in pool.imap_unordered(task, jobs)}
    wall = time.time() - t0
    lines = ["| program | knobs | weights (1/N options each) | combinations | best 1/N S1 ms | best placement | "
             "section 10.3 S1 ms (fused, own weights) | change |", "|" + "---|" * 8]
    for p in progs:
        if not p["applicable"]:
            lines.append(f"| {p['program']} | {p['knobs']} | not applicable: {p['error'][:80]} ({p['where']}) |")
            continue
        mine = [(res[j[0]], j) for j in jobs if j[1] == p["program"] and j[2] == p["knobs"]]
        ok = [(r, j) for r, j in mine if "makespan" in r]
        p["results"] = [dict(params=[[w, [x.axis for x in d]] for w, d in j[3]], **{k: v for k, v in r.items()
                                                                                    if k != "k"}) for r, j in mine]
        r0 = ref.get((p["program"], json.dumps(p["knobs"], sort_keys=True)))
        base = r0["makespan"] if r0 and r0.get("applicable") else None
        if not ok:
            err = next((r for r, _ in mine if "error" in r), {})
            lines.append(f"| {p['program']} | {p['knobs']} | {len(p['weights'])} | {p['combos']} | none priced: "
                         f"{err.get('error', '')[:80]} ({err.get('where')}) | | {base and f'{base * 1e3:.3f}'} | |")
            continue
        best, j = min(ok, key=lambda rj: rj[0]["makespan"])
        p["best"] = dict(makespan=best["makespan"], params=[[w, [x.axis for x in d]] for w, d in j[3]],
                         breakdown=best["breakdown"])
        place = ", ".join(f"{w.replace('layer_self_attn_', '').replace('layer_', '')}:{'/'.join(x.axis for x in d)}"
                          for w, d in j[3])
        lines.append(f"| {p['program']} | {p['knobs'] or '-'} | {len(p['weights'])} | {p['combos']} | "
                     f"{best['makespan'] * 1e3:.3f} | {place} | {base * 1e3:.3f} | "
                     f"{(best['makespan'] - base) * 1e3:+.3f} |" if base else
                     f"| {p['program']} | {p['knobs'] or '-'} | {len(p['weights'])} | {p['combos']} | "
                     f"{best['makespan'] * 1e3:.3f} | {place} | n/a | |")
    roofline = sum(r.get("roofline", 0) for r in res.values()) + sum(e["blocks"].fallback.values())
    json.dump(dict(case=case_name, mesh=mesh_name(MESH), mesh_dims=MESH, jobs=len(jobs), wall_seconds=wall,
                   processes=procs, programs=progs, roofline_pieces=roofline), open(out, "w"), indent=1, default=str)
    print(f"{len(jobs)} lowered + priced plans in {wall:.0f} s on {procs} processes\n")
    print("\n".join(lines))
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, every worker, fusion pricing included): "
          f"{roofline}")
    if roofline:
        sys.exit(1)


def main_descent(out, ref, procs, case_name, e):
    cs = e["cs"]
    jobs, progs = [], []
    for label, knobs, make in E.programs(cs, MESH):
        try:
            prog = make()
            lower(cs, MESH, prog)
        except (Illegal, ValueError, IndexError) as ex:
            progs.append(dict(program=label, knobs=knobs, applicable=False, error=f"{type(ex).__name__}: {ex}"[:200],
                              where=where(ex)))
            continue
        progs.append(dict(program=label, knobs=knobs, applicable=True, k=len(jobs)))
        jobs.append((len(jobs), label, knobs))
    print(f"{len(progs)} programs, {len(jobs)} applicable; weight starts: {WEIGHT_START}", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        res = {r["k"]: r for r in pool.imap_unordered(descent, jobs)}
    wall = time.time() - t0
    lines = ["| program | knobs | weights (candidates each) | own S1 ms | aligned init S1 ms | final S1 ms | passes | "
             "S1 evaluations | final placement | section 10.3 S1 ms (REF) |", "|" + "---|" * 10]
    for p in progs:
        if not p["applicable"]:
            lines.append(f"| {p['program']} | {p['knobs']} | not applicable: {p['error'][:80]} ({p['where']}) |")
            continue
        r = res[p.pop("k")]
        p.update({k: v for k, v in r.items() if k != "k"})
        if "error" in r:
            lines.append(f"| {p['program']} | {p['knobs']} | error: {r['error'][:80]} ({r['where']}) |")
            continue
        r0 = ref.get((p["program"], json.dumps(p["knobs"], sort_keys=True)))
        base = f"{r0['makespan'] * 1e3:.3f}" if r0 and r0.get("applicable") else "n/a"
        place = ", ".join(f"{w.replace('layer_self_attn_', '').replace('layer_', '')}:{'/'.join(a)}"
                          for w, a in r["best"]["params"])
        lines.append(f"| {p['program']} | {p['knobs'] or '-'} | {list(r['options'].values())} | "
                     f"{r['own']['makespan'] * 1e3:.3f} | {r['init']['makespan'] * 1e3:.3f} | "
                     f"{r['best']['makespan'] * 1e3:.3f} | {r['passes']} | {r['evaluations']} | {place} | {base} |")
    roofline = sum(r.get("roofline", 0) for r in res.values()) + sum(e["blocks"].fallback.values())
    json.dump(dict(case=case_name, mesh=mesh_name(MESH), mesh_dims=MESH, weight_start=WEIGHT_START, jobs=len(jobs),
                   wall_seconds=wall, processes=procs, programs=progs, roofline_pieces=roofline), open(out, "w"),
              indent=1, default=str)
    print(f"{len(jobs)} programs' weight starts by coordinate descent in {wall:.0f} s on {procs} processes\n")
    print("\n".join(lines))
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, every worker, fusion pricing included): "
          f"{roofline}")
    if roofline:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("ref", help="CP3B_CP2_FUSED_C2_8.json, or - for no section 10.3 column")
    ap.add_argument("procs", type=int, nargs="?", default=8)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.ref, args.procs, *target(args), legacy=args.legacy_sublayer_override)
