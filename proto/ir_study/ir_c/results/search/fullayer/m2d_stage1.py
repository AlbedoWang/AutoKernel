"""M2d: Stage 1 on a full-layer case and mesh at full size, spatial_milp.solve_pareto_skeletons with
time_limit_per_solve=LIMIT passed explicitly (the function's default stays 30.0): the SpatialSpace (spatial.py, PROCS
processes), the sweep (default lambdas, 5 per lambda) and the static SPMD baselines (default / free G'); every Gurobi
optimize() of Stage 1 recorded -- Gurobi's Runtime and the call's wall time (gurobipy.Model.optimize wrapped here, the
code of the snapshot unchanged) -- with the maximum of both; every skeleton and baseline priced by the pipeline
unpack -> milp.fuse ->
ir_c/weights.weight_coord_descent -> S1 (PROCS processes); per contracting MacroOp the skeletons' spatial digits;
wall seconds; Stage 1's peak RSS: the process's high-water mark reset (/proc/self/clear_refs 5) after the SpatialSpace,
VmHWM read after Stage 1 (m2_rss.py's measure; the process's case and SpatialSpace included, the pool workers apart);
Blocks.fallback.
usage: python -P m2d_stage1.py OUT.json PROCS LIMIT --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import time
from multiprocessing import Pool

import gurobipy as gp

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.milp import US, fuse
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons
from proto.ir_study.ir_c.weights import weight_coord_descent

_W = {}
SOLVES = []                                         # (model name, Gurobi Runtime s, optimize() wall s, status)
_OPT = gp.Model.optimize


def _optimize(self, *a, **k):
    t0 = time.perf_counter()
    try:
        return _OPT(self, *a, **k)
    finally:
        SOLVES.append((self.ModelName, self.Runtime, time.perf_counter() - t0, self.Status))


gp.Model.optimize = _optimize


def rss_mib(key="VmRSS"):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1]) / 1024
    return None


def pipeline(prog):
    """unpack (done) -> milp.fuse -> weight_coord_descent -> S1: (S1 seconds, breakdown, weight starts, fallback)"""
    cs, mesh, m, tab, blocks = _W["cs"], _W["mesh"], _W["m"], _W["tab"], _W["blocks"]
    seen = sum(blocks.fallback.values())
    fused, _ = fuse(cs, mesh, prog, m, tab, blocks)
    wc = weight_coord_descent(cs, mesh, fused, m, tab, blocks)
    return (wc.s1, wc.breakdown, [[w, [d.axis for d in ds]] for w, ds in wc.params],
            sum(blocks.fallback.values()) - seen)


def digits(sp, mc, r):
    """the digits of the SpatialSpace's option r of MacroOp mc"""
    return [(d.axis, d.n, d.role, d.zigzag) for d in sp.options[mc][r].digits]


def main(out, procs, limit, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    r0 = rss_mib()
    t0 = time.time()
    sp = SpatialSpace(cg, mesh, m, tab, procs=procs)
    space_s = time.time() - t0
    r1 = rss_mib()
    print(f"case {name} ({len(cg.macros)} MacroOps), mesh {mesh_name(mesh)}: SpatialSpace {space_s:.1f} s "
          f"(options {sum(len(v) for v in sp.options.values())}, pairs {len(sp.pairs)}); RSS {r0:.0f} -> {r1:.0f} MiB",
          flush=True)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    t0 = time.time()
    skeletons, base, stats = solve_pareto_skeletons(sp, time_limit_per_solve=limit)
    stage1_s = time.time() - t0
    peak = rss_mib("VmHWM")
    sweep = SOLVES[2:]                  # solve_pareto_skeletons: the two static SPMD solves first, then the sweep
    print(f"Gurobi optimize() calls: {len(SOLVES)} (2 static SPMD + {len(sweep)} of the sweep); max Runtime "
          f"{max(x[1] for x in SOLVES):.3f} s, max wall {max(x[2] for x in SOLVES):.3f} s; the sweep's sum Runtime "
          f"{sum(x[1] for x in sweep):.1f} s, sum wall {sum(x[2] for x in sweep):.1f} s", flush=True)
    for x in SOLVES:
        print(f"    optimize {x[0]}: Runtime {x[1]:.3f} s, wall {x[2]:.3f} s, status {x[3]}", flush=True)
    print(f"pruning: options {sum(stats['options_before'].values())} -> {sum(stats['options_after'].values())}, pairs "
          f"{stats['pairs']}; model {stats['vars']} variables ({stats['binaries']} binary), {stats['rows']} rows, "
          f"{stats['nonzeros']} nonzeros", flush=True)
    for s in stats["solves"]:
        extra = f", {s['solutions']} pool solutions, {s['kept']} kept, MIP start {s['start_log']}" \
            if s["kind"] == "pool" else ""
        print(f"lambda {s['lam']} {s['kind']}: {s['seconds']:.1f} s, objective {s['objective']}, bound "
              f"{s['bound']:.1f}, gap {s['gap']}{extra}", flush=True)
    print(f"Stage 1: {len(stats['solves'])} solves, {len(skeletons)} distinct skeletons; pruning "
          f"{stats['prune_seconds']:.1f} s, build {stats['build_seconds']:.1f} s, solves "
          f"{stats['sweep_seconds']:.1f} s (max one {max(s['seconds'] for s in stats['solves']):.1f} s), all of "
          f"Stage 1 with baselines {stage1_s:.1f} s; Stage 1 peak RSS {peak:.0f} MiB (VmHWM after the reset; "
          f"the process after the case {r0:.0f}, after the SpatialSpace {r1:.0f})", flush=True)
    _W.update(cs=cs, mesh=mesh, m=m, tab=tab, blocks=sp.blocks)
    progs = [sk.program for sk in skeletons] + [base["default"]["program"], base["free"]["program"]]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(pipeline, progs, chunksize=1)
    pipe_s = time.time() - t0
    contracting = [mc.name for mc in cg.macros if mc.is_contracting]
    rows = []
    for k, (sk, (s1, bd, w, fb)) in enumerate(zip(skeletons, res)):
        rows.append(dict(rank=k, found=[(lam, j, rec) for lam, j, rec in sk.found], sel=sk.original,
                         mat={x: v > 0.5 for x, v in sk.mat.items()}, choice=list(sk.program.choice),
                         contracting={mc: digits(sp, mc, sk.original[mc]) for mc in contracting if mc in sk.sel},
                         grouped={mc: digits(sp, mc, r) for mc, r in sk.original.items() if mc not in contracting},
                         s1=s1, breakdown=bd, weights=w, fallback=fb))
        lam = ", ".join(f"{a}#{b}" for a, b, _ in sk.found)
        print(f"skeleton {k} (lambda {lam}): MILP {sk.found[0][2]['objective']:.1f} us; pipeline S1 {s1 * 1e3:.3f} ms; "
              f"G' {list(sk.program.choice)}", flush=True)
        for mc in contracting:
            if mc in sk.sel:
                print(f"    {mc}: {digits(sp, mc, sk.original[mc])}")
    bases = {}
    for (nm, rec), (s1, bd, w, fb) in zip(base.items(), res[len(skeletons):]):
        bases[nm] = dict(objective=rec["objective"], comp=rec["comp"], comm=rec["comm"], gap=rec["gap"],
                         seconds=rec["seconds"], build_seconds=rec["build_seconds"], sel=rec["sel"],
                         choice=list(rec["program"].choice), s1=s1, breakdown=bd, weights=w, fallback=fb,
                         contracting={mc: [(d.axis, d.n, d.role, d.zigzag) for d in f.digits]
                                      for f in rec["macro_program"].families for mc in [f.op] if mc in contracting})
        b = bd
        print(f"static SPMD ({nm} G'): additive {rec['objective']:.1f} us; pipeline S1 {s1 * 1e3:.3f} ms: compute "
              f"{b['compute'] * 1e3:.3f}, merge {b['merge'] * 1e3:.3f}, NCCL {b['nccl'] * 1e3:.3f}, CE "
              f"{b['ce'] * 1e3:.3f}, wait comm {b['wait_comm'] * 1e3:.3f}, wait devices {b['wait_devices'] * 1e3:.3f}",
              flush=True)
    fallback = sp.fallback + sum(r[3] for r in res)
    print(f"pipeline: {len(progs)} programs in {pipe_s:.1f} s on {procs} processes; Blocks.fallback {fallback}")
    json.dump(dict(case=name, mesh=mesh_name(mesh), macros=len(cg.macros), space_seconds=space_s,
                   options=sum(len(v) for v in sp.options.values()), pairs=len(sp.pairs), stage1_seconds=stage1_s,
                   stats=stats, limit=limit,
                   optimize_calls=[dict(model=a, runtime=b, wall=c, status=d) for a, b, c, d in SOLVES],
                   rss_after_case_mib=r0, rss_after_space_mib=r1, peak_rss_mib=peak, skeletons=rows,
                   baselines=bases, pipeline_seconds=pipe_s, fallback=fallback, us=US), open(out, "w"), indent=1,
              default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    ap.add_argument("limit", type=float)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.procs, args.limit, *target(args))
