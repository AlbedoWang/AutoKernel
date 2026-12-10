"""M2: Stage 1 on a full-layer case and mesh at full size: the SpatialSpace (spatial.py, PROCS processes), the Pareto
sweep of spatial_milp.solve_pareto_skeletons (default lambdas, 5 per lambda, 30 s per solve) and the static SPMD
baselines (default / free G'); every skeleton and baseline priced by the pipeline unpack -> milp.fuse ->
ir_c/weights.weight_coord_descent -> S1 (PROCS processes); per contracting MacroOp the skeletons' spatial digits;
wall seconds, peak RSS (this process: SpatialSpace's parent and Gurobi; the pool workers apart), Blocks.fallback.
usage: python -P m2_stage1.py OUT.json PROCS --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
import resource
import time
from multiprocessing import Pool

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.milp import US, fuse
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import solve_pareto_skeletons
from proto.ir_study.ir_c.weights import weight_coord_descent

_W = {}


def rss_mib():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS"):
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
    return [(d.axis, d.n, d.role, d.zigzag) for d in sp.options[mc][r].digits]


def main(out, procs, name, mesh):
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
    t0 = time.time()
    skeletons, base, stats = solve_pareto_skeletons(sp)
    stage1_s = time.time() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"Stage 1: {len(stats['solves'])} solves, {len(skeletons)} distinct skeletons; build "
          f"{stats['build_seconds']:.1f} s, solves {stats['sweep_seconds']:.1f} s (max one "
          f"{max(s['seconds'] for s in stats['solves']):.1f} s), with baselines {stage1_s:.1f} s; peak RSS "
          f"{peak:.0f} MiB (after the case {r0:.0f}, after the SpatialSpace {r1:.0f})", flush=True)
    _W.update(cs=cs, mesh=mesh, m=m, tab=tab, blocks=sp.blocks)
    progs = [sk.program for sk in skeletons] + [base["default"]["program"], base["free"]["program"]]
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(pipeline, progs, chunksize=1)
    pipe_s = time.time() - t0
    contracting = [mc.name for mc in cg.macros if mc.is_contracting]
    rows = []
    for k, (sk, (s1, bd, w, fb)) in enumerate(zip(skeletons, res)):
        rows.append(dict(rank=k, found=[(lam, j, rec) for lam, j, rec in sk.found], sel=sk.sel,
                         mat={x: v > 0.5 for x, v in sk.mat.items()}, choice=list(sk.program.choice),
                         contracting={mc: digits(sp, mc, sk.sel[mc]) for mc in contracting if mc in sk.sel},
                         grouped={mc: digits(sp, mc, r) for mc, r in sk.sel.items() if mc not in contracting},
                         s1=s1, breakdown=bd, weights=w, fallback=fb))
        lam = ", ".join(f"{a}#{b}" for a, b, _ in sk.found)
        print(f"skeleton {k} (lambda {lam}): MILP {sk.found[0][2]['objective']:.1f} us; pipeline S1 {s1 * 1e3:.3f} ms; "
              f"G' {list(sk.program.choice)}", flush=True)
        for mc in contracting:
            if mc in sk.sel:
                print(f"    {mc}: {digits(sp, mc, sk.sel[mc])}")
    bases = {}
    for (nm, rec), (s1, bd, w, fb) in zip(base.items(), res[len(skeletons):]):
        bases[nm] = dict(objective=rec["objective"], comp=rec["comp"], comm=rec["comm"], gap=rec["gap"],
                         seconds=rec["seconds"], build_seconds=rec["build_seconds"], sel=rec["sel"],
                         choice=list(rec["program"].choice), s1=s1, breakdown=bd, weights=w, fallback=fb,
                         contracting={mc: digits(sp, mc, rec["sel"][mc]) for mc in contracting if mc in rec["sel"]})
        b = bd
        print(f"static SPMD ({nm} G'): additive {rec['objective']:.1f} us; pipeline S1 {s1 * 1e3:.3f} ms: compute "
              f"{b['compute'] * 1e3:.3f}, merge {b['merge'] * 1e3:.3f}, NCCL {b['nccl'] * 1e3:.3f}, CE "
              f"{b['ce'] * 1e3:.3f}, wait comm {b['wait_comm'] * 1e3:.3f}, wait devices {b['wait_devices'] * 1e3:.3f}",
              flush=True)
    fallback = sp.fallback + sum(r[3] for r in res)
    print(f"pipeline: {len(progs)} programs in {pipe_s:.1f} s on {procs} processes; Blocks.fallback {fallback}")
    json.dump(dict(case=name, mesh=mesh_name(mesh), macros=len(cg.macros), space_seconds=space_s,
                   options=sum(len(v) for v in sp.options.values()), pairs=len(sp.pairs), stage1_seconds=stage1_s,
                   stats=stats, rss_after_case_mib=r0, rss_after_space_mib=r1, peak_rss_mib=peak, skeletons=rows,
                   baselines=bases, pipeline_seconds=pipe_s, fallback=fallback, us=US), open(out, "w"), indent=1,
              default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.procs, *target(args))
