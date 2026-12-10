"""M3 preparation: ir_c/lns.py's S1Pool and blame hotspots on one full-layer case x mesh (h100x8 model values).
  programs   every expert program of M0b (fullayer/m0b_baseline/2_baseline/b_baseline_<case>_<mesh>.json, the applicable
             ones with a result) as M0b priced it: experts.programs' program fused (milp.fuse) at its coordinate-descent
             weight starts (the JSON's per-weight digit axes mapped back to the one space.param_options candidate with
             those axes); then single moves of one of them (seeded, uniform over the distinct experts): a weight start
             to another 1/N candidate, or, on a family leaving a live output partial (space.partial, the families
             space.py:285 gives both merges), its merge flipped consumer <-> chain; kept when its canonical program
             (lns.canonical) is new, until N distinct programs.  Batch A: the experts, then moves up to N/2; batch B:
             the other moves.
  measured   S1Pool(PROCESSES): batch A on fresh workers (their case / tables / Blocks built at start: the cold batch),
             batch B on the same workers (warm Blocks memos), then batch A again (every result from the memo); wall
             seconds of each evaluate, plans per second, the workers' seconds per plan by part (lower, price, signature,
             blame) and the workers' busy share of PROCESSES x wall.
  checks     (1) every expert's S1 equals its M0b S1 (the JSON's best makespan); (2) per priced plan, blame's total
             (summed in cost.py's order) equals Report wait_comm / wait_devices exactly, the attributed sum's closure,
             no unattributed seconds; (3) batch A again: all cached, every Result field the same; (4) signatures:
             distinct count, S1Pool.best consistent (its S1 the minimum over the priced plans of that signature);
             Blocks.fallback is asserted empty by the workers.
  hotspots   lns.hotspots (k 3) of the lowest-S1 expert, next to its breakdown.
usage (README section 5 environment): python -P m3_measure.py OUT.json --case C4|C6 --mesh 2x4 [--programs 200]
       [--processes 16] [--seed 0]"""
import argparse
import json
import os
import random
import sys
import time
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options, partial

M0B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m0b_baseline", "2_baseline")


def experts_at_starts(cs, mesh, m, tab, blocks):
    path = os.path.join(M0B, f"b_baseline_{cs.name}_{mesh_name(mesh)}.json")
    rows = json.load(open(path))["programs"]
    makes = {(lb, json.dumps(kn, sort_keys=True)): mk for lb, kn, mk in E.programs(cs, mesh)}
    out = []
    for p in rows:
        if not p.get("applicable") or "best" not in p:
            continue
        knobs = p["knobs"]
        if "chunks" not in knobs and any("chunks" in k for k in E.knob_sets(p["program"])):
            knobs = dict(knobs, chunks=2)       # M0b listed a composite's default chunks as {} (fullayer/m0c)
        prog, _ = fuse(cs, mesh, makes[(p["program"], json.dumps(knobs, sort_keys=True))](), m, tab, blocks)
        params = []
        for w, axes in p["best"]["params"]:
            cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == axes]
            if len(cand) != 1:
                raise AssertionError(f"{p['program']}: {w} {axes} matches {len(cand)} 1/N candidates")
            params.append((w, cand[0]))
        out.append(dict(label=f"{p['program']} {p['knobs'] or ''}".strip(), prog=prog, params=tuple(params),
                        m0b_ms=p["best"]["makespan"] * 1e3))
    return path, out


def move(cs, mesh, base, rng):
    """one single move of an expert (module docstring) -> (program, params, description) or None"""
    prog, params = base["prog"], base["params"]
    fams = [f for f in prog.families if partial(cs, cs.g.op_by_name(f.op), f.digits)]
    if fams and rng.random() < 0.5:
        f = rng.choice(fams)
        flip = replace(f, merge="chain" if f.merge == "consumer" else "consumer")
        return (replace(prog, families=tuple(flip if x is f else x for x in prog.families)), params,
                f"{base['label']}: merge of {f.op} -> {flip.merge}")
    j = rng.randrange(len(params))
    w, d = params[j]
    opts = [o for o in param_options(cs.g, w, mesh) if o != d]
    if not opts:
        return None
    new = rng.choice(opts)
    return (prog, params[:j] + ((w, new),) + params[j + 1:],
            f"{base['label']}: {w} -> {[x.axis for x in new]}")


def parts(results):
    """per worker part: total, mean and p50 / p90 seconds per plan over the priced (not cached) results"""
    out = {}
    for key in ("lower", "price", "signature", "blame", "failed"):
        xs = sorted(r.seconds[key] for r in results if not r.cached and key in r.seconds)
        if xs:
            out[key] = dict(n=len(xs), total=sum(xs), mean=sum(xs) / len(xs), p50=xs[len(xs) // 2],
                            p90=xs[int(0.9 * (len(xs) - 1))])
    return out


def main(out, case_name, mesh, n, procs, seed):
    t0 = time.perf_counter()
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    setup_env = time.perf_counter() - t0
    t0 = time.perf_counter()
    m0b_path, experts = experts_at_starts(cs, mesh, m, tab, blocks)
    setup_experts = time.perf_counter() - t0
    print(f"case {case_name}, mesh {mesh_name(mesh)}: case + tables + Blocks {setup_env:.1f} s (each worker builds "
          f"the same); {len(experts)} M0b experts ({m0b_path}) fused at their starts in {setup_experts:.1f} s",
          flush=True)
    seen, progs = set(), []
    for x in experts:
        k = lns.canonical(replace(x["prog"], params=x["params"]))
        if k not in seen:
            seen.add(k)
            progs.append(dict(kind="expert", label=x["label"], prog=x["prog"], params=x["params"], m0b_ms=x["m0b_ms"]))
    n_experts, rng, tries = len(progs), random.Random(seed), 0
    bases = progs[:n_experts]
    while len(progs) < n and tries < 100 * n:
        tries += 1
        mv = move(cs, mesh, rng.choice(bases), rng)
        if mv is None:
            continue
        k = lns.canonical(replace(mv[0], params=mv[1]))
        if k not in seen:
            seen.add(k)
            progs.append(dict(kind="move", label=mv[2], prog=mv[0], params=mv[1]))
    half = max(n_experts, n // 2)
    batches = dict(A=progs[:half], B=progs[half:])
    print(f"{len(progs)} distinct programs: {n_experts} experts (of {len(experts)} M0b rows), "
          f"{len(progs) - n_experts} single moves ({tries} drawn); batch A {len(batches['A'])}, "
          f"batch B {len(batches['B'])}", flush=True)
    pool = lns.S1Pool(case_name, mesh, procs)
    runs = {}
    for name in ("A", "B", "A again"):
        b = batches[name.split()[0]]
        t0 = time.perf_counter()
        res = pool.evaluate([x["prog"] for x in b], [x["params"] for x in b])
        wall = time.perf_counter() - t0
        new = [r for r in res if not r.cached]
        busy = sum(sum(r.seconds.values()) for r in new)
        runs[name] = dict(programs=len(b), priced=len(new), illegal=sum(r.illegal is not None for r in new),
                          cached=sum(r.cached for r in res), wall=wall,
                          plans_per_s=len(new) / wall if new else None, parts=parts(res),
                          worker_busy_share=busy / (procs * wall))
        for x, r in zip(b, res):
            x.setdefault("result", r)
        if name == "A again":
            same = all(r.cached and replace(r, cached=False) == x["result"] for x, r in zip(b, res))
            runs[name]["all_cached_and_equal"] = same
        rr = runs[name]
        print(f"batch {name}: {rr['programs']} programs, {rr['priced']} priced by workers ({rr['illegal']} illegal), "
              f"{rr['cached']} from the memo; wall {wall:.2f} s"
              + (f", {rr['plans_per_s']:.1f} plans/s" if new else "")
              + f"; worker busy {rr['worker_busy_share']:.2f} of {procs} x wall", flush=True)
        for key, v in rr["parts"].items():
            print(f"    {key:9s} n {v['n']:4d}  total {v['total']:8.2f} s  mean {v['mean'] * 1e3:8.1f} ms  "
                  f"p50 {v['p50'] * 1e3:8.1f} ms  p90 {v['p90'] * 1e3:8.1f} ms", flush=True)
    pool.close()
    # checks
    priced = [x for x in progs if x["result"].illegal is None]
    d_exp = [abs(x["result"].s1_ms - x["m0b_ms"]) for x in progs if x["kind"] == "expert"]
    exact = [x for x in priced if x["result"].blame["total"] != [x["result"].breakdown["wait_comm"],
                                                                 x["result"].breakdown["wait_devices"]]]
    clos = max((abs(c) for x in priced for c in x["result"].blame["closure"]), default=0.0)
    unatt = max((sum(x["result"].blame["unattributed"]) for x in priced), default=0.0)
    dev = [x for x in priced if x["result"].breakdown["wait_devices"] > 0]
    dev_s = sum(x["result"].breakdown["wait_devices"] for x in dev)
    by_sig = {}
    for x in priced:
        by_sig.setdefault(x["result"].signature, []).append(x["result"].s1_ms)
    best_ok = all(min(v) == pool.best[s][0].s1_ms for s, v in by_sig.items()) and set(by_sig) == set(pool.best)
    illegal = [(x["label"], x["result"].illegal) for x in progs if x["result"].illegal is not None]
    checks = dict(expert_vs_m0b_max_abs_ms=max(d_exp), expert_vs_m0b_exact=sum(d == 0.0 for d in d_exp),
                  experts=len(d_exp), blame_total_not_bitwise_equal=len(exact), blame_closure_max_abs_s=clos,
                  unattributed_max_s=unatt, plans_with_wait_devices=len(dev), wait_devices_sum_s=dev_s,
                  signatures=len(by_sig), best_consistent=best_ok,
                  memo_all_cached_and_equal=runs["A again"]["all_cached_and_equal"], illegal=len(illegal))
    print(f"\nchecks: (1) experts vs M0b S1: {checks['expert_vs_m0b_exact']}/{len(d_exp)} exactly equal, max |diff| "
          f"{checks['expert_vs_m0b_max_abs_ms']:.3e} ms; (2) blame total == Report wait_comm / wait_devices bitwise "
          f"on {len(priced) - len(exact)}/{len(priced)} priced plans, attributed closure max |.| {clos:.3e} s, "
          f"unattributed max {unatt:.3e} s; {len(dev)} plans with wait_devices > 0 ({dev_s * 1e3:.3f} ms in all); "
          f"(3) batch A again all cached and equal: "
          f"{checks['memo_all_cached_and_equal']}; (4) {len(by_sig)} distinct signatures over {len(priced)} priced "
          f"plans, S1Pool.best consistent: {best_ok}; illegal {len(illegal)}", flush=True)
    for lb, err in illegal[:20]:
        print(f"    illegal: {lb}: {err[:160]}")
    # hotspots of the best expert
    top = min((x for x in progs if x["kind"] == "expert" and x["result"].illegal is None),
              key=lambda x: x["result"].s1_ms)
    r = top["result"]
    hs = lns.hotspots(r, 3)
    b = r.breakdown
    print(f"\nhotspots (k 3) of the lowest-S1 expert {top['label']} (signature {r.signature}): S1 {r.s1_ms:.3f} ms; "
          f"compute {b['compute'] * 1e3:.3f}, merge {b['merge'] * 1e3:.3f}, nccl {b['nccl'] * 1e3:.3f}, "
          f"wait_comm {b['wait_comm'] * 1e3:.3f}, wait_devices {b['wait_devices'] * 1e3:.3f} ms; edges "
          f"{len(r.blame['edges'])}, weights {len(r.blame['weights'])}", flush=True)
    for kind in ("edges", "ops", "weights"):
        for row in hs[kind]:
            sec = row[1]
            extra = f" (wait_comm {row[2][0] * 1e3:.3f}, wait_devices {row[2][1] * 1e3:.3f})" if kind != "ops" else ""
            print(f"    {kind:7s} {row[0]}: {sec * 1e3:.3f} ms{extra}")
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), processes=procs, seed=seed, m0b=m0b_path,
                   setup=dict(case_tables_blocks_s=setup_env, experts_fused_s=setup_experts),
                   programs=[dict(kind=x["kind"], label=x["label"], s1_ms=x["result"].s1_ms,
                                  signature=x["result"].signature, illegal=x["result"].illegal,
                                  seconds=x["result"].seconds, m0b_ms=x.get("m0b_ms"),
                                  waits=x["result"].blame and dict(
                                      wait_comm=x["result"].breakdown["wait_comm"],
                                      wait_devices=x["result"].breakdown["wait_devices"],
                                      unattributed=x["result"].blame["unattributed"],
                                      closure=x["result"].blame["closure"])) for x in progs],
                   runs=runs, checks=checks,
                   hotspots=dict(program=top["label"], signature=r.signature, s1_ms=r.s1_ms, breakdown=b,
                                 top=hs, blame=dict(edges=[[list(k), v] for k, v in r.blame["edges"].items()],
                                                    weights=r.blame["weights"],
                                                    unattributed=r.blame["unattributed"], total=r.blame["total"],
                                                    closure=r.blame["closure"]))),
              open(out, "w"), indent=1, default=str)
    ok = (checks["expert_vs_m0b_max_abs_ms"] == 0.0 and not exact and clos < 1e-12 and unatt == 0.0 and best_ok
          and checks["memo_all_cached_and_equal"])
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    ap.add_argument("--programs", type=int, default=200)
    ap.add_argument("--processes", type=int, default=lns.PROCESSES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    main(args.out, *target(args), args.programs, args.processes, args.seed)
