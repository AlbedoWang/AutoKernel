"""M3 development run of lns.search_stage2 on one case x mesh at one size (h100x8 model values), non-expert seeds only.
  seeds     lns.random_macro_program drawn with random.Random(SEEDS_RNG) until N seeds whose lns.own_signature is in
            no expert's (lns.expert_signatures: every experts.programs program at its own params and at params ()),
            whose canonical macro program is new; a drawn program that does not lower is skipped (counted); the
            expert check asserted again on the kept seeds
  search    lns.search_stage2(cg, mesh, m, tab, seeds, beam, budget, procs, seed) REPEAT times on the same seeds:
            the runs' (signature, S1) lists and per-round (best S1, evaluations, illegal counts) compared
  checks    every returned candidate's priced program (Candidate.unpacked) lowered and executed by common/check on
            this case (small) or T4-translated (full: lns.t4); the trace per round
usage (README section 5 environment): python -P m3_dev.py OUT.json --case C4 --mesh 2x4 [--size small|full] [--seeds 6]
       [--beam 12] [--budget 240] [--procs 16] [--seed 0] [--repeat 1]"""
import argparse
import json
import random
import sys
import time

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen, unpack
from proto.ir_study.ir_c.lower import lower

SEEDS_RNG = 12345


def seeds_for(cg, mesh, n, m, tab, blocks):
    cs = cg.case
    t0 = time.perf_counter()
    experts = lns.expert_signatures(cs, mesh)
    t_exp = time.perf_counter() - t0
    rng, mv = random.Random(SEEDS_RNG), lns.Moves(cg, mesh)
    out, seen, drawn, expert_hit, unlowerable = [], set(), 0, 0, 0
    while len(out) < n and drawn < 200 * n:
        drawn += 1
        mp = lns.random_macro_program(cg, mesh, rng, mv)
        k = lns.canonical(mp)
        if k in seen:
            continue
        seen.add(k)
        try:
            sig = lns.own_signature(cs, mesh, unpack(cg, mp), m, tab, blocks)
        except (Illegal, ValueError):
            unlowerable += 1
            continue
        if sig in experts:
            expert_hit += 1
            continue
        out.append((mp, sig))
    assert all(s not in experts for _, s in out)
    return [mp for mp, _ in out], dict(expert_signatures=len(experts), expert_seconds=t_exp, drawn=drawn,
                                       expert_hits=expert_hit, unlowerable=unlowerable, kept=len(out),
                                       seed_signatures=[s for _, s in out])


def verify(cs, mesh, cands):
    rows = []
    for c in cands:
        if cs.size == "small":
            rep = check(cs, lower(cs, mesh, c.unpacked))
            err = max(rep.error.values()) if rep.error else None
            rows.append(dict(sig=c.sig_hash, s1_ms=c.s1_ms, ok=rep.ok, max_error=err,
                             passed=bool(rep.ok and err is not None and err <= 1e-9)))
        else:
            rows.append(dict(sig=c.sig_hash, s1_ms=c.s1_ms, t4=lns.t4(cs, mesh, c.unpacked)))
    return rows


def main(out, case_name, mesh, size, n_seeds, beam, budget, procs, seed, repeat):
    cs = case(case_name, size)
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    cg = coarsen(cs)
    seeds, sinfo = seeds_for(cg, mesh, n_seeds, m, tab, blocks)
    print(f"case {case_name} {size}, mesh {mesh_name(mesh)}: {len(cg.macros)} MacroOps; seeds {json.dumps(sinfo)}",
          flush=True)
    runs = []
    for k in range(repeat):
        cands, trace = lns.search_stage2(cg, mesh, m, tab, seeds, beam_width=beam, budget_seconds=budget,
                                         procs=procs, seed=seed)
        print(f"\nrun {k}: init {json.dumps(trace['init'])}", flush=True)
        for r in trace["rounds"]:
            print(f"    round {r['round']:3d}: best {r['best_s1_ms']:.4f} ms; evaluations {r['evaluations']} (+M4 "
                  f"{r['m4_evaluations']}); illegal family {r['illegal_family']}, illegal priced "
                  f"{r['illegal_priced']}, seen {r['seen']}, no target {r['no_target']}; wall {r['wall_s']:.2f} s "
                  f"({r['evaluations'] / r['wall_s']:.1f} plans/s); elapsed {r['elapsed_s']:.1f} s; "
                  f"{r['by_operator']}", flush=True)
        print(f"    final {json.dumps(trace['final'])}; T4 #1 {json.dumps(trace['t4'])}; elapsed "
              f"{trace['elapsed_s']:.1f} s", flush=True)
        rows = verify(cs, mesh, cands)
        for row in rows:
            print(f"    candidate {json.dumps(row)}")
        from_seeds = [c.sig_hash for c in cands if c.sig_hash in sinfo["seed_signatures"]]
        runs.append(dict(trace=trace, candidates=rows, result=[(c.sig_hash, c.s1_ms) for c in cands],
                         rounds=[(r["best_s1_ms"], r["evaluations"], r["illegal_family"], r["illegal_priced"])
                                 for r in trace["rounds"]], returned_seed_signatures=from_seeds))
    same = all(r["result"] == runs[0]["result"] and r["rounds"] == runs[0]["rounds"] for r in runs)
    print(f"\n{repeat} runs; identical candidates and per-round trace: {same}")
    json.dump(dict(case=case_name, size=size, mesh=mesh_name(mesh), seeds=sinfo, runs=runs, deterministic=same,
                   seed_programs=[repr(lns.canonical(s)) for s in seeds]), open(out, "w"), indent=1, default=str)
    bad = [r for run in runs for r in run["candidates"] if r.get("passed") is False
           or (r.get("t4") and r["t4"].get("applicable") and not r["t4"].get("ok"))]
    if bad or not same:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    ap.add_argument("--size", default="full")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--beam", type=int, default=12)
    ap.add_argument("--budget", type=float, default=240.0)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    main(a.out, *target(a), a.size, a.seeds, a.beam, a.budget, a.procs, a.seed, a.repeat)
