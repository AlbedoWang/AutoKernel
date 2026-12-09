"""Step 3 item D: the cost of the factored encoding (factored.py, 1/N weights, objective min T) over the full generated
space of a case (CASE, default C2) on the flat mesh of 8, estimated from a random sample (h100x8 model values;
one process, Gurobi 8 threads).
  sizes (counted, not priced; factored.Builder.count without lowering): per op every skeleton instantiated for its keys:
    options before dominance, producer keys, need keys, one-sided plans; a chained output's key (its values' layout
    after the chain) needs its plan's lowering, so it is bounded: from above by its one-sided plans' count, from below
    by the distinct layouts the sample's plans give; pairs per class = (producer keys + 1/N weight starts + case
    input) x (need keys + contract), both bounds;
  the sample: FSpace over a random FRACTION of every op's skeletons (seeded), its pairs all priced, each timed;
  pricing estimate: per op the sample's option seconds (compute, keys, one-sided plans) x its skeleton ratio; per class
    the sample's mean seconds per pair x the class's pair count (the overall mean where the sample has none);
  build: FMILP over the sample, timed, x the ratio of (options after dominance + pairs), the full options after
    dominance taken as the sample's kept fraction x the full count;
  rough solve: the sample's MILP solved (no pool, LIMIT seconds); its time is reported, not extrapolated.
usage: python -P d_estimate.py OUT.json FRACTION SEED LIMIT [CASE]  (README section 5 environment; CASE default C2)"""
import json
import random
import sys
import time
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.factored import FMILP, Builder, FSpace
from proto.ir_study.ir_c.milp import US

MESH = MESHES[0]


def main(out, frac, seed, limit, case_name="C2"):
    cs = case(case_name, "full")
    g = cs.g
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    ops, prod, chained, need = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    t_all = time.time()
    for op in cs.ops:
        t0 = time.time()
        b = Builder(cs, MESH, op, blocks)
        n_sk, n_opt, solos = 0, 0, set()
        for sk in SP.skeletons(g, g.op_by_name(op), MESH):
            n, pk, nk, so = b.count(sk, lower=False)
            n_sk += 1
            n_opt += n
            solos |= so
            for c, ks in pk.items():
                for k in ks:
                    (chained if k[1] == "merged" else prod)[c].add(k)
            for t, ks in nk.items():
                need[t] |= ks
        ops[op] = dict(skeletons=n_sk, options=n_opt, solo_plans=len(solos), count_seconds=time.time() - t0)
        print(op, ops[op], flush=True)
    t_count = time.time() - t_all
    t0 = time.time()
    fs = FSpace(cs, MESH, m, tab, blocks=blocks, sample=frac, rng=random.Random(seed), pairs=False)
    t_options = time.time() - t0
    per_class, secs = defaultdict(list), []
    for k in fs.all_pairs():
        t1 = time.time()
        fs.pairs[k] = fs._price(*k)
        per_class[k[0]].append(time.time() - t1)
        secs.append(per_class[k[0]][-1])
    fs.own = {(t, i): pr.own for (t, i, _), pr in fs.pairs.items() if pr.own}
    t_pairs = time.time() - t0 - t_options
    mean = sum(secs) / max(len(secs), 1)
    classes = {}
    for t in set(need) | set(cs.outputs):
        ws = [w for w in (t, g.extraction.residents.get(t)) if w in cs.params]
        n_p = len(prod[t]) + sum(len(SP.param_options(g, w, MESH)) for w in ws) + (t in cs.inputs)
        low = len({i for i in fs.prod.get(t, ()) if i[1] == "merged"})
        n_n = len(need[t]) + (t in cs.outputs)
        each = sum(per_class[t]) / len(per_class[t]) if per_class[t] else mean
        classes[t] = dict(producer_keys_exact=n_p, chained_upper=len(chained[t]), chained_lower=low, need_keys=n_n,
                          pairs=(n_p + len(chained[t])) * n_n, pairs_lower=(n_p + low) * n_n,
                          sampled_pairs=len(per_class[t]), pair_seconds_each=each)
    for op in cs.ops:
        r, b = ops[op], fs.builders[op]
        r.update(sampled_skeletons=fs.skeletons[op], sampled_options=fs.unpruned[op], kept=len(fs.options[op]),
                 sample_seconds=fs.op_seconds[op], sample_solo_seconds=b.seconds["solo"],
                 variants_seconds=b.seconds["variants"],
                 est_option_seconds=b.seconds["variants"] + (fs.op_seconds[op] - b.seconds["variants"])
                 / fs.skeletons[op] * r["skeletons"])
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    t_build = time.time() - t0
    t0 = time.time()
    mi.solve(limit, log=out.replace(".json", "_gurobi.log"))
    t_solve = time.time() - t0
    kept = sum(len(v) for v in fs.options.values()) / max(sum(fs.unpruned.values()), 1)
    x_full = sum(r["options"] for r in ops.values()) * kept
    y_full = sum(c["pairs"] for c in classes.values())
    y_low = sum(c["pairs_lower"] for c in classes.values())
    x_s, y_s = sum(len(v) for v in fs.options.values()), len(fs.pairs)
    est = dict(count=t_count, options=sum(r["est_option_seconds"] for r in ops.values()),
               pairs=sum(c["pairs"] * c["pair_seconds_each"] for c in classes.values()),
               pairs_lower=sum(c["pairs_lower"] * c["pair_seconds_each"] for c in classes.values()),
               build=t_build * (x_full + y_full) / max(x_s + y_s, 1),
               build_lower=t_build * (x_full + y_low) / max(x_s + y_s, 1), solve_sample=t_solve)
    est["total"] = est["count"] + est["options"] + est["pairs"] + est["build"] + t_solve
    est["total_lower"] = est["count"] + est["options"] + est["pairs_lower"] + est["build_lower"] + t_solve
    res = dict(case=case_name, mesh=MESH, fraction=frac, seed=seed, limit=limit,
               totals=dict(skeletons=sum(r["skeletons"] for r in ops.values()),
                           options_before_dominance=sum(r["options"] for r in ops.values()),
                           options_after_dominance_est=x_full, pairs=y_full, pairs_lower=y_low,
                           solo_plans=sum(r["solo_plans"] for r in ops.values()),
                           producer_keys_exact=sum(c["producer_keys_exact"] for c in classes.values()),
                           chained_upper=sum(c["chained_upper"] for c in classes.values()),
                           chained_lower=sum(c["chained_lower"] for c in classes.values()),
                           need_keys=sum(c["need_keys"] for c in classes.values())),
               estimate_seconds=est,
               sample=dict(skeletons=sum(fs.skeletons.values()), options_before=sum(fs.unpruned.values()),
                           options_after=x_s, pairs=y_s, option_seconds=t_options, pair_seconds=t_pairs,
                           pair_seconds_mean=mean, variables=mi.m.NumVars, binaries=mi.m.NumBinVars,
                           rows=mi.m.NumConstrs, general_constraints=mi.m.NumGenConstrs, build_seconds=t_build,
                           solve_seconds=t_solve, status=mi.m.Status, nodes=mi.m.NodeCount,
                           T=mi.T.X / US if mi.m.SolCount else None, bound=mi.m.ObjBound / US,
                           gap=mi.m.MIPGap if mi.m.SolCount else None),
               ops=ops, classes=classes)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("totals", "estimate_seconds", "sample")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), *sys.argv[5:6])
