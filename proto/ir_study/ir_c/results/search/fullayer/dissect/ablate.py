"""Dissection, steps 2-4, priced by the pipeline (lns.S1Pool: unpack -> milp.fuse (fused) or every kernel own
(unfused) -> weights.weight_coord_descent -> S1; PROCS processes per pool):
  ablations on the #1 P, each with P's weight starts kept (S1Pool.evaluate_macro) and re-descended (lns.m4), fused
    and unfused: (a) fence removed, (b) fence moved to the expert's MacroOp, (c) every time digit removed (spatial
    digits only, routes stream, merge consumer), (d) each MacroOp's time digits removed alone, (e) zigzag off on every
    digit, (f) the attention block's MacroOps given the expert's families (spatial, time, routes, merge), (g) the
    MLP block's likewise (blocks: lib.Case labels), (h) P's weight starts replaced by the aligned init (the
    weight_coord_descent init: per weight the 1/N candidate with the fewest gather bytes, weights.gather_bytes)
  reverse transplants on the expert E (E's starts kept, and re-descended), fused: E + P's fence, E + P's time digits
    where they remap (lib.Case.state({"time"})), E + P's attention block's families, E + P's MLP block's families
  waterfall E -> P, fused, re-descended starts except where "weights" is taken (P's starts kept), over the feature
    groups of lib.Case.state in two orders: fence first (fence, time, attention, MLP, weights) and fence last (time,
    attention, MLP, weights, fence); the state with every group checked equal to P (canonical), the empty one to E
  decomposition: the breakdown and lns.hotspots (k 5: blame waits, NCCL / merge busy edges, compute busy ops) of P,
    E and P without its fence (fused, P's / E's starts kept)
usage (README section 5 environment): python -P ablate.py CASE_MESH OUT.json [PROCS]"""
import json
import sys
from dataclasses import replace

from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import unpack
from proto.ir_study.ir_c.ir import timed
from proto.ir_study.ir_c.weights import gather_bytes, program_weights, reader_order
from proto.ir_study.ir_c.space import param_options

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from lib import Case, row, strip_time  # noqa: E402


def aligned_init(K):
    """the weight_coord_descent init of P (weights.py: argmin of the gather bytes per weight, ties the lower index)"""
    prog = unpack(K.cg, K.P)
    ws = program_weights(K.cs, prog)
    options = {w: param_options(K.cs.g, w, K.mesh) for w in ws}
    order = reader_order(K.cs, prog, ws)
    gb = gather_bytes(K.cs, K.mesh, prog, order, options)
    return tuple((w, options[w][min(range(len(options[w])), key=lambda i: (gb[w][i], i))]) for w in order)


def with_fams(prog, new):
    return replace(prog, families=tuple(new.get(f.op, f) for f in prog.families))


def main(name, out, procs):
    K = Case(name)
    P, E = K.P, K.E
    fp, fe = {f.op: f for f in P.families}, {f.op: f for f in E.families}
    timed_macros = [f.op for f in P.families if timed(f.digits)]
    blk = {n: K.block_of(n) for n in fp}
    var = [("#1", P), ("(a) fence removed", replace(P, fences=())),
           (f"(b) fence moved to the expert's {list(E.fences)}", replace(P, fences=E.fences)),
           ("(c) every time digit removed", with_fams(P, {n: strip_time(K.mv, fp[n]) for n in timed_macros}))]
    var += [(f"(d) time digits of {n} removed", with_fams(P, {n: strip_time(K.mv, fp[n])})) for n in timed_macros]
    var += [("(e) zigzag off", with_fams(P, {n: replace(f, digits=tuple(replace(d, zigzag=False) for d in f.digits))
                                            for n, f in fp.items() if any(d.zigzag for d in f.digits)})),
            ("(f) attention block -> the expert's", with_fams(P, {n: fe[n] for n in fp if blk[n] == "attention"})),
            ("(g) MLP block -> the expert's", with_fams(P, {n: fe[n] for n in fp if blk[n] == "MLP"}))]
    rev = [("expert", E), (f"E + #1's fence {list(P.fences)}", replace(E, fences=P.fences)),
           ("E + #1's time digits (where they remap)", K.state({"time"})[0]),
           ("E + #1's attention block", with_fams(E, {n: fp[n] for n in fe if blk[n] == "attention"})),
           ("E + #1's MLP block", with_fams(E, {n: fp[n] for n in fe if blk[n] == "MLP"}))]
    orders = {"fence first": ["fence", "time", "attention", "MLP", "weights"],
              "fence last": ["time", "attention", "MLP", "weights", "fence"]}
    states = {}
    for seq in orders.values():
        for k in range(len(seq) + 1):
            take = frozenset(seq[:k])
            if take not in states:
                states[take] = K.state(take - {"weights"})
    full = states[frozenset(orders["fence first"])][0]
    checks = dict(all_groups_equal_P=lns.canonical(full) == lns.canonical(P),
                  no_group_equals_E=lns.canonical(states[frozenset()][0]) == lns.canonical(E),
                  dropped_time_digits={"+".join(sorted(t)) or "-": d for t, (_, d) in states.items()})
    init = aligned_init(K)
    res = {}
    for fused in (True, False):
        pool = lns.S1Pool(K.cs.name, K.mesh, procs, fused=fused)
        try:
            progs = [v for _, v in var]
            kept = pool.evaluate_macro(K.cg, progs, [K.P_starts] * len(progs))
            red = {lns.canonical(c.macro_prog): c.report for c in lns.m4(pool, K.cg, progs)[0]}
            res[fused] = dict(kept=kept, red=[red.get(lns.canonical(v)) for v in progs],
                              init=pool.evaluate_macro(K.cg, [P], [init])[0])
            if fused:
                rp = [v for _, v in rev]
                res["rev_kept"] = pool.evaluate_macro(K.cg, rp, [K.E_starts] * len(rp))
                rr = {lns.canonical(c.macro_prog): c.report for c in lns.m4(pool, K.cg, rp)[0]}
                res["rev_red"] = [rr.get(lns.canonical(v)) for v in rp]
                sp = [states[t][0] for t in states]
                sk = [t for t in states if "weights" in t]
                sr = {lns.canonical(c.macro_prog): c.report for c in lns.m4(pool, K.cg, sp)[0]}
                skept = pool.evaluate_macro(K.cg, [states[t][0] for t in sk], [K.P_starts] * len(sk))
                res["states"] = {t: (dict(zip(sk, skept))[t] if t in sk else sr.get(lns.canonical(states[t][0])))
                                 for t in states}
                res["decomp"] = dict(zip(("#1", "expert", "#1 without its fence"), pool.evaluate_macro(
                    K.cg, [P, E, replace(P, fences=())], [K.P_starts, K.E_starts, K.P_starts])))
        finally:
            pool.close()
    base = {f: res[f]["kept"][0].s1_ms for f in (True, False)}
    out_rows = []
    print(f"{name}: #1 fused S1 {base[True]:.3f} ms, unfused {base[False]:.3f} ms (#1's starts); run's #1 "
          f"{K.P_s1:.3f}; expert {K.E_s1:.3f}\n\n## ablations on #1 (delta vs #1 with its own starts, same "
          f"pipeline)\n")
    print("| variant | starts | fused S1 (delta) | unfused S1 (delta) | fused: compute / merge / NCCL / CE / wait "
          "comm / wait devices |\n|" + "---|" * 6)
    for i, (lab, _) in enumerate(var):
        for mode in ("kept", "red"):
            f, u = row(res[True][mode][i], base[True]), row(res[False][mode][i], base[False])
            out_rows.append(dict(variant=lab, starts=mode, fused=f, unfused=u))
            print(f"| {lab} | {'#1 kept' if mode == 'kept' else 're-descended'} | {_cell(f)} | {_cell(u)} | "
                  f"{_parts(f)} |")
    f, u = row(res[True]["init"], base[True]), row(res[False]["init"], base[False])
    out_rows.append(dict(variant="(h) aligned-init starts", starts="aligned init", fused=f, unfused=u))
    print(f"| (h) #1's starts -> the aligned init | aligned init | {_cell(f)} | {_cell(u)} | {_parts(f)} |")
    eb = res["rev_kept"][0].s1_ms
    print(f"\n## reverse transplants on the expert (fused; delta vs the expert at its starts {eb:.3f} ms)\n")
    rev_rows = []
    for i, (lab, _) in enumerate(rev):
        k, r = row(res["rev_kept"][i], eb), row(res["rev_red"][i], eb)
        rev_rows.append(dict(variant=lab, kept=k, red=r))
        print(f"  {lab}: E's starts kept {_cell(k)}; re-descended {_cell(r)}")
    print("\n## waterfall expert -> #1 (fused S1; re-descended starts, #1's once 'weights' is taken)\n")
    wf = {}
    for oname, seq in orders.items():
        prev, steps = None, []
        for k in range(len(seq) + 1):
            t = frozenset(seq[:k])
            r = res["states"][t]
            s1 = r.s1_ms if r is not None and r.illegal is None else None
            steps.append(dict(step=seq[k - 1] if k else "expert", s1_ms=s1,
                              delta_ms=None if s1 is None or prev is None else s1 - prev))
            prev = s1 if s1 is not None else prev
        wf[oname] = steps
        print(f"  {oname}: " + " -> ".join(f"{s['step']} {s['s1_ms']:.3f}" + (f" ({s['delta_ms']:+.3f})"
                                                                              if s['delta_ms'] is not None else "")
                                           for s in steps))
    print(f"  checks: {json.dumps({k: v for k, v in checks.items()})}")
    print("\n## decomposition (fused, own starts)\n")
    dec = {}
    for lab, r in res["decomp"].items():
        hs = lns.hotspots(r, 5)
        dec[lab] = dict(row=row(r), hotspots=hs)
        print(f"  {lab}: {_cell(row(r))}; {_parts(row(r))}; blame edges " +
              "; ".join(f"{e} {s * 1e3:.3f}" for e, s, _ in hs["edges"]) + " | weights " +
              "; ".join(f"{w} {s * 1e3:.3f}" for w, s, _ in hs["weights"]) + " | NCCL/merge busy " +
              "; ".join(f"{e} {s * 1e3:.3f}" for e, s in hs["busy_edges"]))
    json.dump(dict(case=name, ablations=out_rows, reverse=rev_rows, waterfall=wf, checks=checks, decomposition=dec,
                   timed_macros=timed_macros), open(out, "w"), indent=1, default=str)


def _cell(r):
    if "illegal" in r:
        return f"illegal: {r['illegal'][:80]}"
    return f"{r['s1_ms']:.3f}" + (f" ({r['delta_ms']:+.3f})" if "delta_ms" in r else "")


def _parts(r):
    if "illegal" in r:
        return "-"
    return " / ".join(f"{r[k]:.3f}" for k in ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else lns.PROCESSES)
