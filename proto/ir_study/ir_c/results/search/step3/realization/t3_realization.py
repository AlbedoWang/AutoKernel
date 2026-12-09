"""CE-first move realization (NOTES_search.md section 13): T3's checks (test_search.compare, its solve / s1_terms /
milp_terms / inexact, unchanged) on the T3 programs whose fixed MILP has a realization binary (milp.py yr), reported,
not asserted, in two solves of the same fixed MILP:
  free  -- yr free, as T3 solves it: MILP T, S1, and per selected pair with a yr its value next to S1's choice for its
           class (NCCL when S1 moved the class's reducing groups there);
  S1    -- yr fixed to S1's realization (1 exactly for the selected pairs of the classes S1 moved to NCCL), re-solved:
           T, and every check of compare() (compute, savings, transfer terms, engine sums, T <= S1, interleaved
           edges) with the terms that differ.
usage: python -P t3_realization.py OUT.json [LABEL ...]  (step3 header_r.sh env; labels: T3 ids, default all)"""
import json
import sys

import pytest

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import REDUCING
from proto.ir_study.ir_c import test_search as T
from proto.ir_study.ir_c.milp import US


def checks(sp, mi, plan, rep, strict):
    c1, s1, x1 = T.s1_terms(plan, rep, sp.blocks)
    c2, s2, x2 = T.milp_terms(sp, mi)
    skip = T.inexact(sp, mi, plan, rep) if strict else set(sp.prod)
    touched = {k[2] for k in set(x1) | set(x2) if k[0] in skip}
    tails = [(p, c, last) for (t, p, c), (ov, last) in mi.overlaps.items() if ov.getValue() > 0.5]
    return dict(
        status=mi.m.Status, T_ms=mi.T.X / US * 1e3, S1_ms=rep.makespan * 1e3, ratio=mi.T.X / US / rep.makespan,
        bound_ok=mi.T.X / US <= rep.makespan * (1 + T.REL),
        compute_diffs=sum(c2[k] != pytest.approx(c1[k], rel=T.REL) for k in set(c1) | set(c2)),
        savings_diffs=sum(s2[d] != pytest.approx(s1[d], rel=T.REL, abs=1e-12) for d in range(mi.world)),
        transfer_diffs=[[*map(str, k), x2[k] * 1e6, x1[k] * 1e6] for k in sorted(set(x1) | set(x2), key=str)
                        if k[0] not in skip and x2[k] != pytest.approx(x1[k], rel=T.REL, abs=1e-12)],
        engine_diffs=[[eng, d, e.getValue(), rep.busy[d][eng] * US] for (eng, d), e in mi.engine.items()
                      if d not in touched and e.getValue() / US != pytest.approx(rep.busy[d][eng], rel=T.REL)],
        interleave_violations=sum(not mi.Fv[c].X >= (mi.Fv[p].X + last.getValue()) * (1 - T.REL) for p, c, last in tails))


def main(out, labels):
    cs, (m, tab) = case("C2", "full"), load("h100x8")
    rows = []
    for label, prog, choose_fusion in T.PROGRAMS:
        if labels and label not in labels:
            continue
        sp, mi, prog, plan, rep = T.solve(cs, m, tab, prog, choose_fusion)
        if not mi.yr:
            continue
        strict = not label.startswith("random")
        nccl = {g.tensor for g in rep.groups if g.chosen in REDUCING}
        pairs = [(t, i, j) for (t, i, j), v in mi.yr.items() if mi.y[t, i, j].X > 0.5]
        free = checks(sp, mi, plan, rep, strict)
        free["pairs"] = [[t, mi.yr[t, i, j].X, "nccl" if t in nccl else "ce"] for t, i, j in pairs]
        for (t, i, j), v in mi.yr.items():
            mi.m.addConstr(v == (1 if t in nccl and mi.y[t, i, j].X > 0.5 else 0))
        mi.solve(300)
        fixed = checks(sp, mi, plan, rep, strict)
        rows.append(dict(label=label, free=free, s1_realization=fixed))
        print(f"{label}: yr free: MILP {free['T_ms']:.3f} ms, S1 {free['S1_ms']:.3f} ms, ratio {free['ratio']:.3f}, "
              f"pairs (class, yr, S1) {free['pairs']}, transfer terms differing {len(free['transfer_diffs'])}; "
              f"yr = S1's: status {fixed['status']}, MILP {fixed['T_ms']:.3f} ms, ratio {fixed['ratio']:.3f}, "
              f"bound {'ok' if fixed['bound_ok'] else 'VIOLATED'}, differing compute / savings / transfer / engine "
              f"{fixed['compute_diffs']} / {fixed['savings_diffs']} / {len(fixed['transfer_diffs'])} / "
              f"{len(fixed['engine_diffs'])}, interleave violations {fixed['interleave_violations']}", flush=True)
        for k in fixed["transfer_diffs"]:
            print(f"    transfer {k[:3]}: MILP {k[3]:.1f} us, S1 {k[4]:.1f} us")
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
