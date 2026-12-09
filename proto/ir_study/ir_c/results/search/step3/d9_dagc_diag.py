"""Step 3 D, part 9 (diagnosis of the dagc rows d9_rows.py found violated; nothing changed): for the expert starts
named, on the factored D6 model with the DAG rows (the D8 re-priced pickle; x fixed and solved as d9_rows.py does),
the rows dagc[u, einsum27, d] for every u: S1's window F_v - S_u (S1's earliest start of u, latest end of v's compute
launches) against the row's terms -- D[o, d] per op of the window (busy - savings at the solve) and the compute-stream
groups --, and for v = einsum27: its chosen option's per-device compute seconds and one-sided compute seconds (folds,
chain passing: FOption.extra), and in S1 the merge launches on device d's stream that run after einsum27's last compute
launch there (their tensors and seconds).
usage: python -P d9_dagc_diag.py OUT.json PICKLE BUILD_JSON LABEL ...  (README section 5 environment)"""
import json
import os
import re
import sys

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute, Merge
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _module("d9_rows")
MESH = MESHES[0]
V = "einsum27"


def main(out, path, build, labels):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    starts = json.load(open(build))["starts"]
    res = {}
    for label in labels:
        fixed = R.D8F.fix_start(mi, fs, cs, starts[label])
        R.solve_fixed(mi)
        plan = lower(cs, MESH, mi.program())
        rep = price(cs, plan, m, tab, blocks)
        S1, F1 = R.s1_times(rep, plan)
        r = next(r for (op, r), x in mi.x.items() if op == V and x.X > 0.5)
        o = fs.options[V][r]
        rec = dict(option=r, compute={d: sum(o.time[d]) * US for d in range(mi.world)},
                   one_sided_compute={d: o.extra.get(("compute", d), 0.0) * US for d in range(mi.world)},
                   savings={d: mi.sav[V, d].getValue() for d in range(mi.world)}, devices={}, rows=[])
        for d in range(mi.world):
            mine = sorted((nd for nd in rep.nodes if ("compute", d) in nd.res), key=lambda nd: nd.order)
            last = max((nd.finish for nd in mine if nd.kind == "compute" and any(
                isinstance(plan.tasks[i], Compute) and plan.tasks[i].op == V for i in nd.tasks)), default=0.0)
            after = [(plan.tasks[nd.tasks[0]].tensor, nd.start * US, nd.dur * US) for nd in mine
                     if nd.kind == "merge" and nd.start >= last - 1e-12
                     and isinstance(plan.tasks[nd.tasks[0]], Merge)]
            rec["devices"][d] = dict(last_compute_end=last * US, merges_after=after,
                                     merges_after_seconds=sum(x[2] for x in after))
        for c in M.getConstrs():
            mt = re.match(rf"^dagc\[(.*),{V},(\d+)\]$", c.ConstrName)
            if not mt or mt.group(2) != "0":
                continue
            u = mt.group(1)
            if u not in S1:
                continue
            omega = [x for x in cs.ops if x in (u, V) or (u in mi.anc[x] and x in mi.anc[V])]
            terms = {x: mi.D[x, 0].X for x in omega}
            row = M.getRow(c)
            groups = sum(row.getCoeff(k) * -1 * row.getVar(k).X for k in range(row.size())
                         if row.getVar(k).VarName.startswith("G["))
            rec["rows"].append(dict(u=u, window=F1[V] - S1[u], rhs=sum(terms.values()) + groups, d_terms=terms,
                                    compute_groups=groups, miss=sum(terms.values()) + groups - (F1[V] - S1[u])))
        res[label] = rec
        for v, lb, ub in fixed:
            v.LB, v.UB = lb, ub
        d0 = rec["devices"][0]
        print(f"\n## {label}: einsum27 option {r}: device 0 compute {rec['compute'][0]:.1f} us, one-sided compute "
              f"(FOption.extra) {rec['one_sided_compute'][0]:.1f} us, savings {rec['savings'][0]:.1f} us; S1 device 0: "
              f"its last compute launch ends at {d0['last_compute_end']:.1f} us, merge launches after it "
              f"{len(d0['merges_after'])} ({d0['merges_after_seconds']:.1f} us): {d0['merges_after'][:6]}")
        for x in sorted(rec["rows"], key=lambda x: -x["miss"])[:6]:
            print(f"  dagc[{x['u']},einsum27,0]: S1 window {x['window']:.1f}, row's terms {x['rhs']:.1f} (D of "
                  f"einsum27 {x['d_terms'][V]:.1f}, compute groups {x['compute_groups']:.1f}), miss {x['miss']:.1f}")
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
