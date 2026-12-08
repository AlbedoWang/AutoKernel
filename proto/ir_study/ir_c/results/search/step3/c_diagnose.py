"""Step 3 item C, diagnosis of the programs whose factored MILP exceeds S1 (c_experts.log): C2 full, flat 8, h100x8
model values.  Per program (fused as NOTES_search.md section 10.3, x fixed as c_experts.py): the resolved families of
the attention and the projections, per op the MILP's S / F against S1's earliest task start and latest task end on the
resolved program's plan, each option's one-sided span / compute / extra busy, per (engine, device) the MILP's busy sum
against S1's, and the pairs the edges into the O projection and the output were priced with (lags, busy).
usage: python -P c_diagnose.py LABEL ...  (README section 5 environment)"""
import sys
from collections import defaultdict
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.factored import FMILP, FSpace, strip
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US, fuse

MESH = MESHES[0]


def main(labels):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    for label, knobs, make in E.programs(cs, MESH):
        if label not in labels:
            continue
        prog, edges = fuse(cs, MESH, make(), m, tab, blocks)
        fams = {f.op: [replace(f, digits=strip(f.digits), kernel="own")] for f in prog.families}
        fs = FSpace(cs, MESH, m, tab, families=fams, placements={w: [dict(prog.params).get(w)] for w in cs.params},
                    blocks=blocks)
        mi = FMILP(fs, fused=set(edges), threads=4)
        mi.m.Params.OutputFlag = 0
        mi.solve(300)
        res = mi.program()
        plan = lower(cs, MESH, res)
        rep = price(cs, plan, m, tab, blocks)
        print(f"\n{label} {knobs}: MILP {mi.T.X / US * 1e3:.3f} ms, S1 of the resolved program {rep.makespan * 1e3:.3f} ms")
        for f in res.families:
            if not f.op.startswith("elementwise") and not f.op.startswith("rowwise"):
                print(f"  family {f.op}: {[(d.axis, d.n, d.role, d.shift, d.zigzag) for d in f.digits]} merge "
                      f"{f.merge} routes {f.routes}")
        start, end = defaultdict(lambda: 1e9), defaultdict(float)
        for nd in rep.nodes:
            for i in nd.tasks:
                t = plan.tasks[i]
                if isinstance(t, Compute):
                    start[t.op] = min(start[t.op], nd.start)
                    end[t.op] = max(end[t.op], nd.finish)
        print("  op | MILP S | MILP F | S1 first start | S1 last end | span max | compute max | one-sided extra (us)")
        for op in cs.ops:
            if op in end:
                o = fs.options[op][0]
                extra = {k: round(v * US, 1) for k, v in sorted(o.extra.items())}
                print(f"  {op} | {mi.Sv[op].X:.1f} | {mi.Fv[op].X:.1f} | {start[op] * US:.1f} | {end[op] * US:.1f} | "
                      f"{max(o.span) * US:.1f} | {max(sum(x) for x in o.time) * US:.1f} | {extra or '-'}")
        for (eng, d), e in sorted(mi.engine.items()):
            print(f"  engine {eng} {d}: MILP {e.getValue():.1f} us, S1 {rep.busy[d][eng] * US:.1f} us")
        for (t, p, c), (credit, last, _, tail, M) in mi.edges.items():
            if c in ("einsum27", "elementwise28"):
                o = fs.options[p][0]
                for i, j in mi.pairs(t, p, c):
                    pr = fs.pairs[t, i, j]
                    lag = mi.lags(t, i, j, range(mi.world))
                    held = f", values held per device {[len(b) for b in i[2]]}" if i[1] == "merged" else ""
                    print(f"  edge {t[:12]} {p} -> {c}: pipe credit {credit.getValue():.0f}, producer merge tail "
                          f"{o.tail.get(t, 0.0) * US:.1f} us, pair lags (blocking, tail) {lag[0] * US:.1f} / "
                          f"{lag[1] * US:.1f} us, pair busy max {max(pr.busy.values(), default=0) * US:.1f} us, own "
                          f"(chain passing) {max(pr.own.values(), default=0) * US:.1f} us; producer key "
                          f"{i[1]}{held}")


if __name__ == "__main__":
    main(sys.argv[1:])
