"""CP3c diagnostic (C2 full, flat 8, h100x8 model values): the T3 programs whose op-level MILP exceeds S1 (passq,
fsdp+passq, Mercury).  Per op of the program: the MILP's S_o / F_o against S1's earliest task start and latest task end
over devices and the per-device spread of its compute; the MILP rows that are tight at the solution along the chain
ending at T (block / stream / first / tail / duration), with the edge's overlap value.
usage: python -P excess.py  (README section 5 environment, from the worktree root)"""
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import price
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import MILP, US
from proto.ir_study.ir_c.price import Space

cs, (m, tab), mesh = case("C2", "full"), load("h100x8"), MESHES[0]
for name in ("passq", "mercury"):
    prog = P.program(cs, mesh, name)
    sp = Space(cs, mesh, {f.op: [f] for f in prog.families}, {w: [None] for w in cs.params}, m, tab)
    mi = MILP(sp, fused=set(), threads=4)
    mi.m.Params.OutputFlag = 0
    mi.solve(300)
    plan = lower(cs, mesh, prog)
    rep = price(cs, plan, m, tab, sp.blocks)
    start, end, busy = defaultdict(lambda: 1e9), defaultdict(float), defaultdict(lambda: defaultdict(float))
    for nd in rep.nodes:
        for i in nd.tasks:
            t = plan.tasks[i]
            if isinstance(t, Compute):
                start[t.op] = min(start[t.op], nd.start)
                end[t.op] = max(end[t.op], nd.finish)
                busy[t.op][t.dev] += sp.blocks.compute(t.op, t.region)
    print(f"\n{name}: MILP T {mi.T.X / US * 1e3:.3f} ms, S1 {rep.makespan * 1e3:.3f} ms (critical device "
          f"{rep.critical})")
    print("op | MILP S | MILP F | S1 first start | S1 last end | busy per device (us) min / max")
    for op in cs.ops:
        if op in busy:
            b = busy[op].values()
            print(f"{op} | {mi.Sv[op].X:.1f} | {mi.Fv[op].X:.1f} | {start[op] * US:.1f} | {end[op] * US:.1f} | "
                  f"{min(b) * US:.1f} / {max(b) * US:.1f}")
    mi.m.update()
    tight = [c for c in mi.m.getConstrs() if abs(c.Slack) < 1e-6 and c.ConstrName.split("[")[0] in ("block",
                                                                                                    "stream")]
    print("tight block / stream rows:", [c.ConstrName[:90] for c in tight][:40])
    for (t, p, c), (overlap, _) in mi.overlaps.items():
        if p in ("attention26", "einsum27") or c in ("attention26", "einsum27"):
            print(f"edge {t[:12]} {p} -> {c}: overlap {overlap.getValue():.0f}")
