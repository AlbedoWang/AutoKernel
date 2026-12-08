"""CP3c (C2 full, flat 8, h100x8 model values): the MILP objective (x fixed, fusion by milp.fuse) and S1 of the two
expert programs the acceptance test names -- ulysses + fusion and head-chunked Ulysses + fusion -- to place them
against the sandbox pool's MILP band; then each program's families (op: digits axis/n/role, merge, kernel).
usage: python -P named.py  (README section 5 environment, from the worktree root)"""
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import price
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import MILP, US, candidates, fuse
from proto.ir_study.ir_c.price import Space

cs, (m, tab), mesh = case("C2", "full"), load("h100x8"), MESHES[0]
named = (("ulysses", P.program(cs, mesh, "ulysses")), ("head_chunked_ulysses", P.head_chunked_ulysses(cs, mesh)))
for name, prog in named:
    prog, _ = fuse(cs, mesh, prog, m, tab)
    sp = Space(cs, mesh, {f.op: [replace(f, kernel="own")] for f in prog.families},
               {w: [dict(prog.params).get(w)] for w in cs.params}, m, tab)
    kernel = {f.op: f.kernel for f in prog.families}
    mi = MILP(sp, fused={e for e in candidates(sp) if kernel.get(e[1]) == kernel.get(e[2]) != "own"}, threads=4)
    mi.m.Params.OutputFlag = 0
    mi.solve(300)
    s1 = price(cs, lower(cs, mesh, prog), m, tab, sp.blocks).makespan
    print(f"{name} + fusion: MILP {mi.T.X / US * 1e3:.3f} ms, S1 {s1 * 1e3:.3f} ms, params {prog.params}")
    for f in prog.families:
        print(f"  {f.op}: {' '.join(f'{g.axis}/{g.n}/{g.role}' for g in f.digits)}  {f.merge}  {f.kernel}")
