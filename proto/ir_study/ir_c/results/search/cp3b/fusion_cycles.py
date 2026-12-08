"""CP3b step 1(a) evidence (C2, flat 8, h100x8 model values): random programs of the generated space (seeds 0-19,
kernel own) fused two ways -- the search-mode MILP over the program's own options (as CP3's evidence_cycles.log), and
milp.fuse (every fusable edge) -- lowered at full size and priced by S1 (a kernel-graph cycle is S1's ValueError),
and lowered on the small instance (search.translate: the small case's class names) and checked by common.check where
the program's digits divide the small shapes.
usage: python -P fusion_cycles.py  (README section 5 environment, from the worktree root)"""
import random

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import MILP, fuse
from proto.ir_study.ir_c.price import Space
from proto.ir_study.ir_c.search import translate

MESH = MESHES[0]
cs, small, (m, tab) = case("C2", "full"), case("C2", "small"), load("h100x8")
blocks = Blocks(cs, m, tab)
for seed in range(20):
    rng, order = random.Random(seed), computed(cs, cs.choice)
    prog = SP.sample_program(cs, MESH, rng, order)
    while any(f.kernel != "own" for f in prog.families):
        prog = SP.sample_program(cs, MESH, rng, order)
    mi = MILP(Space(cs, MESH, {f.op: [f] for f in prog.families}, {w: [None] for w in cs.params}, m, tab, blocks),
              threads=4)
    mi.m.Params.OutputFlag = 0
    mi.solve(300)
    every, edges = fuse(cs, MESH, prog, m, tab, blocks)
    for how, fused, n in (("milp", mi.program(), sum(f.X > 0.5 for f in mi.f.values())), ("fuse", every, len(edges))):
        try:
            s1 = f"S1 {price(cs, lower(cs, MESH, fused), m, tab, blocks).makespan * 1e3:.3f} ms"
        except ValueError as e:
            s1 = f"S1 ValueError: {e}"
        try:
            r = check(small, lower(small, MESH, translate(fused, cs, small)))
            ck = f"small check ok={r.ok} error={max(r.error.values()):.1e}"
        except (Illegal, ValueError) as e:
            ck = f"small instance: {type(e).__name__}: {str(e)[:80]}"
        print(f"random seed={seed} {how}: {n} fused edges, {s1}, {ck}", flush=True)
