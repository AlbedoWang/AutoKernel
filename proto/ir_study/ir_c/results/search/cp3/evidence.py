"""CP3 evidence (C2 full, flat 8, h100x8 model values): the cases where a pair priced alone differs from S1 on the full
plan, and the fused random programs S1 cannot schedule.
  groups   S1's move groups of one class in the full plan vs in the class's mini plan(s): cm_asynctp's E_000010 (three
           readers relay the same boxes; S1 prices same-step moves as one group) and random seed=0's E_000032 (a relay
           forwards at its reader's per-device dataflow step)
  cycles   random programs (test_search's seeds 0-5) with the fusion a search-mode MILP over their own options chooses:
           lowered, priced by S1; a kernel-graph cycle is S1's ValueError
usage: python -P evidence.py {groups|cycles}  (README section 5 environment, from the worktree root)
"""
import random
import sys
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import price
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.lower import computed, lower
from proto.ir_study.ir_c.milp import MILP
from proto.ir_study.ir_c.price import Space, _Pair

MESH = MESHES[0]


def random_program(cs, seed):
    rng, order = random.Random(seed), computed(cs, cs.choice)
    prog = SP.sample_program(cs, MESH, rng, order)
    while any(f.kernel != "own" for f in prog.families):
        prog = SP.sample_program(cs, MESH, rng, order)
    return prog


def show(label, rep, plan, t):
    for g in rep.groups:
        if g.tensor == t:
            print(f"  {label} step {g.step} {g.kind} -> {g.chosen} {g.seconds * 1e6:.2f} us, members {g.members}, "
                  f"moves {len(g.moves)}, options " + ", ".join(f"{k} {v * 1e6:.2f}" for k, v in g.options.items()))


def groups(cs, m, tab):
    for name, prog, t in (("cm_asynctp", P.cm_asynctp(cs, MESH), "E_000010_e962e10dd9"),
                          ("random seed=0", random_program(cs, 0), "E_000032_bc7535f15b")):
        print(f"\n{name}, class {t}")
        sp = Space(cs, MESH, {f.op: [replace(f, kernel="own")] for f in prog.families},
                   {w: [None] for w in cs.params}, m, tab)
        plan = lower(cs, MESH, prog)
        show("full plan", price(cs, plan, m, tab, sp.blocks), plan, t)
        for (t_, i, j) in sp.pairs:
            if t_ == t:
                (_, pn, pr), (_, cn, cr) = sp.prod[t][i][0], sp.need[t][j][0]
                mini = _Pair(cs, MESH, t, [sp.options[pn][pr].fam, sp.options[cn][cr].fam], (), {t: pn}, False,
                             pn).run()
                show(f"pair {pn} -> {cn}", price(cs, mini, m, tab, sp.blocks), mini, t)


def cycles(cs, m, tab):
    for seed in range(6):
        prog = random_program(cs, seed)
        sp = Space(cs, MESH, {f.op: [f] for f in prog.families}, {w: [None] for w in cs.params}, m, tab)
        mi = MILP(sp, threads=4)
        mi.m.Params.OutputFlag = 0
        mi.solve(300)
        fused = mi.program()
        n = sum(f.X > 0.5 for f in mi.f.values())
        try:
            r = price(cs, lower(cs, MESH, fused), m, tab, sp.blocks)
            print(f"random seed={seed}: {n} fused edges, S1 {r.makespan * 1e3:.3f} ms")
        except ValueError as e:
            print(f"random seed={seed}: {n} fused edges, S1 ValueError: {e}")


if __name__ == "__main__":
    cs_, (m_, tab_) = case("C2", "full"), load("h100x8")
    {"groups": groups, "cycles": cycles}[sys.argv[1]](cs_, m_, tab_)
