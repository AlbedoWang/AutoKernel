"""Step 3 D, part 2: the parallel pricing gives the space one process gives.  The 2% sample of d_estimate.py (C2 full,
flat 8, seed 0, 1/N weights), priced by FSpace with procs=1 and with procs=PROCS, compared field by field: every op's
options before and after dominance (family, per slot compute, keys, reads, writes, tasks, loops, time class, the
representative's family, span, one-sided busy, merge tails, slot-tail classes) and every pair (transfer busy, chain
passing, lags, latest devices, smallest merge step), with ==.  Also the skyline dominance (factored.prune) against the
pairwise definition (factored.prune_quadratic) on the same options: the same kept set.
usage: python -P d2_identity.py PROCS [CASE]  (README section 5 environment; CASE default C2)"""
import random
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c.factored import FSpace, prune_quadratic

MESH = MESHES[0]
FIELDS = ("fam", "time", "keys", "reads", "writes", "tasks", "loops", "tclass", "span", "extra", "tail", "cm")
PAIR = ("busy", "moves", "own", "after_last", "after_first", "tail", "latest", "step")


def same_option(a, b):
    bad = [f for f in FIELDS if getattr(a, f) != getattr(b, f)]
    if {c: v and v[0] for c, v in a.rep.items()} != {c: v and v[0] for c, v in b.rep.items()}:
        bad.append("rep")
    return bad


def main(procs, case_name="C2"):
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    spaces = {}
    for n in (1, procs):
        t0 = time.time()
        spaces[n] = FSpace(cs, MESH, m, tab, blocks=Blocks(cs, m, tab), sample=0.02, rng=random.Random(0), procs=n,
                           keep_raw=True)
        print(f"procs={n}: {time.time() - t0:.1f} s, phases {spaces[n].phase}", flush=True)
    a, b = spaces[1], spaces[procs]
    diffs = []
    for op in cs.ops:
        for name, xs, ys in (("raw", a.raw[op], b.raw[op]), ("kept", a.options[op], b.options[op])):
            if len(xs) != len(ys):
                diffs.append(f"{op} {name}: {len(xs)} vs {len(ys)} options")
                continue
            for k, (x, y) in enumerate(zip(xs, ys)):
                bad = same_option(x, y)
                if bad:
                    diffs.append(f"{op} {name} option {k}: {bad}")
    if set(a.pairs) != set(b.pairs):
        diffs.append(f"pair keys differ: {len(set(a.pairs) ^ set(b.pairs))}")
    for k in set(a.pairs) & set(b.pairs):
        bad = [f for f in PAIR if getattr(a.pairs[k], f) != getattr(b.pairs[k], f)]
        if bad:
            diffs.append(f"pair {k[0]}: {bad}")
    for op in cs.ops:
        q = {id(o) for o in prune_quadratic(a.raw[op])}
        s = {id(o) for o in a.options[op]}
        if q != s:
            diffs.append(f"{op}: prune {len(s)} kept vs prune_quadratic {len(q)}")
    print(f"options before dominance {sum(len(v) for v in a.raw.values())}, after "
          f"{sum(len(v) for v in a.options.values())}, pairs {len(a.pairs)}; differences: {len(diffs)}")
    for d in diffs[:40]:
        print(" ", d)


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:3])
