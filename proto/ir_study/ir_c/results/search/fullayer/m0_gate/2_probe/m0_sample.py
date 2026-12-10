# M0: the cost of b_baseline's exhaustive 1/N enumeration on a case / mesh, by sampling (CLAUDE.md: estimate search
# cost from a sampled subset): b_baseline.task (fuse + lower + S1, one process, as each pool worker runs it) on
# PER random 1/N start combinations of each of PROGS programs drawn at random (seed 0) from the applicable ones;
# sys.argv[1:] = case mesh PROGS PER
import itertools
import random
import statistics
import sys
import time
from proto.ir_study.common.cases import MESH_NAMES, case, full_layer_gate
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.lower import lower
sys.path.insert(0, "proto/ir_study/ir_c/results/search/step3")
import b_baseline as B
name, mesh, nprog, per = full_layer_gate(sys.argv[1]), MESH_NAMES[sys.argv[2]], int(sys.argv[3]), int(sys.argv[4])
B.CASE[0], B.MESH = name, mesh
cs = B.env()["cs"]
rng = random.Random(0)
ok = []
for label, knobs, make in E.programs(cs, mesh):
    try:
        prog = make()
        lower(cs, mesh, prog)
    except Exception:
        continue
    ok.append((label, knobs, [[(w, d) for d in SP.param_options(cs.g, w, mesh)] for w in B.weights(cs, prog)]))
secs = []
for label, knobs, opts in rng.sample(ok, nprog):
    for _ in range(per):
        combo = tuple(rng.choice(o) for o in opts)
        t0 = time.time()
        r = B.task((0, label, knobs, combo))
        secs.append(time.time() - t0)
        print(f"{label} {knobs}: {secs[-1]:.2f} s, {'S1 %.3f ms' % (r['makespan'] * 1e3) if 'makespan' in r else r}",
              flush=True)
total = sum(1 for _ in ())
print(f"{len(secs)} plans: mean {statistics.mean(secs):.2f} s, median {statistics.median(secs):.2f} s, "
      f"max {max(secs):.2f} s per plan (first call includes the case's Blocks warm-up)")
