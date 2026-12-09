# scratch: the 12 longest launches of the C5 tpsp[absorb] / tpsp plans at the C5 b_baseline best 1/N placement
import json, sys
from dataclasses import replace
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.ir import Digit
MESH = MESHES[0]
cs = case("C5", "full")
m, tab = load("h100x8")
blocks = Blocks(cs, m, tab)
best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(sys.argv[1]))["programs"]}
for label, knobs, make in E.programs(cs, MESH):
    if (label, knobs) not in (("tpsp[absorb]", {}), ("tpsp", {})):
        continue
    ref = best[(label, json.dumps(knobs, sort_keys=True))]
    params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
    prog, _ = fuse(cs, MESH, make(), m, tab, blocks)
    plan = lower(cs, MESH, replace(prog, params=params))
    r = price(cs, plan, m, tab, blocks)
    print(label, r.makespan)
    for n in sorted((n for n in r.nodes if n.kind == "compute"), key=lambda n: -n.dur)[:12]:
        print(f"  {n.name} {n.res[0]} {n.dur * 1e3:.3f} ms")
