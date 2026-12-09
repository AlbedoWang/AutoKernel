"""Step 3 D, part 9 (diagnosis of the no-start run's crash, follow-up of d9_lower_fail.py; nothing changed): the same
no-start solve again (same model, parameters and machine), every pool solution's program saved, and for each one whose
lowering raises a TypeError the failing call's context read from the traceback frames: the fused group, the slot, the
op, device and region whose earliest step was asked, and per input of that op its present step on the device, whether
a member of the group makes it, that member's region on the device in the same slot, and the pieces the device holds.
usage: python -P d9_lower_diag.py PICKLE OUT_DIR  (README section 5 environment)"""
import json
import os
import sys
import traceback

from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.h100_anchor.plans import program_json
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US
from proto.ir_study.common.builders import project
from autokernel.price.machine import load

MESH = MESHES[0]


def frames(tb):
    out = {}
    while tb is not None:
        out[tb.tb_frame.f_code.co_name] = tb.tb_frame.f_locals
        tb = tb.tb_next
    return out


def context(cs, e):
    f = frames(e.__traceback__)
    em, ea = f["emit"], f["earliest"]
    low, g = em["self"], cs.g
    ops, k, op, dev, region = list(em["ops"]), em["k"], ea["op"], ea["dev"], ea["region"]
    o, b = g.op_by_name(op), low.b
    made = {}
    for m in ops:
        for t in g.op_by_name(m).outputs:
            made[cs.class_of[t]] = m
    inputs = []
    for t in dict.fromkeys(o.inputs):
        need = project(g, o, region, t)
        maker = made.get(t)
        mreg = low.tasks[maker][k][1].get(dev) if maker else None
        inputs.append(dict(input=t, need=str(need), present=b.present(dev, t, need), made_by_group_member=maker,
                           maker_region_on_dev=str(mreg[1]) if mreg else None,
                           maker_position_in_group=ops.index(maker) if maker else None,
                           held=[dict(box=str(p.box), ready=p.ready, cov=str(p.cov), origin=p.origin)
                                 for p in b.held[(dev, t)]][:8]))
    return dict(group=ops, slot=k, op=op, position_in_group=ops.index(op), dev=dev, region=str(region),
                floor=b.floor, inputs=inputs, families={m: program_json_family(low.fams[m]) for m in ops})


def program_json_family(f):
    return dict(digits=[(d.axis, d.n, d.role, tuple(d.shift), d.zigzag) for d in f.digits], merge=f.merge,
                kernel=f.kernel, routes=[list(r) for r in f.routes])


def main(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.MIPFocus = 1
    M.Params.PoolSearchMode = 0
    M.Params.PoolSolutions = 200
    M.Params.TimeLimit = 600
    M.Params.MIPGap = 0.01
    M.Params.Threads = 8
    M.optimize()
    progs, rows = [], []
    for n in range(M.SolCount):
        M.Params.SolutionNumber = n
        prog = mi.program(n)
        progs.append(dict(pool=n, milp_ms=mi.T.Xn / US * 1e3, program=program_json(prog)))
        rec = dict(pool=n, milp_ms=mi.T.Xn / US * 1e3)
        try:
            lower(cs, MESH, prog)
            rec["lowered"] = True
        except TypeError as e:
            rec.update(lowered=False, error=f"TypeError: {e}", context=context(cs, e),
                       trace=traceback.format_exc()[-800:])
        except Exception as e:                      # noqa: BLE001 -- reported, not diagnosed here
            rec.update(lowered=False, error=f"{type(e).__name__}: {e}"[:300])
        rows.append(rec)
        print(json.dumps({x: rec[x] for x in rec if x != "trace"}, default=str)[:3000], flush=True)
    json.dump(progs, open(os.path.join(out_dir, "pool_programs.json"), "w"), indent=1, default=str)
    json.dump(rows, open(os.path.join(out_dir, "lower_diag.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
