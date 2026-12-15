"""T1 implementation check (CPU): case("C8", size) builds -- ops by phase, outputs, the weight-gradient pairs
(Case.paired), residents, inputs, parameters -- and one lowering of it: every op replicated (empty digits), every
weight started at its first 1/N placement (space.param_options; a parameter without one -- a scalar constant -- where it
is read), priced by S1.  Checks: no opt op in the case; every
paired gradient's plan output equals its weight's Plan.inputs placement; every backward Compute after every forward
one (lower.py's phase barrier).  usage: python -P check_c8.py SIZE OUT.json"""
import collections
import json
import sys
import time


def main():
    from autokernel.price.machine import load
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import price
    from proto.ir_study.common.plan import Compute
    from proto.ir_study.ir_c.ir import Family, Program
    from proto.ir_study.ir_c.lower import computed, lower
    from proto.ir_study.ir_c.space import param_options
    size, out = sys.argv[1], sys.argv[2]
    t0 = time.time()
    cs = case("C8", size)
    g = cs.g
    rec = dict(size=size, build_seconds=time.time() - t0, ops=len(cs.ops),
               by_phase=dict(collections.Counter(g.op_by_name(n).phase for n in cs.ops)),
               kinds=dict(collections.Counter(f"{g.op_by_name(n).phase}|{g.op_by_name(n).kind}" for n in cs.ops)),
               outputs=list(cs.outputs), paired=dict(cs.paired), residents=dict(g.extraction.residents),
               inputs=list(cs.inputs), params=list(cs.params),
               traced_ops=dict(collections.Counter(o.phase for o in cs.traced.ops)),
               traced_outputs=list(cs.traced.outputs))
    assert not any(g.op_by_name(n).phase == "opt" for n in cs.ops)
    mesh = ((("u", 8),))
    order = computed(cs, cs.choice)
    starts = {w: param_options(g, w, mesh) for w in cs.params}
    rec["params_without_placement"] = [w for w, ks in starts.items() if not ks]
    params = tuple((w, ks[0]) for w, ks in starts.items() if ks)
    prog = Program(tuple(Family(op) for op in order), params)
    t1 = time.time()
    plan = lower(cs, mesh, prog)
    rec["lower_seconds"] = time.time() - t1
    ok = {t: sorted((d, b.ranges) for d, b in plan.outputs[t]) == sorted((d, b.ranges) for d, b in plan.inputs[w])
          for t, w in cs.paired.items()}
    rec["paired_contract_equals_weight_start"] = ok
    steps = collections.defaultdict(list)
    for t in plan.tasks:
        if isinstance(t, Compute):
            steps[g.op_by_name(t.op).phase].append(t.step)
    rec["last_fwd_step"], rec["first_bwd_step"] = max(steps["fwd"]), min(steps["bwd"])
    m, tab = load("h100x8")
    t1 = time.time()
    rep = price(cs, plan, m, tab)
    rec.update(price_seconds=time.time() - t1, makespan_us=rep.makespan * 1e6, tasks=len(plan.tasks),
               moves=sum(1 for t in plan.tasks if type(t).__name__ == "Move"))
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str)[:6000])
    assert all(ok.values()) and rec["last_fwd_step"] < rec["first_bwd_step"]


if __name__ == "__main__":
    main()
