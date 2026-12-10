"""Step 3 D, part 16 (the coordinator's added finding; diagnosis only): for the absorbed zigzag experts whose start MILP
exceeds their own S1 (agkv[absorb] zigzag, ring[absorb] zigzag), how much of it is the factored space's
one-variant-per-skeleton representative.  Per expert:
  - the expert's own program (experts.programs, fused, its best 1/N placement from BASELINE_JSON), lowered and priced:
    S1 and breakdown, its attention op and digits;
  - the start's program (BUILD_JSON's x, f, mat, z through milp.assemble on PICKLE's options: the program the MILP
    holds), lowered and priced: S1 and breakdown, its attention digits;
  - the start's program against the expert's (d6_plans.diff, both fused: per op digits, merge, kernel, routes; weight
    starts) and the S1 components' differences (start - expert);
  - the variant table of factored.variants for the attention's spatial digits: every (local digit, zigzag) choice
    on the causal axes it splits, legal per ir.check_family, scored as the rule scores it (the first slot's compute
    per device of the untimed family: max, then sum, then the number of knobs); the rule's pick and the expert's own
    variant marked.
usage: python -P d16_variant.py PICKLE BASELINE_JSON BUILD_JSON OUT.json  (README section 5 environment)"""
import itertools
import json
import sys
from collections import defaultdict
from dataclasses import replace

from autokernel.mesh.ir import Illegal, Mesh
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.factored import FSpace, apply, strip
from proto.ir_study.ir_c.ir import LOCAL, Digit, Family, check_family, instantiate, is_spatial
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import assemble, fuse
from proto.ir_study.ir_c.search import program_json

MESH = MESHES[0]
D6 = None
NAMES = ("agkv[absorb] {'zigzag': True}", "ring[absorb] {'zigzag': True}")


def table(cs, op, spatial, blocks):
    """factored.variants' scoring of every variant of these spatial digits"""
    g = cs.g
    o = g.op_by_name(op)
    X = SP.splittable(g, o)
    causal = [a for a in X if g.axes[a].has("causal")] if o.spec.get("causal") else []
    used = defaultdict(lambda: 1)
    for d in spatial:
        used[d.axis] *= d.n
    axes = [a for a in causal if used[a] > 1]
    M, dims, rows = Mesh(tuple(MESH)), dict(MESH), []
    for ch in itertools.product(*([(e, z) for e in (None, *SP.LOCALS) for z in (False, True)] for _ in axes)):
        choice = dict(zip(axes, ch))
        fam = Family(op, apply(spatial, choice))
        try:
            check_family(g, dims, fam)
        except Illegal:
            continue
        per = instantiate(g, M, fam)[0][1]
        comp = [0.0 if per[d][1] is None else blocks.compute(op, per[d][1]) * 1e6 for d in range(M.world)]
        rows.append(dict(choice={a: [e, z] for a, (e, z) in choice.items()},
                         score=[max(comp), sum(comp), sum((e is not None) + z for e, z in ch)], per_device=comp))
    rows.sort(key=lambda r: r["score"])
    return rows


def describe(cs, plan, m, tab, blocks):
    r = price(cs, plan, m, tab, blocks)
    return r.makespan * 1e3, {k: (v * 1e3 if isinstance(v, float) else v) for k, v in r.breakdown.items()}


def main(path, baseline, build, out):
    global D6
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("d6_plans", os.path.join(os.path.dirname(__file__), "d6_plans.py"))
    D6 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D6)
    cs = case("C5", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    blocks = fs.blocks
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    starts = json.load(open(build))["starts"]
    milp = {r["program"]: r.get("milp") for r in json.load(open(build))["rows"]}
    att_ops = {op for op in cs.ops if cs.g.op_by_name(op).kind == "attention"}
    res = {}
    for label, knobs, make in E.programs(cs, MESH):
        name = f"{label} {knobs}"
        if name not in NAMES:
            continue
        ref = best[(label, json.dumps(knobs, sort_keys=True))]
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
        prog, _ = fuse(cs, MESH, make(), m, tab, blocks)
        prog = replace(prog, params=params)
        s1_e, b_e = describe(cs, lower(cs, MESH, prog), m, tab, blocks)
        st = starts[name]
        sprog = assemble(fs, st["x"], [tuple(e) for e in st["f"]], st["mat"], st["z"])
        s1_s, b_s = describe(cs, lower(cs, MESH, sprog), m, tab, blocks)
        fe = next(f for f in prog.families if f.op in att_ops)
        fsd = next(f for f in sprog.families if f.op in att_ops)
        spatial = tuple(d for d in strip(fe.digits) if is_spatial(d))
        tab_rows = table(cs, fe.op, spatial, blocks)
        mine = {a: [next((d.n for d in fe.digits if d.axis == a and d.role == LOCAL), None),
                    any(d.zigzag for d in fe.digits if d.axis == a)]
                for a in (tab_rows[0]["choice"] if tab_rows else {})}
        own = [r for r in tab_rows if r["choice"] == mine]
        dig = lambda f: [(d.axis, d.n, d.role, d.zigzag) for d in f.digits]      # noqa: E731
        res[name] = dict(attention=fe.op, expert=dict(s1_ms=s1_e, breakdown=b_e, digits=dig(fe), choice=mine),
                         start=dict(milp_ms=milp[name] * 1e3, s1_ms=s1_s, breakdown=b_s, digits=dig(fsd)),
                         variants=tab_rows, expert_variant=own[0] if own else None, rule_pick=tab_rows[0])
        print(f"\n## {name}: attention {fe.op}")
        print(f"  expert (zigzag) program: S1 {s1_e:.3f} ms; attention digits {dig(fe)}; compute "
              f"{b_e['compute']:.3f}, CE {b_e['ce']:.3f}, wait comm {b_e['wait_comm']:.3f}, launches {b_e['kernels']}")
        print(f"  start (the MILP's representative) program: MILP {milp[name] * 1e3:.3f} ms, S1 {s1_s:.3f} ms; "
              f"attention digits {dig(fsd)}; compute {b_s['compute']:.3f}, CE {b_s['ce']:.3f}, wait comm "
              f"{b_s['wait_comm']:.3f}, launches {b_s['kernels']}")
        print("  S1 start - expert (ms): " + ", ".join(f"{k} {b_s[k] - b_e[k]:+.3f}" for k in
                                                     ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices"))
              + f", launches {b_s['kernels'] - b_e['kernels']:+d}; makespan {s1_s - s1_e:+.3f}")
        lines = D6.diff(program_json(sprog), program_json(prog), "the expert") or ["no difference"]
        res[name]["diff_start_vs_expert"] = lines
        print("  the start's program against the expert's:")
        for line in lines:
            print(f"    {line}")
        print(f"  variants of the spatial digits {[(d.axis, d.n, d.role) for d in spatial]} (score: first-slot "
              f"attention compute max over devices us, sum us, knobs):")
        for r in tab_rows:
            tag = (" <- the rule's pick" if r is tab_rows[0] else "") + \
                (" <- the expert's variant" if own and r is own[0] else "")
            print(f"    {r['choice']}: {r['score'][0]:.1f}, {r['score'][1]:.1f}, {r['score'][2]}{tag}")
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:5])
