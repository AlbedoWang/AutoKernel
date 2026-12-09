"""CE-first move realization (NOTES_search.md section 13), validation 1: the anchor's seven plans and the held-out i, j,
k, l (h100_anchor/plans.py JSON, unchanged) priced by S1 under the new rule (cost.price without realized=) next to the
measured times (h100_calib timing_v2 and heldout/timing): per plan S1 and its components on the critical device, the
reducing classes it has and the ones S1 moves to NCCL, the groups whose realization differs from the one the harness
executed (the plan JSON's S1 groups), and the replays the whole-plan flip search costs (counted by wrapping
cost._Run.__init__ in this script: one _Run per replay); Spearman(measured, S1) on the seven / the four / the eleven
(summary.spearman, as h100_calib/heldout/spearman.py uses), whether d is first and a, b, c above it.
usage: python -P summary.py OUT.json ANCHOR_TIMING.jsonl HELDOUT_TIMING.jsonl PLAN.json ...  (step3 header.sh env)"""
import json
import sys

from proto.ir_study.common import cost
from proto.ir_study.h100_anchor.summary import spearman

SEVEN, FOUR = tuple("abcdefg"), tuple("ijkl")


def main(out, anchor_timing, heldout_timing, paths):
    from autokernel.price.machine import load as machine
    from proto.ir_study.common.cases import case
    from proto.ir_study.h100_anchor.plans import load
    cs = case("C2", "full")
    m, tab = machine("h100x8")
    blocks = cost.Blocks(cs, m, tab)
    meas = {}
    for path in (anchor_timing, heldout_timing):
        for ln in open(path):
            r = json.loads(ln)
            if r["label"] in SEVEN + FOUR:
                meas.setdefault(r["label"], r["ms"])
    runs = [0]
    init = cost._Run.__init__

    def counted(self, *a, **k):
        runs[0] += 1
        init(self, *a, **k)
    cost._Run.__init__ = counted
    rows = []
    for path in paths:
        plan, s1, rec = load(path)
        runs[0] = 0
        r = cost.price(cs, plan, m, tab, blocks)
        executed = {tuple(sorted(gr["moves"])): gr["chosen"] for gr in s1["groups"]}
        differs = sorted({(g.tensor, g.kind, executed.get(tuple(sorted(g.moves))), g.chosen) for g in r.groups
                          if g.chosen != executed.get(tuple(sorted(g.moves)))}, key=str)
        rows.append(dict(label=rec["label"], name=rec["name"], s1_ms=r.makespan * 1e3, measured_ms=meas[rec["label"]],
                         replays=runs[0], reducing_classes=sorted(cost.reducing_units(r.groups)),
                         nccl=sorted({(g.tensor, g.chosen) for g in r.groups if g.chosen != "ce"}),
                         differs_from_executed=differs, critical=r.critical,
                         breakdown={k: v * 1e3 if isinstance(v, float) else v for k, v in r.breakdown.items()}))
    cost._Run.__init__ = init
    by = {x["label"]: x for x in rows}
    sets = {}
    for name, keys in (("seven", SEVEN), ("four", FOUR), ("eleven", SEVEN + FOUR)):
        keys = [k for k in keys if k in by]
        if len(keys) < 2:
            continue
        s1, ms = [by[k]["s1_ms"] for k in keys], [by[k]["measured_ms"] for k in keys]
        sets[name] = dict(spearman=spearman(ms, s1), s1_order=sorted(keys, key=lambda k: by[k]["s1_ms"]),
                          measured_order=sorted(keys, key=lambda k: by[k]["measured_ms"]))
    seven = [k for k in SEVEN if k in by]
    d_first = bool(seven) and min(seven, key=lambda k: by[k]["s1_ms"]) == "d"
    abc_above = "d" in by and all(by[k]["s1_ms"] > by["d"]["s1_ms"] for k in "abc")
    json.dump(dict(rows=rows, sets=sets, d_first=d_first, abc_above_d=abc_above), open(out, "w"), indent=1)
    print("| plan | S1 ms | measured ms | compute / merge / NCCL / idle (wait comm, wait dev) / CE busy / launches | "
          "replays | reducing classes -> NCCL |\n|---|---|---|---|---|---|")
    for x in rows:
        b = x["breakdown"]
        print(f"| {x['label']} {x['name']} | {x['s1_ms']:.3f} | {x['measured_ms']:.3f} | {b['compute']:.3f} / "
              f"{b['merge']:.3f} / {b['nccl']:.3f} / {b['idle']:.3f} ({b['wait_comm']:.3f}, {b['wait_devices']:.3f}) / "
              f"{b['ce']:.3f} / {b['kernels']} | {x['replays']} | {len(x['reducing_classes'])} -> "
              f"{[n for n in x['nccl']] or '-'} |")
    for name, s in sets.items():
        print(f"{name}: Spearman(measured, S1) = {s['spearman']:.3f}; S1 order {' < '.join(s['s1_order'])}; measured "
              f"order {' < '.join(s['measured_order'])}")
    print(f"d first among the seven in S1: {d_first}; a, b, c above d in S1: {abc_above}")
    print("groups realized otherwise than the harness executed them (tensor, kind, executed, S1):")
    for x in rows:
        print(f"  {x['label']}: {x['differs_from_executed'] or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
