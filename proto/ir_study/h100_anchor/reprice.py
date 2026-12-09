"""H100 calibration step 3: the anchor's plans (plans.py JSON, unchanged) priced by the current S1 (common/cost.py and the
h100 tables) in the move realizations the harness executed (the plan JSON's S1 groups; cost.price realized=), and with
S1 choosing them itself, next to the S1 they were written with and to the hardware: S1 old / new / measured per plan with S1's
component breakdown on its critical device, the Spearman rank correlation, whether `first` is first and `below` all
below it, and how many attention pieces S1 priced by the roofline because no measured row exists (Blocks.fallback).
usage: python -P -m proto.ir_study.h100_anchor.reprice OUT.json TIMING.jsonl PLAN.json ... [--first d --below a,b,c]
       (README section 5 environment)"""
from __future__ import annotations

import argparse
import json

from proto.ir_study.h100_anchor.summary import spearman


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("timing")
    ap.add_argument("plans", nargs="+")
    ap.add_argument("--first", default="d")
    ap.add_argument("--below", default="a,b,c")
    args = ap.parse_args()
    from autokernel.price.machine import load as machine
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks, price
    from proto.ir_study.h100_anchor.plans import load
    cs = case("C2", "full")
    m, tab = machine("h100x8")
    blocks = Blocks(cs, m, tab)
    meas = {json.loads(ln)["label"]: json.loads(ln) for ln in open(args.timing)}
    rows = []
    for path in args.plans:
        plan, s1, rec = load(path)
        before = sum(blocks.fallback.values())
        executed = {tuple(sorted(gr["moves"])): gr["chosen"] for gr in s1["groups"]}     # as the harness ran them
        own = price(cs, plan, m, tab, blocks)
        r = price(cs, plan, m, tab, blocks, realized=executed)
        b = r.breakdown
        flips = sorted({(gr.tensor, gr.chosen) for gr in own.groups
                        if gr.chosen != executed.get(tuple(sorted(gr.moves)))})
        rows.append(dict(label=rec["label"], name=rec["name"], s1_old_ms=s1["makespan"] * 1e3, s1_new_ms=r.makespan * 1e3,
                         s1_new_own_choice_ms=own.makespan * 1e3, own_choice_differs=[list(x) for x in flips],
                         measured_ms=meas[rec["label"]]["ms"], critical=r.critical,
                         breakdown={k: v * 1e3 if isinstance(v, float) else v for k, v in b.items()},
                         busy_critical={k: v * 1e3 for k, v in r.busy[r.critical].items()},
                         old_breakdown={k: v * 1e3 if isinstance(v, float) else v for k, v in s1["breakdown"].items()},
                         roofline_pieces=sum(blocks.fallback.values()) - before))
    labels = [x["label"] for x in rows]
    new, old, ms = ([x[k] for x in rows] for k in ("s1_new_ms", "s1_old_ms", "measured_ms"))
    first_new = min(rows, key=lambda x: x["s1_new_ms"])["label"]
    below = args.below.split(",")
    out = dict(rows=rows, spearman_new=spearman(ms, new), spearman_old=spearman(ms, old),
               first_new=first_new, first_measured=min(rows, key=lambda x: x["measured_ms"])["label"],
               below_new=all(x["s1_new_ms"] > next(y["s1_new_ms"] for y in rows if y["label"] == args.first)
                             for x in rows if x["label"] in below),
               roofline_pieces={f"{k[0]}|{k[1]}|{k[2]}x{k[3]}|{'diag' if k[4] else 'full'}": v
                                for k, v in blocks.fallback.items()})
    json.dump(out, open(args.out, "w"), indent=1)
    print("| plan | S1 old ms | S1 new ms | measured ms | new: compute / merge / NCCL / idle (wait comm, wait dev) / CE "
          "busy / launches | roofline pieces |\n|---|---|---|---|---|---|")
    for x in rows:
        b = x["breakdown"]
        print(f"| {x['label']} {x['name']} | {x['s1_old_ms']:.3f} | {x['s1_new_ms']:.3f} | {x['measured_ms']:.3f} | "
              f"{b['compute']:.3f} / {b['merge']:.3f} / {b['nccl']:.3f} / {b['idle']:.3f} ({b['wait_comm']:.3f}, "
              f"{b['wait_devices']:.3f}) / {b['ce']:.3f} / {b['kernels']} | {x['roofline_pieces']} |")
    print(f"\nSpearman(measured, S1 new) = {out['spearman_new']:.3f}; Spearman(measured, S1 old) = {out['spearman_old']:.3f}")
    own = [x["s1_new_own_choice_ms"] for x in rows]
    print(f"S1 new choosing its own move realizations: Spearman {spearman(ms, own):.3f}; groups it realizes otherwise: "
          + "; ".join(f"{x['label']}: {x['own_choice_differs']}" for x in rows if x["own_choice_differs"]))
    print(f"S1 new order:   {' < '.join(sorted(labels, key=lambda k: new[labels.index(k)]))}")
    print(f"measured order: {' < '.join(sorted(labels, key=lambda k: ms[labels.index(k)]))}")
    print(f"{args.first} first in S1 new: {first_new == args.first}; {args.below} below it in S1 new: {out['below_new']}")
    print(f"attention pieces priced by the roofline (no measured row): {sum(blocks.fallback.values())} "
          f"{dict(blocks.fallback.most_common(10))}")


if __name__ == "__main__":
    main()
