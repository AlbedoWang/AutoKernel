"""CE-first move realization (NOTES_search.md section 13), a check of the flip unit: cost.price flips the reducing groups
of one tensor class together (the MILP's yr is per pair, a class's moves to one reader); the task's wording flips one
group at a time.  For the plans given, the same greedy as cost.price (start all CE, flip while the full replay's
makespan decreases, repeat until none does) with one group per flip, through cost._Run with realized= as cost.price
does, next to cost.price's result: makespan, the groups on NCCL, replays.  Plans whose classes have one reducing group
at most give the same result by construction and are only listed.
usage: python -P group_flip.py OUT.json PLAN.json ...  (step3 header_r.sh env)"""
import json
import sys

from proto.ir_study.common import cost


def main(out, paths):
    from autokernel.price.machine import load as machine
    from proto.ir_study.common.cases import case
    from proto.ir_study.h100_anchor.plans import load
    cs = case("C2", "full")
    m, tab = machine("h100x8")
    blocks = cost.Blocks(cs, m, tab)
    rows = []
    for path in paths:
        plan, _, rec = load(path)
        base = cost._Run(cs, plan, blocks, {}).report()
        units = cost.reducing_units(base.groups)
        if all(len(u) <= 1 for u in units.values()):
            rows.append(dict(label=rec["label"], groups_per_class={t: len(u) for t, u in units.items()}, same=True))
            continue
        per_class = cost.price(cs, plan, m, tab, blocks)
        best, chosen, runs, better = base, {}, 1, True
        singles = [{k: r} for u in units.values() for k, r in u.items()]
        while better:
            better = False
            for flip in singles:
                if all(chosen.get(k) == r for k, r in flip.items()):
                    continue
                rep = cost._Run(cs, plan, blocks, {**chosen, **flip}).report()
                runs += 1
                if rep.makespan < best.makespan:
                    best, chosen, better = rep, {**chosen, **flip}, True
        nccl = lambda r: sorted((g.tensor, g.step, g.chosen) for g in r.groups if g.chosen != "ce")  # noqa: E731
        rows.append(dict(label=rec["label"], groups_per_class={t: len(u) for t, u in units.items()}, same=False,
                         per_class_ms=per_class.makespan * 1e3, per_group_ms=best.makespan * 1e3,
                         per_class_nccl=nccl(per_class), per_group_nccl=nccl(best), per_group_replays=runs))
    json.dump(rows, open(out, "w"), indent=1)
    for x in rows:
        if x["same"]:
            print(f"{x['label']}: reducing groups per class {x['groups_per_class'] or '{}'} -- same by construction")
        else:
            print(f"{x['label']}: reducing groups per class {x['groups_per_class']}; per class {x['per_class_ms']:.3f} ms "
                  f"NCCL {x['per_class_nccl'] or '-'}; per group {x['per_group_ms']:.3f} ms NCCL "
                  f"{x['per_group_nccl'] or '-'}, {x['per_group_replays']} replays")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
