"""FA3 step 4 summary: the two reprice.py runs (OLD: the repository's leaf table; NEW: + the FA3 rows) side by side --
per plan S1 (unfused / fused) old -> new, the causal attention tasks whose block S1 now prices with FA3 (count, ops,
devices), and the attention blocks' S1 seconds summed per device (max over devices) old -> new; plus a check that the
OLD records equal the earlier exported records where those exist (p2_fused/plans, p4_native_audit/plans: same tasks,
same S1 makespan).
usage: python3 compare_reprice.py OLD_DIR NEW_DIR"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
EARLIER = [os.path.join(HERE, "..", "..", "p2_fused", "plans"), os.path.join(HERE, "..", "plans")]


def per_dev(att):
    out = defaultdict(float)
    for a in att:
        out[a["dev"]] += a["seconds"]
    return out


def main(old, new):
    io, inew = (json.load(open(os.path.join(d, "attention_impls.json"))) for d in (old, new))
    print("| plan | S1 unfused old -> new (ms) | S1 fused old -> new (ms) | fused delta | attention tasks FA3 / all | "
          "attention S1 per device, max (ms) old -> new | FA3 ops |")
    print("|---|---|---|---|---|---|---|")
    for name in io:
        rec = {(d, k): json.load(open(os.path.join(d, f"{name}_{k}.json")))
               for d in (old, new) for k in ("unfused", "fused")}
        su = [rec[(d, "unfused")]["s1"]["makespan"] * 1e3 for d in (old, new)]
        sf = [rec[(d, "fused")]["s1"]["makespan"] * 1e3 for d in (old, new)]
        assert rec[(old, "fused")]["plan"] == rec[(new, "fused")]["plan"], name
        fa3 = [a for a in inew[name] if a["impl"] == "fa3"]
        ops = sorted({a["op"] for a in fa3})
        po, pn = max(per_dev(io[name]).values()) * 1e3, max(per_dev(inew[name]).values()) * 1e3
        print(f"| {name} | {su[0]:.3f} -> {su[1]:.3f} | {sf[0]:.3f} -> {sf[1]:.3f} | {sf[1] - sf[0]:+.3f} "
              f"({(sf[1] - sf[0]) / sf[0] * 100:+.1f}%) | {len(fa3)} / {len(inew[name])} | {po:.3f} -> {pn:.3f} | "
              f"{ops} |")
        assert not any(a["impl"] for a in io[name]), f"{name}: the old table chose a non-default implementation"
    print("\nOLD records vs the earlier exports (same plan tasks, same S1 makespan):")
    for name in io:
        for k in ("unfused", "fused"):
            for d in EARLIER:
                p = os.path.join(d, f"{name}_{k}.json")
                if os.path.exists(p):
                    a, b = json.load(open(p)), json.load(open(os.path.join(old, f"{name}_{k}.json")))
                    print(f"  {name}_{k}: tasks equal {a['plan']['tasks'] == b['plan']['tasks']}, S1 "
                          f"{a['s1']['makespan'] * 1e3:.6f} vs {b['s1']['makespan'] * 1e3:.6f} ms "
                          f"({os.path.relpath(p, HERE)})")
                    break


if __name__ == "__main__":
    main(*sys.argv[1:3])
