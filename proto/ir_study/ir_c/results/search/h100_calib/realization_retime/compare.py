"""Realization retime: the regenerated plan JSONs (S1 at the committed realization rule) against the ones timed before
(a-g: h100_anchor/plans, i-l: h100_calib/heldout/plans): program and tasks equal?  Which move groups changed
realization (group = its sorted plan task indices)?
usage: python proto/ir_study/ir_c/results/search/h100_calib/realization_retime/compare.py NEW_DIR OLD_DIR ... """
import glob
import json
import os
import sys


def main(new_dir, old_dirs):
    old = {}
    for d in old_dirs:
        for p in glob.glob(os.path.join(d, "*.json")):
            old[os.path.basename(p)] = p
    out = {}
    for p in sorted(glob.glob(os.path.join(new_dir, "*.json"))):
        name = os.path.basename(p)
        if name.startswith("h_"):
            continue
        n, o = json.load(open(p)), json.load(open(old[name]))
        same = {k: n["plan"][k] == o["plan"][k] for k in n["plan"]}
        same["program"] = n["program"] == o["program"]
        og = {tuple(sorted(g["moves"])): g for g in o["s1"]["groups"]}
        ng = {tuple(sorted(g["moves"])): g for g in n["s1"]["groups"]}
        changed = [(g["tensor"], g["kind"], og[k]["chosen"], g["chosen"]) for k, g in sorted(ng.items())
                   if k in og and og[k]["chosen"] != g["chosen"]]
        out[n["label"]] = dict(name=n["name"], equal=same, groups_same_sets=set(og) == set(ng), changed=changed,
                               s1_old_ms=o["s1"]["makespan"] * 1e3, s1_new_ms=n["s1"]["makespan"] * 1e3)
        print(f"{n['label']} {n['name']}: program equal {same['program']}; plan fields equal "
              f"{all(v for k, v in same.items() if k != 'program')} {sorted(k for k, v in same.items() if not v)}; "
              f"same move groups {set(og) == set(ng)}; S1 in the JSON {o['s1']['makespan'] * 1e3:.3f} -> "
              f"{n['s1']['makespan'] * 1e3:.3f} ms; realization changes {len(changed)}")
        for t, kind, a, b in changed:
            print(f"    {t} {kind}: {a} -> {b}")
    json.dump(out, open(os.path.join(new_dir, "..", "compare.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
