"""M4 final: one batch's plan JSONs, copied from the run_twostage.py records that made them with a batch label and
name (execute.py reports them), nothing else changed; per plan its case / mesh, the objective S1 it was searched or
priced under, the unfused plan's S1 (s1.makespan: what execute.py runs), the S1 breakdown of the unfused plan, the
weight starts (axes per weight) and the move groups S1 realizes with NCCL (members); the case / mesh of every plan
asserted equal (one torchrun builds one Case and Mesh).
usage: python3 assemble.py OUT_DIR LABEL:NAME:SOURCE.json ...   (OUT_DIR/LABEL_NAME.json written; a summary printed)"""
import json
import os
import sys

PARTS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")


def main(out, specs):
    os.makedirs(out, exist_ok=True)
    target = None
    for spec in specs:
        label, name, src = spec.split(":", 2)
        d = json.load(open(src))
        if target is None:
            target = (d["case"], d["mesh"])
        assert (d["case"], d["mesh"]) == target, (src, d["case"], d["mesh"], target)
        d.update(label=label, name=name, source=os.path.relpath(src))
        path = os.path.join(out, f"{label}_{name}.json")
        json.dump(d, open(path, "w"))
        b = d["s1"]["breakdown"]
        starts = {w: [x["axis"] for x in ds] for w, ds in d["program"]["params"]}
        nccl = sorted({(g["chosen"], tuple(g["members"])) for g in d["s1"]["groups"] if g["chosen"].startswith("nccl:")})
        obj = d.get("objective_s1_ms", d.get("fused_s1_ms"))
        print(f"{label} {name} <- {os.path.relpath(src)}: unfused plan S1 {d['s1']['makespan'] * 1e3:.3f} ms "
              f"({', '.join(f'{k} {b[k] * 1e3:.3f}' for k in PARTS)}); searched / priced under S1 {obj:.3f} ms; "
              f"NCCL groups {nccl}; starts {starts}")
    print(f"case {target[0]}, mesh {target[1]}: {len(specs)} plans in {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
