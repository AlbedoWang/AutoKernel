"""FA3 step 4: the existing fused plans re-priced by S1 (no search): for each PLANS entry the program as
twostage/export_plans.fused_program builds it (milp.fuse at its recorded weight starts), its unfused and fused
plans.py records (export_plans.records: `fused` false / true, S1 report) under the leaf table THIS source copy reads
(autokernel/data/tables/h100/leaf_measured.jsonl: the repository's = old; with the FA3 rows appended = new), and per
causal attention Compute task the implementation S1 priced its block with (cost.Blocks.attention_impl; None = the
dispatch default, cuDNN) and the block's seconds.  Run once per table copy; compare_reprice.py compares the two.
usage (README section 5 environment): python -P reprice.py OUT_DIR"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "twostage"))
from autokernel.price.leaf import measured  # noqa: E402
from autokernel.price.machine import load  # noqa: E402
from export_plans import fused_program, records, write_pair  # noqa: E402
from proto.ir_study.common.cases import case  # noqa: E402
from proto.ir_study.common.cost import Blocks  # noqa: E402
from proto.ir_study.h100_anchor.plans import plan_from  # noqa: E402

PLANS = {("C4", "search_1"): ("m3_final", "search_1"), ("C4", "tpsp_sp"): ("m0c", "tpsp|sp", {}),
         ("C4", "tpsp_tpsp"): ("m0c", "tpsp|tpsp", {}), ("C4", "ulysses_sp"): ("m3_final", "expert_best"),
         ("C4", "cm_asynctp"): ("m0c", "cm_asynctp", {}), ("C4", "static_spmd_default"): ("m3_final", "static_default"),
         ("C6", "search_1"): ("m3_final", "search_1"), ("C6", "tpsp_sp"): ("m3_final", "expert_best"),
         ("C6", "tpsp_tpsp"): ("m0c", "tpsp|tpsp", {}), ("C6", "ulysses_sp"): ("m0c", "ulysses|sp", {}),
         ("C6", "cm_asynctp"): ("m0c", "cm_asynctp", {}), ("C6", "static_spmd_default"): ("m3_final", "static_default")}


def main(out):
    os.makedirs(out, exist_ok=True)
    m, tab = load("h100x8")
    rows = measured("h100").t
    n_fa3 = sum(k.endswith("|impl:fa3") for k in rows)
    print(f"leaf table: {len(rows)} measured rows, of them keyed |impl:fa3 {n_fa3}")
    impls = {}
    for (cn, name), src in PLANS.items():
        bl = Blocks(case(cn, "full"), m, tab)
        cs, mesh, prog = fused_program(cn, "2x4", src, m, tab, bl)
        u, f = records(cs, mesh, name, name, prog, m, tab, bl, f"{'/'.join(map(str, src))} (fa3/reprice.py)")
        write_pair(out, f"{cn}_2x4_{name}", u, f)
        g = cs.g
        plan = f["plan"]
        tasks = plan_from(plan).tasks
        att = []
        for i, t in enumerate(plan["tasks"]):
            if t["kind"] != "compute":
                continue
            op = g.op_by_name(t["op"])
            if op.kind == "attention" and op.spec.get("causal"):
                task = tasks[i]
                att.append(dict(task=i, dev=task.dev, op=task.op, impl=bl.attention_impl(task.op, task.region),
                                seconds=bl.compute(task.op, task.region)))
        impls[f"{cn}_2x4_{name}"] = att
        n_fa3 = sum(a["impl"] == "fa3" for a in att)
        att_ms = sum(a["seconds"] for a in att) * 1e3
        print(f"{cn} {name}: S1 unfused {u['unfused_s1_ms']:.3f} ms, fused {f['fused_s1_ms']:.3f} ms; causal attention "
              f"tasks {len(att)}, priced with FA3 {n_fa3}; attention block seconds summed {att_ms:.3f} ms; "
              f"Blocks.fallback {sum(bl.fallback.values())}", flush=True)
    json.dump(impls, open(os.path.join(out, "attention_impls.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
