"""M4 final batch summary: per plan of one H100 batch (h100_anchor/execute.py's timing.jsonl, one row per plan; the plan
JSONs run_twostage.py wrote) -- the fused S1 (the search's objective), the unfused plan's S1 (what execute.py runs),
the measured time (CUDA graph, slowest rank, median with p10 / p90 over the trials), measured / unfused S1, the
relative error against the fp32 reference (eager and graph) next to the bf16 reference's own error (the batch log),
the ranking by measured time against the ranking by unfused and fused S1, and the move groups S1 realizes with NCCL
over fewer devices than the mesh (subgroup collectives) with their kind.
usage: python3 m4_summary.py BATCH_DIR PLAN.json ...  (BATCH_DIR: run_m4.sh's out/BATCH with timing.jsonl and logs)"""
import glob
import json
import os
import re
import sys


def main(batch, paths):
    rows = {json.loads(line)["plan"]: json.loads(line) for line in open(os.path.join(batch, "timing.jsonl"))}
    bf16 = sorted({m.group(1) for f in glob.glob(os.path.join(batch, "*.log")) for m in
                   re.finditer(r"bf16 reference vs fp32 reference: ([0-9.e+-]+)", open(f).read())})
    out = []
    for p in paths:
        d = json.load(open(p))
        r = rows.get(os.path.basename(p))
        world = len(set(dev for gr in d["s1"]["groups"] for dev in gr["members"]))
        sub = sorted({(gr["chosen"], tuple(gr["members"])) for gr in d["s1"]["groups"]
                      if gr["chosen"].startswith("nccl:") and len(gr["members"]) < world})
        out.append(dict(plan=os.path.basename(p), label=d["label"], name=d["name"], fused=d.get("fused_s1_ms"),
                        unfused=d["s1"]["makespan"] * 1e3, measured=r and r["ms"], p10=r and r["p10"],
                        p90=r and r["p90"], err_eager=r and r.get("rel_err_eager"),
                        err_graph=r and r.get("rel_err_graph"), err=r and r.get("err"), subgroup_nccl=sub))
    ran = [x for x in out if x["measured"] is not None]
    for key in ("measured", "unfused", "fused"):
        for i, x in enumerate(sorted((x for x in ran if x[key] is not None), key=lambda x: x[key]), 1):
            x[f"rank_{key}"] = i
    print(f"batch {batch}; bf16 reference vs fp32 reference (per run): {bf16}\n")
    print("| plan | fused S1 ms | unfused S1 ms | measured ms (p10 / p90) | measured / unfused S1 | rel err eager / "
          "graph | rank measured / unfused / fused | subgroup NCCL groups |\n|" + "---|" * 8)
    for x in out:
        if x["measured"] is None:
            print(f"| {x['label']} {x['name']} | {x['fused']} | {x['unfused']:.3f} | not run | | | | |")
            continue
        fused = f"{x['fused']:.3f}" if x["fused"] is not None else "-"
        print(f"| {x['label']} {x['name']} | {fused} | {x['unfused']:.3f} | {x['measured']:.3f} "
              f"({x['p10']:.3f} / {x['p90']:.3f}) | {x['measured'] / x['unfused']:.3f} | {x['err_eager']:.3e} / "
              f"{x['err_graph']:.3e} | {x['rank_measured']} / {x['rank_unfused']} / {x.get('rank_fused', '-')} | "
              f"{x['subgroup_nccl'] or 'none'} |")
    same = [x["rank_measured"] == x["rank_unfused"] for x in ran]
    reducing = any(k in ("nccl:reduce-scatter", "nccl:all-reduce") for x in out for k, _ in x["subgroup_nccl"])
    print(f"\nmeasured ranking equals the unfused S1 ranking: {all(same)}; a subgroup reduce-scatter / all-reduce in "
          f"some plan: {reducing}")
    json.dump(out, open(os.path.join(batch, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
