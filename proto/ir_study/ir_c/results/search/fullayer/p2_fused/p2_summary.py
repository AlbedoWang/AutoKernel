"""P2 summary: per plan of one batch of box_p2.sh pair runs (h100_anchor/execute.py's timing.jsonl: per pair the
unfused row, then the fused row) -- S1 unfused, S1 fused (the plan records), H100 unfused, H100 fused (CUDA graph,
slowest rank: the median of the trials with runtime/harness.time_graph's p10 / p90, which over 7 trials are the
fastest and slowest trial), the fusion realization rate (H100 unfused - H100 fused) / (S1 unfused - S1 fused),
correctness (relative error against the fp32 reference, eager and graph; the bounded-spin err; fused - unfused output
difference), arena per device (the plan's own) and the fused nodes compiled (graph breaks, unique graphs: Dynamo
counters, cumulative per process).
usage: python3 p2_summary.py BATCH_DIR PLANS_DIR [CASE_MESH_NAME ...]   (names as "C4_2x4_ulysses_sp")"""
import glob
import json
import os
import re
import sys


def main(batch, plans, names):
    rows = {}
    for line in open(os.path.join(batch, "timing.jsonl")):
        r = json.loads(line)
        rows[r["plan"]] = r
    if not names:
        names = sorted({os.path.basename(p)[:-len("_fused.json")]
                        for p in glob.glob(os.path.join(plans, "*_fused.json"))})
    bf16 = sorted({m.group(1) for f in glob.glob(os.path.join(batch, "*.log")) for m in
                   re.finditer(r"bf16 reference vs fp32 reference: ([0-9.e+-]+)", open(f).read())})
    out = []
    for n in names:
        rec = {k: json.load(open(os.path.join(plans, f"{n}_{k}.json"))) for k in ("unfused", "fused")}
        r = {k: rows.get(f"{n}_{k}.json") for k in ("unfused", "fused")}
        s1u, s1f = rec["unfused"]["s1"]["makespan"] * 1e3, rec["fused"]["s1"]["makespan"] * 1e3
        x = dict(plan=n, s1_unfused=s1u, s1_fused=s1f)
        for k in ("unfused", "fused"):
            if r[k] is None:
                continue
            x.update({f"h100_{k}": r[k]["ms"], f"p10_{k}": r[k]["p10"], f"p90_{k}": r[k]["p90"],
                      f"err_eager_{k}": r[k].get("rel_err_eager"), f"err_graph_{k}": r[k].get("rel_err_graph"),
                      f"spin_err_{k}": r[k]["err"], f"arena_{k}": r[k].get("arena_plan_GiB"),
                      f"empty_{k}": r[k]["empty"]["ms"] if "empty" in r[k] else None})
        if r["fused"] is not None:
            x["diff_fused_unfused"] = r["fused"].get("rel_diff_vs_pair")
            comp = r["fused"].get("fused_compile_per_rank") or []
            x["fused_nodes_per_rank"] = [c["fused_nodes"] for c in comp]
            x["graph_breaks"] = sum(c["graph_breaks"] for c in comp)
            x["unique_graphs_per_rank"] = [c["unique_graphs"] for c in comp]
            x["warm_s_max"] = max((c["warm_s"] for c in comp), default=None)
            x["fused_launches_rank0"] = r["fused"]["stats_rank0_iteration"].get("fused_launches")
            st = r["fused"]["stats_rank0_iteration"]
            x["fused_output_layout_writes_rank0"] = st.get("fused_output_layout_writes")
        if r["fused"] is not None and r["unfused"] is not None:
            x["realization"] = (x["h100_unfused"] - x["h100_fused"]) / (s1u - s1f)
        out.append(x)
    print(f"bf16 reference vs fp32 reference (batch logs): {bf16}")
    print("\n| plan | S1 unfused | S1 fused | S1 saving | H100 unfused (p10-p90) | H100 fused (p10-p90) | "
          "H100 saving | realization | err graph unfused / fused | spin err | fused - unfused | "
          "arena GiB unfused / fused |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in out:
        if "h100_fused" not in x or "h100_unfused" not in x:
            print(f"| {x['plan']} | {x['s1_unfused']:.3f} | {x['s1_fused']:.3f} | not run |")
            continue
        print(f"| {x['plan']} | {x['s1_unfused']:.3f} | {x['s1_fused']:.3f} | {x['s1_unfused'] - x['s1_fused']:.3f} | "
              f"{x['h100_unfused']:.3f} ({x['p10_unfused']:.3f}-{x['p90_unfused']:.3f}) | "
              f"{x['h100_fused']:.3f} ({x['p10_fused']:.3f}-{x['p90_fused']:.3f}) | "
              f"{x['h100_unfused'] - x['h100_fused']:.3f} | {x['realization']:.2f} | "
              f"{x['err_graph_unfused']:.3e} / {x['err_graph_fused']:.3e} | "
              f"{x['spin_err_unfused']} / {x['spin_err_fused']} | {x['diff_fused_unfused']:.3e} | "
              f"{x['arena_unfused']:.3f} / {x['arena_fused']:.3f} |")
    print("\nfused compile (Dynamo counters): plan | fused nodes per rank | graph breaks | unique graphs per rank | "
          "warm s (max rank) | fused launches / layout write-backs (rank 0 iteration)")
    for x in out:
        if "graph_breaks" in x:
            print(f"  {x['plan']} | {x['fused_nodes_per_rank']} | {x['graph_breaks']} | "
                  f"{x['unique_graphs_per_rank']} | {x['warm_s_max']:.1f} | {x['fused_launches_rank0']} / "
                  f"{x['fused_output_layout_writes_rank0']}")
    print("\nper case and arm, every plan against the case's search_1 (median gap other - #1, its p10-p90 interval "
          "against #1's: overlap or not)")
    for cn in sorted({x["plan"].split("_")[0] for x in out}):
        first = next((x for x in out if x["plan"].startswith(cn + "_") and x["plan"].endswith("search_1")), None)
        if first is None:
            continue
        for arm in ("unfused", "fused"):
            if f"h100_{arm}" not in first:
                continue
            a = (first[f"p10_{arm}"], first[f"p90_{arm}"])
            print(f"  {cn} {arm}: #1 {first[f'h100_{arm}']:.3f} ({a[0]:.3f}-{a[1]:.3f})")
            for x in sorted((x for x in out if x["plan"].startswith(cn + "_") and x is not first
                             and f"h100_{arm}" in x), key=lambda x: x[f"h100_{arm}"]):
                b = (x[f"p10_{arm}"], x[f"p90_{arm}"])
                gap = x[f"h100_{arm}"] - first[f"h100_{arm}"]
                print(f"    {x['plan']}: {x[f'h100_{arm}']:.3f} ({b[0]:.3f}-{b[1]:.3f}); gap {gap:+.3f} ms "
                      f"({gap / first[f'h100_{arm}'] * 100:+.1f}%); intervals "
                      f"{'overlap' if a[0] <= b[1] and b[0] <= a[1] else 'disjoint'}")
    json.dump(out, open(os.path.join(batch, "p2_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
