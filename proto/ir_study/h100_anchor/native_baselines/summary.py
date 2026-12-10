"""P3 summary from OUT/ulysses.jsonl and OUT/titan.jsonl (ulysses.py, titan.py) and the export logs: the gate table
(rel_error vs our fp32 reference against the band C4 <= 2.5e-2, C6 <= 1.0e-2), the attention kernels that ran, the
collective / symmetric-memory ops seen, the outer-CUDA-graph outcome, and one field table per case and baseline.
usage: python summary.py OUT"""
import json
import os
import sys

BAND = {"C4": 2.5e-2, "C6": 1.0e-2}


def rows(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def comm(r):
    ops = r.get("comm_ops", [])
    keys = (("symm_mem", "symm_mem"), ("FSDP::all_gather", "FSDP all-gather"), ("all_to_all", "all-to-all"),
            ("reduce_scatter", "reduce-scatter"), ("_allgather", "all-gather"))
    return ", ".join(lbl for k, lbl in keys if any(k in o for o in ops)) or "-"


def main(out):
    rs = rows(os.path.join(out, "ulysses.jsonl")) + rows(os.path.join(out, "titan.jsonl"))
    print("| baseline | case | S | weights / attn | backend | rel_err | band | pass | attention kernel | collectives | "
          "outer CUDA graph | replay rel_err |\n|" + "---|" * 12)
    for r in sorted(rs, key=lambda r: (r["case"], r["baseline"], r["seq"], r.get("weights", ""), r.get("backend",
                                                                                                    r.get("attn")))):
        band = BAND[r["case"]]
        e = r["rel_err_eager"]
        kern = "; ".join(k[:60] for k in r["attention_kernels"]) or "-"
        print(f"| {r['baseline']} | {r['case']} | {r['seq']} | {r.get('weights', 'TP 1/8')} | "
              f"{r.get('backend', r.get('attn'))} | {e:.3e} | {band:g} | {e <= band} | {kern} | {comm(r)} | "
              f"{r['cuda_graph']}" + (f" ({r['cuda_graph_error'][:80]})" if r["cuda_graph"] != "captured" else "")
              + f" | {r.get('rel_err_graph', float('nan')):.3e} |")
    seen = set()
    for r in rs:
        key = (r["baseline"].split("_")[0], r["case"])
        if key in seen:
            continue
        seen.add(key)
        print(f"\nfield table, {key[0]} {key[1]} (S = {r['seq']}): field | traced HF config | module")
        for f, a, b in r["field_table"]:
            print(f"  {f} | {a} | {b}")


if __name__ == "__main__":
    main(sys.argv[1])
