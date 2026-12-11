"""M5 H100 batch summary (box/out/BATCH, box_m5.sh): per case our fused plans -- new #1, the M3 #1 under the new table
(FA3 where cheaper), the new expert best, static SPMD -- with S1 (fused), the measured time (CUDA graph, slowest rank,
median of 7 trials with runtime/harness.time_graph's p10 / p90 = fastest / slowest trial), the numeric gate (relative
error of the fused and the unfused record against the same fp32 reference, fused - unfused output difference,
bounded-spin err), and the natives (TorchTitan TP+SP / AsyncTP varlen default, DeepSpeed-Ulysses 1/N / Replicated
default; NCCL as execute.py sets it) with their attention kernel family; ours against the fastest native.
usage: python3 h100_summary.py BATCH_DIR"""
import json
import os
import sys

OURS = (("new #1", "a_searched_1"), ("M3 #1, new table (FA3 arm)", "search_1"),
        ("new expert best", "c_expert_best"), ("static SPMD", "b_static_spmd_default"))


def rows(d, name):
    p = os.path.join(d, name)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def fam(kernels):
    k = " ".join(kernels).lower()
    return "FA3" if "flashattnfwdsm90" in k else "cuDNN" if "cudnn" in k else "?"


def native_name(r):
    if r["baseline"].startswith("torchtitan"):
        return "TorchTitan " + {"tp_sp": "TP+SP", "async_tp": "AsyncTP"}[r["baseline"].split("_", 1)[1]]
    return "DeepSpeed-Ulysses " + {"fsdp": "1/N (FSDP2)", "replicated": "Replicated"}[r["weights"]]


def t(r):
    return f"{r['ms']:.3f} ({r['p10']:.3f}-{r['p90']:.3f})"


def main(d):
    ours = {r["plan"]: r for r in rows(d, "ours.jsonl")}
    out = {}
    for c in ("C4", "C6"):
        print(f"\n### {c}, S=32768, 2x4 (ours) / 8 GPUs (natives), same batch\n")
        print("| arm | S1 fused (ms) | H100 ms median (fastest-slowest) | rel_err fused / unfused | fused - unfused | "
              "spin err fused / unfused |")
        print("|---|---|---|---|---|---|")
        res = []
        for label, key in OURS:
            f, u = ours.get(f"{c}_2x4_{key}_fused.json"), ours.get(f"{c}_2x4_{key}_unfused.json")
            if not f:
                print(f"| {label} | missing |")
                continue
            res.append((label, f["ms"]))
            print(f"| {label} | {f['s1_ms']:.3f} | {t(f)} | {f['rel_err_graph']:.3e} / "
                  f"{u['rel_err_graph'] if u else float('nan'):.3e} | {f.get('rel_diff_vs_pair', float('nan')):.3e} | "
                  f"{f['err']} / {u['err'] if u else '-'} |")
            out[f"{c} {label}"] = dict(fused=f, unfused=u)
        nat = sorted((r for r in rows(d, "natives.jsonl") if r["case"] == c and "timing" in r),
                     key=lambda r: r["timing"]["ms"])
        for r in nat:
            print(f"| {native_name(r)} ({fam(r.get('attention_kernels', []))}) | - | {t(r['timing'])} | "
                  f"{r.get('rel_err_eager', float('nan')):.3e} | - | - |")
            out[f"{c} {native_name(r)}"] = r
        if nat:
            best = nat[0]
            print(f"\nfastest native {c}: {native_name(best)} {best['timing']['ms']:.3f} ms; ours against it: " +
                  "; ".join(f"{lb} {(x - best['timing']['ms']) / best['timing']['ms'] * 100:+.1f}%" for lb, x in res))
    json.dump(out, open(os.path.join(d, "h100_summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
