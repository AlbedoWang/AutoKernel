"""FA3 step 5 summary of the H100 batch (box_h100.sh; outputs in box/out/BATCH): per plan the cuDNN arm (repository
table: cuDNN everywhere) and the FA3 arm (+ FA3 rows: S1's cheaper implementation per attention block) -- S1 of the
fused plan, measured fused time (CUDA graph, slowest rank, median of 7 trials with runtime/harness.time_graph's p10 /
p90 = the fastest / slowest trial), FA3 - cuDNN; the numeric gate per arm (relative error of the fused and the unfused
plan against the same fp32 reference, fused - unfused output difference, bounded-spin err); the natives (TorchTitan
TP+SP / AsyncTP varlen default, DeepSpeed-Ulysses 1/N / Replicated default; NCCL as execute.py sets it) with their
attention kernel family; and per case our fused plans against the fastest native.
usage: python3 fa3_summary.py BATCH_DIR"""
import json
import os
import sys

PLANS = ("search_1", "tpsp_sp", "tpsp_tpsp", "ulysses_sp", "cm_asynctp", "static_spmd_default")


def rows(d, name):
    p = os.path.join(d, name)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def fam(kernels):
    k = " ".join(kernels).lower()
    return "FA3" if "flashattnfwdsm90" in k else "cuDNN" if "cudnn" in k else "flex" if "flex" in k else "?"


def native_name(r):
    if r["baseline"].startswith("torchtitan"):
        return "TorchTitan " + {"tp_sp": "TP+SP", "async_tp": "AsyncTP"}[r["baseline"].split("_", 1)[1]]
    return "DeepSpeed-Ulysses " + {"fsdp": "1/N (FSDP2)", "replicated": "Replicated"}[r["weights"]]


def t(r):
    return f"{r['ms']:.3f} ({r['p10']:.3f}-{r['p90']:.3f})"


def main(d):
    arms = {a: {r["plan"]: r for r in rows(d, f"{a}.jsonl")} for a in ("cudnn", "fa3")}
    out = dict(plans={}, natives=[])
    for c in ("C4", "C6"):
        print(f"\n### {c}, S=32768, 2x4: our fused plans, cuDNN arm vs FA3 arm (same batch, same 8 GPUs)\n")
        print("| plan | S1 fused cuDNN / FA3 (ms) | H100 cuDNN arm | H100 FA3 arm | FA3 - cuDNN (ms, %) | "
              "rel_err fused cuDNN / FA3 | rel_err unfused cuDNN / FA3 | fused - unfused cuDNN / FA3 | spin err |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k in PLANS:
            n = f"{c}_2x4_{k}"
            f = {a: arms[a].get(f"{n}_fused.json") for a in arms}
            u = {a: arms[a].get(f"{n}_unfused.json") for a in arms}
            if not all(f.values()):
                print(f"| {k} | missing: {[a for a, r in f.items() if not r]} |")
                continue
            dlt = f["fa3"]["ms"] - f["cudnn"]["ms"]
            print(f"| {k} | {f['cudnn']['s1_ms']:.3f} / {f['fa3']['s1_ms']:.3f} | {t(f['cudnn'])} | {t(f['fa3'])} | "
                  f"{dlt:+.3f} ({dlt / f['cudnn']['ms'] * 100:+.1f}%) | {f['cudnn']['rel_err_graph']:.3e} / "
                  f"{f['fa3']['rel_err_graph']:.3e} | {u['cudnn']['rel_err_graph']:.3e} / "
                  f"{u['fa3']['rel_err_graph']:.3e} | {f['cudnn'].get('rel_diff_vs_pair', float('nan')):.3e} / "
                  f"{f['fa3'].get('rel_diff_vs_pair', float('nan')):.3e} | "
                  f"{any(r['err'] for r in (*f.values(), *u.values()))} |")
            out["plans"][n] = dict(cudnn=f["cudnn"], fa3=f["fa3"], unfused_cudnn=u["cudnn"], unfused_fa3=u["fa3"])
        nat = [r for r in rows(d, "natives.jsonl") if r["case"] == c and "timing" in r]
        print(f"\nnatives ({c}): name | attention kernels | ms median (fastest-slowest trial) | rel_err vs fp32 ref")
        for r in sorted(nat, key=lambda r: r["timing"]["ms"]):
            print(f"  {native_name(r)} | {fam(r.get('attention_kernels', []))} | {t(r['timing'])} | "
                  f"{r.get('rel_err_eager', float('nan')):.3e}")
            out["natives"].append(r)
        if nat:
            best = min(nat, key=lambda r: r["timing"]["ms"])
            print(f"\nfastest native {c}: {native_name(best)} {best['timing']['ms']:.3f} ms; our fused plans "
                  "against it:")
            for k in PLANS:
                r = out["plans"].get(f"{c}_2x4_{k}")
                if r:
                    for a in ("cudnn", "fa3"):
                        x = r[a]["ms"]
                        rel = (x - best["timing"]["ms"]) / best["timing"]["ms"] * 100
                        print(f"  {k} {a} arm {x:.3f} ms: {rel:+.1f}%")
    json.dump(out, open(os.path.join(d, "fa3_summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1])
