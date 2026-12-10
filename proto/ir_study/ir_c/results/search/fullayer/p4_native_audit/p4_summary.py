"""P4 summary from box/out (box_p4.sh): the timing tables per case (execute.py fused plans vs the native baselines), the
same-strategy runtime tax (execute - native) / native, the four-bucket tables of the nsys pairs, the S=1024 TorchTitan
varlen gates; written as the tables of AUDIT_native_vs_execute.md (stdout).
usage: python3 p4_summary.py box/out"""
import json
import os
import sys

BUCKETS = (("attention", "attention kernels"), ("gemm_relayout", "GEMM + relayout"),
           ("elementwise", "elementwise / fused MacroOp"), ("comm_sync", "communication (CE / NCCL / symm_mem) + sync"),
           ("idle", "idle (no GPU work)"), ("unclassified", "unclassified"))
OURS = (("search_1", "Search #1"), ("ulysses_sp", "ulysses|sp"), ("tpsp_sp", "tpsp|sp"),
        ("static_spmd_default", "static SPMD"))


def rows(d, name):
    p = os.path.join(d, name)
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def native_key(r):
    if r["baseline"].startswith("torchtitan"):
        return ("TorchTitan " + {"tp_sp": "TP+SP", "async_tp": "AsyncTP"}[r["baseline"].split("_", 1)[1]],
                {"varlen_cudnn": "matched cuDNN (varlen)", "varlen_default": "native default (varlen)"}[r["attn"]])
    return ("DeepSpeed-Ulysses " + {"fsdp": "1/N (FSDP2)", "replicated": "Replicated"}[r["weights"]],
            {"cudnn": "matched cuDNN", "default": "native default (SDPA)"}[r["backend"]])


def fam(kernels):
    k = " ".join(kernels).lower()
    return "FA3" if "flashattnfwdsm90" in k else "cuDNN" if "cudnn" in k else "flex" if "flex" in k else "?"


def ms(t):
    return f"{t['ms']:.3f} ({t['p10']:.3f}-{t['p90']:.3f})"


def main(d):
    ours = {(r["plan"].split("_2x4_")[0], r["name"]): r for r in rows(d, "ours.jsonl")}
    ex = {(r["case"], native_key(r)): r for r in rows(d, "time_execnccl.jsonl")}
    df = {(r["case"], native_key(r)): r for r in rows(d, "time_defaultnccl.jsonl")}
    pairs = {}
    for case in ("C4", "C6"):
        print(f"\n### Table {'A' if case == 'C4' else 'B'}: {case}, S=32768, B=1, bf16, 8xH100 (mesh 2x4 for ours)\n")
        print("| arm | backend (attention kernel) | ms median (min-max of 7 trials) | ms, NCCL defaults | rel_err vs fp32 ref "
              "| weights resident / rank | timed as |\n|---|---|---|---|---|---|---|")
        for key, lbl in OURS:
            r = ours.get((case, key))
            if r:
                print(f"| execute.py fused {lbl} | cuDNN (execute.py leaf) | {ms(r)} | - | {r['rel_err_graph']:.2e} "
                      f"| 1/8 (weight starts) | CUDA graph |")
        for (c, (arm, be)), r in sorted(ex.items()):
            if c != case:
                continue
            t, t2 = r.get("timing"), df.get((c, (arm, be)), {}).get("timing")
            print(f"| {arm} | {be} ({fam(r.get('attention_kernels', []))}) | {ms(t) if t else 'failed'} | "
                  f"{ms(t2) if t2 else '-'} | {r['rel_err_graph']:.2e} | {r['resident_params_per_rank']:,} params "
                  f"| {t['method'] if t else '-'} |")
        if case == "C6":
            print("| TorchTitan TP+SP / AsyncTP | matched cuDNN (varlen) | n/a: torch varlen cuDNN forward takes "
                  "(q, v) head dims > 128 on SM100 only (torch/nn/attention/varlen.py:91-105); (192, 128) here | - | - "
                  "| - | - |")
        tax = []
        for k, arm in (("ulysses_sp", ("DeepSpeed-Ulysses 1/N (FSDP2)", "matched cuDNN")),
                       ("tpsp_sp", ("TorchTitan TP+SP", "matched cuDNN (varlen)" if case == "C4" else
                                    "native default (varlen)"))):
            o, n = ours.get((case, k)), ex.get((case, arm))
            if o and n and n.get("timing"):
                tax.append((k, arm, o["ms"], n["timing"]["ms"]))
        print("\npure runtime tax per same-strategy pair, (execute - native) / native, NCCL as execute.py sets it:")
        for k, (arm, be), a, b in tax:
            print(f"- execute.py fused {dict(OURS)[k]} {a:.3f} ms vs {arm}, {be} {b:.3f} ms: {(a - b) / b:+.1%}")
        fastest = min((r for (c, _), r in ex.items() if c == case and r.get("timing")), key=lambda r: r["timing"]["ms"])
        s1 = ours.get((case, "search_1"))
        if s1:
            arm, be = native_key(fastest)
            f_ms = fastest["timing"]["ms"]
            print(f"- (cross-strategy, not a tax) Search #1 {s1['ms']:.3f} ms vs the fastest native, {arm}, {be} "
                  f"{f_ms:.3f} ms: {(s1['ms'] - f_ms) / f_ms:+.1%}")
        pairs[case] = fastest
    print("\n### Four-bucket breakdowns (nsys --cuda-graph-trace=node, graph replays, critical rank = the rank with "
          "the longest median iteration, ms per iteration)")
    fastest_txt = open(os.path.join(d, "fastest.txt")).read() if os.path.exists(os.path.join(d, "fastest.txt")) else ""
    for case in ("C4", "C6"):
        line = next((x for x in fastest_txt.splitlines() if x.startswith(f"fastest native {case}:")), "")
        w = line.split(":", 1)[1].split() if line else []
        nat = {"ulysses_sp": f"ulysses_{case}_fsdp_cudnn",
               "tpsp_sp": f"titan_{case}_tp_sp_{'varlen_cudnn' if case == 'C4' else 'varlen_default'}",
               "search_1": (f"titan_{case}_{w[1]}_{w[2]}" if w[0] == "titan" else f"ulysses_{case}_{w[1]}_{w[2]}")
               if w else None}
        cols = []
        for k in ("ulysses_sp", "tpsp_sp", "search_1"):
            A, B = (json.load(open(os.path.join(d, f"buckets_{x}.json"))) for x in (f"ours_{case}_{k}", nat[k]))
            cols.append((k, nat[k], *(X["devices"][str(X["critical_device"])]["median"] for X in (A, B)),
                         A["critical_device"], B["critical_device"]))
        print(f"\n{case}: (1) ulysses|sp vs {cols[0][1]}; (2) tpsp|sp vs {cols[1][1]}; (3) Search #1 vs {cols[2][1]} "
              f"(the case's fastest native); critical ranks " + ", ".join(f"{c[4]} / {c[5]}" for c in cols) + "\n")
        print("| bucket | (1) ours | native | diff | (2) ours | native | diff | (3) ours | native | diff |\n|"
              + "---|" * 10)
        for key, name in BUCKETS + (("wall", "iteration wall"),):
            print(f"| {name} | " + " | ".join(f"{c[2][key]:.3f} | {c[3][key]:.3f} | {c[2][key] - c[3][key]:+.3f}"
                                              for c in cols) + " |")
    g = rows(d, "gate1024.jsonl")
    if g:
        print("\n### TorchTitan varlen gates at S=1024 (band C4 2.5e-2, C6 1.0e-2)\n")
        for r in g:
            print(f"- {r['baseline']} {r['case']} {r['attn']}: rel_err {r['rel_err_eager']:.3e}, graph "
                  f"{r['cuda_graph']} ({fam(r['attention_kernels'])})")


if __name__ == "__main__":
    main(sys.argv[1])
