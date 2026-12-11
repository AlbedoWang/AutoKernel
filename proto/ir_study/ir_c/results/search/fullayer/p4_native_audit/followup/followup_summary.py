"""P4 follow-up summary from box/out (box_followup.sh): per case the timing table (ours: every fused plan; natives), the
strictly matched pairs' tax (execute - native) / native, the closed four-bucket tables of the nsys pairs (new traces in
box/out, the P4 traces re-split in resplit_p4), the clock record of the C6 runs (nvidia-smi every 100 ms, per run
window from marks.txt), and the D / F micro calls.
usage: python3 followup_summary.py box/out resplit_p4 box/micro_v2/micro.json   (the micro calls of the rerun with the
       native operands at 16 heads; the batch's own micro.json had them at 1 head)"""
import csv
import datetime
import json
import os
import statistics
import sys

KEYS = (("attention", "attention"), ("gemm_relayout", "GEMM + relayout"), ("elementwise", "elementwise / fused"),
        ("unclassified", "unclassified"), ("comm_sync", "comm (CE / NCCL / symm_mem) + sync kernels"),
        ("idle", "idle (no GPU work; our flag waits)"), ("comm_sync_idle", "comm + sync + idle (merged)"),
        ("wall", "iteration wall"))
OURS = ("tpsp_tpsp", "tpsp_sp", "ulysses_sp", "ulysses_sp_replicated", "search_1")
REASONS = {0x1: "idle", 0x2: "app clocks", 0x4: "SW power cap", 0x8: "HW slowdown", 0x10: "sync boost",
           0x20: "SW thermal", 0x40: "HW thermal", 0x80: "HW power brake", 0x100: "display clock"}


def rows(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def native_name(r):
    if r["baseline"].startswith("torchtitan"):
        return f"TorchTitan {'TP+SP' if 'tp_sp' in r['baseline'] else 'AsyncTP'} {r['attn']}"
    return f"DeepSpeed-Ulysses {'1/N (FSDP2)' if r['weights'] == 'fsdp' else 'Replicated'} {r['backend']}"


def fam(r):
    k = " ".join(r.get("attention_kernels", [])).lower()
    return "FA3" if "flashattnfwdsm90" in k else "cuDNN" if "cudnn" in k else "?"


def bucket_table(title, pairs, d):
    """pairs: [(label, buckets json path, label, buckets json path)]"""
    print(f"\n{title}\n\n| bucket | " + " | ".join(f"{a} | {b} | diff" for a, _, b, _ in pairs) + " |\n|"
          + "---|" * (1 + 3 * len(pairs)))
    ms = []
    for a, pa, b, pb in pairs:
        A, B = (json.load(open(os.path.join(d, p))) for p in (pa, pb))
        ms.append(tuple(X["devices"][str(X["critical_device"])]["median"] for X in (A, B)))
    for k, name in KEYS:
        print(f"| {name} | " + " | ".join(f"{x[k]:.3f} | {y[k]:.3f} | {x[k] - y[k]:+.3f}" for x, y in ms) + " |")


def clocks(d):
    path = os.path.join(d, "clocks_C6.csv")
    if not os.path.exists(path):
        return
    marks, open_ = [], {}
    for line in open(os.path.join(d, "marks.txt")):
        t, what, name = line.split()
        if what == "start":
            open_[name] = float(t)
        else:
            marks.append((name, open_.pop(name), float(t)))
    samples = []
    with open(path) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if len(row) < 7:
                continue
            ts = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=datetime.timezone.utc).timestamp()
            samples.append((ts, int(row[1]), float(row[2].split()[0]), float(row[4].split()[0]),
                            float(row[5]), int(row[6].strip(), 16)))
    print("\n### Clocks during the C6 runs (nvidia-smi every 100 ms; samples with power > 300 W = under load)\n")
    print("| run | samples (loaded) | SM MHz min / median / max (loaded) | power W max | temp C max | event reasons "
          "seen while loaded (share of loaded samples) |\n|---|---|---|---|---|---|")
    for name, t0, t1 in marks:
        if "_C6_" not in name:
            continue
        s = [x for x in samples if t0 <= x[0] <= t1]
        ld = [x for x in s if x[3] > 300]
        if not ld:
            continue
        sm = sorted(x[2] for x in ld)
        reasons = {}
        for x in ld:
            for bit, lbl in REASONS.items():
                if x[5] & bit:
                    reasons[lbl] = reasons.get(lbl, 0) + 1
        print(f"| {name} | {len(s)} ({len(ld)}) | {sm[0]:.0f} / {statistics.median(sm):.0f} / {sm[-1]:.0f} | "
              f"{max(x[3] for x in ld):.0f} | {max(x[4] for x in ld):.0f} | "
              + (", ".join(f"{k} {v / len(ld):.0%}" for k, v in sorted(reasons.items())) or "none") + " |")


def main(d, old, m):
    ours = {(r["plan"].split("_2x4_")[0], r["name"]): r for r in rows(os.path.join(d, "ours.jsonl"))}
    nat = {(r["case"], native_name(r)): r for r in rows(os.path.join(d, "natives.jsonl"))}
    for case in ("C4", "C6"):
        print(f"\n### {case}, S=32768: timing (CUDA graph, 7 trials x 20 replays, each trial the slowest of 8 ranks; "
              "median, min-max of the trials, ms)\n")
        print("| arm | ms | trials min-max | rel_err | attention | weights / rank |\n|---|---|---|---|---|---|")
        for k in OURS:
            r = ours.get((case, k))
            if r:
                print(f"| ours fused {k} | {r['ms']:.3f} | {r['p10']:.3f}-{r['p90']:.3f} | {r['rel_err_graph']:.2e} | "
                      f"cuDNN | {'where read (replicated)' if k == 'ulysses_sp_replicated' else '1/8 starts'} |")
        for (c, n), r in sorted(nat.items()):
            if c == case and r.get("timing"):
                t = r["timing"]
                print(f"| {n} | {t['ms']:.3f} | {t['p10']:.3f}-{t['p90']:.3f} | {r['rel_err_graph']:.2e} | {fam(r)} | "
                      f"{r['resident_params_per_rank']:,} params |")
        print("\nstrictly matched pairs, (execute - native) / native:")
        for k, n in (("tpsp_tpsp", f"TorchTitan TP+SP {'varlen_cudnn' if case == 'C4' else 'varlen_default'}"),
                     ("ulysses_sp_replicated", "DeepSpeed-Ulysses Replicated cudnn")):
            o, r = ours.get((case, k)), nat.get((case, n))
            if o and r and r.get("timing"):
                b = r["timing"]["ms"]
                print(f"- {k} {o['ms']:.3f} vs {n} ({fam(r)}) {b:.3f}: {(o['ms'] - b) / b:+.1%}")
        print("labelled comparisons (not a tax):")
        for k, n, why in (("ulysses_sp", "DeepSpeed-Ulysses 1/N (FSDP2) cudnn",
                           "L=1, FSDP2 without cross-layer prefetch -- upper bound on the native's cost"),
                          ("tpsp_sp", f"TorchTitan TP+SP {'varlen_cudnn' if case == 'C4' else 'varlen_default'}",
                           "mixed strategy vs TP+SP (not a tax)")):
            o, r = ours.get((case, k)), nat.get((case, n))
            if o and r and r.get("timing"):
                b = r["timing"]["ms"]
                print(f"- {k} {o['ms']:.3f} vs {n} {b:.3f}: {(o['ms'] - b) / b:+.1%} ({why})")
    for case in ("C4", "C6"):
        a = "varlen_cudnn" if case == "C4" else "varlen_default"
        bucket_table(f"### {case}: closed buckets (nsys, the critical rank's median-wall iteration, ms) -- strictly "
                     "matched pairs",
                     [("tpsp|tpsp", f"buckets_ours_{case}_tpsp_tpsp.json", f"TT TP+SP {a}",
                       f"buckets_titan_{case}_tp_sp_{a}.json"),
                      ("ulysses|sp repl.", f"buckets_ours_{case}_ulysses_sp_replicated.json", "DS-U Replicated",
                       f"buckets_ulysses_{case}_replicated_cudnn.json")], d)
    for case in ("C4", "C6"):
        a = "varlen_cudnn" if case == "C4" else "varlen_default"
        fastest = "ulysses_C4_replicated_cudnn" if case == "C4" else "titan_C6_async_tp_varlen_default"
        bucket_table(f"### {case}: the P4 pairs re-split (closed; P4 traces)",
                     [("ulysses|sp", f"buckets_ours_{case}_ulysses_sp.json", "DS-U 1/N",
                       f"buckets_ulysses_{case}_fsdp_cudnn.json"),
                      ("tpsp|sp", f"buckets_ours_{case}_tpsp_sp.json", "TT TP+SP",
                       f"buckets_titan_{case}_tp_sp_{a}.json"),
                      ("Search #1", f"buckets_ours_{case}_search_1.json", fastest, f"buckets_{fastest}.json")], old)
    clocks(d)
    if os.path.exists(m):
        rec = json.load(open(m))
        print("\n### Micro calls (one GPU, CUDA events around single calls, median of 10, ms; per-call samples in "
              "the JSON)\n")
        for part in ("D", "F"):
            for k, v in rec[part].items():
                print(f"- {part} {k}: {v['ms']:.3f} ({v['min']:.3f}-{v['max']:.3f})")
        print("ours layout: " + "; ".join(f"{x['tensor']} storage {x['leaf_axes']} {x['storage_shape']} -> view "
                                          f"{x['view_shape']} stride {x['view_stride']}" for x in rec["ours_layout"]))
        print("native layout: " + "; ".join(f"view {x['view_shape']} stride {x['view_stride']}"
                                            for x in rec["native_layout"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
