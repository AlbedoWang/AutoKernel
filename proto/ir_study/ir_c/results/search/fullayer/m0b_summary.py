"""M0b summary, per case x mesh, from DIR (fullayer/m0b_baseline: 2_baseline/b_baseline_T.json, 3_fence/fence_T.json,
4_gemm/gemm_T.json) and M0's own-placement probe (OWN_DIR/gemm_own_CASE_2x4.json, m0_gate/2_probe):
  the ranking by the strict expert baseline (the top 5: the faster of fenced / fence-free, the rest: fenced), with
  S1 at the expert's own placement (fused, own weights) and its rank there, at the aligned init and final, passes,
  S1 evaluations, the init's weights at 0 gather bytes, the final placement; the S1 breakdown of the top 5;
  checks: own S1 against M0's probe (2x4), final <= init, the last pass changed nothing (trace), Blocks.fallback
  (baseline, fence, GEMM runs), the GEMM status at the final placements, the fence-free small-instance checks.
usage: python -P m0b_summary.py DIR OWN_DIR"""
import json
import os
import sys
from collections import Counter

CASES = [("C4", "2x4"), ("C4", "8"), ("C6", "2x4"), ("C6", "8")]


def short(w):
    return w.replace("layer_self_attn_", "").replace("layer_mlp_", "").replace("layer_", "")


def main(d, own_dir):
    for cs, ms in CASES:
        t = f"{cs}_{ms}"
        b = json.load(open(os.path.join(d, "2_baseline", f"b_baseline_{t}.json")))
        f = json.load(open(os.path.join(d, "3_fence", f"fence_{t}.json")))
        gm = json.load(open(os.path.join(d, "4_gemm", f"gemm_{t}.json")))
        fence = {(r["program"], json.dumps(r["knobs"], sort_keys=True)): r for r in f["rows"]}
        ok = [p for p in b["programs"] if "best" in p]
        rows = []
        for p in ok:
            key = (p["program"], json.dumps(p["knobs"], sort_keys=True))
            fr = fence.get(key)
            strict, flag, bd = p["best"]["makespan"], "yes", p["best"]["breakdown"]
            if fr is not None and fr["strict_fence"] == "no":
                strict, flag, bd = fr["strict_s1"], "no", fr["best"]["breakdown"]
            zero = sum(1 for w in p["order"] if p["init"]["gather_bytes"][w] == 0)
            rows.append(dict(name=f"{p['program']} {p['knobs'] or ''}".strip(), m0key=f"{p['program']} {p['knobs']}",
                             own=p["own"]["makespan"],
                             init=p["init"]["makespan"], final=p["best"]["makespan"], strict=strict, flag=flag,
                             checked=fr is not None, free=fr["fence_free_s1"] if fr else None, bd=bd,
                             passes=p["passes"], evals=p["evaluations"], zero=zero, nw=len(p["order"]),
                             place=", ".join(f"{short(w)}:{'/'.join(a)}" for w, a in p["best"]["params"]),
                             nonzero={short(w): p["init"]["gather_bytes"][w] for w in p["order"]
                                      if p["init"]["gather_bytes"][w]}, trace=p["trace"]))
        own_rank = {r["name"]: i for i, r in enumerate(sorted(rows, key=lambda r: r["own"]), 1)}
        rows.sort(key=lambda r: r["strict"])
        print(f"\n### {cs} {ms}: {len(rows)} experts; weight_start: {b['weight_start']}\n")
        print("| rank | expert | own S1 (rank) | aligned init S1 | final S1 (fenced) | fence-free S1 | strict S1 | "
              "fence | passes | S1 evals | init weights at 0 gather bytes | final placement |\n|" + "---|" * 12)
        for i, r in enumerate(rows, 1):
            free = f"{r['free'] * 1e3:.3f}" if r["checked"] else "-"
            print(f"| {i} | {r['name']} | {r['own'] * 1e3:.3f} ({own_rank[r['name']]}) | {r['init'] * 1e3:.3f} | "
                  f"{r['final'] * 1e3:.3f} | {free} | {r['strict'] * 1e3:.3f} | {r['flag'] if r['checked'] else '-'}"
                  f" | {r['passes']} | {r['evals']} | {r['zero']} / {r['nw']} | {r['place']} |")
        print("\ntop 5 S1 breakdown (ms, the strict variant):\n\n| rank | expert | fence | S1 | compute | merge | "
              "NCCL | CE | wait comm | wait devices | launches |\n|" + "---|" * 11)
        for i, r in enumerate(rows[:5], 1):
            x = r["bd"]
            print(f"| {i} | {r['name']} | {r['flag']} | {r['strict'] * 1e3:.3f} | " + " | ".join(
                f"{x[k] * 1e3:.3f}" for k in ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices"))
                  + f" | {x['kernels']} |")
        for name in ("tpsp|sp", "ulysses|sp", "cm_asynctp", "tpsp|tpsp", "ulysses|tpsp"):
            r = next((r for r in rows if r["name"] == name), None)
            if r:
                print(f"{name}: own rank {own_rank[name]} ({r['own'] * 1e3:.3f} ms) -> strict rank "
                      f"{rows.index(r) + 1} ({r['strict'] * 1e3:.3f} ms); init weights at 0 gather bytes {r['zero']} "
                      f"/ {r['nw']}, nonzero {r['nonzero']}")
        # checks
        if ms == "2x4":
            own = json.load(open(os.path.join(own_dir, f"gemm_own_{cs}_2x4.json")))["experts"]
            diffs = [abs(r["own"] * 1e3 - own[r["m0key"]]["s1_ms"]) for r in rows if r["m0key"] in own]
            print(f"check: own S1 vs M0 probe: {len(diffs)} experts matched of {len(rows)} / {len(own)}, max |diff| "
                  f"{max(diffs):.2e} ms")
        still = all(s["before"] == s["after"] for r in rows for s in r["trace"] if s["pass_"] == r["passes"])
        print(f"check: final <= init for all: {all(r['final'] <= r['init'] for r in rows)}; final < init for "
              f"{sum(r['final'] < r['init'] for r in rows)}; last pass changed nothing for all: {still}; passes "
              f"{dict(Counter(r['passes'] for r in rows))}; evaluations min / max {min(r['evals'] for r in rows)} / "
              f"{max(r['evals'] for r in rows)}")
        print(f"check: Blocks.fallback: baseline {b['roofline_pieces']}, fence {f['roofline_pieces']}, GEMM probe "
              f"{sum(x['roofline_pieces'] for x in gm['experts'].values())}; GEMM status at the final placements "
              f"{dict(Counter(g['status'] for x in gm['experts'].values() for g in x['gemm_blocks']))} over "
              f"{len(gm['experts'])} experts; fence-free small checks "
              f"{[(r['program'], r['small_check']['ok']) for r in f['rows']]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
