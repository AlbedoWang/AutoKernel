"""FINAL M3 summary from DIR/<CASE>_<MESH>/twostage_<CASE>_<MESH>_full.json (results/search/twostage/run_twostage.py):
per config the contract rows (search #1 without expert warm starts, static SPMD default / free G', the M0c expert best,
the best 2-D expert) with S1 and its breakdown, the unfused S1 of the plan records (#1, static default, expert best,
2-D expert), evaluations, the per-round trajectory, T4 of #1, Blocks.fallback, the expert-coincidence lines, the
wall seconds per stage, and the M3 acceptance: #1 <= 1.005 x the expert best AND #1 < every static SPMD row.
usage: python -P m3f_summary.py DIR"""
import json
import os
import sys

RUNS = [("C4", "2x4"), ("C4", "8"), ("C6", "2x4"), ("C6", "8")]
PARTS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")


def main(d):
    table = []
    for cs, ms in RUNS:
        path = os.path.join(d, f"{cs}_{ms}", f"twostage_{cs}_{ms}_full.json")
        if not os.path.exists(path):
            print(f"\n### {cs} {ms}: no output")
            continue
        r = json.load(open(path))
        rows = r["rows"]
        top = rows[0]
        static = [x for x in rows if x["label"].startswith("static SPMD")]
        best = next(x for x in rows if x["label"].startswith("expert best"))
        two = next((x for x in rows if x["label"].startswith("2-D expert")), None)
        ok_expert = top["s1_ms"] <= 1.005 * best["s1_ms"]
        ok_static = all(top["s1_ms"] < x["s1_ms"] for x in static)
        print(f"\n### {cs} {ms}: seeds {r['seeds_source']}; Stage 1 {r['stage1'].get('skeletons')} skeletons; "
              f"budget {r['budget_seconds']} s, {r['procs']} processes, seed {r['seed']}\n")
        print("| row | S1 ms | vs expert best | " + " | ".join(PARTS) + " | signature |\n|" + "---|" * 10)
        for x in rows:
            print(f"| {x['label']} | {x['s1_ms']:.3f} | {x['s1_ms'] / best['s1_ms'] - 1:+.2%} | "
                  + " | ".join(f"{x[k]:.3f}" for k in PARTS) + f" | {x['signature']} |")
        print("\nunfused (the M4 plan records: kernels back to own): "
              + "; ".join(f"{p['label']} {p['name']} fused {p['fused_s1_ms']:.3f} / unfused {p['unfused_s1_ms']:.3f} ms"
                          for p in r["plans"]))
        tr = r["trace"]
        print(f"evaluations {r['evaluations']}; rounds {len(tr['rounds'])}, stop {tr['final'].get('stop')}; "
              f"trajectory (round: best ms) " + ", ".join(f"{x['round']}: {x['best_s1_ms']:.3f}" for x in tr["rounds"]))
        print(f"T4 of #1: {tr.get('t4')}; Blocks.fallback (SpatialSpace) {r['spatial']['fallback']}")
        print(f"expert coincidence: {r['expert_coincidence']}")
        print(f"wall seconds: {({k: round(v, 1) for k, v in r['wall_s'].items()})}; Stage 1 "
              f"{({k: r['stage1'][k] for k in ('skeletons', 'build_seconds', 'sweep_seconds') if k in r['stage1']})}")
        print(f"ACCEPTANCE: #1 {top['s1_ms']:.3f} vs expert best {best['s1_ms']:.3f} "
              f"({top['s1_ms'] / best['s1_ms'] - 1:+.2%}, within 0.5% or better: {ok_expert}); beats static SPMD "
              f"{[round(x['s1_ms'], 3) for x in static]}: {ok_static}" + (f"; 2-D expert {two['s1_ms']:.3f}" if two
                                                                            else ""))
        table.append((cs, ms, top["s1_ms"], best["s1_ms"], [x["s1_ms"] for x in static], ok_expert, ok_static))
    print("\n| config | #1 ms | expert best ms | #1 vs expert | static SPMD ms (default, free) | pass |\n"
          "|---|---|---|---|---|---|")
    for cs, ms, t, b, st, oe, os_ in table:
        print(f"| {cs} {ms} | {t:.3f} | {b:.3f} | {t / b - 1:+.2%} | {', '.join(f'{x:.3f}' for x in st)} | "
              f"{oe and os_} |")


if __name__ == "__main__":
    main(sys.argv[1])
