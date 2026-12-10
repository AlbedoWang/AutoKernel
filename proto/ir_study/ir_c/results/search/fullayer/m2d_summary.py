"""M2d summary from DIR/1_stage1/stage1_CASE_MESH.json (m2d_stage1.py) and the FINAL M3 rows
(M3_DIR/<CASE>_<MESH>/twostage_<CASE>_<MESH>_full.json, the expert best and the best 2-D expert): per case x mesh every
Gurobi optimize() of Stage 1 (Runtime, wall of the call) with the maxima against 30.0 s, the sweep's solve seconds and
all of Stage 1, the peak RSS, per lambda the gap, the skeletons and per contracting MacroOp the distinct spatial digit
tuples over them, the static SPMD baselines' S1 breakdown next to the expert rows and the best skeleton; then one table
over the configs.
usage: python -P m2d_summary.py DIR M3_DIR"""
import json
import os
import sys

RUNS = [("C4", "2x4"), ("C4", "8"), ("C6", "2x4"), ("C6", "8")]
KEYS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")
STATUS = {2: "OPTIMAL", 9: "TIME_LIMIT"}


def fmt(d):
    return "/".join(f"{a}{n}{u}{'z' if z else ''}" for a, n, u, z in d) or "replicated"


def main(d, m3):
    table = []
    for cs, ms in RUNS:
        path = os.path.join(d, "1_stage1", f"stage1_{cs}_{ms}.json")
        if not os.path.exists(path):
            print(f"\n### {cs} {ms}: no output")
            continue
        r = json.load(open(path))
        st = r["stats"]
        calls = r["optimize_calls"]
        rt, wall = max(c["runtime"] for c in calls), max(c["wall"] for c in calls)
        ks = r["skeletons"]
        print(f"\n### {cs} {ms}: {r['macros']} MacroOps, options {r['options']}, pairs {r['pairs']}; SpatialSpace "
              f"{r['space_seconds']:.1f} s; time_limit_per_solve {r['limit']}; MILP build {st['build_seconds']:.1f} s; "
              f"sweep solves {st['sweep_seconds']:.1f} s; all of Stage 1 (pruning, static SPMD, build, sweep) "
              f"{r['stage1_seconds']:.1f} s; peak RSS {r['peak_rss_mib']:.0f} MiB; skeletons {len(ks)}; "
              f"Blocks.fallback {r['fallback']}")
        print("\n| optimize() | Gurobi Runtime s | wall s | status |\n|---|---|---|---|")
        names = ["static SPMD default G'", "static SPMD free G'"] + [f"sweep lambda {s['lam']}" for s in st["solves"]]
        for nm, c in zip(names, calls):
            print(f"| {nm} | {c['runtime']:.3f} | {c['wall']:.3f} | {STATUS.get(c['status'], c['status'])} |")
        print(f"max Runtime {rt:.3f} s, max wall {wall:.3f} s, both < 30.0: {rt < 30.0 and wall < 30.0}")
        print("\n| lambda | objective | bound | gap | pool solutions | kept |\n|---|---|---|---|---|---|")
        for s in st["solves"]:
            print(f"| {s['lam']} | {s['objective']:.1f} | {s['bound']:.1f} | {s['gap']:.4%} | {s['solutions']} | "
                  f"{s['kept']} |")
        contracting = sorted({mc for k in ks for mc in k["contracting"]})
        print("\nper contracting MacroOp, the distinct spatial digit tuples over the skeletons (count of skeletons):")
        for mc in contracting:
            seen = {}
            for k in ks:
                if mc in k["contracting"]:
                    key = fmt(k["contracting"][mc])
                    seen[key] = seen.get(key, 0) + 1
            print(f"  {mc}: {len(seen)} distinct: " + "; ".join(
                f"{a} ({b})" for a, b in sorted(seen.items(), key=lambda x: -x[1])))
        print("\nskeletons by pipeline S1 (ms): " + ", ".join(
            f"#{k['rank']} {k['s1'] * 1e3:.3f}" for k in sorted(ks, key=lambda k: k["s1"])))
        print("\n| program | S1 ms | " + " | ".join(KEYS) + " |\n|" + "---|" * (len(KEYS) + 2))
        for nm, b in r["baselines"].items():
            print(f"| static SPMD, {nm} G' (additive {b['objective']:.1f} us) | {b['s1'] * 1e3:.3f} | "
                  + " | ".join(f"{b['breakdown'][k] * 1e3:.3f}" for k in KEYS) + " |")
        rows = json.load(open(os.path.join(m3, f"{cs}_{ms}", f"twostage_{cs}_{ms}_full.json")))["rows"]
        for x in rows:
            if x["label"].startswith(("expert best", "2-D expert")):
                print(f"| FINAL M3 {x['label']} | {x['s1_ms']:.3f} | " + " | ".join(f"{x[k]:.3f}" for k in KEYS) + " |")
        top = min(ks, key=lambda k: k["s1"])
        print(f"| best skeleton #{top['rank']} (no Stage 2) | {top['s1'] * 1e3:.3f} | "
              + " | ".join(f"{top['breakdown'][k] * 1e3:.3f}" for k in KEYS) + " |")
        table.append((cs, ms, rt, wall, st["sweep_seconds"], r["stage1_seconds"], r["peak_rss_mib"], len(ks),
                      [s["gap"] for s in st["solves"]]))
    print("\n| config | max Runtime s | max wall s | sweep solves s | all of Stage 1 s | peak RSS MiB | skeletons | "
          "gap per lambda (0, 0.25, 0.6, 1, 2) |\n|---|---|---|---|---|---|---|---|")
    for cs, ms, rt, wall, sw, s1, rss, n, gaps in table:
        print(f"| {cs} {ms} | {rt:.3f} | {wall:.3f} | {sw:.1f} | {s1:.1f} | {rss:.0f} | {n} | "
              + ", ".join(f"{g:.2%}" for g in gaps) + " |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
