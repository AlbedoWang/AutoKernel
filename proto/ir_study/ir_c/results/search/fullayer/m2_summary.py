"""M2 summary from DIR/1_stage1/stage1_CASE_MESH.json and the M0b baselines (M0B_DIR/b_baseline_CASE_MESH.json, the
strict expert best: the fenced coordinate-descent final S1, fullayer/m0b_baseline): per case x mesh the Stage 1 timing
and memory, per contracting MacroOp the distinct spatial digit tuples over the skeletons, the skeletons' pipeline S1
(sorted), the static SPMD baselines' S1 breakdown next to the M0b strict expert best's.
usage: python -P m2_summary.py DIR M0B_DIR"""
import json
import os
import sys

RUNS = [("C4", "2x4"), ("C6", "2x4"), ("C4", "8"), ("C6", "8")]
KEYS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")


def fmt(d):
    return "/".join(f"{a}{n}{u}{'z' if z else ''}" for a, n, u, z in d) or "replicated"


def main(d, m0b):
    for cs, ms in RUNS:
        path = os.path.join(d, "1_stage1", f"stage1_{cs}_{ms}.json")
        if not os.path.exists(path):
            continue
        r = json.load(open(path))
        st = r["stats"]
        times = [s["seconds"] for s in st["solves"]]
        print(f"\n### {cs} {ms}: {r['macros']} MacroOps, options {r['options']}, pairs {r['pairs']}; SpatialSpace "
              f"{r['space_seconds']:.1f} s; MILP build {st['build_seconds']:.1f} s; {len(times)} solves: max "
              f"{max(times):.1f} s, sum {sum(times):.1f} s, at the 30 s limit {sum(t >= 30 for t in times)}; gaps max "
              f"{max(s['gap'] for s in st['solves']):.4f}; peak RSS {r['peak_rss_mib']:.0f} MiB (after the case "
              f"{r['rss_after_case_mib']:.0f}); skeletons {len(r['skeletons'])}; pipeline {r['pipeline_seconds']:.1f} "
              f"s; Blocks.fallback {r['fallback']}")
        ks = r["skeletons"]
        contracting = sorted({mc for k in ks for mc in k["contracting"]})
        print("\nper contracting MacroOp, the distinct spatial digit tuples over the skeletons (count of skeletons):")
        for mc in contracting:
            seen = {}
            for k in ks:
                if mc in k["contracting"]:
                    key = fmt(k["contracting"][mc])
                    seen[key] = seen.get(key, 0) + 1
            print(f"  {mc}: {len(seen)} distinct: " + "; ".join(f"{a} ({b})" for a, b in sorted(seen.items(),
                                                                                              key=lambda x: -x[1])))
        print("\nskeletons by pipeline S1 (ms): " + ", ".join(
            f"#{k['rank']} {k['s1'] * 1e3:.3f}" for k in sorted(ks, key=lambda k: k["s1"])))
        b0 = json.load(open(os.path.join(m0b, f"b_baseline_{cs}_{ms}.json")))
        best = min((p for p in b0["programs"] if "best" in p), key=lambda p: p["best"]["makespan"])
        print("\n| program | S1 ms | " + " | ".join(KEYS) + " | launches |\n|" + "---|" * (len(KEYS) + 3))
        for nm, b in r["baselines"].items():
            print(f"| static SPMD, {nm} G' (additive {b['objective']:.1f} us) | {b['s1'] * 1e3:.3f} | "
                  + " | ".join(f"{b['breakdown'][k] * 1e3:.3f}" for k in KEYS) + f" | {b['breakdown']['kernels']} |")
        bb = best["best"]["breakdown"]
        print(f"| M0b strict expert best: {best['program']} {best['knobs'] or ''} | "
              f"{best['best']['makespan'] * 1e3:.3f} | " + " | ".join(f"{bb[k] * 1e3:.3f}" for k in KEYS)
              + f" | {bb['kernels']} |")
        top = min(ks, key=lambda k: k["s1"])
        print(f"| best skeleton #{top['rank']} | {top['s1'] * 1e3:.3f} | "
              + " | ".join(f"{top['breakdown'][k] * 1e3:.3f}" for k in KEYS) + f" | {top['breakdown']['kernels']} |")
        for nm, b in r["baselines"].items():
            print(f"static SPMD {nm} G' contracting choices: " + "; ".join(f"{mc} {fmt(v)}" for mc, v in
                                                                         b["contracting"].items()) +
                  f"; G' {b['choice']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
