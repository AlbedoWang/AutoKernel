"""M2c step 4: the skeleton sets of two Stage 1 runs (m2b_stage1.py JSONs: OLD_DIR / NEW_DIR, 1_stage1 / 4_stage1
layout given as the directories holding stage1_CASE_MESH.json) per case x mesh: how many, how many with the same
options (sel, the SpatialSpace's indices) and G' in both, the same contracting projection in both, the pipeline S1
range and best of each, and the solve records' seconds and gaps.
usage: python -P m2c_compare.py OLD_DIR NEW_DIR"""
import json
import os
import sys

RUNS = [("C6", "2x4"), ("C4", "2x4"), ("C4", "8"), ("C6", "8")]


def keyset(r):
    full = {(tuple(sorted(k["sel"].items())), tuple(sorted(k["mat"].items()))) for k in r["skeletons"]}
    proj = {tuple(sorted((mc, tuple(map(tuple, d))) for mc, d in k["contracting"].items())) for k in r["skeletons"]}
    return full, proj


def main(old, new):
    for cs, ms in RUNS:
        a = json.load(open(os.path.join(old, f"stage1_{cs}_{ms}.json")))
        b = json.load(open(os.path.join(new, f"stage1_{cs}_{ms}.json")))
        fa, pa = keyset(a)
        fb, pb = keyset(b)
        s1a = sorted(k["s1"] * 1e3 for k in a["skeletons"])
        s1b = sorted(k["s1"] * 1e3 for k in b["skeletons"])
        ta = [s["seconds"] for s in a["stats"]["solves"]]
        tb = [s["seconds"] for s in b["stats"]["solves"]]
        ga = [s["gap"] for s in a["stats"]["solves"]]
        gb = [s["gap"] for s in b["stats"]["solves"]]
        print(f"{cs} {ms}: skeletons {len(fa)} -> {len(fb)}, the same options and G' {len(fa & fb)}, the same "
              f"contracting projection {len(pa & pb)} of {len(pa)} / {len(pb)}; pipeline S1 best {s1a[0]:.3f} -> "
              f"{s1b[0]:.3f} ms, range {s1a[0]:.3f}..{s1a[-1]:.3f} -> {s1b[0]:.3f}..{s1b[-1]:.3f}; solves {len(ta)} "
              f"(sum {sum(ta):.1f} s, max {max(ta):.1f} s, max gap {max(g for g in ga if g is not None):.4f}) -> "
              f"{len(tb)} (sum {sum(tb):.1f} s, max {max(tb):.1f} s, max gap {max(g for g in gb if g is not None):.4f})"
              f"; peak RSS {a['peak_rss_mib']:.0f} -> {b['peak_rss_mib']:.0f} MiB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
