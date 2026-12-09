"""Step 3 D, part 15: the stop conditions between the validation steps (reads saved JSON only).
  rows ROWS_JSON     d9_rows.py's: every dagp / dags class, unfused and fused, 0 violations
  cexp CEXP_JSON     c_experts.py's: no MILP / S1 > 1 (against the program's S1 and the resolved S1)
  build BUILD_JSON   d2_build.py's: 23 mapped starts, each status 2 with MILP <= its resolved S1
usage: python3 d15_gate.py MODE JSON"""
import json
import sys


def main(mode, path):
    d = json.load(open(path))
    if mode == "rows":
        cls = {k: v for k, v in d["classes"].items() if k.split(" ")[0] in ("dagp", "dags")}
        for k, v in sorted(cls.items()):
            print(f"{k}: {v['rows']} rows (skipped {v.get('skipped', 0)}), {v.get('violated', 0)} violated, worst "
                  f"{v.get('worst', 0.0):.3f}")
        bad = sum(v.get("violated", 0) for v in cls.values())
    elif mode == "cexp":
        rows = [r for r in d["rows"] if r.get("milp") is not None]
        over = [(r["program"], r["milp"] / r["s1_program"], r["milp"] / r["s1_resolved"]) for r in rows
                if r["milp"] > r["s1_program"] * (1 + 1e-9) or r["milp"] > r["s1_resolved"] * (1 + 1e-9)]
        print(f"{len(rows)} programs solved; max MILP / S1 program {max(r['milp'] / r['s1_program'] for r in rows):.4f}"
              f", resolved {max(r['milp'] / r['s1_resolved'] for r in rows):.4f}; above 1: {over}")
        bad = len(over)
    else:
        rows = [r for r in d["rows"] if r.get("mapped")]
        bad_rows = [r["program"] for r in rows if r.get("status") != 2 or r.get("milp") is None
                    or r.get("s1_resolved") is None or r["milp"] > r["s1_resolved"] * (1 + 1e-9)]
        over = [(r["program"], round(r["milp"] * 1e6, 3), round(r["s1_one_n"] * 1e6, 3)) for r in rows
                if r.get("milp") and r["milp"] > r["s1_one_n"]]
        print(f"{len(rows)} mapped starts; failing (status != 2 or MILP > S1 resolved): {bad_rows}")
        print(f"MILP above the expert's own 1/N S1 (us; one-variant-per-skeleton pricing, accepted): {over}")
        bad = len(bad_rows) + (len(rows) != 23)
    print(f"gate {mode}: {'pass' if not bad else 'FAIL'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
