"""Step 3 D, part 16: the program difference (d6_plans.diff: per op digits, merge, kernel, routes; weight starts) of the
D16 run's MILP optimum against the D13 run's (both as their runs wrote them, fused), from the saved run JSONs.
usage: python -P d16_odiff.py D16_RUN_JSON SIG16 D13_RUN_JSON SIG13  (README section 5 environment)"""
import json
import os
import sys


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D6 = _module("d6_plans")


def main(run16, sig16, run13, sig13):
    a = next(r for r in json.load(open(run16))["rows_"] if r["signature"] == sig16)
    b = next(r for r in json.load(open(run13))["rows_"] if r["signature"] == sig13)
    print(f"{sig16} (D16: MILP {a['milp'] * 1e3:.3f} ms, S1 {a['s1'] * 1e3:.3f} ms) against {sig13} (D13: MILP "
          f"{b['milp'] * 1e3:.3f} ms, S1 {b['s1'] * 1e3:.3f} ms):")
    for line in D6.diff(a["program"], b["program"], sig13) or ["  no difference"]:
        print(f"  {line}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
