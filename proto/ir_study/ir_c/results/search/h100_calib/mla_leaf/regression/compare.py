"""Compare the old (7048280) and new (MLA leaf) trees' no-GPU regression outputs (run_regression.sh, pulled back to OUT):
per case, every number d6_plans.json holds -- each expert's S1 makespan and breakdown (`parts`), each solve row's S1 and
breakdown, each written plan's S1 / breakdown -- old against new: the count compared, the count not bit-identical and the
max |new - old|; then the two pytest logs' PASSED / FAILED sets.
usage: python3 -I compare.py OUT  (OUT holds old/ and new/ as run_regression.sh writes them)"""
import json
import os
import re
import sys


def numbers(x, path=()):
    """(path, value) of every number in a JSON value, paths that hold a machine-local path left out"""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, (int, float)):
        yield path, x
    elif isinstance(x, dict):
        for k, v in x.items():
            if k != "path":
                yield from numbers(v, (*path, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers(v, (*path, i))


def main(out):
    worst = 0.0
    for case in ("c5", "c2"):
        a, b = (json.load(open(os.path.join(out, v, case, "d6_plans.json"))) for v in ("old", "new"))
        for part in ("experts", "rows", "written", "best_expert"):
            na, nb = dict(numbers(a.get(part))), dict(numbers(b.get(part)))
            if na.keys() != nb.keys():
                print(f"{case} {part}: different structure ({len(na)} vs {len(nb)} numbers)")
                worst = float("inf")
                continue
            diff = [abs(nb[k] - na[k]) for k in na if nb[k] != na[k]]
            worst = max([worst, *diff])
            print(f"{case} {part}: {len(na)} numbers compared, {len(diff)} not bit-identical, max |new - old| "
                  f"{max(diff, default=0.0)}")
        print(f"{case} experts: {len(a['experts'])}, solve rows: {len(a['rows'])}, written plans: {len(a['written'])}")
    print(f"max |new - old| over every number: {worst}")
    res = {}
    for v in ("old", "new"):
        text = open(os.path.join(out, v, "tests.log")).read()
        # -rA short summary: "PASSED <id>" / "FAILED <id> - <message>" (ids may hold spaces: the whole line is the key)
        res[v] = sorted(m.group(0) for m in re.finditer(r"^(PASSED|FAILED|ERROR) .*$", text, re.M))
        print(f"{v} tests: {re.findall(r'^[0-9]+ (?:failed|passed).* in [0-9.]+s.*$', text, re.M)}; short-summary "
              f"lines {len(res[v])} ({sum(x.startswith('PASSED') for x in res[v])} PASSED)")
    print(f"short-summary lines identical old / new (status, test id and failure message): {res['old'] == res['new']}")
    for x in res["new"]:
        if not x.startswith("PASSED"):
            print(f"  new: {x[:220]}")


if __name__ == "__main__":
    main(sys.argv[1])
