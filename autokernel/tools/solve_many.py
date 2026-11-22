"""Solve a list of suite workloads in parallel on this machine (the solve hosts of tools/loop_remote.py: CPU servers with
their own Gurobi license).  Every workload: tools/solve.py with the suite's arguments and the loop's FULL space, into
<out>/<name>.json (+ <name>.log); a name <mode>__<workload> is solved as tools/evaluate.py solves that eval mode
(evaluate.solve_cmd: the E2E plans go through the measurement loop too); finished outputs are kept (restart-safe);
<out>/DONE lists "<name> OK|FAIL" at the end.
usage: python -m autokernel.tools.solve_many --names a,b --out DIR --prices store.jsonl [--leaf leaf.jsonl] [--jobs 8]"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

FULL = ["--space", "full", "--gen", "exec", "--windows", "convex", "--programs", "--mesh", "auto", "--time_limit", "120"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--leaf", default="", help="$AK_LEAF_EXTRA for the solves (the loop's measured-leaf store)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--extra", default="", help="further tools/solve.py arguments, e.g. '--pool 10' (the differential "
                    "sweep: every pool solution exported, strictly assembled and replayed)")
    args = ap.parse_args()
    from autokernel.workloads.suite import WORKLOADS
    os.makedirs(args.out, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", AK_MACHINE=os.environ.get("AK_MACHINE", "h100x8"))
    if args.leaf:
        env["AK_LEAF_EXTRA"] = os.path.abspath(args.leaf)
    prices = os.path.abspath(args.prices)

    def solve(n):
        out = os.path.join(args.out, f"{n}.json")
        if "__" in n:
            from autokernel.tools.evaluate import solve_cmd
            mode, wl = n.split("__", 1)
            cmd = solve_cmd(mode, wl, out, prices=prices)
        else:
            cmd = [sys.executable, "-W", "ignore", "-m", "autokernel.tools.solve"] + WORKLOADS[n] + FULL + ["--prices", prices, "--out", out]
        cmd += args.extra.split()
        if not os.path.exists(out):
            with open(os.path.join(args.out, f"{n}.log"), "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        return n, os.path.exists(out)

    names = [n for n in args.names.split(",") if n]
    with ThreadPoolExecutor(args.jobs) as ex:
        res = list(ex.map(solve, names))
    with open(os.path.join(args.out, "DONE.tmp"), "w") as f:
        f.write("".join(f"{n} {'OK' if ok else 'FAIL'}\n" for n, ok in res))
    os.replace(os.path.join(args.out, "DONE.tmp"), os.path.join(args.out, "DONE"))


if __name__ == "__main__":
    main()
