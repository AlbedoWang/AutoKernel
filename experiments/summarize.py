"""Collect the original GPU drivers' single-run timings in a Markdown table."""
import json
from pathlib import Path
from statistics import median
import sys


def records(path, prefix):
    for line in path.read_text().splitlines():
        if line.startswith(prefix):
            yield json.loads(line.removeprefix(prefix))


def timings(gpu):
    if (gpu / "results.jsonl").exists():
        row = json.loads((gpu / "results.jsonl").read_text())
        if row["err"] or not all(0 <= row[k] <= .025 for k in ("rel_err_eager", "rel_err_graph")):
            raise ValueError("inference check failed")
        # The original harness stores the minimum and maximum under these keys.
        return "one layer forward", row["trials"], row["ms"], row["p10"], row["p90"]

    benchmark = gpu / "accumulated" / "benchmark.log"
    if benchmark.exists():
        samples = [max(rank[0] for rank in step["ranks_ms"])
                   for pair in records(benchmark, "timed ") for step in pair["steps"]]
        scope = "full step with Adam"
    else:
        samples, = records(gpu / "run.log", "samples_ms ")
        scope = "four blocks F+B"
    return scope, len(samples), median(samples), min(samples), max(samples)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python summarize.py RUN [RUN ...]")
    print("| Run | Scope | Samples | Median ms | Min ms | Max ms |")
    print("|---|---|---:|---:|---:|---:|")
    failed = False
    for run in map(Path, sys.argv[1:]):
        gpu = run / "gpu"
        try:
            if (gpu / "run.exit").read_text().strip() != "0":
                raise ValueError("execution failed")
            scope, n, mid, low, high = timings(gpu)
        except (OSError, KeyError, ValueError) as error:
            print(f"{run} skipped ({error})", file=sys.stderr)
            failed = True
            continue
        print(f"| {run} | {scope} | {n} | {mid:.5f} | {low:.5f} | {high:.5f} |")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
