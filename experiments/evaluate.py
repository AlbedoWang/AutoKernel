"""Summarize individual AK, AutoParallel, TorchTitan and Megatron timing records."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median, stdev
import sys


def steps(rows, trainer):
    # An observation is a pair of adjacent windows starting at the same optimizer state.
    if trainer:
        if [r["step"] for r in rows] != list(range(1, 25)):
            raise ValueError("expected 3 warmup and 9 measured TorchTitan pairs")
        for i, row in enumerate(rows):
            if row["adam_step"] != 1 + i % 2 or row["flash"] != "FA3":
                raise ValueError("unexpected optimizer reset or attention backend")
        pairs = [rows[i:i + 2] for i in range(6, 24, 2)]
    else:
        if [r["trial"] for r in rows] != list(range(9)) or len({r["arm"] for r in rows}) != 1:
            raise ValueError("expected nine consecutive pairs from one system")
        pairs = [r["steps"] for r in rows]

    columns = ["full step", "F+B", "update"]
    if not trainer:
        columns.extend(["forward + loss", "backward"])
    world = len(pairs[0][0]["ranks_ms"])
    samples = []
    for first, second in pairs:
        times = []
        for step in (first, second):
            ranks = step["ranks_ms"]
            if not isfinite(step["loss"]) or len(ranks) != world or world not in (2, 4, 8, 16):
                raise ValueError("invalid loss or inconsistent rank count")
            if any(len(r) != len(columns) + 1 or not all(map(isfinite, r)) for r in ranks):
                raise ValueError("invalid per-rank times")
            # Preserve the components of the slowest rank, which can change between steps.
            slow = max(ranks, key=lambda r: r[0])
            if not isclose(slow[0], slow[1] + slow[2], abs_tol=.01):
                raise ValueError("step does not match F+B plus update")
            times.append(slow[:-1])
        samples.append([mean(pair) for pair in zip(*times, strict=True)])
    return dict(zip(columns, zip(*samples, strict=True), strict=True))


def inference(record):
    timing = record.get("timing", record)
    if record.get("err") or not all(0 <= record[k] <= .025 for k in ("rel_err_eager", "rel_err_graph")):
        raise ValueError("inference validation failed")
    samples = timing["samples_ms"]
    if len(samples) != timing["trials"] or timing["n_replays"] != 20 or len(samples) != 7:
        raise ValueError("expected seven groups of twenty inference replays")
    return {"one layer forward": samples}


def timings(path):
    for status in (path.with_suffix(".exit"), path.parent / "run.exit"):
        if status.exists() and status.read_text().strip() != "0":
            raise ValueError(f"failed run per {status}")
    if path.suffix == ".jsonl":
        return inference(json.loads(path.read_text()))

    with path.open() as stream:
        lines = [line.removeprefix("[rank0]:") for line in stream]

    def records(prefix):
        return [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]

    trials = records("timed ")
    trainer = records("TT timing ")
    four = records("samples_ms ")
    if sum(map(bool, (trials, trainer, four))) != 1:
        raise ValueError("expected a single timing protocol in one rank-zero log")
    if four:
        samples, = four
        if len(samples) != 12:
            raise ValueError("expected twelve four-block timing groups")
        return {"four blocks F+B": samples}
    if trials and not any(line.startswith("PASS timing ") for line in lines):
        raise ValueError("missing end-of-timing check")
    return steps(trainer or trials, bool(trainer))


def main():
    if not sys.argv[1:]:
        raise SystemExit("Usage: python evaluate.py LOG_OR_JSONL [LOG_OR_JSONL ...]")
    print("| Record | Scope | Samples | Median ms | Sample SD ms | Min ms | Max ms |")
    print("|---|---|---:|---:|---:|---:|---:|")
    failed = False
    for path in map(Path, sys.argv[1:]):
        try:
            series = timings(path)
            if not all(isfinite(x) and x > 0 for values in series.values() for x in values):
                raise ValueError("non-positive or non-finite time")
            for scope, values in series.items():
                print(f"| {path} | {scope} | {len(values)} | {median(values):.5f} | "
                      f"{stdev(values):.5f} | {min(values):.5f} | {max(values):.5f} |")
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            print(f"{path} skipped ({error})", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
