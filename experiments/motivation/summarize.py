"""Rebuild the two original table formats from the per-run GPU logs."""
import csv
import json
import math
from pathlib import Path
from statistics import median, stdev


def read_run(folder, model, seq, count, status="run.exit"):
    if (folder / status).read_text().strip() != "0":
        raise ValueError(f"{folder} failed")
    rows = [json.loads(line) for line in (folder / "raw.log").read_text().splitlines()
            if line.startswith('{"')]
    if seq is not None:
        end = rows.pop()
        if (end["model"], end["seq"], end["batch"], end["world"], end["status"], end["finite"]) != (
                model, seq, 8, 8, "OK", True):
            raise ValueError(f"{folder} has an unexpected prefill result")
    if len(rows) != count:
        raise ValueError(f"{folder} has {len(rows)} records, expected {count}")
    for row in rows:
        raw = row["raw"]
        if len(raw) != 7 or not all(math.isfinite(t) and t > 0 for t in raw):
            raise ValueError(f"{folder} has invalid timings")
        if row.get("input_error", 0) or not math.isclose(median(raw), row["ms"], abs_tol=1e-6):
            raise ValueError(f"{folder} has inconsistent inputs or timings")
        if row["arm"] not in ("copies", "prefix"):
            for key in ("relL2", "replay_relL2"):
                val = row[key]
                if not all(map(math.isfinite, val if isinstance(val, list) else [val])):
                    raise ValueError(f"{folder} has a non-finite output error")
    return rows


def projections(folder, model, seq, fixed=False):
    rows = read_run(folder, model, seq, 44 if fixed else 74, "run.exit" if fixed else "exit")
    choices = ("whole", "tiled") if fixed else ("joint1", "joint2", "joint4", "joint8")
    choices += ("separate", "contiguous", "interleaved")
    arms = {"QKV": choices, "GateUp": choices}
    if not fixed:
        arms["QKV_weights"] = ("fused", "separate", "tiled")
    for label, names in arms.items():
        subset = [r for r in rows if r["projection"] == label]
        order = [(copy, name) for copy in (False, True) for name in names] + [(True, "copies")]
        for block, expected in enumerate((order, order[::-1])):
            actual = [(r["copy"], r["arm"]) for r in subset if r["block"] == block]
            if actual != expected:
                raise ValueError(f"{folder} {label} has a missing or reordered arm")
        for copy, name in order:
            pair = [r for r in subset if (r["copy"], r["arm"]) == (copy, name)]
            a, b = [[1000 * t for t in r["raw"]] for r in pair]
            times = a + b
            yield dict(model=model, tokens=8 * seq, projection=label, transfers=int(copy), arm=name,
                       median_us=median(times), sd_us=stdev(times), forward_order_us=median(a),
                       reverse_order_us=median(b), min_us=min(times), max_us=max(times),
                       max_eager_relL2=max(r["relL2"] for r in pair),
                       max_replay_relL2=max(r["replay_relL2"] for r in pair))


def blocks():
    gpu = Path("blocks/gpu")
    if (gpu / "run.exit").read_text().strip() != "0":
        raise ValueError("Incomplete block experiment")
    devices = [s.split(", ")[2] for s in (gpu / "environment.log").read_text().splitlines()
               if "GPU-" in s and "H100" in s]
    for model in ("8b", "70b"):
        for seq in (256, 1024, 4096):
            folder = gpu / f"{model}-{seq}"
            actual = [s.split(", ")[1] for s in (folder / "gpu").read_text().splitlines()[1:]]
            if len(set(devices)) != 8 or actual != devices:
                raise ValueError(f"{folder} uses a different GPU allocation")
            yield from projections(folder, model, seq)


def error_text(value):
    if value is None:
        return ""
    return ", ".join(f"{v:.6g}" for v in (value if isinstance(value, list) else [value]))


def context():
    jobs = {"backward-70b-c8": 9, "context-70b-1024": 14, "groups-8b-1024": 15,
            "spatial-70b-1024": 10, "spatial-8b-1024": 10}
    for job, count in jobs.items():
        name, model, seq = job.split("-")
        folder = Path("context") / job
        rows = read_run(folder, model, None if seq == "c8" else int(seq), count)
        seen = set()
        for row in rows:
            mode = row.get("mode", "isolated")
            if "copy" in row:
                mode = "transfer" if row["copy"] else "ready"
            tp = row.get("tp", 2 if name == "context" and row["arm"] != "prefix" else 8)
            key = tp, mode, row["arm"]
            if key in seen:
                raise ValueError(f"Duplicate condition in {folder}: {key}")
            seen.add(key)
            times = [1000 * t for t in row["raw"]]
            yield dict(run=job, model=model, tp=tp, condition=mode, arm=row["arm"],
                       median_us=median(times), sd_us=stdev(times), min_us=min(times), max_us=max(times),
                       eager_relL2=error_text(row.get("relL2")), replay_relL2=error_text(row.get("replay_relL2")),
                       **{f"trial{i}_us": t for i, t in enumerate(times, 1)})


def write(folder, records):
    rows = list(records)
    path = Path(folder) / "summary.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}  {len(rows)} conditions")


if __name__ == "__main__":
    if not any(Path(d).is_dir() for d in ("fixed", "blocks", "context")):
        raise SystemExit("Run from a directory containing fixed, blocks or context measurements.")
    if Path("fixed").is_dir():
        for run in ("fixed", "fixed/single"):
            write(run, projections(Path(run) / "measurement", "8b", 1024, fixed=True))
    if Path("blocks").is_dir():
        write("blocks", blocks())
    if Path("context").is_dir():
        write("context", context())
