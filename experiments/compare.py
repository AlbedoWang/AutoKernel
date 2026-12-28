"""Print a Markdown comparison of a completed run and an archived plan directory."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def compare(current, previous):
    def read(path):
        return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()

    raw, old = read(current), read(previous)
    record, reference = json.loads(raw), json.loads(old)
    # The full model also has separate decoder and endpoint plans.
    changed = [k for k in sorted(record.keys() | reference.keys())
               if k not in record or k not in reference or record[k] != reference[k]]
    families = record["program"]["families"]
    timed = [f["op"] for f in families if any(d["role"] in ("t0", "t1") for d in f["digits"])]
    fields = ", ".join(changed) or ("encoding only" if raw != old else "none")
    print(f"| {current} | {len(families)} | {len(timed)} | {len(record['plan']['tasks'])} "
          f"| {hashlib.sha256(raw).hexdigest()} | {hashlib.sha256(old).hexdigest()} | {fields} |")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python compare.py RUN ARCHIVED_PLAN_DIRECTORY")
    run, previous = map(Path, sys.argv[1:])
    if (run / "run.exit").read_text().strip() != "0":
        raise SystemExit(f"Incomplete search in {run}")
    subprocess.run(["sha256sum", "--quiet", "-c", "frozen.sha256"], cwd=run, check=True)
    print("| Plan | Families | Tiled | Tasks | SHA-256 (uncompressed) | Archive SHA-256 | Changed fields |")
    print("|---|---:|---:|---:|---|---|---|")
    if (run / "full8.json").is_file():
        for name in ("full8.json", "ends.json", "training-plan.json.gz"):
            compare(run / name, previous / name)
    else:
        folder = run / "search" if (run / "search").is_dir() else run
        compare(folder / "winner.json", previous / "winner.json")


if __name__ == "__main__":
    main()
