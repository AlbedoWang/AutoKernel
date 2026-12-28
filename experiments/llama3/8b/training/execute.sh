#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../gpu.sh"
patch -s --batch --fuzz=0 -p1 -d src < "$workload/eight-gpu.patch"
patch -s --batch --fuzz=0 -p1 -d src < "$workload/eight-accumulated.patch"
cp "$workload"/{data.py,data.sha256} "$run"/inputs/{data.json,tokenizer.json} .
head -2 data.sha256 | sha256sum -c -
OMP_NUM_THREADS=16 python -u data.py
sha256sum -c data.sha256
mkdir accumulated
cp "$workload"/accumulated/*.py accumulated/
cp "$run"/{case.pkl.gz,full8.json,exterior.pkl.gz} accumulated/
cd accumulated
for stage in verify reference benchmark; do
    "${launch[@]}" "$stage.py" ak >"$stage.log" 2>&1
done
