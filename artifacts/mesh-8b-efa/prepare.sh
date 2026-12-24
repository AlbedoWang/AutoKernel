#!/usr/bin/env bash
# Materialize the two code versions in a new directory outside the repository.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=5b6733381c5c8fc0413304ebc5e183b31c48c8b7
git -C "$repo" cat-file -e "$base^{commit}"
if [[ -n $(ls -A) ]]; then
    echo "Choose an empty run directory." >&2
    exit 1
fi
cp -R "$here/workspace/." .
mkdir source4 logs node0 node1
mapfile -t files < "$here/overlays/paths.txt"
git -C "$repo" archive "$base" -- "${files[@]}" | tar -x -C source4
patch -s --batch --forward --fuzz=0 -p1 -d source4 < "$here/overlays/search.patch"
cat "$here/calibration/leaf.jsonl" >> source4/autokernel/data/tables/h100/leaf_measured.jsonl
cp "$here/calibration/efa.jsonl" source4/proto/ir_study/common/
cp -R source4 setup/src
patch -s --batch --forward --fuzz=0 -p1 -d setup/src < train04/replay.patch
patch -s --batch --forward --fuzz=0 -p1 -d setup/src < "$here/overlays/gpu.patch"
cp profile/profile_subgroups.py extended/large/
