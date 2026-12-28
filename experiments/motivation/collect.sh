#!/usr/bin/env bash
# Run in a fresh results directory. Read the originals without writing through links.
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd -P)
runs=$(cd "${1:?Pass the archive/runs directory}" && pwd -P)
mkdir fixed blocks context figures trace
for name in fixed blocks context figures; do
    ln -s "$runs/motivation-$name-20261226" "$name/original"
done
ln -s "$runs/ak-motivation-20261223-0511" trace/original
for name in fixed blocks context; do
    (cd "$name/original" && sha256sum --quiet -c archive.sha256)
done
(cd figures/original && sha256sum --quiet -c outputs.sha256)

for job in measurement single/measurement; do
    mkdir -p "fixed/$job"
    cp "fixed/original/$job"/{raw.log,run.exit,environment.log} "fixed/$job/"
done
mkdir blocks/gpu
cp blocks/original/gpu/{environment.log,run.exit} blocks/gpu/
for job in blocks/original/gpu/*/raw.log; do
    dir=$(dirname "$job")
    mkdir "blocks/gpu/${dir##*/}"
    cp "$dir"/{gpu,raw.log,exit,start,end} "blocks/gpu/${dir##*/}/"
done
for job in context/original/*/raw.log; do
    dir=$(dirname "$job")
    mkdir "context/${dir##*/}"
    cp "$dir"/{raw.log,run.exit,environment.log,start,end} "context/${dir##*/}/"
done
bash "$suite/summarize.sh"
for file in fixed/{measurement,single/measurement}/summary.txt fixed/comparisons.txt \
            blocks/{summary.csv,deltas.txt} context/summary.csv; do
    cmp "$file" "${file%%/*}/original/${file#*/}"
    echo "Matched $file"
done

# The timeline uses a separate archived trace. No plan enters any timed run.
(
    cd trace
    mkdir -p gpu/trace/training training/full
    cp original/gpu/trace/training/replay.sqlite gpu/trace/training/
    cp original/training/full/winner.json training/full/
    python3 "$suite/trace/read_four.py" >four.txt
    python3 "$suite/trace/arrivals.py" >arrivals.log
    for file in arrivals.csv queue.csv gemms.csv; do
        cmp "$file" "original/$file"
        echo "Matched trace/$file"
    done
)
cp fixed/original/motivation.{png,pdf,svg} fixed/
cp blocks/original/cases.{png,pdf,svg} blocks/
cp figures/original/{motivation,weights}.{png,pdf,svg} figures/
cp figures/original/points.txt figures/
