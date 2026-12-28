#!/usr/bin/env bash
# Stage a fresh Llama 3.2 full-step run from the original model-specific sources.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
case "$(basename "$(dirname "$here")")" in
    1b) n=2 ;;
    3b) n=4 ;;
    *) exit 2 ;;
esac
kit=$here/../../../../artifacts/five-workloads/workspace
base=$(realpath "${1:?Expected the archive/runs directory}/compare-five-eef3978-20261222-1750")
study=scale16-20261223-0448
model=$study/n$n
test -z "$(ls -A)" || { echo "Start in an empty directory." >&2; exit 1; }
mkdir -p "$model/eight/src" eight logs
cp "$kit"/{env.sh,queue.sh} .
cp -R "$base"/{ap,titan} .
cp "$base"/eight/{tokenizer.json,data.json} eight/
cp "$base/$study"/{inputs.sh,execute.sh} "$study/"
cp "$base/$model"/{run8.sh,data.py,tt.sh,tt_cases.py,tt_time.py,tt_export.py,tt_data.py} "$model/"
cp "$kit/absorbed-20261223-0131/n2/env.sh" "$model/"
cp "$base/$model/inputs.sha256" "$model/expected.sha256"
cp "$base/$model"/eight/*.py "$model/eight/"
# Include the measured library and runtime sources, excluding previous runs and placements.
(cd "$base/$model/eight/src" && find autokernel proto/ir_study -name results -prune -o -type f \
    \( -name '*.py' -o -path 'autokernel/data/*' -o -path 'autokernel/codegen/rt/*' \
    -o -path 'autokernel/codegen/skel/*' \) -print0 | tar --null -T - -cf -) | tar xf - -C "$model/eight/src"
sed -i "s|/dev/shm/compare-five-eef3978-20261222-1750/$study-n$n|verification|g" \
    "$model"/eight/{trainstep,reference,boundaries}.py
find "$study" ap titan eight *.sh -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >source.sha256
echo "Run from this directory with the CPU environment active: (cd $model && bash run8.sh)"
