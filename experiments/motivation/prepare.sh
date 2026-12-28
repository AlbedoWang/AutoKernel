#!/usr/bin/env bash
# Assemble the timed programs from uninstrumented sources in an empty run directory.
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd -P)
runs=$(cd "${1:?Pass the archive/runs directory}" && pwd -P)
if [[ -n $(ls -A) ]]; then
    echo "Prepare in an empty directory." >&2
    exit 1
fi

# All six prefill variants share the same git archive of autokernel/*.py.
base="$runs/motivation-fixed-20261226/base.tar"
echo "f6e12a2f087df33fe06ecb7fb86e16c18a0197e806e8db2a9f535627883f63ab  $base" | sha256sum -c -
mkdir code
for name in fixed blocks context spatial; do
    mkdir "code/$name"
    tar xf "$base" -C "code/$name"
done
apply_window() {
    patch -s --batch --forward --fuzz=0 -p1 -d "code/$1" <"$suite/$2.patch"
}
apply_window fixed fixed/window
cp -a code/fixed code/single
apply_window single fixed/single
apply_window blocks blocks/window
apply_window context context/qkv
apply_window spatial context/ffn
cp -a code/spatial code/groups
apply_window groups context/groups

# Use the four-layer training runtime and input manifest without any solver output.
dense="$runs/experiments-current-20261226"
llama="$suite/../llama3/70b"
mkdir code/backward
cp -a "$dense/packaging/dense/execution" code/backward/src
(cd code/backward/src && sha256sum --quiet -c "$dense/dense-execution.sha256")
cp -L "$dense/dense-data.sha256" "$suite/../env.sh" "$llama/rotary.py" \
      "$llama/training"/{native_four,native_inputs,trace}.py code/backward/
apply_window backward context/backward
cp "$suite/execute.sh" .
find code execute.sh -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >code.sha256
