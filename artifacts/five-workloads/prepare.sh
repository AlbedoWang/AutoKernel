#!/usr/bin/env bash
# Run from a new empty directory outside the checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
base=8ec3addd7b993a72c962f9710cba51ec6ce56226
git -C "$repo" cat-file -e "$base^{commit}"
if [[ -n $(ls -A) ]]; then
    echo "Choose a new empty run directory." >&2
    exit 1
fi

cp -R "$here/workspace/." .
mkdir src logs
git -C "$repo" archive "$base" AGENTS.md pyproject.toml autokernel proto \
    ':(exclude)proto/ir_study/*/results/**' | tar -x -C src

copy_variant() {
    cp -R "$1" "$2"
    patch -s --batch --forward --fuzz=0 -p1 -d "$2" < "$here/overlays/$3.patch"
}

study=absorbed-20261223-0131
copy_variant "$study/n2" "$study/n4" runners-4
ln -s ../src cpu/src
copy_variant src cpu/eight/src eight
copy_variant cpu/eight/src eight/src eight-gpu
copy_variant eight/src eight/accumulated/src eight-accumulated
copy_variant src chunk/src chunk
copy_variant src lora/src lora
mkdir cpu/chunk
ln -s ../../chunk/src cpu/chunk/src
ln -s ../../lora/src cpu/lora/src
ln -s ../src four/src
copy_variant src four/metered meter-training
copy_variant lora/src lora/metered meter-training
copy_variant src decode/metered meter-decode
copy_variant chunk/src chunk/metered meter-chunk
for n in 2 4; do
    for task in four lora; do
        copy_variant "$task/metered" "$study/n$n/$task/metered" "training-$n"
    done
done
copy_variant eight/accumulated/src "$study/n2/eight/src" eight-2
copy_variant eight/accumulated/src "$study/n4/eight/src" mesh-4
for task in decode chunk; do
    copy_variant "$task/metered" "$study/n2/$task/metered" mla-2
    copy_variant "$task/metered" "$study/n4/$task/metered" mesh-4
done
