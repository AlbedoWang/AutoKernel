#!/bin/bash
# usage: scripts/run_plans.sh <out.jsonl> <plan.json> [...]
# Runs plan JSONs through the executor on the 8 GPUs of the machine (correctness check + CUDA-graph timing), appending
# one record per plan to <out.jsonl>.  Environment of the 8xH100 machine: torch env in ~/ak_env, CUTLASS in ~/cutlass.
set -e
unset LD_LIBRARY_PATH                      # the DLAMI's CUDA 13 libraries break torch's cuDNN
export AK_MACHINE=${AK_MACHINE:-h100x8} AK_CUTLASS=${AK_CUTLASS:-$HOME/cutlass/include} PYTHONHASHSEED=0
TORCHRUN=${TORCHRUN:-$HOME/ak_env/bin/torchrun}
export PATH=$(dirname $TORCHRUN):$PATH          # FlashInfer's JIT (the MLA leaf) builds with the env's ninja
cd "$(dirname "$0")/.."
out=$1; shift
$TORCHRUN --nproc_per_node=${NPROC:-8} -m autokernel.tools.run --plan "$@" --out "$out"
