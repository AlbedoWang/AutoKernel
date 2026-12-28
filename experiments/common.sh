# Source from a workload's search.sh in an empty output directory.
set -euo pipefail
workload=$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd -P)
repo=$(cd "$workload/../../../.." && pwd -P)
if [[ -n $(ls -A) || $(pwd -P)/ == "$repo/"* ]]; then
    echo "Run from an empty directory outside the checkout." >&2
    exit 1
fi
exec >run.log 2>&1
start=$(date +%s)
trap 'status=$?; echo "elapsed_s $(($(date +%s) - start)) exit $status"; date -u; echo "$status" >run.exit' EXIT
date -u
echo "$workload"
git -C "$repo" rev-parse HEAD
git -C "$repo" status --short -- autokernel proto
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" AK_MACHINE=h100x8
export HF_HOME="$PWD/hf" XDG_CACHE_HOME="$PWD/cache"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir src
(cd "$repo" && find autokernel proto/ir_study -name results -prune -o -type f \
    \( -name '*.py' -o -path 'autokernel/data/*' -o -path 'autokernel/codegen/rt/*' \
        -o -path 'autokernel/codegen/skel/*' \) -print0 | tar --null -T - -cf -) | tar xf - -C src
if [[ -e $workload/workload.patch || -L $workload/workload.patch ]]; then
    patch -s --batch --forward --fuzz=0 -p1 -d src < "$workload/workload.patch"
fi
find src -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >inputs.sha256
python -c 'import sys,torch,numpy,transformers,gurobipy; print(sys.version, torch.__version__, numpy.__version__, transformers.__version__, gurobipy.gurobi.version())'
