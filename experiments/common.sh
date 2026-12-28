# Stage the current checkout in an empty run directory before tracing.
set -euo pipefail
workload=$(cd "$(dirname "$0")" && pwd -P)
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
git -C "$repo" status --short -- autokernel proto/ir_study experiments
git -C "$repo" diff --binary HEAD -- autokernel proto/ir_study experiments >source.diff
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" AK_MACHINE=h100x8
export HF_HOME="$PWD/hf" XDG_CACHE_HOME="$PWD/cache"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir src
(cd "$repo" && git ls-files -z -- 'autokernel/*.py' autokernel/data autokernel/codegen/rt \
    autokernel/codegen/skel 'proto/ir_study/*.py' ':(exclude)proto/ir_study/**/results/**' \
    | tar --null -T - -cf -) | tar xf - -C src
if [[ -f $workload/workload.patch ]]; then
    # Reject any overlay outside model definitions, input dimensions and reference export.
    (cd src && git apply --numstat "$workload/workload.patch" | while read -r add del path; do
        case "$path" in
            autokernel/workloads/llama_torch.py|autokernel/workloads/deepseek_torch.py|\
            proto/ir_study/common/models.py|proto/ir_study/h100_anchor/native_baselines/export.py) ;;
            *) echo "Unsupported workload edit: $path" >&2; exit 1 ;;
        esac
    done && git apply "$workload/workload.patch")
fi
echo "${workload#"$repo/experiments/"}" >workload
(cd "$repo/experiments" && find -L . -path ./motivation -prune -o -type f \
    \( -name '*.py' -o -name '*.sh' -o -name '*.patch' \) -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) >drivers.sha256
find src workload source.diff drivers.sha256 -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >inputs.sha256
python -c 'import sys,torch,numpy,transformers,gurobipy; print(sys.version, torch.__version__, numpy.__version__, transformers.__version__, gurobipy.gurobi.version())'
