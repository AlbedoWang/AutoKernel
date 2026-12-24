set -eu
name=$1
dest=$2
source "$(dirname "$0")/env.sh" chunk/src
exec > "$root/$dest.log" 2>&1
trap 'echo $? > "$root/$dest.exit"; date -u' EXIT
set -x
date -u
echo "$PYTHONPATH"
"$py" -c "import sys,torch,transformers,gurobipy,numpy;print(sys.version,torch.__version__,transformers.__version__,gurobipy.gurobi.version(),numpy.__version__)"
"$py" -u -m proto.ir_study.h100_anchor.e2e "$root/$dest" --case "$name" --mesh 8 --search-only
