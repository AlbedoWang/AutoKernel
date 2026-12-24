set -euo pipefail
source env.sh
exec 9>"$root/gpu.lock"
flock -w 1800 9
log="$root/logs/$1"
shift
exec >"$log.log" 2>&1
trap 'status=$?; echo "$status" > "$log.exit"; date -u; nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv' EXIT
set -x
date -u
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv
"$@"
