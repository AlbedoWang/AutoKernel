set -euo pipefail
cd "$(dirname "$0")"
gate(){
    local name=$1 host=$2
    while true; do
        status=$(ssh -o ConnectTimeout=15 "$host" "cd ak-8b-run && if test -s $name.exit;then cat $name.exit;else echo running;fi")
        case $status in
            running) sleep 12;;
            0) return;;
            *) echo "$name failed $status"; exit 1;;
        esac
    done
}
gate "$1" ak-efa0

model=$2
port=$3
shift 3
for run in "$@";do
    label="matched-$model-$run"
    arm=${run##*-}
    date -u
    echo "$label $port"
    case $arm in
        tp|async|lora) bash both.sh timing "$label" tt.sh "eight_$arm" flash_time "$port";;
        ak|ap) bash both.sh timing "$label" run-eight.sh "$model" "$arm" time "$port";;
        *) exit 1;;
    esac
    gate "$label" ak-efa0
    gate "$label" ak-efa1
    port=$((port+1))
done
date -u
