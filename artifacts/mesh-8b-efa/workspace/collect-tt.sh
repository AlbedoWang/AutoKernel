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
gate "$1" ak-efa1
bash fetch.sh
bash analyze-tt-profile.sh "$2"
