set -euo pipefail
cd "$(dirname "$0")"
for arm in tp async; do
    case "$arm" in
        tp) port=29659;;
        async) port=29660;;
    esac
    date -u
    bash both.sh flash "flash-$arm" tt-profile.sh "eight_$arm" flash_trace "$port" "flash-$arm-trace"
    bash collect-tt.sh "flash-$arm" "flash-$arm-trace"
    python3 flash-gate.py "flash-$arm-trace" >"flash-$arm-check.log"
done
date -u
