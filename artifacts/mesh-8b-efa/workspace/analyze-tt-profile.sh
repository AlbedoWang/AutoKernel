set -eo pipefail
cd "$(dirname "$0")"
for rank in 0 1; do
    ips=(ak-efa0 ak-efa1)
    mkdir -p "node$rank/$1"
    rsync -az -e "ssh" "${ips[$rank]}":ak-8b-run/"$1"/replay.sqlite "node$rank/$1/" &
    pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
PYTHONPATH=. python3 trace-stats/tt-split.py node{0,1}/"$1"/replay.sqlite >"$1.log"
