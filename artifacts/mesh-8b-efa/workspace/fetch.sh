set -eu
ips=(ak-efa0 ak-efa1)
for rank in 0 1; do
 rsync -az --include='/large/***' --include='/logs/' --include='/logs/*.txt' --include='/eight/' --include='/eight/*.sha256' --include='/*.exit' --include='/*.boot' --include='/*.log' --include='/nccl-*/' --include='/nccl-*/net.*' --exclude='*' -e "ssh" "${ips[rank]}":ak-8b-run/ "node$rank/" &
 pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid";done
