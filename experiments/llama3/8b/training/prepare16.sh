#!/usr/bin/env bash
# Reassemble the standalone P2P search and the matching two-node drivers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
kit=$here/../../../../artifacts/five-workloads/workspace
runs=$(realpath "${1:?Expected the archive/runs directory}")
src=$runs/rdma-p2p-standalone-20261227
drivers=$runs/rdma-8b-p2p-20261227/benchmark8/gpu
test -z "$(ls -A)" || { echo "Start in an empty directory." >&2; exit 1; }
(cd "$src" && sha256sum --quiet -c provenance/source.sha256)
tar xzf "$src/provenance/source.tar.gz" 8b exterior spatial.sh finish.sh freeze.py \
    decoder-check.sh audit-decoder.py phase.py phase.sh
mkdir -p gpu/eight/on
cp "$drivers"/{data.sha256,model.sha256,inputs.sha256,inputs.sh,tt_export.py,tt_shard.sh} gpu/
cp "$drivers"/{flash_time.py,flash_cases.py,tt.sh,run-eight.sh} gpu/
cp "$drivers"/eight/{data.py,tokenizer.json,data.json} gpu/eight/
cp -R "$runs/compare-five-eef3978-20261222-1750"/{ap,titan} gpu/
cp -R 8b/physical/{autokernel,proto} gpu/eight/on/
cp 8b/runtime/*.py gpu/eight/on/
patch --batch --forward --fuzz=0 -s -d gpu/eight/on -p1 < "$here/ap16.patch"
sed -i 's|/dev/shm/mesh-8b-efa-20261224/full4|verification|g' gpu/eight/on/{trainstep,reference,boundaries}.py
cp "$kit/env.sh" gpu/env.sh
cat >>gpu/env.sh <<'ENV'
export FI_PROVIDER=efa NCCL_DEBUG=INFO
export LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:$LD_LIBRARY_PATH"
iface=$(ip route get "$PEER" | awk 'NR==1 {for(i=1;i<=NF;i++) if($i=="dev")print $(i+1)}')
test -n "$iface"
export NCCL_SOCKET_IFNAME="=$iface"
export PYTHONPATH="$root/eight/on:$root:$PYTHONPATH"
ENV
find . -type f ! -name source.sha256 -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >source.sha256
echo "Run from this directory: bash spatial.sh 8b && bash finish.sh 8b"
