#!/usr/bin/env bash
# Run on both nodes, starting at the root of separate copies of one fresh freeze.
set -euo pipefail
rank=${1:?Expected node rank}
export MASTER=${2:?Expected rank 0 address} PEER=${3:?Expected peer address}
[[ $rank == 0 || $rank == 1 ]]
test "$(cat 8b/joint.exit)" = 0
sha256sum --quiet -c source.sha256
(cd exterior/8b && sha256sum --quiet -c frozen.sha256)
test ! -e gpu/eight/on/placement.json
mkdir gpu/record
cp exterior/8b/{full8.json,case.pkl.gz,exterior.pkl.gz} gpu/eight/on/
cd gpu
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHFT_LIGHTHOUSE=http://localhost:29510
record() {
    local name=$1 status=0
    shift
    "$@" >"record/$name.log" 2>&1 </dev/null || status=$?
    echo "$status" >"record/$name.exit"
    return "$status"
}
record inputs bash inputs.sh
record eight-verify bash run-eight.sh "$rank" on ak verify 29612
record eight-on bash run-eight.sh "$rank" on ak time 29616
record eight-tt bash tt.sh "$rank" eight_tp flash_time 29617
record eight-ap-verify bash run-eight.sh "$rank" on ap verify 29618
record eight-ap bash run-eight.sh "$rank" on ap time 29619
