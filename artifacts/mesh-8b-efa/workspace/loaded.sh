set -euo pipefail
cd "$(dirname "$0")"
for arm in tp async;do
  case $arm in
   tp) port=29681;;
   async) port=29682;;
  esac
  date -u
  bash both.sh initialized loaded-$arm tt.sh eight_$arm tt_loaded "$port"
  bash matched-sequence.sh "loaded-$arm" full4 "$port"
  bash fetch.sh
  test "$(cat node1/loaded-$arm.exit)" = 0
  grep 'PASS loaded weights' "node0/loaded-$arm.log"
done
date -u
