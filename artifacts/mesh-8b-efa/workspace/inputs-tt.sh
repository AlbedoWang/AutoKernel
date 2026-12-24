set -euo pipefail
cd "$(dirname "$0")"
for arm in tp async;do
  case $arm in
    tp) port=29684;;
    async) port=29685;;
  esac
  date -u
  bash both.sh observe-input "input-$arm" tt.sh "eight_$arm" tt_input "$port"
  bash matched-sequence.sh "input-$arm" full4 "$port"
  bash fetch.sh
  test "$(cat node1/input-$arm.exit)" = 0
done
date -u
