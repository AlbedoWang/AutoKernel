#!/usr/bin/env bash
# Run the first timing order of the eight-GPU comparison kit.
set -euo pipefail
timing=timing-20261222-2029
test "$(cat cpu/eight/run.exit)" = 0
test ! -e "$timing/A-ap"
test ! -e logs/timing-A-ak.log
(cd eight && sha256sum --quiet -c data.sha256)
(cd eight/accumulated && sha256sum --quiet -c frozen.sha256)
cmp eight/accumulated/case.pkl.gz eight/verify/case.pkl.gz
status=0
bash queue.sh ak8-accumulated bash accumulated.sh accumulated verify || status=1
if [[ $(cat logs/ak8-accumulated.exit) == 0 ]]; then
    bash queue.sh ak8-accumulated-ref bash accumulated.sh accumulated reference || status=1
fi
bash queue.sh ap8-verify bash verify8.sh ap || status=1
bash queue.sh timing-A-ak bash accumulated.sh accumulated benchmark || status=1
bash queue.sh timing-A-ap bash "$timing/ap.sh" A-ap || status=1
for mode in tp async; do
    bash queue.sh "timing-A-$mode" bash "$timing/tt_time.sh" "eight_$mode" || status=1
done
exit "$status"
